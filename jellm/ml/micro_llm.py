"""jelNet-v2 — Pure-NumPy Frontier-Architecture Trainable Micro-LLM for jelSI.

Reverse-engineers core Qwen3 & Phi-4 compact architecture breakthroughs into a
100% offline, zero-external-dependency CPU-trainable neural core (<25 MB RAM):
1. RMSNorm (faster & lower memory than LayerNorm)
2. QK-Norm (per-head RMSNorm on Q & K — prevents attention logit explosion)
3. RoPE (Rotary Position Embeddings for superior length generalization)
4. Grouped-Query Attention (GQA — slashes KV memory footprint by 2x)
5. Sparse Top-2 SwiGLU Mixture-of-Experts (MoE — 4 experts, 2 active per token)
6. Hot-Swappable Rank-r LoRA Domain Adapters (for .kpkg specialization with zero forgetting)
"""
from __future__ import annotations

import json
import re
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np

from ..paths import MICRO_LLM_DIR, ensure_directories

WORD_SPLIT_RE = re.compile(r"[A-Za-z0-9_']+|[.,!?;:\-\(\)\[\]\"/\n]")
ARCH_VERSION = "jelNet-v2"


def _softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    m = np.max(x, axis=axis, keepdims=True)
    e = np.exp(x - m)
    return e / np.sum(e, axis=axis, keepdims=True)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    xc = np.clip(x, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-xc))


def _rms_norm(x: np.ndarray, g: np.ndarray, eps: float = 1e-5):
    ms = np.mean(x * x, axis=-1, keepdims=True)
    inv_rms = 1.0 / np.sqrt(ms + eps)
    x_hat = x * inv_rms
    return x_hat * g, (x_hat, inv_rms, g)


def _rms_norm_backward(dout: np.ndarray, cache):
    x_hat, inv_rms, g = cache
    dg = np.sum(dout * x_hat, axis=tuple(range(dout.ndim - 1)))
    dx_hat = dout * g
    dot = np.mean(dx_hat * x_hat, axis=-1, keepdims=True)
    dx = (dx_hat - x_hat * dot) * inv_rms
    return dx, dg


def _build_rope_tables(max_seq: int, head_dim: int, base: float = 10000.0):
    half = head_dim // 2
    inv_freq = 1.0 / (base ** (np.arange(0, half, dtype=np.float32) * 2.0 / float(head_dim)))
    positions = np.arange(max_seq, dtype=np.float32)
    freqs = np.outer(positions, inv_freq)  # (max_seq, half)
    return np.cos(freqs).astype(np.float32), np.sin(freqs).astype(np.float32)


def _apply_rope(x: np.ndarray, cos: np.ndarray, sin: np.ndarray) -> np.ndarray:
    """Apply RoPE to tensor x of shape (H, T, hd)."""
    T = x.shape[1]
    c = cos[:T][None, :, :]
    s = sin[:T][None, :, :]
    x_e = x[..., 0::2]
    x_o = x[..., 1::2]
    out = np.empty_like(x)
    out[..., 0::2] = x_e * c - x_o * s
    out[..., 1::2] = x_e * s + x_o * c
    return out


def _apply_rope_backward(dy: np.ndarray, cos: np.ndarray, sin: np.ndarray) -> np.ndarray:
    """Exact inverse rotation R(theta)^T = R(-theta)."""
    T = dy.shape[1]
    c = cos[:T][None, :, :]
    s = sin[:T][None, :, :]
    dy_e = dy[..., 0::2]
    dy_o = dy[..., 1::2]
    dx = np.empty_like(dy)
    dx[..., 0::2] = dy_e * c + dy_o * s
    dx[..., 1::2] = -dy_e * s + dy_o * c
    return dx


class MicroTransformerLM:
    """jelNet-v2 compact causal Transformer: RMSNorm + RoPE + GQA + QK-Norm + Sparse SwiGLU-MoE + LoRA."""

    SPECIAL_TOKENS = ["<pad>", "<unk>", "<bos>", "<eos>"]

    def __init__(
        self,
        checkpoint_dir: Path = MICRO_LLM_DIR,
        d_model: int = 64,
        n_heads: int = 4,
        n_kv_heads: int = 2,
        n_experts: int = 4,
        top_k_experts: int = 2,
        seq_len: int = 48,
        max_vocab: int = 3072,
        lora_rank: int = 8,
    ) -> None:
        ensure_directories()
        self.checkpoint_dir = checkpoint_dir
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.lora_dir = self.checkpoint_dir / "loras"
        self.lora_dir.mkdir(parents=True, exist_ok=True)

        self.d_model = d_model
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads if (n_heads % n_kv_heads == 0) else n_heads
        self.kv_groups = self.n_heads // self.n_kv_heads
        self.head_dim = d_model // n_heads
        self.kv_dim = self.n_kv_heads * self.head_dim
        self.n_experts = n_experts
        self.top_k_experts = min(top_k_experts, n_experts)
        self.dff_expert = d_model  # Compact per-expert hidden width (total MoE = 4x, active top-2 = 2x)
        self.seq_len = seq_len
        self.max_vocab = max_vocab
        self.lora_rank = lora_rank

        self._lock = threading.RLock()
        self.vocab: list[str] = list(self.SPECIAL_TOKENS)
        self.tok2id: dict[str, int] = {t: i for i, t in enumerate(self.vocab)}
        self.params: dict[str, np.ndarray] = {}
        self.adam_m: dict[str, np.ndarray] = {}
        self.adam_v: dict[str, np.ndarray] = {}
        self.active_lora_id: str = ""
        self.active_lora: dict[str, np.ndarray] | None = None
        self.step: int = 0
        self.history: list[dict[str, Any]] = []
        self.trained_tokens: int = 0

        self.rope_cos, self.rope_sin = _build_rope_tables(max(128, self.seq_len * 2), self.head_dim)

        if not self.load():
            self._init_weights(len(self.vocab))

    def _init_weights(self, vocab_size: int) -> None:
        rng = np.random.default_rng(42)
        d = self.d_model
        kvd = self.kv_dim
        hd = self.head_dim
        de = self.dff_expert
        s = 0.07

        p: dict[str, np.ndarray] = {
            "wte": (rng.standard_normal((vocab_size, d)) * s).astype(np.float32),
            "rms1_g": np.ones(d, dtype=np.float32),
            "wq": (rng.standard_normal((d, d)) * s).astype(np.float32),
            "wk": (rng.standard_normal((d, kvd)) * s).astype(np.float32),
            "wv": (rng.standard_normal((d, kvd)) * s).astype(np.float32),
            "wo": (rng.standard_normal((d, d)) * s).astype(np.float32),
            "q_norm_g": np.ones(hd, dtype=np.float32),
            "k_norm_g": np.ones(hd, dtype=np.float32),
            "rms2_g": np.ones(d, dtype=np.float32),
            "w_router": (rng.standard_normal((d, self.n_experts)) * 0.04).astype(np.float32),
            "rmsf_g": np.ones(d, dtype=np.float32),
            "lm_head": (rng.standard_normal((d, vocab_size)) * s).astype(np.float32),
            "lm_bias": np.zeros(vocab_size, dtype=np.float32),
        }
        for e in range(self.n_experts):
            p[f"e{e}_wg"] = (rng.standard_normal((d, de)) * s).astype(np.float32)
            p[f"e{e}_wu"] = (rng.standard_normal((d, de)) * s).astype(np.float32)
            p[f"e{e}_wd"] = (rng.standard_normal((de, d)) * s).astype(np.float32)

        self.params = p
        self.adam_m = {k: np.zeros_like(v) for k, v in self.params.items()}
        self.adam_v = {k: np.zeros_like(v) for k, v in self.params.items()}

    def _expand_vocab(self, tokens: list[str]) -> int:
        added = 0
        counts: dict[str, int] = {}
        for t in tokens:
            counts[t] = counts.get(t, 0) + 1
        ranked = sorted(counts.items(), key=lambda kv: kv[1], reverse=True)
        new_words = [w for w, _ in ranked if w not in self.tok2id]
        room = max(0, self.max_vocab - len(self.vocab))
        new_words = new_words[:room]
        if not new_words:
            return 0

        for w in new_words:
            self.tok2id[w] = len(self.vocab)
            self.vocab.append(w)
            added += 1
        new_v = len(self.vocab)

        rng = np.random.default_rng(100 + new_v)
        d = self.d_model
        wte_ext = (rng.standard_normal((added, d)) * 0.07).astype(np.float32)
        head_ext = (rng.standard_normal((d, added)) * 0.07).astype(np.float32)
        bias_ext = np.zeros(added, dtype=np.float32)

        self.params["wte"] = np.concatenate([self.params["wte"], wte_ext], axis=0)
        self.params["lm_head"] = np.concatenate([self.params["lm_head"], head_ext], axis=1)
        self.params["lm_bias"] = np.concatenate([self.params["lm_bias"], bias_ext], axis=0)

        for store in (self.adam_m, self.adam_v):
            store["wte"] = np.concatenate([store["wte"], np.zeros((added, d), dtype=np.float32)], axis=0)
            store["lm_head"] = np.concatenate([store["lm_head"], np.zeros((d, added), dtype=np.float32)], axis=1)
            store["lm_bias"] = np.concatenate([store["lm_bias"], np.zeros(added, dtype=np.float32)], axis=0)
        return added

    def tokenize(self, text: str) -> list[str]:
        return WORD_SPLIT_RE.findall(text.lower())

    def encode(self, text: str) -> list[int]:
        unk = self.tok2id["<unk>"]
        return [self.tok2id.get(tok, unk) for tok in self.tokenize(text)]

    def decode(self, ids: list[int]) -> str:
        words = [self.vocab[i] for i in ids if 0 <= i < len(self.vocab) and self.vocab[i] not in self.SPECIAL_TOKENS]
        out = ""
        for w in words:
            if w in ".,!?;:)]":
                out += w
            elif w == "\n":
                out += "\n"
            elif not out or out.endswith(("\n", "(", "[")):
                out += w
            else:
                out += " " + w
        return out.strip()

    def _effective_wq_wo(self, lora: dict[str, np.ndarray] | None = None):
        p = self.params
        l_dict = lora if lora is not None else self.active_lora
        if l_dict is None:
            return p["wq"], p["wo"]
        scale = 1.0 / float(max(1, l_dict["q_A"].shape[1]))
        wq = p["wq"] + scale * (l_dict["q_A"] @ l_dict["q_B"])
        wo = p["wo"] + scale * (l_dict["o_A"] @ l_dict["o_B"])
        return wq, wo

    def _forward_logits(self, x_ids: np.ndarray, lora: dict[str, np.ndarray] | None = None) -> np.ndarray:
        """Fast inference-only forward pass for jelNet-v2."""
        T = len(x_ids)
        p = self.params
        d, H, Hkv, hd = self.d_model, self.n_heads, self.n_kv_heads, self.head_dim
        wq, wo = self._effective_wq_wo(lora)

        x = p["wte"][x_ids]  # (T, d) — RoPE supplies position info
        n1, _ = _rms_norm(x, p["rms1_g"])
        Q = (n1 @ wq).reshape(T, H, hd).transpose(1, 0, 2)
        K = (n1 @ p["wk"]).reshape(T, Hkv, hd).transpose(1, 0, 2)
        V = (n1 @ p["wv"]).reshape(T, Hkv, hd).transpose(1, 0, 2)

        # QK-Norm + RoPE
        Q, _ = _rms_norm(Q, p["q_norm_g"])
        K, _ = _rms_norm(K, p["k_norm_g"])
        Q = _apply_rope(Q, self.rope_cos, self.rope_sin)
        K = _apply_rope(K, self.rope_cos, self.rope_sin)

        # GQA KV repeat
        K_rep = np.repeat(K, self.kv_groups, axis=0)
        V_rep = np.repeat(V, self.kv_groups, axis=0)

        scale = 1.0 / np.sqrt(float(hd))
        scores = np.matmul(Q, K_rep.transpose(0, 2, 1)) * scale
        mask = np.triu(np.ones((T, T), dtype=np.float32), k=1) * -1e9
        attn = _softmax(scores + mask[None, :, :], axis=-1)
        ctx = np.matmul(attn, V_rep).transpose(1, 0, 2).reshape(T, d)
        x1 = x + ctx @ wo

        # Sparse Top-2 SwiGLU Mixture-of-Experts
        n2, _ = _rms_norm(x1, p["rms2_g"])
        r_probs = _softmax(n2 @ p["w_router"], axis=-1)  # (T, E)
        top_idx = np.argsort(-r_probs, axis=-1)[:, : self.top_k_experts]
        top_w = np.take_along_axis(r_probs, top_idx, axis=-1)
        top_w = top_w / (np.sum(top_w, axis=-1, keepdims=True) + 1e-8)

        moe_out = np.zeros_like(n2)
        for e in range(self.n_experts):
            mask_e = (top_idx == e)
            if not np.any(mask_e):
                continue
            weights_e = np.sum(np.where(mask_e, top_w, 0.0), axis=-1, keepdims=True)  # (T, 1)
            g_pre = n2 @ p[f"e{e}_wg"]
            u_pre = n2 @ p[f"e{e}_wu"]
            h = (g_pre * _sigmoid(g_pre)) * u_pre
            moe_out += weights_e * (h @ p[f"e{e}_wd"])
        x2 = x1 + moe_out

        nf, _ = _rms_norm(x2, p["rmsf_g"])
        return nf @ p["lm_head"] + p["lm_bias"]

    def _forward_and_loss(
        self,
        x_ids: np.ndarray,
        y_ids: np.ndarray,
        lora_only: dict[str, np.ndarray] | None = None,
    ):
        """Full forward + exact analytical backpropagation for jelNet-v2."""
        T = len(x_ids)
        p = self.params
        d, H, Hkv, hd = self.d_model, self.n_heads, self.n_kv_heads, self.head_dim
        wq, wo = self._effective_wq_wo(lora_only)

        x = p["wte"][x_ids]  # (T, d)

        # 1. Pre-RMSNorm + GQA + QK-Norm + RoPE
        n1, rms1_cache = _rms_norm(x, p["rms1_g"])
        Q_lin = (n1 @ wq).reshape(T, H, hd).transpose(1, 0, 2)
        K_lin = (n1 @ p["wk"]).reshape(T, Hkv, hd).transpose(1, 0, 2)
        V = (n1 @ p["wv"]).reshape(T, Hkv, hd).transpose(1, 0, 2)

        Q_norm, qn_cache = _rms_norm(Q_lin, p["q_norm_g"])
        K_norm, kn_cache = _rms_norm(K_lin, p["k_norm_g"])
        Q = _apply_rope(Q_norm, self.rope_cos, self.rope_sin)
        K = _apply_rope(K_norm, self.rope_cos, self.rope_sin)

        K_rep = np.repeat(K, self.kv_groups, axis=0)
        V_rep = np.repeat(V, self.kv_groups, axis=0)

        scale = 1.0 / np.sqrt(float(hd))
        scores = np.matmul(Q, K_rep.transpose(0, 2, 1)) * scale
        mask = np.triu(np.ones((T, T), dtype=np.float32), k=1) * -1e9
        attn = _softmax(scores + mask[None, :, :], axis=-1)
        ctx = np.matmul(attn, V_rep)
        ctx_cat = ctx.transpose(1, 0, 2).reshape(T, d)
        x1 = x + ctx_cat @ wo

        # 2. Pre-RMSNorm + Sparse Top-2 SwiGLU MoE
        n2, rms2_cache = _rms_norm(x1, p["rms2_g"])
        r_logits = n2 @ p["w_router"]  # (T, E)
        r_probs = _softmax(r_logits, axis=-1)
        top_idx = np.argsort(-r_probs, axis=-1)[:, : self.top_k_experts]
        top_mask = np.zeros_like(r_probs)
        for k_pos in range(self.top_k_experts):
            top_mask[np.arange(T), top_idx[:, k_pos]] = 1.0
        masked_p = r_probs * top_mask
        sum_mp = np.sum(masked_p, axis=-1, keepdims=True) + 1e-8
        gate_w = masked_p / sum_mp  # (T, E) sparse top-2 normalized weights

        moe_out = np.zeros_like(n2)
        expert_caches: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
        for e in range(self.n_experts):
            we = gate_w[:, e : e + 1]  # (T, 1)
            if not np.any(we > 0.0):
                continue
            g_pre = n2 @ p[f"e{e}_wg"]
            u_pre = n2 @ p[f"e{e}_wu"]
            sig_g = _sigmoid(g_pre)
            silu_g = g_pre * sig_g
            h = silu_g * u_pre
            y_e = h @ p[f"e{e}_wd"]
            moe_out += we * y_e
            expert_caches[e] = (g_pre, u_pre, sig_g, h, y_e)
        x2 = x1 + moe_out

        # 3. Final RMSNorm + LM Head
        nf, rmsf_cache = _rms_norm(x2, p["rmsf_g"])
        logits = nf @ p["lm_head"] + p["lm_bias"]
        probs = _softmax(logits, axis=-1)
        loss = -float(np.mean(np.log(probs[np.arange(T), y_ids] + 1e-9)))

        # --- Backward Pass ---
        grads: dict[str, np.ndarray] = {}
        dlogits = probs.copy()
        dlogits[np.arange(T), y_ids] -= 1.0
        dlogits /= float(T)

        if lora_only is None:
            grads["lm_head"] = nf.T @ dlogits
            grads["lm_bias"] = np.sum(dlogits, axis=0)
        dnf = dlogits @ p["lm_head"].T
        dx2, drmsf_g = _rms_norm_backward(dnf, rmsf_cache)
        if lora_only is None:
            grads["rmsf_g"] = drmsf_g

        # MoE Backward
        dn2 = np.zeros_like(n2)
        dgate_w = np.zeros_like(gate_w)
        for e in range(self.n_experts):
            if e not in expert_caches:
                if lora_only is None:
                    grads[f"e{e}_wg"] = np.zeros_like(p[f"e{e}_wg"])
                    grads[f"e{e}_wu"] = np.zeros_like(p[f"e{e}_wu"])
                    grads[f"e{e}_wd"] = np.zeros_like(p[f"e{e}_wd"])
                continue
            g_pre, u_pre, sig_g, h, y_e = expert_caches[e]
            we = gate_w[:, e : e + 1]
            dgate_w[:, e] = np.sum(dx2 * y_e, axis=-1)
            dy_e = dx2 * we
            dh = dy_e @ p[f"e{e}_wd"].T
            du_pre = dh * (g_pre * sig_g)
            dsilu_g = dh * u_pre
            dg_pre = dsilu_g * (sig_g * (1.0 + g_pre * (1.0 - sig_g)))
            if lora_only is None:
                grads[f"e{e}_wd"] = h.T @ dy_e
                grads[f"e{e}_wu"] = n2.T @ du_pre
                grads[f"e{e}_wg"] = n2.T @ dg_pre
            dn2 += dg_pre @ p[f"e{e}_wg"].T + du_pre @ p[f"e{e}_wu"].T

        # Router backward through sparse renormalization + softmax
        dmasked_p = (dgate_w - np.sum(dgate_w * gate_w, axis=-1, keepdims=True)) / sum_mp
        dr_probs = dmasked_p * top_mask
        dr_logits = r_probs * (dr_probs - np.sum(dr_probs * r_probs, axis=-1, keepdims=True))
        if lora_only is None:
            grads["w_router"] = n2.T @ dr_logits
        dn2 += dr_logits @ p["w_router"].T

        dx1_moe, drms2_g = _rms_norm_backward(dn2, rms2_cache)
        if lora_only is None:
            grads["rms2_g"] = drms2_g
        dx1 = dx2 + dx1_moe

        # Attention Backward (wo + GQA + RoPE + QK-Norm)
        dwo_full = ctx_cat.T @ dx1
        if lora_only is not None:
            l_scale = 1.0 / float(max(1, lora_only["o_A"].shape[1]))
            grads["o_A"] = l_scale * (dwo_full @ lora_only["o_B"].T)
            grads["o_B"] = l_scale * (lora_only["o_A"].T @ dwo_full)
        else:
            grads["wo"] = dwo_full

        dctx_cat = dx1 @ wo.T
        dctx = dctx_cat.reshape(T, H, hd).transpose(1, 0, 2)
        dattn = np.matmul(dctx, V_rep.transpose(0, 2, 1))
        dV_rep = np.matmul(attn.transpose(0, 2, 1), dctx)

        dscores = attn * (dattn - np.sum(dattn * attn, axis=-1, keepdims=True)) * scale
        dQ = np.matmul(dscores, K_rep)
        dK_rep = np.matmul(dscores.transpose(0, 2, 1), Q)

        # Collapse GQA grouped gradients back to (Hkv, T, hd)
        dK = dK_rep.reshape(Hkv, self.kv_groups, T, hd).sum(axis=1)
        dV = dV_rep.reshape(Hkv, self.kv_groups, T, hd).sum(axis=1)

        # RoPE backward + QK-Norm backward
        dQ_norm = _apply_rope_backward(dQ, self.rope_cos, self.rope_sin)
        dK_norm = _apply_rope_backward(dK, self.rope_cos, self.rope_sin)
        dQ_lin, dq_norm_g = _rms_norm_backward(dQ_norm, qn_cache)
        dK_lin, dk_norm_g = _rms_norm_backward(dK_norm, kn_cache)

        dQ_2d = dQ_lin.transpose(1, 0, 2).reshape(T, d)
        dK_2d = dK_lin.transpose(1, 0, 2).reshape(T, self.kv_dim)
        dV_2d = dV.transpose(1, 0, 2).reshape(T, self.kv_dim)

        dwq_full = n1.T @ dQ_2d
        if lora_only is not None:
            l_scale = 1.0 / float(max(1, lora_only["q_A"].shape[1]))
            grads["q_A"] = l_scale * (dwq_full @ lora_only["q_B"].T)
            grads["q_B"] = l_scale * (lora_only["q_A"].T @ dwq_full)
            return loss, grads

        grads["wq"] = dwq_full
        grads["wk"] = n1.T @ dK_2d
        grads["wv"] = n1.T @ dV_2d
        grads["q_norm_g"] = dq_norm_g
        grads["k_norm_g"] = dk_norm_g

        dn1 = dQ_2d @ wq.T + dK_2d @ p["wk"].T + dV_2d @ p["wv"].T
        dx_attn, grads["rms1_g"] = _rms_norm_backward(dn1, rms1_cache)
        dx = dx1 + dx_attn

        dwte = np.zeros_like(p["wte"])
        np.add.at(dwte, x_ids, dx)
        grads["wte"] = dwte

        return loss, grads

    def _adamw_step(self, grads: dict[str, np.ndarray], lr: float = 0.008, wd: float = 0.01) -> None:
        self.step += 1
        b1, b2, eps = 0.9, 0.999, 1e-8
        bc1 = 1.0 - b1 ** self.step
        bc2 = 1.0 - b2 ** self.step
        for k, g in grads.items():
            g_clip = np.clip(g, -2.0, 2.0)
            self.adam_m[k] = b1 * self.adam_m[k] + (1.0 - b1) * g_clip
            self.adam_v[k] = b2 * self.adam_v[k] + (1.0 - b2) * (g_clip * g_clip)
            m_hat = self.adam_m[k] / bc1
            v_hat = self.adam_v[k] / bc2
            self.params[k] = self.params[k] * (1.0 - lr * wd) - lr * m_hat / (np.sqrt(v_hat) + eps)

    def _build_windows(self, ids: list[int]) -> list[tuple[np.ndarray, np.ndarray]]:
        seq_len = min(self.seq_len, max(4, len(ids) - 1))
        windows: list[tuple[np.ndarray, np.ndarray]] = []
        stride = max(2, seq_len // 2)
        for i in range(0, max(1, len(ids) - seq_len), stride):
            x = np.array(ids[i : i + seq_len], dtype=np.int64)
            y = np.array(ids[i + 1 : i + 1 + seq_len], dtype=np.int64)
            if len(x) == len(y) and len(x) >= 2:
                windows.append((x, y))
        if not windows:
            windows.append((np.array(ids[:-1], dtype=np.int64), np.array(ids[1:], dtype=np.int64)))
        return windows

    def train_on_text(self, corpus: str, epochs: int = 6, lr: float = 0.008, max_steps: int = 180) -> dict[str, Any]:
        with self._lock:
            toks = self.tokenize(corpus)
            if len(toks) < 8:
                raise ValueError("Need at least 8 tokens of training text to train jelNet-v2.")

            t0 = time.time()
            added_vocab = self._expand_vocab(toks)
            ids = [self.tok2id["<bos>"]] + self.encode(corpus) + [self.tok2id["<eos>"]]
            windows = self._build_windows(ids)

            epoch_losses: list[float] = []
            steps_run = 0
            rng = np.random.default_rng(self.step + 7)
            for _ep in range(epochs):
                order = rng.permutation(len(windows))
                losses: list[float] = []
                for idx in order:
                    x, y = windows[int(idx)]
                    loss, grads = self._forward_and_loss(x, y)
                    self._adamw_step(grads, lr=lr)
                    losses.append(loss)
                    steps_run += 1
                    self.trained_tokens += len(x)
                    if steps_run >= max_steps:
                        break
                epoch_losses.append(round(float(np.mean(losses)), 4))
                if steps_run >= max_steps:
                    break

            elapsed = round(time.time() - t0, 2)
            record = {
                "architecture": ARCH_VERSION,
                "step": self.step,
                "epochs": len(epoch_losses),
                "initial_loss": epoch_losses[0],
                "final_loss": epoch_losses[-1],
                "epoch_losses": epoch_losses,
                "vocab_size": len(self.vocab),
                "added_vocab": added_vocab,
                "elapsed_sec": elapsed,
            }
            self.history.append(record)
            self.history = self.history[-50:]
            self.save()
            return record

    def train_lora_adapter(
        self,
        adapter_id: str,
        corpus: str,
        epochs: int = 5,
        lr: float = 0.015,
        max_steps: int = 100,
    ) -> dict[str, Any]:
        """Train a hot-swappable rank-r domain LoRA adapter (e.g. from a .kpkg) while freezing base weights."""
        with self._lock:
            safe_id = re.sub(r"[^a-zA-Z0-9._-]+", "-", adapter_id.strip()) or "domain-lora"
            toks = self.tokenize(corpus)
            if len(toks) < 8:
                raise ValueError("Need at least 8 tokens to train a domain LoRA adapter.")
            added_vocab = self._expand_vocab(toks)
            ids = [self.tok2id["<bos>"]] + self.encode(corpus) + [self.tok2id["<eos>"]]
            windows = self._build_windows(ids)

            d, r = self.d_model, self.lora_rank
            rng = np.random.default_rng(abs(hash(safe_id)) % 100000)
            lora = {
                "q_A": (rng.standard_normal((d, r)) * 0.05).astype(np.float32),
                "q_B": np.zeros((r, d), dtype=np.float32),
                "o_A": (rng.standard_normal((d, r)) * 0.05).astype(np.float32),
                "o_B": np.zeros((r, d), dtype=np.float32),
            }
            m = {k: np.zeros_like(v) for k, v in lora.items()}
            v = {k: np.zeros_like(v) for k, v in lora.items()}
            lstep = 0
            epoch_losses: list[float] = []
            t0 = time.time()

            for _ep in range(epochs):
                losses: list[float] = []
                for idx in rng.permutation(len(windows)):
                    x, y = windows[int(idx)]
                    loss, grads = self._forward_and_loss(x, y, lora_only=lora)
                    lstep += 1
                    bc1 = 1.0 - 0.9 ** lstep
                    bc2 = 1.0 - 0.999 ** lstep
                    for k, g in grads.items():
                        gc = np.clip(g, -2.0, 2.0)
                        m[k] = 0.9 * m[k] + 0.1 * gc
                        v[k] = 0.999 * v[k] + 0.001 * (gc * gc)
                        lora[k] -= lr * (m[k] / bc1) / (np.sqrt(v[k] / bc2) + 1e-8)
                    losses.append(loss)
                    if lstep >= max_steps:
                        break
                epoch_losses.append(round(float(np.mean(losses)), 4))
                if lstep >= max_steps:
                    break

            lora_path = self.lora_dir / f"{safe_id}.npz"
            np.savez_compressed(str(lora_path), **lora)
            self.active_lora_id = safe_id
            self.active_lora = lora
            self.save()
            return {
                "adapter_id": safe_id,
                "rank": r,
                "lora_params": int(sum(arr.size for arr in lora.values())),
                "initial_loss": epoch_losses[0],
                "final_loss": epoch_losses[-1],
                "steps": lstep,
                "added_vocab": added_vocab,
                "elapsed_sec": round(time.time() - t0, 2),
            }

    def list_lora_adapters(self) -> list[str]:
        return sorted(p.stem for p in self.lora_dir.glob("*.npz"))

    def load_lora_adapter(self, adapter_id: str) -> bool:
        with self._lock:
            if not adapter_id:
                self.active_lora_id = ""
                self.active_lora = None
                return True
            path = self.lora_dir / f"{Path(adapter_id).stem}.npz"
            if not path.exists():
                return False
            data = np.load(str(path))
            self.active_lora = {k: data[k].astype(np.float32) for k in data.files}
            self.active_lora_id = path.stem
            return True

    def generate(self, prompt: str, max_new_tokens: int = 48, temperature: float = 0.75) -> str:
        with self._lock:
            if len(self.vocab) <= len(self.SPECIAL_TOKENS) or (self.step == 0 and self.active_lora is None):
                return (
                    "The built-in jelNet-v2 Micro-LLM has not been trained yet. Open 'Training & Grounding' "
                    "to train it on your documents / .kpkg packs or switch back to the GGUF llama.cpp engine."
                )

            ids = [self.tok2id["<bos>"]] + self.encode(prompt)
            if len(ids) == 1:
                ids.append(min(len(self.vocab) - 1, len(self.SPECIAL_TOKENS)))

            rng = np.random.default_rng()
            generated: list[int] = []
            eos_id = self.tok2id["<eos>"]

            for _ in range(max_new_tokens):
                ctx_ids = np.array(ids[-self.seq_len :], dtype=np.int64)
                logits = self._forward_logits(ctx_ids)[-1]
                logits[:3] = -1e9
                temp = max(0.15, float(temperature))
                probs = _softmax(logits / temp, axis=-1)
                next_id = int(rng.choice(len(self.vocab), p=probs))
                if next_id == eos_id:
                    break
                ids.append(next_id)
                generated.append(next_id)

            return self.decode(generated) or "(end of sequence)"

    def param_count(self) -> int:
        return int(sum(v.size for v in self.params.values()))

    def active_param_count(self) -> int:
        inactive_experts = max(0, self.n_experts - self.top_k_experts)
        per_expert = sum(self.params[f"e0_{w}"].size for w in ("wg", "wu", "wd"))
        return int(self.param_count() - inactive_experts * per_expert)

    def status(self) -> dict[str, Any]:
        with self._lock:
            return {
                "architecture": ARCH_VERSION,
                "primitives": ["RMSNorm", "RoPE", "GQA", "QK-Norm", f"SwiGLU-MoE ({self.top_k_experts}/{self.n_experts})", f"LoRA-r{self.lora_rank}"],
                "d_model": self.d_model,
                "n_heads": self.n_heads,
                "n_kv_heads": self.n_kv_heads,
                "n_experts": self.n_experts,
                "top_k_experts": self.top_k_experts,
                "seq_len": self.seq_len,
                "vocab_size": len(self.vocab),
                "param_count": self.param_count(),
                "active_param_count": self.active_param_count(),
                "active_lora_id": self.active_lora_id,
                "lora_adapters": self.list_lora_adapters(),
                "training_steps": self.step,
                "trained_tokens": self.trained_tokens,
                "recent_runs": self.history[-10:],
            }

    def save(self) -> None:
        meta = {
            "architecture": ARCH_VERSION,
            "d_model": self.d_model,
            "n_heads": self.n_heads,
            "n_kv_heads": self.n_kv_heads,
            "n_experts": self.n_experts,
            "top_k_experts": self.top_k_experts,
            "lora_rank": self.lora_rank,
            "active_lora_id": self.active_lora_id,
            "seq_len": self.seq_len,
            "vocab": self.vocab,
            "step": self.step,
            "trained_tokens": self.trained_tokens,
            "history": self.history,
        }
        (self.checkpoint_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        np.savez_compressed(str(self.checkpoint_dir / "weights.npz"), **self.params)

    def load(self) -> bool:
        meta_path = self.checkpoint_dir / "meta.json"
        weights_path = self.checkpoint_dir / "weights.npz"
        if not (meta_path.exists() and weights_path.exists()):
            return False
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if meta.get("architecture") != ARCH_VERSION:
                return False
            self.d_model = int(meta["d_model"])
            self.n_heads = int(meta["n_heads"])
            self.n_kv_heads = int(meta.get("n_kv_heads", max(1, self.n_heads // 2)))
            self.kv_groups = self.n_heads // self.n_kv_heads
            self.head_dim = self.d_model // self.n_heads
            self.kv_dim = self.n_kv_heads * self.head_dim
            self.n_experts = int(meta.get("n_experts", 4))
            self.top_k_experts = int(meta.get("top_k_experts", 2))
            self.lora_rank = int(meta.get("lora_rank", 8))
            self.seq_len = int(meta["seq_len"])
            self.vocab = list(meta["vocab"])
            self.tok2id = {t: i for i, t in enumerate(self.vocab)}
            self.step = int(meta.get("step", 0))
            self.trained_tokens = int(meta.get("trained_tokens", 0))
            self.history = list(meta.get("history", []))
            self.rope_cos, self.rope_sin = _build_rope_tables(max(128, self.seq_len * 2), self.head_dim)
            data = np.load(str(weights_path))
            self.params = {k: data[k].astype(np.float32) for k in data.files}
            self.adam_m = {k: np.zeros_like(v) for k, v in self.params.items()}
            self.adam_v = {k: np.zeros_like(v) for k, v in self.params.items()}
            saved_lora = str(meta.get("active_lora_id", ""))
            if saved_lora:
                self.load_lora_adapter(saved_lora)
            return True
        except Exception:
            return False
