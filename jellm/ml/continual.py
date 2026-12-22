"""Continual Machine Learning, Adaptive Memory, Neural Reranker, & Upgrade Packs for jelSI.

Allows jelSI to genuinely grow and adapt over time and preserve its learned intelligence
across base-model upgrades:
1. Adaptive Memory DB (auto-extracted & user-taught facts/preferences with salience decay/boost).
2. Supervised Teaching (SFT) & Preference (DPO) JSONL dataset curation from live chat feedback.
3. Real trainable 2-layer NumPy Neural Relevance/Preference Network (MLP + Adam) trained on
   user feedback & grounded pairs to continuously improve retrieval & response grounding.
4. Portable `.jellmpack` upgrade bundles (export/import all learned weights, memories, datasets,
   and guardrails when upgrading to a larger or newer GGUF model).
"""
from __future__ import annotations

import json
import re
import contextlib
import sqlite3
import threading
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from ..paths import (
    ADAPTERS_DIR,
    CONFIG_PATH,
    DPO_DATASET_PATH,
    EXPORTS_DIR,
    GROUNDING_DB,
    MEMORY_DB,
    MICRO_LLM_DIR,
    SFT_DATASET_PATH,
    ensure_directories,
)
from .grounding import EMBED_DIM, local_embed

MEMORY_PATTERNS = [
    re.compile(r"\b(?:my name is|call me)\s+([A-Z][a-zA-Z0-9_\- ]{1,30})", re.IGNORECASE),
    re.compile(r"\b(?:i prefer|always use|remember that)\s+([^.!?\n]{4,140})", re.IGNORECASE),
    re.compile(r"\b(?:i work (?:as|on|at)|my role is)\s+([^.!?\n]{3,120})", re.IGNORECASE),
]


class NeuralPreferenceScorer:
    """2-layer MLP trained online with Adam on (query_vec, doc_vec) relevance pairs."""

    def __init__(self, weights_path: Path = ADAPTERS_DIR / "neural_reranker.npz") -> None:
        self.weights_path = weights_path
        self.weights_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self.in_dim = EMBED_DIM * 2 + 2  # q_vec, c_vec, dot, l1_dist
        self.h_dim = 48
        self.step = 0
        self.loss_history: list[float] = []
        self._init_or_load()

    def _init_or_load(self) -> None:
        if self.weights_path.exists():
            try:
                d = np.load(str(self.weights_path))
                self.w1 = d["w1"].astype(np.float32)
                self.b1 = d["b1"].astype(np.float32)
                self.w2 = d["w2"].astype(np.float32)
                self.b2 = d["b2"].astype(np.float32)
                self.step = int(d["step"][0])
                self.loss_history = [float(x) for x in d["loss_history"].tolist()]
                self._reset_adam()
                return
            except Exception:
                pass
        rng = np.random.default_rng(1337)
        self.w1 = (rng.standard_normal((self.in_dim, self.h_dim)) * 0.06).astype(np.float32)
        self.b1 = np.zeros(self.h_dim, dtype=np.float32)
        self.w2 = (rng.standard_normal((self.h_dim, 1)) * 0.06).astype(np.float32)
        self.b2 = np.zeros(1, dtype=np.float32)
        self._reset_adam()

    def _reset_adam(self) -> None:
        self._m = {k: np.zeros_like(getattr(self, k)) for k in ("w1", "b1", "w2", "b2")}
        self._v = {k: np.zeros_like(getattr(self, k)) for k in ("w1", "b1", "w2", "b2")}

    def _featurize(self, q_vec: np.ndarray, c_vec: np.ndarray) -> np.ndarray:
        dot = float(np.dot(q_vec, c_vec))
        l1 = float(np.mean(np.abs(q_vec - c_vec)))
        return np.concatenate([q_vec, c_vec, np.array([dot, l1], dtype=np.float32)])

    def score(self, q_vec: np.ndarray, c_vec: np.ndarray) -> float:
        with self._lock:
            x = self._featurize(q_vec, c_vec)
            h = np.maximum(0.0, x @ self.w1 + self.b1)
            logit = float((h @ self.w2 + self.b2)[0])
            return float(1.0 / (1.0 + np.exp(-np.clip(logit, -20.0, 20.0))))

    def train_pairs(self, pairs: list[tuple[str, str, float]], epochs: int = 8, lr: float = 0.015) -> dict[str, Any]:
        if not pairs:
            return {"trained_pairs": 0, "step": self.step, "final_loss": None}
        with self._lock:
            X = np.stack([self._featurize(local_embed(q), local_embed(c)) for q, c, _ in pairs])
            Y = np.array([[float(label)] for _, _, label in pairs], dtype=np.float32)

            b1, b2, eps = 0.9, 0.999, 1e-8
            losses: list[float] = []
            for _ in range(epochs):
                h_pre = X @ self.w1 + self.b1
                h = np.maximum(0.0, h_pre)
                logits = h @ self.w2 + self.b2
                preds = 1.0 / (1.0 + np.exp(-np.clip(logits, -20.0, 20.0)))
                loss = -float(np.mean(Y * np.log(preds + 1e-7) + (1.0 - Y) * np.log(1.0 - preds + 1e-7)))
                losses.append(round(loss, 4))

                dlogits = (preds - Y) / len(pairs)
                grads = {
                    "w2": h.T @ dlogits,
                    "b2": np.sum(dlogits, axis=0),
                }
                dh = (dlogits @ self.w2.T) * (h_pre > 0)
                grads["w1"] = X.T @ dh
                grads["b1"] = np.sum(dh, axis=0)

                self.step += 1
                bc1 = 1.0 - b1 ** self.step
                bc2 = 1.0 - b2 ** self.step
                for k, g in grads.items():
                    self._m[k] = b1 * self._m[k] + (1.0 - b1) * g
                    self._v[k] = b2 * self._v[k] + (1.0 - b2) * (g * g)
                    param = getattr(self, k)
                    updated = param - lr * (self._m[k] / bc1) / (np.sqrt(self._v[k] / bc2) + eps)
                    setattr(self, k, updated.astype(np.float32))

            self.loss_history.extend(losses)
            self.loss_history = self.loss_history[-100:]
            self.save()
            return {
                "trained_pairs": len(pairs),
                "epochs": epochs,
                "step": self.step,
                "initial_loss": losses[0],
                "final_loss": losses[-1],
                "epoch_losses": losses,
            }

    def save(self) -> None:
        np.savez_compressed(
            str(self.weights_path),
            w1=self.w1,
            b1=self.b1,
            w2=self.w2,
            b2=self.b2,
            step=np.array([self.step], dtype=np.int64),
            loss_history=np.array(self.loss_history, dtype=np.float32),
        )

    def status(self) -> dict[str, Any]:
        return {
            "step": self.step,
            "param_count": int(self.w1.size + self.b1.size + self.w2.size + self.b2.size),
            "recent_losses": self.loss_history[-20:],
        }


class ContinualLearner:
    def __init__(self, db_path: Path = MEMORY_DB) -> None:
        ensure_directories()
        self.db_path = db_path
        self._lock = threading.RLock()
        self.reranker = NeuralPreferenceScorer()
        self._init_db()

    @contextlib.contextmanager
    def _connect(self):
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_db(self) -> None:
        with self._lock, self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS memories (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    kind TEXT NOT NULL DEFAULT 'fact',
                    content TEXT NOT NULL,
                    salience REAL NOT NULL DEFAULT 1.0,
                    hits INTEGER NOT NULL DEFAULT 0,
                    embedding BLOB NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS feedback (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    prompt TEXT NOT NULL,
                    response TEXT NOT NULL,
                    rating INTEGER NOT NULL,
                    correction TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL
                );
                """
            )

    def add_memory(self, content: str, kind: str = "fact", salience: float = 1.0) -> dict[str, Any]:
        cleaned = content.strip()
        if not cleaned:
            raise ValueError("Memory content cannot be empty.")
        now = datetime.now(timezone.utc).isoformat()
        emb = local_embed(cleaned).tobytes()
        with self._lock, self._connect() as conn:
            # Avoid exact duplicates
            existing = conn.execute("SELECT id, salience FROM memories WHERE LOWER(content) = LOWER(?)", (cleaned,)).fetchone()
            if existing:
                new_sal = min(5.0, float(existing["salience"]) + 0.5)
                conn.execute(
                    "UPDATE memories SET salience = ?, updated_at = ? WHERE id = ?",
                    (new_sal, now, existing["id"]),
                )
                conn.commit()
                return {"id": existing["id"], "kind": kind, "content": cleaned, "salience": new_sal}

            cur = conn.execute(
                """
                INSERT INTO memories (kind, content, salience, hits, embedding, created_at, updated_at)
                VALUES (?, ?, ?, 0, ?, ?, ?)
                """,
                (kind, cleaned, salience, emb, now, now),
            )
            conn.commit()
            return {"id": cur.lastrowid, "kind": kind, "content": cleaned, "salience": salience, "created_at": now}

    def auto_extract_memories(self, user_message: str) -> list[dict[str, Any]]:
        added: list[dict[str, Any]] = []
        for pat in MEMORY_PATTERNS:
            for m in pat.finditer(user_message):
                snippet = m.group(0).strip()
                if 6 <= len(snippet) <= 180:
                    added.append(self.add_memory(snippet, kind="preference", salience=1.2))
        return added

    def list_memories(self, limit: int = 100) -> list[dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT id, kind, content, salience, hits, created_at, updated_at "
                "FROM memories ORDER BY salience DESC, id DESC LIMIT ?",
                (limit,),
            ).fetchall()
            return [dict(r) for r in rows]

    def delete_memory(self, mem_id: int) -> bool:
        with self._lock, self._connect() as conn:
            cur = conn.execute("DELETE FROM memories WHERE id = ?", (mem_id,))
            conn.commit()
            return cur.rowcount > 0

    def recall_memories(self, query: str, top_k: int = 5) -> list[dict[str, Any]]:
        q_vec = local_embed(query)
        _MEM_STOP = {
            "what", "when", "where", "which", "who", "whom", "whose", "why", "how",
            "this", "that", "these", "those", "with", "from", "into", "about", "after",
            "before", "between", "explain", "describe", "tell", "give", "show", "make",
            "create", "write", "generate", "please", "could", "would", "should", "have",
            "does", "their", "there", "they", "them", "your", "just", "very", "more",
            "most", "some", "many", "much", "also", "only", "like", "need", "want",
        }
        q_terms = {
            t for t in re.findall(r"[a-z0-9]{4,}", (query or "").lower())
            if t not in _MEM_STOP
        }
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT id, kind, content, salience, hits, embedding FROM memories"
            ).fetchall()
            if not rows:
                return []
            prefs: list[tuple[float, dict[str, Any]]] = []
            scored: list[tuple[float, dict[str, Any]]] = []
            for r in rows:
                kind = str(r["kind"] or "")
                content_str = str(r["content"] or "")
                m_vec = np.frombuffer(r["embedding"], dtype=np.float32)
                sim = float(np.dot(q_vec, m_vec))
                rank = sim * 0.7 + min(2.0, float(r["salience"]) * 0.25)
                if kind == "preference":
                    prefs.append((
                        rank,
                        dict(id=r["id"], kind=kind, content=content_str[:160], salience=r["salience"], score=round(rank, 4)),
                    ))
                    continue
                if sim < 0.34:
                    continue
                if q_terms:
                    m_terms = set(re.findall(r"[a-z0-9]{4,}", content_str.lower())) - _MEM_STOP
                    if not (q_terms & m_terms):
                        continue
                scored.append((
                    rank,
                    dict(id=r["id"], kind=kind, content=content_str[:280], salience=r["salience"], score=round(rank, 4)),
                ))
            prefs.sort(key=lambda x: x[0], reverse=True)
            scored.sort(key=lambda x: x[0], reverse=True)
            picked = [item for _, item in prefs[:2]] + [item for _, item in scored[:max(1, top_k - min(2, len(prefs)))]]
            picked = picked[:top_k]
            for item in picked:
                conn.execute("UPDATE memories SET hits = hits + 1 WHERE id = ?", (item["id"],))
            conn.commit()
            return picked

    def record_feedback(
        self,
        prompt: str,
        response: str,
        rating: int,
        correction: str = "",
        lr: float = 0.02,
    ) -> dict[str, Any]:
        """Record user rating (+1 / -1) and optional correction; update SFT/DPO datasets & train reranker."""
        now = datetime.now(timezone.utc).isoformat()
        with self._lock, self._connect() as conn:
            cur = conn.execute(
                "INSERT INTO feedback (prompt, response, rating, correction, created_at) VALUES (?, ?, ?, ?, ?)",
                (prompt, response, int(rating), correction.strip(), now),
            )
            fb_id = cur.lastrowid
            conn.commit()

        pairs: list[tuple[str, str, float]] = []
        if rating > 0:
            self._append_jsonl(
                SFT_DATASET_PATH,
                {
                    "instruction": prompt,
                    "output": response,
                    "source": "positive_feedback",
                    "ts": now,
                },
            )
            pairs.append((prompt, response, 1.0))
        else:
            pairs.append((prompt, response, 0.0))

        if correction.strip():
            self._append_jsonl(
                SFT_DATASET_PATH,
                {
                    "instruction": prompt,
                    "output": correction.strip(),
                    "source": "user_correction",
                    "ts": now,
                },
            )
            self._append_jsonl(
                DPO_DATASET_PATH,
                {
                    "prompt": prompt,
                    "chosen": correction.strip(),
                    "rejected": response,
                    "ts": now,
                },
            )
            self.add_memory(f"When asked '{prompt[:90]}', prefer: {correction.strip()[:200]}", kind="correction", salience=2.0)
            pairs.append((prompt, correction.strip(), 1.0))

        train_result = self.reranker.train_pairs(pairs, epochs=5, lr=lr) if pairs else {}
        return {"feedback_id": fb_id, "reranker_update": train_result}

    def add_training_example(self, instruction: str, ideal_output: str, context: str = "") -> dict[str, Any]:
        now = datetime.now(timezone.utc).isoformat()
        rec = {
            "instruction": instruction.strip(),
            "input": context.strip(),
            "output": ideal_output.strip(),
            "source": "training_studio",
            "ts": now,
        }
        self._append_jsonl(SFT_DATASET_PATH, rec)
        self.add_memory(f"Learned QA — {instruction.strip()[:100]} => {ideal_output.strip()[:220]}", kind="taught", salience=1.8)
        update = self.reranker.train_pairs([(instruction, ideal_output, 1.0)], epochs=6)
        return {"saved": True, "record": rec, "reranker_update": update}

    def _append_jsonl(self, path: Path, obj: dict[str, Any]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(obj, ensure_ascii=False) + "\n")

    def list_sft_examples(self, limit: int = 50) -> list[dict[str, Any]]:
        return self.list_dataset("sft", limit=limit)

    def _dataset_path(self, kind: str) -> Path:
        if kind == "sft":
            return SFT_DATASET_PATH
        if kind == "dpo":
            return DPO_DATASET_PATH
        raise ValueError("kind must be 'sft' or 'dpo'")

    def list_dataset(self, kind: str, limit: int = 100) -> list[dict[str, Any]]:
        path = self._dataset_path(kind)
        if not path.exists():
            return []
        lines = path.read_text(encoding="utf-8").splitlines()
        items: list[dict[str, Any]] = []
        for idx, ln in enumerate(lines):
            if not ln.strip():
                continue
            try:
                rec = json.loads(ln)
                rec["_index"] = idx
                items.append(rec)
            except Exception:
                continue
        return list(reversed(items[-limit:]))

    def delete_dataset_entry(self, kind: str, line_index: int) -> bool:
        path = self._dataset_path(kind)
        if not path.exists():
            return False
        with self._lock:
            lines = path.read_text(encoding="utf-8").splitlines()
            if line_index < 0 or line_index >= len(lines):
                return False
            del lines[line_index]
            path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
            return True

    def deduplicate_datasets(self) -> dict[str, int]:
        removed = {"sft": 0, "dpo": 0}
        with self._lock:
            for kind in ("sft", "dpo"):
                path = self._dataset_path(kind)
                if not path.exists():
                    continue
                lines = [ln for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
                seen: set[str] = set()
                kept: list[str] = []
                for ln in lines:
                    try:
                        obj = json.loads(ln)
                        key = (
                            f"{obj.get('instruction', '').strip().lower()}||{obj.get('output', '').strip().lower()}"
                            if kind == "sft"
                            else f"{obj.get('prompt', '').strip().lower()}||{obj.get('chosen', '').strip().lower()}"
                        )
                    except Exception:
                        key = ln
                    if key in seen:
                        removed[kind] += 1
                    else:
                        seen.add(key)
                        kept.append(ln)
                path.write_text("\n".join(kept) + ("\n" if kept else ""), encoding="utf-8")
        return removed

    def list_lora_adapters(self) -> list[dict[str, Any]]:
        ADAPTERS_DIR.mkdir(parents=True, exist_ok=True)
        out = []
        for p in sorted(ADAPTERS_DIR.glob("*.gguf")):
            out.append(
                {
                    "filename": p.name,
                    "path": str(p),
                    "size_mb": round(p.stat().st_size / 1024**2, 2),
                }
            )
        return out

    def save_lora_adapter(self, filename: str, raw: bytes) -> dict[str, Any]:
        safe = Path(filename).name
        if not safe.lower().endswith(".gguf"):
            raise ValueError("LoRA adapters for llama.cpp must be .gguf files.")
        ADAPTERS_DIR.mkdir(parents=True, exist_ok=True)
        dest = ADAPTERS_DIR / safe
        dest.write_bytes(raw)
        return {"filename": safe, "path": str(dest), "size_mb": round(len(raw) / 1024**2, 2)}

    def delete_lora_adapter(self, filename: str) -> bool:
        safe = Path(filename).name
        target = ADAPTERS_DIR / safe
        if target.exists() and target.suffix.lower() == ".gguf":
            target.unlink()
            return True
        return False

    def export_qlora_training_bundle(self, base_model_hint: str = "Qwen/Qwen2.5-3B-Instruct") -> dict[str, Any]:
        """Generate a ready-to-run QLoRA fine-tuning script + SFT/DPO dataset bundle for creating GGUF LoRA adapters."""
        EXPORTS_DIR.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        script_code = f'''"""Auto-generated QLoRA Fine-Tuning Script for jelSI ({stamp}).
Requires: pip install torch transformers peft trl datasets bitsandbytes
After training, convert adapter to GGUF LoRA via llama.cpp's convert_lora_to_gguf.py
and upload the resulting .gguf file in jelSI -> Training & Grounding -> LoRA Adapters.
"""
import json
from pathlib import Path

BASE_MODEL = "{base_model_hint}"
SFT_PATH = Path("sft_dataset.jsonl")
OUTPUT_DIR = Path("jellm_lora_out")

def main():
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from trl import SFTConfig, SFTTrainer

    rows = [json.loads(l) for l in SFT_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
    texts = [f"### Instruction:\\n{{r['instruction']}}\\n\\n### Response:\\n{{r['output']}}" for r in rows]
    ds = Dataset.from_dict({{"text": texts}})

    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4")
    tok = AutoTokenizer.from_pretrained(BASE_MODEL)
    model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, quantization_config=bnb, device_map="auto")
    lora = LoraConfig(r=16, lora_alpha=32, target_modules=["q_proj", "k_proj", "v_proj", "o_proj"], lora_dropout=0.05, task_type="CAUSAL_LM")
    trainer = SFTTrainer(model=model, tokenizer=tok, train_dataset=ds, peft_config=lora, args=SFTConfig(output_dir=str(OUTPUT_DIR), num_train_epochs=3, per_device_train_batch_size=2, learning_rate=2e-4))
    trainer.train()
    trainer.save_model(str(OUTPUT_DIR))
    print("Saved LoRA adapter to", OUTPUT_DIR)

if __name__ == "__main__":
    main()
'''
        dest = EXPORTS_DIR / f"jellm_qlora_bundle_{stamp}.zip"
        with zipfile.ZipFile(dest, "w", zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("train_jellm_qlora.py", script_code)
            if SFT_DATASET_PATH.exists():
                zf.write(SFT_DATASET_PATH, arcname="sft_dataset.jsonl")
            if DPO_DATASET_PATH.exists():
                zf.write(DPO_DATASET_PATH, arcname="dpo_dataset.jsonl")
        return {"filename": dest.name, "path": str(dest), "size_kb": round(dest.stat().st_size / 1024, 1)}

    def train_reranker_from_all_data(self, grounding_chunks: list[str] | None = None, epochs: int = 10) -> dict[str, Any]:
        pairs: list[tuple[str, str, float]] = []
        for ex in self.list_sft_examples(limit=200):
            pairs.append((ex.get("instruction", ""), ex.get("output", ""), 1.0))
        with self._lock, self._connect() as conn:
            rows = conn.execute("SELECT prompt, response, rating, correction FROM feedback ORDER BY id DESC LIMIT 200").fetchall()
            for r in rows:
                pairs.append((r["prompt"], r["response"], 1.0 if r["rating"] > 0 else 0.0))
                if r["correction"]:
                    pairs.append((r["prompt"], r["correction"], 1.0))
        if grounding_chunks:
            for idx, ch in enumerate(grounding_chunks[:40]):
                words = ch.split()
                if len(words) > 10:
                    q = " ".join(words[:8])
                    pairs.append((q, ch, 1.0))
                    neg = grounding_chunks[(idx + 1) % len(grounding_chunks)]
                    if neg != ch:
                        pairs.append((q, neg, 0.0))
        return self.reranker.train_pairs(pairs, epochs=epochs)

    def export_upgrade_pack(self, pack_name: str = "") -> Path:
        """Bundle all learned intelligence into a portable `.jellmpack` zip for seamless model upgrades."""
        EXPORTS_DIR.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        fname = f"{pack_name or 'jellm_knowledge_' + stamp}.jellmpack"
        dest = EXPORTS_DIR / Path(fname).name
        with zipfile.ZipFile(dest, "w", zipfile.ZIP_DEFLATED) as zf:
            for src, arc in (
                (CONFIG_PATH, "config.json"),
                (GROUNDING_DB, "grounding.db"),
                (MEMORY_DB, "memory.db"),
                (SFT_DATASET_PATH, "training/sft_dataset.jsonl"),
                (DPO_DATASET_PATH, "training/dpo_dataset.jsonl"),
                (ADAPTERS_DIR / "neural_reranker.npz", "adapters/neural_reranker.npz"),
                (MICRO_LLM_DIR / "meta.json", "micro_llm/meta.json"),
                (MICRO_LLM_DIR / "weights.npz", "micro_llm/weights.npz"),
            ):
                if src.exists():
                    zf.write(src, arcname=arc)
        return dest

    def stats(self) -> dict[str, Any]:
        sft_count = sum(1 for _ in SFT_DATASET_PATH.open("r", encoding="utf-8")) if SFT_DATASET_PATH.exists() else 0
        dpo_count = sum(1 for _ in DPO_DATASET_PATH.open("r", encoding="utf-8")) if DPO_DATASET_PATH.exists() else 0
        with self._lock, self._connect() as conn:
            m_count = int(conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0])
            fb_pos = int(conn.execute("SELECT COUNT(*) FROM feedback WHERE rating > 0").fetchone()[0])
            fb_neg = int(conn.execute("SELECT COUNT(*) FROM feedback WHERE rating <= 0").fetchone()[0])
        return {
            "memory_count": m_count,
            "sft_examples": sft_count,
            "dpo_pairs": dpo_count,
            "positive_feedback": fb_pos,
            "negative_feedback": fb_neg,
            "reranker": self.reranker.status(),
            "lora_adapters": [p.name for p in sorted(ADAPTERS_DIR.glob("*.gguf"))],
        }
