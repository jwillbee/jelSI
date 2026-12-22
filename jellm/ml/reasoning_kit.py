"""Qwen3 Reasoning Fine-Tune Kit Integration for jelSI (jel Synaptic Intelligence).

Bridges `tools/qwen3_reasoning_kit` (GSM8K + curated `<think>` reasoning seeds + user
corrections + QLoRA/GGUF export) directly into jelSI's continual learning & API layer:
  - Exposes live kit status (dataset counts, correction count, recommended Qwen3 sampling)
  - Appends user corrections directly to `corrections.jsonl` in Qwen3 `<think>` chat format
    (and mirrors them into jelSI's SFT continual-learning dataset)
  - Rebuilds `train.jsonl` and `eval.jsonl` in-process with deterministic shuffling
  - Loads curated `seed_reasoning.jsonl` examples for evaluation and reasoning calibration
"""
from __future__ import annotations

import importlib.util
import json
import random
import re
from pathlib import Path
from typing import Any

from ..paths import DATA_DIR, PROJECT_ROOT, SFT_DATASET_PATH

QWEN3_THINK_SAMPLING: dict[str, Any] = {
    "temperature": 0.6,
    "top_p": 0.95,
    "top_k": 20,
}


def resolve_reasoning_kit_dir(source_root: Path | None = None) -> Path | None:
    """Locate the `tools/qwen3_reasoning_kit` directory in source or configured workspace."""
    candidates: list[Path] = []
    if source_root is not None:
        candidates.append(Path(source_root) / "tools" / "qwen3_reasoning_kit")
    candidates.append(PROJECT_ROOT / "tools" / "qwen3_reasoning_kit")
    candidates.append(Path.cwd() / "tools" / "qwen3_reasoning_kit")
    candidates.append(DATA_DIR / "training" / "qwen3_reasoning_kit")

    for cand in candidates:
        try:
            r = cand.resolve()
            if (r / "data" / "seed_reasoning.jsonl").exists() or (r / "build_dataset.py").exists():
                return r
        except Exception:
            continue
    return None


def _count_jsonl(path: Path) -> int:
    if not path.exists():
        return 0
    try:
        return sum(1 for ln in path.read_text(encoding="utf-8", errors="ignore").splitlines() if ln.strip())
    except Exception:
        return 0


def get_reasoning_kit_status(source_root: Path | None = None) -> dict[str, Any]:
    """Return complete status of the integrated Qwen3 reasoning fine-tune kit."""
    kit_dir = resolve_reasoning_kit_dir(source_root)
    unsloth_ready = importlib.util.find_spec("unsloth") is not None
    if not kit_dir:
        return {
            "available": False,
            "kit_dir": "",
            "unsloth_installed": unsloth_ready,
            "recommended_sampling": dict(QWEN3_THINK_SAMPLING),
        }

    data_dir = kit_dir / "data"
    return {
        "available": True,
        "kit_dir": str(kit_dir),
        "unsloth_installed": unsloth_ready,
        "counts": {
            "gsm8k_train": _count_jsonl(data_dir / "gsm8k" / "train.jsonl"),
            "gsm8k_test": _count_jsonl(data_dir / "gsm8k" / "test.jsonl"),
            "seed_reasoning": _count_jsonl(data_dir / "seed_reasoning.jsonl"),
            "corrections": _count_jsonl(data_dir / "corrections.jsonl"),
            "train_built": _count_jsonl(data_dir / "train.jsonl"),
            "eval_built": _count_jsonl(data_dir / "eval.jsonl"),
        },
        "scripts": {
            "build_dataset": str(kit_dir / "build_dataset.py"),
            "add_correction": str(kit_dir / "add_correction.py"),
            "train_lora": str(kit_dir / "train_lora.py"),
            "export_gguf": str(kit_dir / "export_gguf.py"),
        },
        "recommended_sampling": dict(QWEN3_THINK_SAMPLING),
    }


def load_seed_reasoning_examples(
    max_examples: int = 16,
    source_root: Path | None = None,
) -> list[dict[str, str]]:
    """Load curated `(prompt, reasoning, answer)` triples from `seed_reasoning.jsonl`."""
    kit_dir = resolve_reasoning_kit_dir(source_root)
    if not kit_dir:
        return []
    seed_file = kit_dir / "data" / "seed_reasoning.jsonl"
    if not seed_file.exists():
        return []

    out: list[dict[str, str]] = []
    for line in seed_file.read_text(encoding="utf-8", errors="ignore").splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
            msgs = row.get("messages") or []
            if len(msgs) < 2:
                continue
            q = str(msgs[0].get("content") or "").strip()
            a_raw = str(msgs[1].get("content") or "").strip()
            m = re.match(r"^<think>\s*([\s\S]*?)\s*</think>\s*([\s\S]*)$", a_raw)
            think = m.group(1).strip() if m else ""
            ans = m.group(2).strip() if m else a_raw
            if q and ans:
                out.append({"prompt": q, "reasoning": think, "answer": ans})
        except Exception:
            continue
        if len(out) >= max_examples:
            break
    return out


def append_reasoning_correction(
    prompt: str,
    reasoning: str,
    answer: str,
    *,
    source_root: Path | None = None,
    mirror_to_sft: bool = True,
) -> dict[str, Any]:
    """Append a Qwen3 `<think>` reasoning correction to `corrections.jsonl` (and optionally SFT dataset)."""
    p = (prompt or "").strip()
    r = (reasoning or "").strip()
    a = (answer or "").strip()
    if not p or not a:
        raise ValueError("Both `prompt` and `answer` are required to record a reasoning correction.")

    kit_dir = resolve_reasoning_kit_dir(source_root)
    if kit_dir:
        corr_path = kit_dir / "data" / "corrections.jsonl"
    else:
        corr_path = DATA_DIR / "training" / "qwen3_reasoning_kit" / "data" / "corrections.jsonl"
    corr_path.parent.mkdir(parents=True, exist_ok=True)

    assistant_text = f"<think>\n{r}\n</think>\n\n{a}" if r else a
    record = {
        "messages": [
            {"role": "user", "content": p},
            {"role": "assistant", "content": assistant_text},
        ]
    }
    with corr_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")

    if mirror_to_sft:
        try:
            SFT_DATASET_PATH.parent.mkdir(parents=True, exist_ok=True)
            with SFT_DATASET_PATH.open("a", encoding="utf-8") as sft:
                sft.write(json.dumps({"prompt": p, "response": assistant_text, "source": "reasoning_kit"}, ensure_ascii=False) + "\n")
        except Exception:
            pass

    total = _count_jsonl(corr_path)
    return {
        "saved": True,
        "corrections_path": str(corr_path),
        "total_corrections": total,
    }


def rebuild_reasoning_dataset(
    *,
    gsm_limit: int | None = None,
    seed_repeat: int = 4,
    corr_repeat: int = 5,
    eval_n: int = 200,
    seed: int = 42,
    source_root: Path | None = None,
) -> dict[str, Any]:
    """Rebuild `data/train.jsonl` and `data/eval.jsonl` from GSM8K + seed_reasoning + corrections."""
    kit_dir = resolve_reasoning_kit_dir(source_root)
    if not kit_dir:
        raise FileNotFoundError("Qwen3 reasoning kit directory not found (expected `tools/qwen3_reasoning_kit`).")

    data_dir = kit_dir / "data"
    gsm_train_path = data_dir / "gsm8k" / "train.jsonl"
    gsm_test_path = data_dir / "gsm8k" / "test.jsonl"
    if not gsm_train_path.exists() or not gsm_test_path.exists():
        raise FileNotFoundError(f"GSM8K dataset missing under {data_dir / 'gsm8k'}")

    rng = random.Random(seed)
    rows: dict[str, list[dict[str, Any]]] = {}
    for split, pth in (("train", gsm_train_path), ("test", gsm_test_path)):
        items: list[dict[str, Any]] = []
        for line in pth.read_text(encoding="utf-8", errors="ignore").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if "####" not in str(r.get("answer", "")):
                continue
            body, final = str(r["answer"]).split("####", 1)
            body = re.sub(r"<<[^>]*>>", "", body).strip()
            items.append(
                {
                    "messages": [
                        {"role": "user", "content": str(r["question"]).strip()},
                        {"role": "assistant", "content": f"<think>\n{body}\n</think>\n\nThe answer is {final.strip()}."},
                    ]
                }
            )
        rows[split] = items

    gsm_slice = rows["train"][:gsm_limit] if gsm_limit is not None else list(rows["train"])
    evals = rng.sample(rows["test"], min(eval_n, len(rows["test"])))

    seed_path = data_dir / "seed_reasoning.jsonl"
    corr_path = data_dir / "corrections.jsonl"
    seed_rows = (
        [json.loads(ln) for ln in seed_path.read_text(encoding="utf-8", errors="ignore").splitlines() if ln.strip()]
        if seed_path.exists()
        else []
    )
    corr_rows = (
        [json.loads(ln) for ln in corr_path.read_text(encoding="utf-8", errors="ignore").splitlines() if ln.strip()]
        if corr_path.exists()
        else []
    )

    train_rows = list(gsm_slice) + (seed_rows * max(1, seed_repeat)) + (corr_rows * max(1, corr_repeat))
    rng.shuffle(train_rows)

    (data_dir / "train.jsonl").write_text(
        "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in train_rows),
        encoding="utf-8",
    )
    (data_dir / "eval.jsonl").write_text(
        "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in evals),
        encoding="utf-8",
    )

    return {
        "rebuilt": True,
        "train_count": len(train_rows),
        "eval_count": len(evals),
        "gsm8k_used": len(gsm_slice),
        "seed_examples": len(seed_rows),
        "seed_repeat": seed_repeat,
        "corrections": len(corr_rows),
        "corr_repeat": corr_repeat,
        "train_path": str(data_dir / "train.jsonl"),
        "eval_path": str(data_dir / "eval.jsonl"),
    }
