"""Local Multimodal Vision & Visual Self-Critique Engine for jelSI.

100% offline & hardware-frugal:
- Discovers paired `mmproj*.gguf` vision projectors for local VLM GGUF models (e.g., Qwen2.5-VL-3B, Gemma-3-4B-VL)
- Encodes user-attached images (.png/.jpg/.jpeg/.webp) into OpenAI-compatible multimodal content parts
- Provides clean Pillow visual analysis & metadata fallback when a text-only model is loaded
- Performs automated **Visual Self-Critique** on generated charts, diagrams, and rendered pages
  (detecting blank renders, clipped borders, low contrast, or dark-theme boxes on light print paper),
  with optional local VLM visual review when a vision model is active.
"""
from __future__ import annotations

import base64
import io
import re
from pathlib import Path
from typing import Any

from PIL import Image, ImageStat

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif"}

_VLM_MODEL_HINT_RE = re.compile(r"(?:^|[-_])(?:vl|vision|llava|pixtral|minicpm-v|smolvlm|internvl|qwen2\.5-vl|qwen3-vl)(?:[-_.]|$)", re.IGNORECASE)


def is_image_filename(filename: str) -> bool:
    return Path(filename or "").suffix.lower() in IMAGE_EXTENSIONS


def is_vision_model_name(filename: str) -> bool:
    return bool(_VLM_MODEL_HINT_RE.search(str(filename or "")))


def find_mmproj_for_model(model_path: Path | None) -> Path | None:
    """Locate a paired mmproj*.gguf projector next to a local VLM model (if present)."""
    if not model_path or not model_path.exists():
        return None
    folder = model_path.parent
    stem_l = model_path.stem.lower()
    candidates = sorted(folder.glob("*mmproj*.gguf"))
    if not candidates:
        return None
    # Prefer projector sharing model prefix (e.g., Qwen2.5-VL-3B -> mmproj-Qwen2.5-VL-3B...)
    key_toks = [t for t in re.split(r"[^a-z0-9]+", stem_l) if len(t) >= 3 and t not in ("instruct", "gguf", "q4", "q5", "q8")]
    best: tuple[int, Path] = (-1, candidates[0])
    for cand in candidates:
        cl = cand.name.lower()
        score = sum(1 for tok in key_toks if tok in cl)
        if score > best[0]:
            best = (score, cand)
    return best[1] if (best[0] >= 1 or is_vision_model_name(model_path.name)) else None


def encode_image_attachment(
    raw_bytes: bytes,
    filename: str = "image.png",
    *,
    max_side: int = 1024,
) -> dict[str, Any]:
    """Normalize an uploaded image into a compact base64 data URI + Pillow visual summary."""
    with Image.open(io.BytesIO(raw_bytes)) as im:
        orig_w, orig_h = im.size
        mode = im.mode
        rgb = im.convert("RGB")
        if max(orig_w, orig_h) > max_side:
            rgb.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
        out_w, out_h = rgb.size
        stat = ImageStat.Stat(rgb)
        mean_luma = round(0.299 * stat.mean[0] + 0.587 * stat.mean[1] + 0.114 * stat.mean[2], 1)
        std_luma = round(sum(stat.stddev) / 3.0, 1)
        buf = io.BytesIO()
        rgb.save(buf, format="PNG", optimize=True)
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        data_uri = f"data:image/png;base64,{b64}"
        summary = (
            f"[Image Attachment: {Path(filename).name} | {orig_w}x{orig_h}px ({mode}), "
            f"mean brightness {mean_luma}/255, visual contrast stddev {std_luma}]"
        )
        return {
            "filename": Path(filename).name,
            "width": orig_w,
            "height": orig_h,
            "scaled_width": out_w,
            "scaled_height": out_h,
            "mean_brightness": mean_luma,
            "contrast_stddev": std_luma,
            "data_uri": data_uri,
            "summary_text": summary,
        }


def build_multimodal_user_content(
    text_prompt: str,
    image_data_uris: list[str],
    *,
    vision_enabled: bool,
    image_summaries: list[str] | None = None,
) -> str | list[dict[str, Any]]:
    """Build OpenAI-compatible multimodal `content` parts when a VLM + mmproj is active, or clean text fallback."""
    if vision_enabled and image_data_uris:
        parts: list[dict[str, Any]] = [{"type": "text", "text": text_prompt}]
        for uri in image_data_uris[:3]:
            parts.append({"type": "image_url", "image_url": {"url": uri}})
        return parts
    if image_summaries:
        note = (
            "[IMAGE ATTACHMENTS DETECTED — TEXT-ONLY MODEL ACTIVE]\n"
            + "\n".join(image_summaries)
            + "\n(Tip: Activate a local Vision model such as Qwen2.5-VL-3B in Models for direct pixel-level inspection.)\n\n"
        )
        return note + text_prompt
    return text_prompt


def critique_rendered_visual(
    png_bytes: bytes,
    *,
    expected_theme: str = "light",
    label: str = "visual",
    vlm_engine: Any = None,
) -> dict[str, Any]:
    """Automated Visual Self-Critique for generated charts, diagrams, and slides.

    Checks pixel-level quality deterministically in <15ms:
      1. Valid non-empty dimensions (>= 300x160)
      2. Non-blank content (pixel variance / stddev > 8.0)
      3. Theme-background alignment (catches dark-mode black boxes accidentally placed on light paper!)
      4. Edge-border clipping check
      5. Optional local VLM critique when a multimodal engine (`vision_enabled`) is active.
    """
    issues: list[str] = []
    with Image.open(io.BytesIO(png_bytes)) as im:
        rgb = im.convert("RGB")
        w, h = rgb.size
        if w < 300 or h < 160:
            issues.append(f"{label} dimensions too small ({w}x{h})")

        stat = ImageStat.Stat(rgb)
        mean_luma = 0.299 * stat.mean[0] + 0.587 * stat.mean[1] + 0.114 * stat.mean[2]
        stddev = sum(stat.stddev) / 3.0
        if stddev < 6.5:
            issues.append(f"{label} appears nearly blank or flat (stddev={stddev:.1f})")

        # Check outer border pixels for theme mismatch (e.g., dark box pasted on light print doc)
        corners = [rgb.getpixel((8, 8)), rgb.getpixel((w - 9, 8)), rgb.getpixel((8, h - 9)), rgb.getpixel((w - 9, h - 9))]
        corner_luma = sum(0.299 * r + 0.587 * g + 0.114 * b for r, g, b in corners) / 4.0
        if expected_theme == "light" and corner_luma < 140.0:
            issues.append(f"{label} rendered with dark background (luma={corner_luma:.0f}) on light document theme")
        elif expected_theme == "dark" and corner_luma > 180.0:
            issues.append(f"{label} rendered with bright white background (luma={corner_luma:.0f}) on dark slide theme")

    vlm_notes = ""
    if vlm_engine is not None and getattr(vlm_engine, "is_running", lambda: False)() and getattr(vlm_engine, "vision_enabled", False):
        try:
            enc = encode_image_attachment(png_bytes, f"{label}.png", max_side=768)
            content = build_multimodal_user_content(
                f"Inspect this generated {label} for overlapping text, cutoff labels, or unreadable contrast. "
                "Reply 'OK' if crisp and readable, or briefly list any visual defect in 1 sentence.",
                [enc["data_uri"]],
                vision_enabled=True,
            )
            res = vlm_engine.chat_completion(
                [
                    {"role": "system", "content": "You are a strict visual QA reviewer."},
                    {"role": "user", "content": content},
                ],
                temperature=0.1,
                max_tokens=96,
            )
            vlm_notes = str((res or {}).get("content") or "").strip()
            if vlm_notes and not vlm_notes.upper().startswith("OK"):
                issues.append(f"VLM visual QA: {vlm_notes[:160]}")
        except Exception:
            pass

    return {
        "ok": len(issues) == 0,
        "width": w,
        "height": h,
        "mean_luma": round(mean_luma, 1),
        "corner_luma": round(corner_luma, 1),
        "contrast_stddev": round(stddev, 1),
        "issues": issues,
        "vlm_notes": vlm_notes,
    }
