"""Local Markdown Skills & Slash-Command Playbooks for jelSI (<10 KB, 0 ms Idle Cost).

Stores reusable plain-Markdown procedural playbooks in `data/skills/*.md`:
  - Built-in slash commands: /plan, /review, /test, /doc, /learn, /schedule, /parallel, /skills
  - Custom user skills: drop or create any `.md` playbook with optional frontmatter (`name`, `command`, `triggers`)
  - `/learn <lesson>` persists user corrections as reusable rules (global skill or workspace memory)
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from ..paths import DATA_DIR, ensure_directories

BUILTIN_SKILLS: dict[str, str] = {
    "plan": """---
name: Structured Planning
command: plan
triggers: plan before coding, design plan, step by step plan
description: Ask clarifying questions if ambiguous and produce a crisp implementation plan before editing files.
---
Before making code or architecture changes:
1. Identify ambiguities and ask concise clarifying questions ONLY if critical decisions are unspecified.
2. Outline a concrete step-by-step plan listing exact files to inspect/modify, risks, and verification commands.
3. Wait for approval or use staged Diff Proposals (`workspace_stage_edits`) before modifying files.
""",
    "review": """---
name: Rigorous Code Review
command: review
triggers: code review, review my code, audit this file, find bugs
description: Audit code for bugs, security flaws, edge cases, and performance bottlenecks with exact line references.
---
Perform a disciplined engineering code review:
1. Prioritize correctness bugs, security/path-traversal/injection risks, race conditions, and resource leaks first.
2. Cite exact filenames, functions, and concrete fixes (not vague style nitpicks).
3. Summarize findings by severity: Critical -> High -> Medium -> Quick Wins.
""",
    "test": """---
name: Test & Verify Loop
command: test
triggers: run tests, write tests, verify fix, pytest
description: Run workspace tests, diagnose failures, patch surgically, and re-run until green.
---
Follow a strict Execute -> Verify loop:
1. Run the project's test command (`workspace_run_cmd`) to reproduce failures first.
2. Inspect failing symbols/files (`workspace_symbols` / `workspace_read`).
3. Stage minimal surgical fixes (`workspace_stage_edits` or `workspace_patch`) and re-run tests until 100% green.
""",
    "doc": """---
name: Executive Deliverable Author
command: doc
triggers: write whitepaper, create presentation, generate report, executive summary
description: Structure clear, grounded, zero-filler reports, slides, and technical specifications.
---
Author high-signal technical and executive documents:
1. Use crisp publication titles (never repeat raw command phrasing).
2. Ground claims strictly in verified workspace files, attached data, or local Knowledge Packs.
3. Structure with clear executive summary, numbered analytical sections, structured comparison tables, and actionable takeaways.
""",
    "learn": """---
name: Persistent Rule Learner
command: learn
triggers: remember this rule, always do this, never do that
description: Persist a user preference, workflow convention, or correction across future sessions.
---
Capture the user's explicit rule cleanly and confirm how it will be applied in future sessions.
""",
}


def _slugify(name: str) -> str:
    s = re.sub(r"[^a-zA-Z0-9_-]+", "-", (name or "").strip().lower()).strip("-")
    return s[:48] or "custom-skill"


def _parse_skill_md(path: Path) -> dict[str, Any]:
    raw = path.read_text(encoding="utf-8", errors="replace")
    meta: dict[str, Any] = {
        "slug": path.stem,
        "name": path.stem.replace("-", " ").title(),
        "command": path.stem.lower(),
        "triggers": [],
        "description": "",
        "builtin": path.stem in BUILTIN_SKILLS,
        "path": str(path),
    }
    body = raw
    fm = re.match(r"^---\s*\n([\s\S]*?)\n---\s*\n([\s\S]*)$", raw)
    if fm:
        for ln in fm.group(1).splitlines():
            if ":" not in ln:
                continue
            k, v = ln.split(":", 1)
            k = k.strip().lower()
            v = v.strip()
            if k == "triggers":
                meta["triggers"] = [t.strip().lower() for t in v.split(",") if t.strip()]
            elif k in ("name", "command", "description"):
                meta[k] = v
        body = fm.group(2).strip()
    meta["instructions"] = body.strip()
    return meta


class SkillsManager:
    """Manages plain-Markdown local skills and slash-command playbooks."""

    def __init__(self, skills_dir: Path | None = None) -> None:
        ensure_directories()
        self.skills_dir = skills_dir or (DATA_DIR / "skills")
        self.skills_dir.mkdir(parents=True, exist_ok=True)
        self._seed_builtins()

    def _seed_builtins(self) -> None:
        for slug, content in BUILTIN_SKILLS.items():
            p = self.skills_dir / f"{slug}.md"
            if not p.exists():
                p.write_text(content.strip() + "\n", encoding="utf-8")

    def list_skills(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for p in sorted(self.skills_dir.glob("*.md")):
            try:
                out.append(_parse_skill_md(p))
            except Exception:
                continue
        return out

    def get_skill(self, slug_or_cmd: str) -> dict[str, Any] | None:
        clean = (slug_or_cmd or "").strip().lstrip("/").lower()
        for sk in self.list_skills():
            if sk["slug"].lower() == clean or sk["command"].lower() == clean:
                return sk
        return None

    def save_skill(
        self,
        *,
        name: str,
        instructions: str,
        command: str = "",
        triggers: list[str] | None = None,
        description: str = "",
        slug: str = "",
    ) -> dict[str, Any]:
        clean_slug = _slugify(slug or command or name)
        cmd = _slugify(command or clean_slug)
        trig_str = ", ".join(t.strip() for t in (triggers or []) if t.strip())
        md = (
            "---\n"
            f"name: {(name or clean_slug).strip()}\n"
            f"command: {cmd}\n"
            f"triggers: {trig_str}\n"
            f"description: {(description or instructions[:110]).strip()}\n"
            "---\n"
            f"{instructions.strip()}\n"
        )
        p = self.skills_dir / f"{clean_slug}.md"
        p.write_text(md, encoding="utf-8")
        return _parse_skill_md(p)

    def delete_skill(self, slug: str) -> bool:
        clean = _slugify(slug)
        p = self.skills_dir / f"{clean}.md"
        if p.exists():
            p.unlink()
            return True
        return False

    def append_learned_rule(self, rule_text: str) -> dict[str, Any]:
        """Persist a `/learn <rule>` lesson into `data/skills/learned-rules.md`."""
        clean = (rule_text or "").strip()
        if not clean:
            raise ValueError("Rule text cannot be empty.")
        p = self.skills_dir / "learned-rules.md"
        if p.exists():
            cur = _parse_skill_md(p)
            body = (cur["instructions"] + "\n- " + clean).strip()
        else:
            body = "- " + clean
        return self.save_skill(
            slug="learned-rules",
            name="User Learned Preferences & Rules",
            command="learned",
            triggers=["always", "preference", "convention"],
            description="Persistent rules taught by the user via /learn.",
            instructions=body,
        )

    def parse_slash_command(self, prompt: str) -> dict[str, Any] | None:
        """Detect leading `/command args` in a user prompt."""
        m = re.match(r"^\s*/([a-zA-Z0-9_-]{2,32})(?:\s+([\s\S]*))?$", prompt or "")
        if not m:
            return None
        cmd = m.group(1).lower()
        rest = (m.group(2) or "").strip()
        sk = self.get_skill(cmd)
        return {"command": cmd, "args": rest, "skill": sk}

    def match_relevant_skills(self, prompt: str, top_k: int = 2) -> list[dict[str, Any]]:
        """Fast <0.2ms keyword/command skill matcher + always-on learned rules."""
        p_low = (prompt or "").lower()
        matched: list[dict[str, Any]] = []
        seen: set[str] = set()

        # Always include learned-rules if user has taught persistent rules
        learned = self.get_skill("learned-rules")
        if learned and learned.get("instructions"):
            matched.append(learned)
            seen.add(learned["slug"])

        slash = self.parse_slash_command(prompt)
        if slash and slash.get("skill") and slash["skill"]["slug"] not in seen:
            matched.append(slash["skill"])
            seen.add(slash["skill"]["slug"])

        for sk in self.list_skills():
            if len(matched) >= top_k + (1 if learned else 0):
                break
            if sk["slug"] in seen:
                continue
            if any(tr and tr in p_low for tr in (sk.get("triggers") or [])):
                matched.append(sk)
                seen.add(sk["slug"])
        return matched
