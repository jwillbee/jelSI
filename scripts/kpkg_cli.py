"""CLI tool for compiling and verifying .kpkg Portable Knowledge Packages."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from jellm.cluster.identity import NodeIdentity
from jellm.kpkg.package import compile_kpkg, verify_kpkg


def main() -> int:
    parser = argparse.ArgumentParser(description="jelLM .kpkg Compiler & Verifier")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_build = sub.add_parser("compile", help="Compile a signed, 4KB-aligned .kpkg package")
    p_build.add_argument("--id", required=True, help="Package ID (e.g., python-systems-v1)")
    p_build.add_argument("--name", required=True, help="Human-readable package name")
    p_build.add_argument("--desc", default="", help="Package description")
    p_build.add_argument("--domain", default="general", help="Domain tag")
    p_build.add_argument("--keywords", default="", help="Comma-separated trigger keywords")
    p_build.add_argument("--docs-dir", default="", help="Directory of .txt/.md files to index")
    p_build.add_argument("--lora", default="", help="Optional path to .gguf LoRA adapter")
    p_build.add_argument("--base-sha256", default="", help="Optional host base GGUF SHA-256")
    p_build.add_argument("--out", required=True, help="Output .kpkg file path")

    p_ver = sub.add_parser("verify", help="Verify .kpkg security allowlist, Merkle root, and Ed25519 signature")
    p_ver.add_argument("path", help="Path to .kpkg file")

    args = parser.parse_args()
    if args.cmd == "compile":
        docs = []
        if args.docs_dir:
            for p in sorted(Path(args.docs_dir).glob("*")):
                if p.suffix.lower() in (".txt", ".md", ".py", ".json", ".csv"):
                    docs.append({"title": p.name, "source": p.name, "text": p.read_text(encoding="utf-8", errors="ignore")})
        res = compile_kpkg(
            output_path=Path(args.out),
            package_id=args.id,
            name=args.name,
            description=args.desc,
            identity=NodeIdentity(),
            documents=docs or None,
            lora_gguf_path=Path(args.lora) if args.lora else None,
            trigger_keywords=[k.strip() for k in args.keywords.split(",") if k.strip()],
            base_model_sha256=args.base_sha256,
            domain=args.domain,
        )
        print(json.dumps({k: v for k, v in res.items() if k != "manifest"}, indent=2))
        return 0

    if args.cmd == "verify":
        res = verify_kpkg(Path(args.path))
        print(json.dumps({k: v for k, v in res.items() if k != "manifest"}, indent=2))
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
