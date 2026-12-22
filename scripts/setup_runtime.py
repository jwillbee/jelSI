"""Cross-platform setup helper for jelLM runtime (llama.cpp) and starter GGUF model."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from jellm.core.runtime_setup import (  # noqa: E402
    STARTER_MODEL,
    install_llama_cpp,
    install_starter_model,
    select_llama_asset,
)

setup_llama_cpp = install_llama_cpp
setup_starter_model = install_starter_model
_select_llama_asset = select_llama_asset


def main() -> int:
    skip_model = "--skip-model" in sys.argv
    skip_runtime = "--skip-runtime" in sys.argv

    def _log(_pct: int, _d: float, _t: float, msg: str) -> None:
        print(msg, flush=True)

    if not skip_runtime:
        install_llama_cpp(on_progress=_log)
    if not skip_model:
        install_starter_model(on_progress=_log)
    print("Setup complete.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
