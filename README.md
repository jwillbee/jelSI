# jelLM — jel Language Model (Local-First, Scalable, Adaptive LLM)

**jelLM** is a cross-platform (Windows, macOS, Linux) local AI platform designed to run smoothly on minimal hardware (**default 16 GB RAM / 100 GB storage**, **minimum 8 GB RAM / 50 GB storage**) and scale cleanly upward to 32 GB / 64 GB+ workstations and external storage.

## Key Capabilities
1. **Scalable Hardware Limits & External Storage**:
   - Presents live detected RAM, disk, and accelerator ceilings with adjustable limits (**8 GB min / 16 GB default RAM**; **50 GB min / 100 GB default storage**; scalable upward whenever hardware or attached storage allows).
   - Scalable GGUF catalog from **1.5B Compact (8GB+)** and **3B–7B Standard (16GB)** up to **14B / 32B / 70B Workstation** models with dynamic RAM-fit badges.
   - Connect **Physical External Storage** (USB SSD/HDD, SD card, secondary drives, NAS) and **Cloud Storage** (synced OneDrive/Google Drive/Dropbox/iCloud folders or S3/R2/MinIO/WebDAV endpoints) with I/O latency probing and clear response-time warnings.
2. **Offline-First Architecture**: 100% air-gapped by default—local weights, local SQLite hybrid vector/BM25 RAG, local UI assets, and a hard network gate that blocks outbound internet requests unless enabled.
3. **Controlled Internet Access (Settings)**: Opt-in web search (DuckDuckGo, zero API keys) and URL fetching governed by user instructions, domain allowlists/blocklists, and automatic PII scrubbing.
4. **Training & Grounding Studio**:
   - Upload `.txt`, `.md`, `.pdf`, `.csv`, `.json`, or source code into the local Grounding Knowledge Base.
   - Teach corrections and ideal responses (`sft_dataset.jsonl`, `dpo_dataset.jsonl`).
   - Train the local **Neural Relevance Reranker** (NumPy MLP + Adam) and the built-in pure-NumPy **Causal Micro-Transformer** directly on CPU.
   - Export portable `.jellmpack` upgrade bundles so learned knowledge carries forward across model upgrades.
5. **Multi-LLM Interop & jeMesh Clustering**:
   - Connect to sibling LLMs (Ollama, LM Studio, OpenAI-compatible, Anthropic, Gemini, other jeLLM nodes) for multi-LLM council consultation.
   - Ed25519-signed `jellm-mesh/1.0` peer handshakes and privacy-filtered interactive knowledge sharing (see `docs/CLUSTER_PROTOCOL.md`).
   - OpenAI-compatible local endpoint (`/v1/chat/completions`, `/v1/models`).
6. **Multi-Stage User Guardrails**: Input/output topic, keyword, and regex restrictions, prompt-injection shield, automatic PII redaction, system-policy compilation, live tester, and audit log.
7. **One-Click Desktop Launcher (Windows, macOS, Linux)**:
   - Windows: Desktop shortcut (`jeLLM.lnk`) via `launchers/install_windows.ps1`
   - macOS: Native `~/Desktop/jeLLM.app` via `launchers/install_macos.sh`
   - Linux: Native `~/Desktop/jellm.desktop` via `launchers/install_linux.sh`

## Quick Start
- **Simple & Advanced Experience Modes**: Opens in a clean, beginner-friendly **Simple Mode** (with a Quick Start `?` guide, drag-and-drop file grounding, and 1-click Guardrail safety presets) while offering a 1-click **Advanced Mode** switch in the sidebar that unlocks all power-user tools (`.kpkg` 4KB-aligned knowledge packages, LoRA hot-swapping, Eval Bench, Micro-LLM training, SFT/DPO Dataset Curator, per-peer P2P ACLs, Flash Attention, and Speculative Decoding).
- **Desktop Window**: Double-click the **jelLM** icon on your Desktop, or run `python run_jellm.py`
- **Browser Mode**: `python run_jellm.py --browser`
- **Headless / Cluster Node**: `python run_jellm.py --server-only`
- **Run Tests**: `pytest`
