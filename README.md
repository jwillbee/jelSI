# jelSI — jel Synaptic Intelligence (Local-First Private AI Platform)

**jelSI** (*jel Synaptic Intelligence*) is a cross-platform, local-first AI platform built for Windows, macOS, and Linux. It runs smoothly on standard 16 GB RAM hardware (minimum 8 GB RAM / 50 GB storage), automatically tunes model selection to your hardware, and scales upward across multi-machine encrypted meshes and specialized editions including **jelSI · SOAR**.

---

## Core Capabilities

1. **Private, Offline-First Local Runtime**:
   - Runs 100% locally in **Offline Mode** with zero outbound network traffic, native `llama.cpp` GPU (Vulkan/CUDA/Metal) and CPU acceleration, quantized KV cache, and automatic hardware-aware model selection.
   - One-click **Online Mode** enables controlled web research, live public data APIs, and connected external tools governed by strict domain allowlists/blocklists and automatic PII scrubbing.
2. **Cultivate (Portable Signed `.kpkg` Knowledge Packs)**:
   - Research any topic automatically or ingest local `.txt`, `.md`, `.pdf`, `.csv`, `.json`, and source code into 4 KB-aligned, Ed25519-signed `.kpkg` Knowledge Packs.
   - Audit, refine, deepen, and share `.kpkg` packs selectively with connected peers.
3. **Connect (Searchable Integrations & Live Feeds)**:
   - Browse by category or keyword to link everyday tools (Gmail, Outlook/Office 365, Google Drive, OneDrive, Notion, Obsidian, GitHub, Slack, Teams), enable zero-key live news and public data feeds (Reuters, AP, BLS, FRED, SEC EDGAR, NOAA, arXiv, NVD, CISA KEV), or pull community connectors from GitHub.
   - Optionally escalate or gather consensus with external/LAN AI providers (Google Gemini, OpenAI, Anthropic Claude, xAI Grok, Ollama, LM Studio, vLLM).
4. **Collaborate (Post-Quantum Encrypted `jelMesh`)**:
   - Link multiple laptops and desktops over Post-Quantum encrypted LAN or WAN tunnels (`ML-KEM-768` + `X25519` hybrid key exchange, Ed25519 peer identity) to pool memory across nodes and share selected `.kpkg` packs securely.
5. **Verified Math Sandbox & Document Studio**:
   - Built-in offline Python sandbox verifies calculations accurately before responding.
   - Local Document Studio compiles ready-to-share **PowerPoint (`.pptx`)**, **Word (`.docx`)**, **Excel (`.xlsx`)**, **PDF**, and **SVG/PNG charts** directly on your machine.
6. **Multi-Stage Guardrails & Prompt-Injection Defense**:
   - Configurable topic, keyword, and regex policies, Unicode/zero-width normalized prompt-injection shield, automatic PII/secret redaction, SOC forensic defanging mode, and local audit log.
7. **jelSI · SOAR Edition & MAISP (Malware & AI Information Sharing Platform)**:
   - Launch with `--edition soar` to run as a dedicated local SOC & Threat-Intelligence sidecar for **jelSOAR**.
   - **MAISP** unifies classic Malware IOCs (IPs, SHA-256 hashes, domains, URLs, CVEs, Sigma rules) with **MITRE ATLAS** AI attack patterns (indirect prompt injection, MCP tool-description rug-pulls, RAG corpus poisoning, rogue autonomous agent C2, model extraction, and persistent agent memory poisoning).
   - Mandatory local scrubber deterministically strips RFC1918 private IPs, emails, internal hostnames, PEM keys, Bearer/JWT tokens, DB URIs, AWS keys, and case IDs before sharing (`consume_only`, `peer_circle`, or opt-in `community_hub`).
   - Pre-designated specialist agents (`/api/soar/analyze` and `/api/soar/agent`: `triage`, `hunter`, `responder`, and compact `aar` Delta AAR) with canonical MITRE ATT&CK / ICS / ATLAS grounding and TLP 2.0 (`TLP:CLEAR`, `TLP:GREEN`, `TLP:AMBER`, `TLP:RED`).

---

## Quick Start

- **Windows Desktop Installer**: Download the latest `jelSI-*-windows-x64-Setup.exe` from [GitHub Releases](https://github.com/jwillbee/jelSI/releases) or [jelsoar.com/products](https://jelsoar.com/products#jelsi).
- **Run from Source (Desktop App)**: `python run_jellm.py`
- **SOAR Edition (Desktop or Headless Sidecar)**:
  - Desktop: `python run_jellm.py --edition soar`
  - Headless sidecar for jelSOAR: `python run_jellm.py --edition soar --headless --port 18420`
- **Browser Mode**: `python run_jellm.py --browser`
- **Run Tests**: `pytest`
