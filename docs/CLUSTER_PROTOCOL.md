# jelMesh Cluster Protocol Specification (`jellm-mesh/1.0`)

## Purpose
`jelMesh` enables independent user-hosted **jelLM** nodes to interoperate with external LLMs today and form peer-to-peer knowledge-sharing clusters—without sacrificing local privacy, user guardrails, or hardware limits.

## How to Enable jelMesh Between Two Machines (Step-by-Step)
1. **Open the `Cluster & Multi-LLM` tab** on both machines running **jelLM**.
2. **Enable Node Settings on the Host (Machine B — the node sharing knowledge or accepting queries):**
   - Set a clear **Node Name** (e.g., `Home-Workstation`).
   - Check **Listen on LAN** so jelLM binds to `0.0.0.0:8420` instead of loopback-only `127.0.0.1:8420`.
   - Check **Allow Privacy-Filtered Knowledge Share** (and optionally **Allow Trusted Peer Queries**).
   - Keep **Require Ed25519 Signed Handshakes** enabled for cryptographic peer verification.
   - Click **Save Cluster Settings**, then **restart jelLM** so the LAN listener takes effect.
   - *(Windows Firewall: allow local private network traffic on port `8420` if prompted.)*
3. **Tag Knowledge You Want to Share (Privacy First):**
   - In **Training & Grounding**, all documents default to **`private`**—they can **never** leave your machine.
   - Click **Tag** on any non-sensitive document you want peers to access and cycle it to **`shared`** or **`public`** (matching your `Shareable Grounding Tags` list). All outbound snippets are also scrubbed for PII/secrets by Guardrails.
4. **Perform a Signed Handshake (from Machine A):**
   - Enter Machine B's LAN URL (e.g., `http://192.168.1.50:8420`) under **jelMesh Cluster Peers** and click **Signed Handshake**.
   - Machine A sends its Ed25519-signed node manifest to Machine B.
   - On Machine B, the peer appears as **`pending`**—click **Trust** to approve it (or **Revoke**/**Delete** at any time).
5. **Share Knowledge & Collaborate:**
   - Use **Interactive Knowledge Pull** in **Cluster & Multi-LLM** to query a trusted peer's `shared`/`public` knowledge base and optionally import snippets directly into your local grounding.
   - To consult a peer jelLM during Chat (Council Mode), add its URL under **Connected External / Sibling LLMs** (`Provider: Another jelLM Node`) and check its box in the Chat composer bar.

## Implemented in v1.0
- **Cryptographic Identity (`Ed25519`)**: Persistent keypair in `data/cluster/node_identity.json` (`node_id = "jellm-" + sha256(pubkey)[:16]`).
- **Explicit Trust & SQL-Level Privacy Isolation**: Only tags listed in `cluster.shareable_tags` are queried; outbound text is PII-redacted via `GuardrailEngine.sanitize_for_external()`.
- **Standardized Endpoints**:
  - `GET  /api/v1/cluster/manifest` — Signed node capability & identity manifest.
  - `POST /api/v1/cluster/handshake` — Mutual Ed25519-signed peer registration.
  - `POST /api/v1/cluster/knowledge/pull` — Privacy-filtered RAG snippet retrieval.
  - `POST /v1/chat/completions` — OpenAI-compatible inference API for peer & external LLM interoperability.

## Planned Roadmap (v2.0+ Distributed Clustering)
- **Zero-Config LAN Discovery**: mDNS / DNS-SD advertisement (`_jellm._tcp.local`).
- **Wide-Area Peer Overlay**: Optional libp2p / WireGuard / Kademlia DHT overlay with NAT traversal.
- **Federated LoRA Adaptation (FedAvg)**: Exchanging only differentially private LoRA weight deltas (`ΔW = B·A`)—never raw chats.
- **Distributed Pipeline Parallelism**: Splitting 14B–70B GGUF models across cooperating 16GB nodes via `llama.cpp` RPC (`rpc-server`).
