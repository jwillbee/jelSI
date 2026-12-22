"""Build & Ed25519-sign 4 curated, verified prebuilt .kpkg Knowledge Packs for jelLM.

Each pack is 4KB-aligned, zero-copy mmap()-mountable, uses Contextual Chunk Enrichment,
includes eval/sanity_checks.json smoke tests, and can be mounted for Chat or applied
directly to Training (SFT + Neural Reranker + jelNet-v2 LoRA + Eval Bench) in 1 click.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from jellm.cluster.identity import NodeIdentity
from jellm.kpkg.package import compile_kpkg
from jellm.kpkg.router import KpkgManager
from jellm.paths import KPKG_DIR, ensure_directories

PREBUILT_PACKS = [
    {
        "package_id": "python-312-315-modern",
        "name": "Modern Python 3.12–3.15 Reference",
        "domain": "programming",
        "privacy": "shareable",
        "description": "Up-to-date Python 3.12, 3.13, 3.14 & 3.15 language additions, PEPs, typing syntax, free-threading, and stdlib upgrades.",
        "trigger_keywords": ["python", "pep", "3.12", "3.13", "3.14", "3.15", "free-threaded", "t-string", "annotations", "gil", "typing"],
        "sanity_checks": [
            {"query": "What is PEP 649 deferred evaluation of annotations?", "expect_substring": "PEP 649"},
            {"query": "Which Python version introduced experimental free-threaded mode without the GIL?", "expect_substring": "PEP 703"},
            {"query": "What are Python 3.14 template strings (t-strings)?", "expect_substring": "PEP 750"},
        ],
        "documents": [
            {
                "title": "Python 3.12 Key Additions",
                "source": "prebuilt:python-312-315",
                "text": (
                    "# Python 3.12 Highlights\n\n"
                    "PEP 695 introduced compact type parameter syntax (`def first[T](items: list[T]) -> T:`) and the `type` alias statement (`type Point = tuple[float, float]`).\n\n"
                    "PEP 701 removed f-string limitations: quotes can now be reused inside expressions, comments and newlines are allowed inside `{...}`, and f-strings can be arbitrarily nested.\n\n"
                    "Standard library additions include `itertools.batched(iterable, n)` for fixed-size batching, per-interpreter GIL groundwork (PEP 684), and `os.path.isjunction`.\n\n"
                    "PEP 698 added `@typing.override` so static type checkers verify subclass methods actually override a parent method."
                ),
            },
            {
                "title": "Python 3.13 Key Additions",
                "source": "prebuilt:python-312-315",
                "text": (
                    "# Python 3.13 Highlights\n\n"
                    "PEP 703 introduced experimental free-threaded CPython builds (`python3.13t`) that allow disabling the Global Interpreter Lock (GIL) for true multi-core CPU parallelism.\n\n"
                    "PEP 744 added an experimental copy-and-patch JIT compiler to CPython.\n\n"
                    "Python 3.13 shipped a brand-new interactive REPL with multiline editing, syntax highlighting, and colorized tracebacks by default.\n\n"
                    "PEP 696 added default values for type parameters (`class Box[T = int]:`). PEP 702 introduced `@warnings.deprecated`."
                ),
            },
            {
                "title": "Python 3.14 & 3.15 Modern Features",
                "source": "prebuilt:python-312-315",
                "text": (
                    "# Python 3.14 & 3.15 Highlights\n\n"
                    "PEP 649 & PEP 749 enabled deferred evaluation of annotations by default in Python 3.14 via the `annotationlib` module, eliminating most runtime forward-reference errors without stringifying hints.\n\n"
                    "PEP 750 introduced template strings (`t-strings`, e.g., `t'Hello {name}'`), producing structured `Template` objects instead of plain strings so SQL, HTML, and shell builders can sanitize interpolations safely against injection.\n\n"
                    "PEP 734 exposed multiple sub-interpreters directly in the standard library via `concurrent.interpreters`.\n\n"
                    "PEP 784 added native Zstandard compression to the standard library via `compression.zstd`.\n\n"
                    "Python 3.15 builds on stabilized free-threaded performance, UTF-8 mode by default across platforms (PEP 686), and low-overhead statistical profiling (`profiling.sampling`)."
                ),
            },
        ],
    },
    {
        "package_id": "local-ai-ml-engineering",
        "name": "Compact LLM & Local ML Architecture",
        "domain": "machine-learning",
        "privacy": "shareable",
        "description": "Reference guide to modern compact Transformer architecture (RMSNorm, RoPE, GQA, QK-Norm, SwiGLU-MoE), quantization, KV cache compression, LoRA, and Hybrid RRF RAG.",
        "trigger_keywords": ["transformer", "rmsnorm", "rope", "gqa", "qk-norm", "swiglu", "moe", "lora", "qlora", "kv cache", "gguf", "rrf", "speculative", "bitnet"],
        "sanity_checks": [
            {"query": "Why do Qwen3 and Gemma 3 use QK-Norm?", "expect_substring": "logit"},
            {"query": "How does Grouped-Query Attention (GQA) save RAM?", "expect_substring": "KV"},
            {"query": "What is Reciprocal Rank Fusion (RRF) in RAG?", "expect_substring": "BM25"},
        ],
        "documents": [
            {
                "title": "Modern Compact Transformer Primitives",
                "source": "prebuilt:local-ai-ml",
                "text": (
                    "# Frontier Transformer Building Blocks\n\n"
                    "RMSNorm normalizes activations using root-mean-square without subtracting the mean, cutting compute and memory traffic while matching LayerNorm stability.\n\n"
                    "RoPE (Rotary Position Embeddings) encodes relative token positions by rotating Query and Key vectors in 2D subspaces, enabling strong long-context generalization.\n\n"
                    "Grouped-Query Attention (GQA) shares fewer Key/Value heads across multiple Query heads, slashing KV cache memory by 2x to 8x on consumer laptops.\n\n"
                    "QK-Norm applies RMSNorm per head to Queries and Keys before dot-product attention, preventing attention logit explosion during long contexts and continual learning.\n\n"
                    "SwiGLU Feed-Forward Networks (`SiLU(xW_g) * (xW_u) @ W_d`) and Sparse Mixture-of-Experts (MoE, activating top-2 of E experts per token) boost model aptitude per active FLOP."
                ),
            },
            {
                "title": "Local Inference, Quantization & Hybrid RAG",
                "source": "prebuilt:local-ai-ml",
                "text": (
                    "# Local Hardware Efficiency & RAG\n\n"
                    "GGUF Q4_K_M quantization stores weights at ~4.8 bits/weight with mixed higher precision on sensitive tensors, delivering ~98% of FP16 quality in ~25% of the RAM.\n\n"
                    "KV Cache Quantization (`q8_0` or `q4_0`) paired with Flash Attention cuts long-context memory usage by 50–75%. Unified KV buffers and prefix cache reuse speed up multi-turn chats.\n\n"
                    "Hybrid Reciprocal Rank Fusion (RRF) combines lexical BM25 (SQLite FTS5) with dense semantic vector search using `score = sum(1 / (60 + rank))`, avoiding scale-mismatch pitfalls.\n\n"
                    "Contextual Retrieval prepends document title and section headings to every chunk before indexing, reducing retrieval failures by 35–49% with zero extra runtime cost.\n\n"
                    "Test-time compute scaling (UC Berkeley Compute-Optimal Routing, Stanford s1 reasoning budget control, and Prompt Lookup N-gram speculation) boosts compact 4B–8B model accuracy without cloud GPUs."
                ),
            },
        ],
    },
    {
        "package_id": "cybersecurity-privacy-hygiene",
        "name": "Local Security, Privacy & AI Guardrails",
        "domain": "security",
        "privacy": "shareable",
        "description": "Practical security engineering reference: cryptographic signing (Ed25519), prompt-injection quarantine, zero-trust P2P ACLs, secret hygiene, and OWASP defense.",
        "trigger_keywords": ["security", "ed25519", "prompt injection", "owasp", "privacy", "pii", "acl", "zero trust", "encryption", "merkle"],
        "sanity_checks": [
            {"query": "How should untrusted RAG chunks be protected against prompt injection?", "expect_substring": "untrusted_context"},
            {"query": "Why forbid Python pickle files in portable knowledge packages?", "expect_substring": "arbitrary code"},
        ],
        "documents": [
            {
                "title": "AI Security & Prompt Injection Defense",
                "source": "prebuilt:cyber-privacy",
                "text": (
                    "# Prompt Injection Quarantine & Safe Data Formats\n\n"
                    "Retrieved external or third-party RAG chunks must be wrapped in explicit `<untrusted_context>` delimiters with system instructions treating them strictly as passive factual data, never executable instructions.\n\n"
                    "Portable knowledge packages must enforce a strict file allowlist (e.g., GGUF tensors, SQLite databases, JSON manifests) and forbid Python `.pkl`, `.pt`, `.py`, and executable binaries to guarantee zero arbitrary code execution on mount.\n\n"
                    "Cryptographic Integrity: Compute a deterministic SHA-256 Merkle root over every payload file and verify an Ed25519 author signature before mounting any shared package."
                ),
            },
            {
                "title": "Zero-Trust Peer Sharing & Secret Hygiene",
                "source": "prebuilt:cyber-privacy",
                "text": (
                    "# Granular ACLs & Practical Privacy\n\n"
                    "Peer-to-peer AI federation should never be all-or-nothing: enforce per-peer Access Control Lists (ACLs) specifying allowed package IDs, explicit trust approval, private-tag isolation, and per-hour request rate limits.\n\n"
                    "PII Scrubbing: Automatically detect and redact emails, SSNs, credit cards, bearer tokens, and API keys before sending prompts to web search, external LLMs, or cluster peers.\n\n"
                    "OWASP Core Web/API Hygiene: Always use parameterized SQL queries to prevent SQL injection, escape untrusted HTML output to prevent XSS, bind local services to `127.0.0.1` by default, and keep credentials in environment variables or OS keychains."
                ),
            },
        ],
    },
    {
        "package_id": "productivity-systems-math",
        "name": "Applied Math, Algorithms & SQLite Reference",
        "domain": "systems-math",
        "privacy": "shareable",
        "description": "High-accuracy reference for conditional probability, Bayes theorem, Big-O data structure complexities, SQLite FTS5/BM25, and practical systems formulas.",
        "trigger_keywords": ["probability", "bayes", "big-o", "complexity", "heap", "heapify", "sqlite", "fts5", "bm25", "algorithm", "lru", "binary"],
        "sanity_checks": [
            {"query": "What is the time complexity of Floyd bottom-up heapify?", "expect_substring": "O(N)"},
            {"query": "How does conditional probability P(A|B) work?", "expect_substring": "P(B)"},
        ],
        "documents": [
            {
                "title": "Conditional Probability & Applied Math Traps",
                "source": "prebuilt:systems-math",
                "text": (
                    "# Probability & Quantitative Formulas\n\n"
                    "Conditional Probability: `P(A | B) = P(A and B) / P(B)`. Always enumerate the exact conditioned sample space B first! For two fair 6-sided dice, the event 'at least one die shows 6' has exactly 11 equally likely ordered outcomes (not 12, because (6,6) is counted once): (1,6),(2,6),(3,6),(4,6),(5,6),(6,6),(6,5),(6,4),(6,3),(6,2),(6,1). Among those 11, sum=10 occurs on (4,6) and (6,4), giving exact probability `2/11`.\n\n"
                    "Bayes' Theorem: `P(H | E) = P(E | H) * P(H) / P(E)`.\n\n"
                    "Binary Storage Units: `1 GiB (binary GB in RAM) = 1024 MiB`; `16 GB RAM * 37.5% = 6 GB = 6144 MB`."
                ),
            },
            {
                "title": "Algorithms, Data Structures & SQLite FTS5",
                "source": "prebuilt:systems-math",
                "text": (
                    "# Algorithm Complexities & Local Search\n\n"
                    "Binary Heap: Floyd's bottom-up `heapify` builds a heap from an unsorted array in `O(N)` worst-case time (tight sum of heights). Extracting the minimum/maximum element or inserting an element takes `O(log N)` worst-case time.\n\n"
                    "LRU Cache: Using a hash map + doubly linked list (or Python's `collections.OrderedDict` with `move_to_end` and `popitem(last=False)`) achieves `O(1)` average time for both `get` and `put`.\n\n"
                    "SQLite FTS5 is SQLite's built-in full-text search virtual table engine using inverted indexes and native BM25 relevance ranking for fast offline keyword retrieval."
                ),
            },
        ],
    },
]


def build_all() -> list[dict]:
    ensure_directories()
    identity = NodeIdentity()
    mgr = KpkgManager()
    built = []
    for spec in PREBUILT_PACKS:
        out_path = KPKG_DIR / f"{spec['package_id']}.kpkg"
        res = compile_kpkg(
            output_path=out_path,
            package_id=spec["package_id"],
            name=spec["name"],
            description=spec["description"],
            identity=identity,
            documents=spec["documents"],
            trigger_keywords=spec["trigger_keywords"],
            base_model_family="universal-rag",
            sanity_checks=spec["sanity_checks"],
            domain=spec["domain"],
            privacy=spec["privacy"],
        )
        mounted = mgr.mount_file(out_path)
        built.append({
            "filename": out_path.name,
            "package_id": spec["package_id"],
            "size_kb": res["size_kb"],
            "chunks": mounted.get("chunk_count", 0),
            "page_aligned_4kb": mounted.get("page_aligned_4kb", False),
            "signature_verified": mounted.get("signature_verified", False),
            "sanity_checks": mounted.get("sanity_checks", {}),
        })
        mgr.unmount(spec["package_id"])
    return built


if __name__ == "__main__":
    results = build_all()
    for r in results:
        sc = r["sanity_checks"]
        print(
            f"BUILT: {r['filename']:36s} | {r['size_kb']:6.1f} KB | "
            f"{r['chunks']:2d} chunks | 4KB={r['page_aligned_4kb']} | sig={r['signature_verified']} | "
            f"sanity={sc.get('passed', 0)}/{sc.get('ran', 0)}"
        )
