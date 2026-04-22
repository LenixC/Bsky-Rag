# bsky-rag

Real-time semantic search and Q&A over the Bluesky firehose, running entirely on-device.

Streams posts from [Bluesky's Jetstream WebSocket](https://github.com/bluesky-social/jetstream), compresses embeddings using Google's [TurboQuant](https://research.google/blog/turboquant-redefining-ai-efficiency-with-extreme-compression/) algorithm via [pyturboquant](https://github.com/jorgebmann/pyturboquant), and answers natural-language questions about what's happening right now using a local LLM via Ollama.

## Why TurboQuant?

A naive float32 embedding store for 500,000 posts (384-dim) would cost ~750 MB. At 4-bit TurboQuant compression that's ~100 MB — small enough to coexist with the embedding model and LLM on a single consumer machine. Unlike FAISS or ScaNN, TurboQuant requires no codebook training and supports truly online ingestion: new posts are indexed instantly without any reindexing step.

## Architecture

Three processes, one machine:

```
Bluesky Jetstream (WebSocket)
        │
        ▼
  ingest.py          — parses posts, batches them, POSTs to server
        │  HTTP
        ▼
  server.py          — owns the live TurboQuant index in memory
        │               evicts old posts with recency-weighted scoring
        │  HTTP
        ▼
  ask.py             — retrieves relevant posts, sends to local LLM
```

`server.py` is the single owner of the index — both other processes talk to it over a local HTTP API, so the index is always live and consistent. No pickle files, no stale snapshots.

## Eviction

The index maintains a fixed-size sliding window (default 500k posts). When full, posts are evicted using a recency-weighted score:

```
score = 0.7 × age_decay + 0.3 × (1 / log(1 + engagement))
```

Posts that are old *and* low-engagement are evicted first. High-engagement posts get a reprieve even as they age. The half-life and weight are tunable in `server.py`.

## Requirements

- Python 3.12+
- [Ollama](https://ollama.com) with at least one model pulled

```bash
pip install "pyturboquant[langchain]" sentence-transformers websockets httpx uvicorn fastapi ollama
```

## Usage

Start the three processes in order, each in its own terminal:

```bash
# 1 — index server (keep this running)
python server.py

# 2 — ingest from Bluesky firehose
python ingest.py

# 3 — ask questions (once the window has a few thousand posts)
python ask.py "What are people talking about right now?"
python ask.py "Any drama on Bluesky today?"
python ask.py --model qwen3.5 "What's people's take on AI?"
python ask.py --list-models
python ask.py   # interactive REPL
```

## Configuration

Key knobs are at the top of each file:

| File | Variable | Default | Description |
|---|---|---|---|
| `server.py` | `MAX_POSTS` | 500,000 | Sliding window size |
| `server.py` | `TQ_BITS` | 4 | Quantization bits (2–8) |
| `server.py` | `RECENCY_WEIGHT` | 0.7 | Blend of age vs engagement in eviction score |
| `server.py` | `DECAY_HALF_LIFE_MINUTES` | 30 | How fast posts age out |
| `ingest.py` | `BATCH_SIZE` | 20 | Posts per HTTP flush to server |
| `ask.py` | `TOP_K` | 5 | Posts retrieved per query |
| `ask.py` | `MAX_POST_CHARS` | 200 | Post truncation in prompt |

## Storage estimate

At default settings with 500k posts:

| Component | Size |
|---|---|
| TurboQuant index | ~100 MB |
| Post metadata (text + fields) | ~100–200 MB |
| Embedding model (all-MiniLM-L6-v2) | ~90 MB |
| **Total** | **~400 MB** |

## Limitations

- `pyturboquant` v0.1 has no per-vector deletion — evicted posts leave orphaned vectors in the index that are filtered at query time via the metadata map
- Search is a full linear scan (O(n)); IVF partitioning for sub-linear search is on the pyturboquant roadmap for v0.5
- The Jetstream WebSocket is JSON-only and unauthenticated — no cryptographic verification of post authenticity
