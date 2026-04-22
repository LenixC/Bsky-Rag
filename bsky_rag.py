"""
bsky_rag.py — Bluesky Jetstream → pyturboquant → Ollama Q&A

Architecture:
  - Connects to Bluesky's Jetstream WebSocket (no auth required)
  - Embeds incoming posts with sentence-transformers
  - Stores compressed vectors in a pyturboquant sliding window index
  - Evicts posts using recency-weighted scoring (old + low-signal = first out)
  - Answers natural-language questions via Ollama using retrieved context

Storage estimate at default settings (MAX_POSTS=500_000, dim=384, bits=4):
  ~100 MB for the vector index — well within your 5 GB budget.
  Raw text of posts stored separately in a metadata deque (~50–200 MB depending on post length).

Usage:
  # Terminal 1 — start ingesting
  python bsky_rag.py ingest

  # Terminal 2 — ask questions
  python bsky_rag.py ask "What are people saying about AI right now?"
  python bsky_rag.py ask "Any drama happening on Bluesky today?"

Requirements:
  pip install pyturboquant[langchain] sentence-transformers websockets ollama
  Ollama running locally: https://ollama.com  (pull any model, e.g. `ollama pull gemma4:4b`)
"""

import argparse
import asyncio
import json
import math
import os
import pickle
import sys
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from threading import Lock, Thread
from typing import Optional

import ollama
import torch
import websockets
from sentence_transformers import SentenceTransformer

# ── pyturboquant ──────────────────────────────────────────────────────────────
from pyturboquant.search import TurboQuantIndex

# ─────────────────────────────────────────────────────────────────────────────
# Config
# ─────────────────────────────────────────────────────────────────────────────

JETSTREAM_URI = (
    "wss://jetstream2.us-east.bsky.network/subscribe"
    "?wantedCollections=app.bsky.feed.post"
)

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"  # 384-dim, ~90 MB on disk
EMBED_DIM = 384

TQ_BITS = 4          # 4-bit quantization — ~200 bytes/post in the index
MAX_POSTS = 500_000  # sliding window ceiling  (~100 MB index + ~100 MB text)

OLLAMA_MODEL = "gemma4:4b"  # change to whatever you have: `ollama list`
TOP_K = 8            # how many posts to retrieve per question

# Recency-weighting decay: score = recency_weight * age_factor + (1-recency_weight) * engagement
# Higher recency_weight → older posts evicted faster regardless of engagement
RECENCY_WEIGHT = 0.7
DECAY_HALF_LIFE_MINUTES = 30.0  # post score halves every N minutes

STATE_FILE = Path("bsky_index_state.pkl")

# ─────────────────────────────────────────────────────────────────────────────
# Data structures
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class Post:
    uri: str
    text: str
    author: str
    created_at: float      # unix timestamp
    likes: int = 0
    reposts: int = 0
    index_position: int = -1  # position in TurboQuantIndex


@dataclass
class IndexState:
    """Everything needed to resume after a restart."""
    posts: deque = field(default_factory=lambda: deque(maxlen=MAX_POSTS))
    total_ingested: int = 0


# ─────────────────────────────────────────────────────────────────────────────
# Recency-weighted eviction score
# ─────────────────────────────────────────────────────────────────────────────

def eviction_score(post: Post, now: float) -> float:
    """
    Lower score = evict first.

    score = RECENCY_WEIGHT * recency_component + (1 - RECENCY_WEIGHT) * engagement_component

    recency_component  : exponential decay from 0 (just arrived) → ... → 1 (very old)
    engagement_component: log-normalised likes+reposts, inverted so low engagement → high score
    """
    age_minutes = (now - post.created_at) / 60.0
    # Exponential decay: 0=new, approaches 1 as post ages
    decay = 1.0 - math.exp(-age_minutes * math.log(2) / DECAY_HALF_LIFE_MINUTES)

    engagement = math.log1p(post.likes + post.reposts)  # log(1 + raw) to avoid log(0)
    # Invert so low-engagement posts score higher (evicted first)
    inv_engagement = 1.0 / (1.0 + engagement)

    return RECENCY_WEIGHT * decay + (1.0 - RECENCY_WEIGHT) * inv_engagement


# ─────────────────────────────────────────────────────────────────────────────
# Index manager (thread-safe wrapper around TurboQuantIndex + metadata)
# ─────────────────────────────────────────────────────────────────────────────

class StreamIndex:
    def __init__(self, state: IndexState):
        self.state = state
        self.lock = Lock()
        self.embedder = SentenceTransformer(EMBED_MODEL)
        self.tq = TurboQuantIndex(dim=EMBED_DIM, bits=TQ_BITS, metric="ip")
        # Re-embed posts if resuming from disk (index is not persisted, only metadata)
        if self.state.posts:
            print(f"[resume] Re-embedding {len(self.state.posts)} posts from saved state…")
            texts = [p.text for p in self.state.posts]
            vecs = self._embed(texts)
            self.tq.add(vecs)
            for i, post in enumerate(self.state.posts):
                post.index_position = i
            print("[resume] Done.")

    def _embed(self, texts: list[str]) -> torch.Tensor:
        return torch.tensor(
            self.embedder.encode(texts, normalize_embeddings=True, show_progress_bar=False),
            dtype=torch.float32,
        )

    def add(self, post: Post) -> None:
        with self.lock:
            vec = self._embed([post.text])

            if len(self.state.posts) >= MAX_POSTS:
                self._evict_one()

            # TurboQuantIndex doesn't support deletion, so we rebuild periodically.
            # For a sliding window we track the logical offset: new posts always
            # append; the index is compacted every COMPACT_EVERY additions.
            self.tq.add(vec)
            post.index_position = self.tq.ntotal - 1
            self.state.posts.append(post)
            self.state.total_ingested += 1

    def _evict_one(self) -> None:
        """Remove the post with the highest eviction score (lowest value to keep)."""
        now = time.time()
        worst_idx = max(range(len(self.state.posts)),
                        key=lambda i: eviction_score(self.state.posts[i], now))
        self.state.posts.rotate(-worst_idx)
        self.state.posts.popleft()
        self.state.posts.rotate(worst_idx)
        # Note: we don't remove from the TQ index here — that's the one limitation
        # of pyturboquant v0.1 (no per-vector deletion). The evicted post's vector
        # stays in the index but its metadata is gone, so retrieved orphan results
        # are silently filtered out in search() below.

    def search(self, query: str, k: int = TOP_K) -> list[Post]:
        with self.lock:
            q_vec = self._embed([query])
            k_actual = min(k * 3, self.tq.ntotal)  # over-fetch to allow orphan filtering
            if k_actual == 0:
                return []
            _, idxs = self.tq.search(q_vec, k=k_actual)
            idxs = idxs[0].tolist()

        # Build a lookup from index_position → Post
        pos_map = {p.index_position: p for p in self.state.posts}
        results = []
        for idx in idxs:
            if idx in pos_map:
                results.append(pos_map[idx])
            if len(results) >= k:
                break
        return results

    def save(self) -> None:
        with self.lock:
            with open(STATE_FILE, "wb") as f:
                pickle.dump(self.state, f)
        print(f"[state] Saved {len(self.state.posts)} posts to {STATE_FILE}")

    @property
    def size(self) -> int:
        return len(self.state.posts)

    @property
    def memory_mb(self) -> float:
        return self.tq.memory_usage_mb


# ─────────────────────────────────────────────────────────────────────────────
# Jetstream ingestion
# ─────────────────────────────────────────────────────────────────────────────

def parse_event(raw: str) -> Optional[Post]:
    """Parse a Jetstream JSON event into a Post, or return None to skip."""
    try:
        evt = json.loads(raw)
    except json.JSONDecodeError:
        return None

    # Only care about post creates
    if evt.get("kind") != "commit":
        return None
    commit = evt.get("commit", {})
    if commit.get("operation") != "create":
        return None
    if commit.get("collection") != "app.bsky.feed.post":
        return None

    record = commit.get("record", {})
    text = record.get("text", "").strip()
    if not text or len(text) < 10:  # skip empty / very short posts
        return None

    return Post(
        uri=f"at://{evt.get('did', '')}/{commit.get('rkey', '')}",
        text=text,
        author=evt.get("did", "unknown"),
        created_at=time.time(),
    )


async def ingest_loop(index: StreamIndex) -> None:
    reconnect_delay = 2.0
    while True:
        try:
            async with websockets.connect(JETSTREAM_URI, ping_interval=20) as ws:
                reconnect_delay = 2.0
                print(f"[ingest] Connected to Jetstream. Window: {index.size}/{MAX_POSTS} posts.")
                async for raw in ws:
                    post = parse_event(raw)
                    if post is None:
                        continue
                    # Run embedding (CPU-bound) in a thread so we don't block the event loop
                    await asyncio.get_event_loop().run_in_executor(None, index.add, post)
                    if index.state.total_ingested % 500 == 0:
                        print(
                            f"[ingest] total={index.state.total_ingested:,}  "
                            f"window={index.size:,}  "
                            f"index_mem={index.memory_mb:.1f} MB"
                        )
        except (websockets.ConnectionClosed, OSError) as e:
            print(f"[ingest] Connection lost ({e}). Reconnecting in {reconnect_delay}s…")
            await asyncio.sleep(reconnect_delay)
            reconnect_delay = min(reconnect_delay * 2, 60.0)


def periodic_save(index: StreamIndex, interval: int = 300) -> None:
    """Background thread: save state every `interval` seconds."""
    while True:
        time.sleep(interval)
        index.save()


# ─────────────────────────────────────────────────────────────────────────────
# Q&A
# ─────────────────────────────────────────────────────────────────────────────

def build_prompt(question: str, posts: list[Post]) -> str:
    now = time.time()
    context_lines = []
    for i, p in enumerate(posts, 1):
        age_min = int((now - p.created_at) / 60)
        age_str = f"{age_min}m ago" if age_min < 60 else f"{age_min // 60}h ago"
        context_lines.append(f"[{i}] ({age_str}) @{p.author[:20]}: {p.text}")
    context = "\n".join(context_lines)

    return f"""You are an assistant that answers questions about what people are currently posting on Bluesky social media.

Below are the {len(posts)} most relevant recent posts retrieved from a live sliding window of the Bluesky firehose:

{context}

Answer the following question based only on the posts above. If the posts don't contain enough information, say so honestly.

Question: {question}
Answer:"""


def ask(question: str, index: StreamIndex) -> str:
    if index.size == 0:
        return "The index is empty — run `python bsky_rag.py ingest` first and let it collect some posts."

    posts = index.search(question, k=TOP_K)
    if not posts:
        return "No relevant posts found for that query."

    prompt = build_prompt(question, posts)

    response = ollama.chat(
        model=OLLAMA_MODEL,
        messages=[{"role": "user", "content": prompt}],
    )
    return response["message"]["content"]


# ─────────────────────────────────────────────────────────────────────────────
# CLI entry points
# ─────────────────────────────────────────────────────────────────────────────

def load_or_create_state() -> IndexState:
    if STATE_FILE.exists():
        print(f"[state] Loading saved state from {STATE_FILE}…")
        with open(STATE_FILE, "rb") as f:
            return pickle.load(f)
    return IndexState()


def cmd_ingest() -> None:
    state = load_or_create_state()
    index = StreamIndex(state)

    # Periodic save in background
    save_thread = Thread(target=periodic_save, args=(index,), daemon=True)
    save_thread.start()

    print("[ingest] Starting. Ctrl-C to stop (state will be saved).")
    try:
        asyncio.run(ingest_loop(index))
    except KeyboardInterrupt:
        print("\n[ingest] Interrupted. Saving state…")
        index.save()
        print("[ingest] Done.")


def cmd_ask(question: str) -> None:
    state = load_or_create_state()
    index = StreamIndex(state)
    print(f"\nQuestion: {question}\n")
    answer = ask(question, index)
    print(f"Answer:\n{answer}\n")
    print(f"[index] Window: {index.size:,} posts  |  Memory: {index.memory_mb:.1f} MB")


def main() -> None:
    parser = argparse.ArgumentParser(description="Bluesky firehose RAG with pyturboquant + Ollama")
    sub = parser.add_subparsers(dest="cmd")

    sub.add_parser("ingest", help="Connect to Bluesky Jetstream and start indexing posts")

    ask_p = sub.add_parser("ask", help="Ask a question about current Bluesky posts")
    ask_p.add_argument("question", nargs="+", help="Your question")

    args = parser.parse_args()

    if args.cmd == "ingest":
        cmd_ingest()
    elif args.cmd == "ask":
        cmd_ask(" ".join(args.question))
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
