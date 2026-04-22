"""
server.py — pyturboquant index server

Runs a FastAPI HTTP server that owns the live TurboQuant index.
Both ingest.py and ask.py talk to this process.

Usage:
    python server.py

Endpoints:
    POST /add          — add a batch of posts (called by ingest.py)
    POST /search       — semantic search (called by ask.py)
    GET  /stats        — window size, memory, total ingested
"""

import math
import time
from collections import deque
from dataclasses import dataclass, field
from threading import Lock
from typing import Optional

import torch
import uvicorn
from fastapi import FastAPI
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer
from pyturboquant.search import TurboQuantIndex

# ── Config ────────────────────────────────────────────────────────────────────

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
EMBED_DIM = 384
TQ_BITS = 4
MAX_POSTS = 500_000

RECENCY_WEIGHT = 0.7
DECAY_HALF_LIFE_MINUTES = 30.0

HOST = "127.0.0.1"
PORT = 7433

# ── Data model ────────────────────────────────────────────────────────────────

@dataclass
class Post:
    uri: str
    text: str
    author: str
    created_at: float
    likes: int = 0
    reposts: int = 0
    tq_position: int = -1  # position in TurboQuantIndex at time of add


def eviction_score(post: Post, now: float) -> float:
    age_minutes = (now - post.created_at) / 60.0
    decay = 1.0 - math.exp(-age_minutes * math.log(2) / DECAY_HALF_LIFE_MINUTES)
    inv_engagement = 1.0 / (1.0 + math.log1p(post.likes + post.reposts))
    return RECENCY_WEIGHT * decay + (1.0 - RECENCY_WEIGHT) * inv_engagement


# ── Index ─────────────────────────────────────────────────────────────────────

class StreamIndex:
    def __init__(self):
        self.lock = Lock()
        self.embedder = SentenceTransformer(EMBED_MODEL)
        self.tq = TurboQuantIndex(dim=EMBED_DIM, bits=TQ_BITS, metric="ip")
        self.posts: deque[Post] = deque()
        self.total_ingested = 0

    def _embed(self, texts: list[str]) -> torch.Tensor:
        return torch.tensor(
            self.embedder.encode(texts, normalize_embeddings=True, show_progress_bar=False),
            dtype=torch.float32,
        )

    def add_batch(self, items: list[dict]) -> int:
        """Embed and index a batch of post dicts. Returns number added."""
        texts = [it["text"] for it in items]
        vecs = self._embed(texts)

        with self.lock:
            added = 0
            for i, item in enumerate(items):
                if len(self.posts) >= MAX_POSTS:
                    self._evict_one_unsafe()
                vec = vecs[i].unsqueeze(0)
                self.tq.add(vec)
                post = Post(
                    uri=item["uri"],
                    text=item["text"],
                    author=item["author"],
                    created_at=item.get("created_at", time.time()),
                    likes=item.get("likes", 0),
                    reposts=item.get("reposts", 0),
                    tq_position=self.tq.ntotal - 1,
                )
                self.posts.append(post)
                self.total_ingested += 1
                added += 1
            return added

    def _evict_one_unsafe(self):
        """Must be called with self.lock held."""
        now = time.time()
        worst = max(range(len(self.posts)),
                    key=lambda i: eviction_score(self.posts[i], now))
        self.posts.rotate(-worst)
        self.posts.popleft()
        self.posts.rotate(worst)

    def search(self, query: str, k: int = 8) -> list[dict]:
        vec = self._embed([query])
        with self.lock:
            k_fetch = min(k * 3, self.tq.ntotal)
            if k_fetch == 0:
                return []
            _, idxs = self.tq.search(vec, k=k_fetch)
            idxs = idxs[0].tolist()
            pos_map = {p.tq_position: p for p in self.posts}

        results = []
        for idx in idxs:
            if idx in pos_map:
                p = pos_map[idx]
                results.append({
                    "uri": p.uri,
                    "text": p.text,
                    "author": p.author,
                    "created_at": p.created_at,
                    "likes": p.likes,
                    "reposts": p.reposts,
                })
            if len(results) >= k:
                break
        return results

    @property
    def stats(self) -> dict:
        with self.lock:
            return {
                "window_size": len(self.posts),
                "max_posts": MAX_POSTS,
                "total_ingested": self.total_ingested,
                "index_memory_mb": round(self.tq.memory_usage_mb, 2),
            }


# ── FastAPI app ───────────────────────────────────────────────────────────────

app = FastAPI(title="bsky-rag index server")
index: Optional[StreamIndex] = None


@app.on_event("startup")
def startup():
    global index
    print("[server] Loading embedding model…")
    index = StreamIndex()
    print(f"[server] Ready on http://{HOST}:{PORT}")


class AddRequest(BaseModel):
    posts: list[dict]


class SearchRequest(BaseModel):
    query: str
    k: int = 8


@app.post("/add")
def add(req: AddRequest):
    n = index.add_batch(req.posts)
    return {"added": n, "window_size": len(index.posts)}


@app.post("/search")
def search(req: SearchRequest):
    results = index.search(req.query, k=req.k)
    return {"results": results}


@app.get("/stats")
def stats():
    return index.stats


if __name__ == "__main__":
    uvicorn.run("server:app", host=HOST, port=PORT, log_level="warning")
