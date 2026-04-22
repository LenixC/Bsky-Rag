"""
ingest.py — Bluesky Jetstream → index server

Connects to Bluesky's Jetstream WebSocket and streams posts to server.py.
Batches posts before sending to reduce HTTP overhead.

Usage:
    python ingest.py
"""

import asyncio
import json
import time
from typing import Optional

import httpx
import websockets

# ── Config ────────────────────────────────────────────────────────────────────

JETSTREAM_URI = (
    "wss://jetstream2.us-east.bsky.network/subscribe"
    "?wantedCollections=app.bsky.feed.post"
)

SERVER_URL = "http://127.0.0.1:7433"
BATCH_SIZE = 20       # posts to accumulate before sending to server
BATCH_TIMEOUT = 2.0   # seconds — flush even if batch isn't full yet
MIN_TEXT_LEN = 10


# ── Parse ─────────────────────────────────────────────────────────────────────

def parse_event(raw: str) -> Optional[dict]:
    try:
        evt = json.loads(raw)
    except json.JSONDecodeError:
        return None

    if evt.get("kind") != "commit":
        return None
    commit = evt.get("commit", {})
    if commit.get("operation") != "create":
        return None
    if commit.get("collection") != "app.bsky.feed.post":
        return None

    text = commit.get("record", {}).get("text", "").strip()
    if not text or len(text) < MIN_TEXT_LEN:
        return None

    return {
        "uri": f"at://{evt.get('did', '')}/{commit.get('rkey', '')}",
        "text": text,
        "author": evt.get("did", "unknown"),
        "created_at": time.time(),
        "likes": 0,
        "reposts": 0,
    }


# ── Sender ────────────────────────────────────────────────────────────────────

async def flush_batch(client: httpx.AsyncClient, batch: list[dict], total: list[int]):
    if not batch:
        return
    try:
        resp = await client.post(
            f"{SERVER_URL}/add",
            json={"posts": batch},
            timeout=10.0,
        )
        data = resp.json()
        total[0] += data["added"]
        if total[0] % 500 == 0:
            # Also fetch stats for a richer log line
            stats = (await client.get(f"{SERVER_URL}/stats", timeout=5.0)).json()
            print(
                f"[ingest] sent={total[0]:,}  "
                f"window={stats['window_size']:,}  "
                f"index_mem={stats['index_memory_mb']} MB"
            )
    except httpx.RequestError as e:
        print(f"[ingest] failed to flush batch: {type(e).__name__}: {e}")


# ── Main loop ─────────────────────────────────────────────────────────────────

async def ingest_loop():
    reconnect_delay = 2.0
    total = [0]  # mutable ref so flush_batch can update it

    async with httpx.AsyncClient() as client:
        # Wait for server to be ready
        for _ in range(20):
            try:
                await client.get(f"{SERVER_URL}/stats", timeout=2.0)
                break
            except httpx.RequestError:
                print("[ingest] Waiting for server…")
                await asyncio.sleep(1.0)
        else:
            print("[ingest] Server not reachable. Is server.py running?")
            return

        while True:
            try:
                async with websockets.connect(JETSTREAM_URI, ping_interval=20) as ws:
                    reconnect_delay = 2.0
                    print("[ingest] Connected to Jetstream.")
                    batch: list[dict] = []
                    last_flush = time.monotonic()

                    async for raw in ws:
                        post = parse_event(raw)
                        if post:
                            batch.append(post)

                        now = time.monotonic()
                        if len(batch) >= BATCH_SIZE or (batch and now - last_flush >= BATCH_TIMEOUT):
                            await flush_batch(client, batch, total)
                            batch = []
                            last_flush = now

            except (websockets.ConnectionClosed, OSError) as e:
                print(f"[ingest] Connection lost ({e}). Reconnecting in {reconnect_delay}s…")
                await asyncio.sleep(reconnect_delay)
                reconnect_delay = min(reconnect_delay * 2, 60.0)


if __name__ == "__main__":
    asyncio.run(ingest_loop())
