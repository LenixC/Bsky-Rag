"""
ask.py — Q&A against the live Bluesky index

Queries server.py for relevant posts, then sends them as context to Ollama.
Automatically uses whichever model you have installed — no config needed.

Usage:
    python ask.py "What are people saying about AI?"
    python ask.py                         # interactive REPL
    python ask.py --model llama3.2 "..."  # force a specific model
    python ask.py --list-models           # show available models
"""

import argparse
import sys
import time

import httpx
import ollama

# ── Config ────────────────────────────────────────────────────────────────────

SERVER_URL = "http://127.0.0.1:7433"
TOP_K = 5
MAX_POST_CHARS = 200  # truncate long posts in the prompt to keep context small


# ── Model detection ───────────────────────────────────────────────────────────

def list_models() -> list[str]:
    try:
        models = ollama.list().get("models", [])
        # ollama client >=0.2 uses "model", older versions use "name"
        return [m.get("model") or m.get("name") or str(m) for m in models]
    except Exception as e:
        print(f"Could not connect to Ollama: {e}")
        sys.exit(1)


def detect_model(override: str | None = None) -> str:
    """Use override if given, otherwise pick the first installed model."""
    if override:
        return override
    models = list_models()
    if not models:
        print("No Ollama models found. Pull one first, e.g.:\n  ollama pull llama3.2")
        sys.exit(1)
    chosen = models[0]
    print(f"[ask] Using model: {chosen}  (override with --model <name>)")
    return chosen


# ── Retrieval ─────────────────────────────────────────────────────────────────

def fetch_posts(query: str, k: int = TOP_K) -> list[dict]:
    with httpx.Client() as client:
        resp = client.post(
            f"{SERVER_URL}/search",
            json={"query": query, "k": k},
            timeout=15.0,
        )
    return resp.json().get("results", [])


def fetch_stats() -> dict:
    with httpx.Client() as client:
        return client.get(f"{SERVER_URL}/stats", timeout=5.0).json()


# ── Prompt ────────────────────────────────────────────────────────────────────

def build_prompt(question: str, posts: list[dict]) -> str:
    now = time.time()
    lines = []
    for i, p in enumerate(posts, 1):
        age_s = now - p["created_at"]
        if age_s < 60:
            age_str = f"{int(age_s)}s ago"
        elif age_s < 3600:
            age_str = f"{int(age_s // 60)}m ago"
        else:
            age_str = f"{int(age_s // 3600)}h ago"
        text = p['text'][:MAX_POST_CHARS] + ("…" if len(p['text']) > MAX_POST_CHARS else "")
        lines.append(f"[{i}] ({age_str}) @{p['author'][:24]}: {text}")

    context = "\n".join(lines)
    return f"""You are an assistant that answers questions about what people are currently posting on Bluesky social media.

The {len(posts)} most relevant recent posts retrieved from a live sliding window of the Bluesky firehose are below:

{context}

Answer the following question based only on the posts above. Be concise. If the posts don't contain enough relevant information, say so.

Question: {question}
Answer:"""


# ── Answer ────────────────────────────────────────────────────────────────────

def answer(question: str, model: str, debug: bool = False) -> None:
    try:
        stats = fetch_stats()
    except httpx.RequestError:
        print("Error: server.py doesn't appear to be running (http://127.0.0.1:7433).")
        return

    window = stats.get("window_size", 0)
    if window == 0:
        print("The index is empty — let ingest.py run for a bit first.")
        return

    try:
        posts = fetch_posts(question)
    except httpx.RequestError as e:
        print(f"Search failed: {e}")
        return

    if not posts:
        print("No relevant posts found.")
        return

    prompt = build_prompt(question, posts)
    print(f"\n[retrieving from {window:,} posts · model: {model}]\n")

    if debug:
        print("── prompt ──")
        print(prompt)
        print(f"── {len(prompt)} chars ──\n")

    stream = ollama.chat(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        stream=True,
    )
    for chunk in stream:
        print(chunk["message"]["content"], end="", flush=True)
    print(
        f"\n\n[index] window={window:,}  "
        f"mem={stats.get('index_memory_mb', '?')} MB  "
        f"total_ingested={stats.get('total_ingested', '?'):,}"
    )


# ── CLI ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Ask questions about live Bluesky posts")
    parser.add_argument("question", nargs="*", help="Question to ask")
    parser.add_argument("--model", "-m", default=None, help="Ollama model name (default: auto-detect)")
    parser.add_argument("--list-models", action="store_true", help="Print available Ollama models and exit")
    args = parser.parse_args()

    parser.add_argument("--debug", action="store_true", help="Print the full prompt before sending")
    args = parser.parse_args()

    if args.list_models:
        models = list_models()
        if models:
            print("Available models:")
            for m in models:
                print(f"  {m}")
        else:
            print("No models installed.")
        return

    model = detect_model(args.model)

    if args.question:
        answer(" ".join(args.question), model, debug=args.debug)
    else:
        print("Bluesky RAG — type a question, or 'quit' to exit.\n")
        while True:
            try:
                q = input("? ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if not q or q.lower() in ("quit", "exit", "q"):
                break
            answer(q, model, debug=args.debug)
            print()


if __name__ == "__main__":
    main()
