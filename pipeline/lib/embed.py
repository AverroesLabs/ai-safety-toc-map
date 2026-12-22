"""Text embeddings with an on-disk cache, for dedupe and for finding candidate duplicate steps.

    from embed import embed
    vecs = embed(["text one", "text two"])   # numpy array, rows L2-normalised

Uses OpenAI text-embedding-3-small (about $0.02 per million tokens). The cache is
data/cache/embeddings.sqlite, keyed by model and text, so reruns cost nothing.
"""
import hashlib, os, sqlite3, sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
MODEL = "text-embedding-3-small"
DB = os.path.join(ROOT, "data", "cache", "embeddings.sqlite")


def _load_env():
    p = os.path.join(ROOT, ".env")
    if os.path.exists(p):
        for line in open(p):
            if "=" in line and not line.startswith("#"):
                k, v = line.strip().split("=", 1)
                os.environ.setdefault(k, v)


def _key(t):
    return hashlib.sha1((MODEL + "\0" + t).encode()).hexdigest()


def embed(texts, batch=1000):
    os.makedirs(os.path.dirname(DB), exist_ok=True)
    con = sqlite3.connect(DB)
    con.execute("create table if not exists e (k text primary key, v blob)")
    keys = [_key(t) for t in texts]
    have = {}
    for i in range(0, len(keys), 900):
        chunk = keys[i:i + 900]
        for k, v in con.execute(f"select k, v from e where k in ({','.join('?' * len(chunk))})", chunk):
            have[k] = np.frombuffer(v, dtype=np.float32)
    todo = sorted({(k, t) for k, t in zip(keys, texts) if k not in have})
    if todo:
        _load_env()
        from openai import OpenAI
        client = OpenAI()
        for i in range(0, len(todo), batch):
            part = todo[i:i + batch]
            r = client.embeddings.create(model=MODEL, input=[t[:8000] or " " for _, t in part])
            rows = [(k, np.asarray(d.embedding, dtype=np.float32).tobytes()) for (k, _), d in zip(part, r.data)]
            con.executemany("insert or replace into e values (?, ?)", rows)
            con.commit()
            for k, v in rows:
                have[k] = np.frombuffer(v, dtype=np.float32)
            print(f"embedded {min(i + batch, len(todo))}/{len(todo)}", file=sys.stderr)
    con.close()
    m = np.stack([have[k] for k in keys]) if keys else np.zeros((0, 1536), dtype=np.float32)
    return m / np.maximum(np.linalg.norm(m, axis=1, keepdims=True), 1e-9)
