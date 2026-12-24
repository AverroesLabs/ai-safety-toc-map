"""Refine the authors' links and put them back into the map (Jason, 2026-12-23; design in docs/decisions.md that day).

  1. prepare + reduce (scripts/phase3/link_reduction.py): tree edges and author links, cycles broken, then any link
     that a longer path already covers is removed.
  2. Refine every surviving author link STEP -> TARGET with the rel2 judge (scripts/phase3/test_refine_variants.py,
     54 of 60 right on the hand-labelled set). The first call also names STEP's relation to TARGET itself: a link whose
     step is the same as its target or unrelated to it is dropped (an extraction or merge error, not a "leads to"), and
     so is a link that still points at the root or a top branch after the walk-down. Then the link walks down TARGET's children, one call per level, moving only
     where the relation is leads_to or way_of, until no child fits.
  3. Break cycles and reduce again (refined links are often covered by a longer path now), write the map.
The raw extraction graphs are never edited: the authors' original links stay there.

Usage (on the pod): python scripts/phase3/refine_links.py MAP.json[.gz] --out OUT.json.gz [--batch] [--budget 200]
       [--limit 300] (a test on that many random links, standard calls) [--cache data/cache/refine-links.sqlite]
"""
import argparse, collections, glob, gzip, hashlib, json, os, random, sqlite3, sys, threading, time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(ROOT, "scripts", "r2"))
import link_reduction as LR  # noqa: E402
from test_refine_variants import REL2, REL_S  # noqa: E402
from merge import call, load_env  # noqa: E402

LINK0 = REL2 + """

Also give target_relation: STEP's relation to TARGET itself, with the same meanings (leads_to, way_of, same, alternative, narrower, upstream, unrelated). The author linked STEP to TARGET; say leads_to or way_of when that link is right, even if it skips steps."""
LINK0_S = {"type": "object", "additionalProperties": False, "required": ["why", "target_relation", "child", "relation"], "properties": {
    "why": {"type": "string"},
    "target_relation": {"type": "string", "enum": ["leads_to", "way_of", "same", "alternative", "narrower", "upstream", "unrelated"]},
    "child": {"type": "integer"},
    "relation": {"type": "string", "enum": ["leads_to", "way_of", "same", "alternative", "narrower", "upstream", "unrelated", "none"]}}}
DROP = {"same", "unrelated"}                              # the test on 300 links: alternative/upstream drops were mostly real links
MOVE = {"leads_to", "way_of"}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("map"); ap.add_argument("--out", required=True)
    ap.add_argument("--graphs", default=os.path.join(ROOT, "data", "graphs", "full", "gpt-6.1-terra-ctx"))
    ap.add_argument("--cache", default=os.path.join(ROOT, "data", "cache", "refine-links.sqlite"))
    ap.add_argument("--judge", default="gpt-6.1-terra"); ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--batch", action="store_true"); ap.add_argument("--max-batches", type=int, default=3)
    ap.add_argument("--budget", type=float, default=200.0); ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--sample", default=os.path.join(ROOT, "research_notes", "link-refine-sample.md"))
    a = ap.parse_args()
    load_env()
    from openai import OpenAI
    client = OpenAI()

    G = LR.load(a.map)
    N, tree, w, E, out, support = LR.prepare(G)
    rem1 = LR.reduce(out, E)
    print(f"first reduction removed {rem1['tree']} tree edges and {rem1['author']} author links", flush=True)
    kids = collections.defaultdict(list)
    for c_, p_ in tree.items():
        kids[p_].append(c_)
    lab = {k: n["label"] for k, n in N.items()}
    root, dep, top = LR.helpers(N, tree)
    def anc(x):
        o, y = [], x
        while y in tree and len(o) < 300:
            y = tree[y]; o.append(y)
        return o
    def sub(x):
        o, st = set(), [x]
        while st:
            y = st.pop()
            if y not in o:
                o.add(y); st += kids[y]
        return o
    quote = {}
    for f in glob.glob(os.path.join(a.graphs, "*.json")):
        if f.endswith("endpoint_levels.json"):
            continue
        g = json.load(open(f))
        for s in g["nodes"]:
            quote[f"{g['toc_id']}#{s['id']}"] = s.get("quote") or ""
    ins, outs = collections.defaultdict(list), collections.defaultdict(list)
    for (s, t) in w:
        outs[s].append(t); ins[t].append(s)
    links = [q for q, k in E.items() if k == "author"]
    if a.limit:
        random.seed(7); links = random.sample(links, min(a.limit, len(links)))
    print(f"refining {len(links)} author links", flush=True)

    # ---- judge cache and Batch API (as in place3.py)
    db = sqlite3.connect(a.cache, check_same_thread=False)
    db.execute("create table if not exists c (k text primary key, v text)")
    lock = threading.Lock(); pending = {}
    toks = collections.Counter()
    class Pending(Exception):
        pass
    def get(key):
        with lock:
            row = db.execute("select v from c where k = ?", (key,)).fetchone()
        return json.loads(row[0]) if row else None
    def put(key, r):
        with lock:
            db.execute("insert or replace into c values (?, ?)", (key, json.dumps(r)))
    def spent():
        return toks["b"] / 1e6 * 0.5 + toks["b:o"] / 1e6 * 2.5 + toks["s"] / 1e6 * 1.0 + toks["s:o"] / 1e6 * 5.0
    def judge(inst, user, schema, name):
        key = hashlib.sha1(f"{a.judge}\0{inst}\0{user}".encode()).hexdigest()
        r = get(key)
        if r is not None:
            return r
        if a.batch:
            with lock:
                pending[key] = (inst, user, schema, name)
            raise Pending()
        if spent() >= a.budget:
            raise SystemExit(f"budget ${a.budget} reached")
        r, u = call(client, a.judge, inst, user, schema, name)
        put(key, r)
        with lock:
            toks["s"] += u[0]; toks["s:o"] += u[1]
        return r
    def flush():
        items = list(pending.items()); pending.clear()
        if not items:
            return
        est = sum(len(i) + len(u) for _, (i, u, _, _) in items) / 4 / 1e6 * 0.5 + len(items) * 120 / 1e6 * 2.5
        if spent() + est > a.budget:
            db.commit(); sys.exit(f"stopping: this batch (about ${est:.2f}) would pass --budget ${a.budget} (spent ${spent():.2f})")
        bdir = os.path.join(ROOT, "data", "cache", "refine-batches"); os.makedirs(bdir, exist_ok=True)
        chunks, cur, size = [], [], 0
        for key, (inst, user, schema, name) in items:
            line = json.dumps({"custom_id": key, "method": "POST", "url": "/v1/responses", "body": {
                "model": a.judge, "instructions": inst, "input": user, "reasoning": {"effort": "low"}, "max_output_tokens": 6000,
                "text": {"format": {"type": "json_schema", "name": name, "schema": schema, "strict": True}}}}) + "\n"
            if cur and (size + len(line.encode()) > 150e6 or len(cur) >= 40000):
                chunks.append(cur); cur, size = [], 0
            cur.append(line); size += len(line.encode())
        if cur:
            chunks.append(cur)
        print(f"  batch: {len(items)} requests in {len(chunks)} files (about ${est:.2f}; spent ${spent():.2f})", flush=True)
        todo, left, retries = list(range(len(chunks))), {}, collections.Counter()
        def submit(k):
            p = os.path.join(bdir, f"refine-{int(time.time())}-{k}.jsonl")
            open(p, "w").writelines(chunks[k])
            up = client.files.create(file=open(p, "rb"), purpose="batch"); os.remove(p)
            left[client.batches.create(input_file_id=up.id, endpoint="/v1/responses", completion_window="24h").id] = k
        while todo or left:
            while todo and len(left) < a.max_batches:
                submit(todo.pop(0))
            time.sleep(60)
            for bid in list(left):
                b = client.batches.retrieve(bid)
                if b.status not in ("completed", "expired", "cancelled", "failed"):
                    continue
                k = left.pop(bid)
                if b.status == "failed":
                    msg = "; ".join(f"{e.code}: {e.message}" for e in (b.errors.data if b.errors else []))[:300]
                    retries[k] += 1
                    if "limit" in msg.lower() and retries[k] <= 30:
                        print(f"  batch file {k} refused ({msg}); resending later", flush=True)
                        todo.append(k); time.sleep(240); continue
                    db.commit(); sys.exit(f"stopping: batch {bid} failed: {msg}")
                for fid in (b.output_file_id, b.error_file_id):
                    if not fid:
                        continue
                    for line in client.files.content(fid).text.splitlines():
                        r = json.loads(line); body = ((r.get("response") or {}).get("body") or {})
                        try:
                            txt = next(cc["text"] for o in body["output"] if o["type"] == "message" for cc in o["content"] if cc["type"] == "output_text")
                            put(r["custom_id"], json.loads(txt))
                            u = body.get("usage") or {}
                            with lock:
                                toks["b"] += u.get("input_tokens", 0); toks["b:o"] += u.get("output_tokens", 0)
                        except Exception:  # noqa: BLE001
                            pass
                print(f"  batch file {k} done ({b.request_counts.completed} ok, {b.request_counts.failed} failed); spent ${spent():.2f}", flush=True)
                db.commit()
        db.commit()

    # ---- the walk-down
    from embed import embed
    vec = {}
    vl = threading.Lock()
    def V(ids):
        need = [i for i in ids if i not in vec]
        if need:
            vs = embed([lab[i] for i in need])
            with vl:
                for i, v in zip(need, vs):
                    vec[i] = v
        return np.stack([vec[i] for i in ids])
    def options(s, cur, own):
        ch = [k for k in kids[cur] if k not in own and k != s]
        if len(ch) > 15:                                   # the hand-built children and the 15 most like the step
            sims = V(ch) @ V([s])[0]
            keep = set([k for k in ch if N[k].get("taxonomy")] + [ch[i] for i in np.argsort(-sims)[:15]])
            ch = [k for k in ch if k in keep]
        return sorted(ch, key=lambda k: lab[k])
    def refine(link):
        s, t = link
        own = sub(s)
        ctx = (f"STEP: {lab[s]}\nAuthor's words: {quote.get(s, '')[:300]}\n"
               f"Author's steps leading to it: {'; '.join(lab[x] for x in ins[s][:3]) or '(none)'}\n"
               f"Author's steps it leads to: {'; '.join(lab[x] for x in outs[s][:4])}")
        cur, path, first = t, [], True
        for _ in range(8):
            ch = options(s, cur, own)
            if not ch and not first:
                break
            u = (ctx + f"\n\nTARGET: {lab[cur]}  [-> {' -> '.join(lab[p][:40] for p in anc(cur)[:3]) or '(top)'}]\nCHILDREN:\n"
                 + ("\n".join(f"{i + 1}. {lab[k]}" for i, k in enumerate(ch)) if ch else "(none)"))
            r = judge(LINK0, u, LINK0_S, "link0") if first else judge(REL2, u, REL_S, "rel2")
            if first:
                first = False
                if r["target_relation"] in DROP:
                    return {"drop": r["target_relation"], "to": None, "levels": 0}
            if not (1 <= r["child"] <= len(ch)) or r["relation"] not in MOVE:
                break
            cur = ch[r["child"] - 1]; path.append(cur)
        if dep(cur) <= 1:                                  # still at the root or a top branch: a skip the walk-down could not
            return {"drop": "top-level", "to": None, "levels": len(path)}   # resolve; it says almost nothing, so it is dropped
        return {"drop": None, "to": cur, "levels": len(path)}
    def pmap(f, xs):
        def safe(x):
            try:
                return f(x)
            except Pending:
                return Pending
        for rnd in range(30):
            with ThreadPoolExecutor(a.workers) as ex:
                res = list(ex.map(safe, xs))
            if not any(r is Pending for r in res):
                db.commit(); return res
            print(f"  round {rnd + 1}: {sum(1 for r in res if r is Pending)} links wait for {len(pending)} calls", flush=True)
            flush()
        raise RuntimeError("judge calls still missing after 30 rounds")
    res = pmap(refine, links)
    if a.limit:                                            # test: a sheet of what happened to each tested link
        random.seed(3)
        rows = random.sample(list(zip(links, res)), min(60, len(links)))
        L = lambda x: lab[x].replace("|", "/")
        lines = [f"# Link refinement test on {len(links)} random author links ({os.path.basename(a.map)})", "",
                 "| # | Step | Author's link target | Result |", "|---|---|---|---|"]
        for i, ((s, t), r) in enumerate(rows, 1):
            res_ = f"dropped ({r['drop']})" if r["drop"] else ("kept" if r["to"] == t else f"moved down {r['levels']} to: {L(r['to'])}")
            lines.append(f"| {i} | {L(s)} | {L(t)} | {res_} |")
        c_ = collections.Counter("dropped" if r["drop"] else "kept" if r["to"] == t else "moved" for (s, t), r in zip(links, res))
        lines += ["", f"Totals: {dict(c_)}; drop reasons {dict(collections.Counter(r['drop'] for r in res if r['drop']))}; spent ${spent():.2f}"]
        open(a.sample, "w").write("\n".join(lines) + "\n")
        print("test sheet ->", a.sample, dict(c_), f"spent ${spent():.2f}", flush=True)
        return
    note = {}
    moved = dropped = 0
    drops = collections.Counter(); levels = collections.Counter()
    for (s, t), r in zip(links, res):
        if (s, t) not in E:
            continue
        if r["drop"]:
            out[s].discard(t); del E[(s, t)]; dropped += 1; drops[r["drop"]] += 1
            note[(s, t)] = f"dropped: {r['drop']}"
            continue
        levels[r["levels"]] += 1
        if r["to"] != t:
            nt = r["to"]
            out[s].discard(t); del E[(s, t)]
            if (s, nt) not in E:
                E[(s, nt)] = "refined"; out[s].add(nt)
            w[(s, nt)] += w.get((s, t), 1)
            note[(s, nt)] = f"moved down {r['levels']} from: {lab[t][:60]}"
            moved += 1
    print(f"refined: {moved} moved down, {dropped} dropped {dict(drops)}, levels {dict(sorted(levels.items()))}; spent ${spent():.2f}", flush=True)
    more = LR.break_cycles(N, out, E, w)
    rem2 = LR.reduce(out, E)
    print(f"after refining: {more} more dropped for cycles; second reduction removed {rem2['tree']} tree edges and "
          f"{rem2['author'] + rem2['refined']} links", flush=True)
    print(f"restored {LR.restore_tree(tree, out, E)} tree edges whose covering link was dropped", flush=True)
    kept = LR.report(N, tree, w, E, out)
    LR.sample_sheet(N, tree, w, kept, a.sample, f"Sample of author links after refining and reducing ({os.path.basename(a.map)}"
                    + (f", test on {a.limit} links" if a.limit else "") + ")", 40,
                    extra={q: note.get(q, "kept as the author linked it") for q in kept})
    if not a.limit:
        LR.write_map(G, N, tree, w, E, out, support, a.out, "scripts/phase3/refine_links.py, 2026-12-23")
    print(f"done; spent ${spent():.2f}", flush=True)


if __name__ == "__main__":
    main()
