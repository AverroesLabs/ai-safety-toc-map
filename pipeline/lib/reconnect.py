"""Re-connect suspicious steps to better parents, after place3 (2026-12-13).

place3 routes each step only against the hand-built nodes, so a step that is really a specific case of another author's
step ends up beside it, under the same hand-built node. This pass looks for such steps and moves them.

Usage: .venv/bin/python scripts/phase3/reconnect.py --set p3j [--rounds 3] [--workers 16]
Reads site/<set>-tax/data/toc-graph.json (place3's map). Writes data/graphs/<set>/reconnect/{moves.csv,flags.csv} and
site/<set>-rc-tax/data/toc-graph.json (the map with the moves applied).

1. Flag. Only steps whose parent is a hand-built or group node (a step under its own author's next step follows the
   author's link and is left alone). A step is flagged if
   - crowd: its parent has more than --crowd children;
   - sibling: a sibling from another theory of change is worded alike (cosine >= --sib);
   - neighbours: most of its nearest steps elsewhere (cosine >= 0.6) hang under one other node;
   - support: a direct step (not enabling) hangs in a Support area.
2. Judge. Candidates are the nearest other authors' steps and the group or hand-built nodes they hang under (not the
   step's own subtree, its parent, or anything broader on the parent's route). One call with the rel2 relation
   definitions (the best of six designs on 60 hand-labelled link decisions) picks the best candidate and its relation.
3. Move only if the relation is leads_to or way_of and the judge says the candidate is more specific than the current
   parent (--spec adds a head-to-head check against the old parent; off by default, see trial-lessons). Guards: no cycles; at most --chain steps in a row under a non-step node; a move to another top branch needs
   a second check (VER); a direct step never moves into a Support area. The old parent edge was added by the placer (a route or group link), so it is replaced; the
   authors' own links stay in the map's original_edges and in the raw data.
4. Repeat up to --rounds times (cached calls cost nothing on a second pass).
"""
import argparse, collections, csv, hashlib, json, os, sqlite3, sys, threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.dirname(__file__))
from embed import embed  # noqa: E402
from merge import call, load_env  # noqa: E402
from test_refine_variants import REL2, VER, VER_S  # noqa: E402

DEFS = REL2[REL2.index("Relations of STEP"):REL2.index("\n\nGive the ONE")].replace("a child", "a candidate").replace("the child", "the candidate").replace("The child", "The candidate")
TEST = REL2[REL2.index("Test before answering"):].replace("CHILD", "CANDIDATE")
RECON = f"""A map of AI safety work has nodes linked by "leads to": each node's parent is a node it leads to or is one specific way of achieving. STEP, from an author's theory of change, now hangs under PARENT. Below are numbered candidate nodes elsewhere in the map, each with its route up the map. Decide whether one of them is a better, more specific parent for STEP.

{DEFS}

Give the ONE candidate that fits STEP best and its relation, and say whether that candidate is more specific than PARENT about what STEP achieves (a narrower method, case or result that STEP serves). STEP moves under the candidate only if the relation is leads_to or way_of and it is more specific than PARENT. Give candidate 0 and relation none if no candidate is a better parent than PARENT.

{TEST}"""
SPEC = """A map of AI safety work has nodes linked by "leads to": each node's parent is a node it leads to or is one specific way of achieving. STEP, from an author's theory of change, could hang under either of two nodes. Which is the more specific and accurate home for STEP: the one that names more precisely the method, area or result STEP is part of or brings about? A vague or general statement ("AI governance is effective", "Developers improve AI systems", "Governments pass sensible laws") is less specific than a named method, area or result, even when it sounds close to STEP's words. Answer 1 or 2, or 0 if they are equally specific or neither is a better home for STEP."""
SPEC_S = {"type": "object", "additionalProperties": False, "required": ["why", "better"], "properties": {
    "why": {"type": "string"}, "better": {"type": "integer"}}}
RECON_S = {"type": "object", "additionalProperties": False, "required": ["why", "candidate", "relation", "more_specific"], "properties": {
    "why": {"type": "string"}, "candidate": {"type": "integer"},
    "relation": {"type": "string", "enum": ["leads_to", "way_of", "same", "alternative", "narrower", "upstream", "unrelated", "none"]},
    "more_specific": {"type": "boolean"}}}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--set", required=True); ap.add_argument("--judge", default="gpt-6.1-terra")
    ap.add_argument("--rounds", type=int, default=3); ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--crowd", type=int, default=10); ap.add_argument("--sib", type=float, default=0.70)
    ap.add_argument("--chain", type=int, default=3, help="most steps in a row below a hand-built or group node")
    ap.add_argument("--k", type=int, default=10, help="candidates per step"); ap.add_argument("--cache", default=None)
    ap.add_argument("--spec", action="store_true", help="also run the head-to-head check (off: it cost more good moves than bad on p3h)")
    a = ap.parse_args()
    load_env()
    from openai import OpenAI
    client = OpenAI()
    m = json.load(open(os.path.join(ROOT, "site", f"{a.set}-tax", "data", "toc-graph.json")))
    N = {n["id"]: n for n in m["nodes"]}
    label = {k: n["label"] for k, n in N.items()}
    parent, pedge = {}, {}
    for e in m["edges"]:
        if not e.get("support") and e["source"] not in parent:
            parent[e["source"]] = e["target"]; pedge[e["source"]] = e
    out_links = collections.defaultdict(list)
    for e in m["original_edges"]:
        out_links[e["source"]].append(e["target"])
    is_step = {k: not n["taxonomy"] and not n["grouping"] for k, n in N.items()}
    steps = sorted(k for k in N if is_step[k])
    tocs_of = {k: {s["id"] for s in N[k]["sources"]} or {k.split("#")[0]} for k in steps}

    # judge cache (SQLite, as in place3)
    cp = os.path.join(ROOT, a.cache or os.path.join("data", "cache", f"reconnect-{a.set}.sqlite"))
    db = sqlite3.connect(cp, check_same_thread=False); db.execute("create table if not exists c (k text primary key, v text)")
    lock = threading.Lock(); calls = collections.Counter(); toks = collections.Counter()
    def c(inst, user, schema, name):
        key = hashlib.sha1(f"{a.judge}\0{inst}\0{user}".encode()).hexdigest()
        with lock:
            row = db.execute("select v from c where k = ?", (key,)).fetchone()
        if row:
            return json.loads(row[0])
        r, u = call(client, a.judge, inst, user, schema, name)
        with lock:
            db.execute("insert or replace into c values (?, ?)", (key, json.dumps(r))); db.commit()
            calls[name] += 1; toks["in"] += u[0]; toks["out"] += u[1]
        return r

    V = dict(zip(steps, np.asarray(embed([label[s] for s in steps]), dtype=np.float32)))
    X = np.stack([V[s] for s in steps]) if steps else np.zeros((0, 1536), dtype=np.float32)
    # nearest steps from other theories of change, in chunks (400,000 steps at full scale)
    near = {}
    for i in range(0, len(steps), 512):
        sims = X[i:i + 512] @ X.T
        for r, row in enumerate(sims):
            s = steps[i + r]
            top = np.argpartition(-row, min(40, len(row) - 1))[:40]
            near[s] = [(steps[j], float(row[j])) for j in sorted(top, key=lambda j: -row[j])
                       if steps[j] != s and not (tocs_of[steps[j]] & tocs_of[s]) and row[j] >= 0.55][:2 * a.k]

    def up(x):
        o, seen = [], {x}
        while parent.get(x) and parent[x] not in seen:
            x = parent[x]; o.append(x); seen.add(x)
        return o
    def branch(x):
        p = [x] + up(x)
        return p[-3] if len(p) >= 3 else p[-1]
    def in_sup(x):
        return any(label[y].startswith("Support") for y in [x] + up(x) if not is_step.get(y))
    def chain(x):   # steps in a row from x up to the first non-step
        n = 0
        while x and is_step.get(x):
            n += 1; x = parent.get(x)
        return n
    def kids_of():
        k = collections.defaultdict(list)
        for c_, p_ in parent.items():
            k[p_].append(c_)
        return k
    def below(x, kids):   # longest run of steps under x
        return max([1 + below(y, kids) for y in kids[x] if is_step.get(y)] or [0])
    def subtree(x, kids):
        o, st = set(), [x]
        while st:
            y = st.pop()
            if y not in o:
                o.add(y); st += kids[y]
        return o
    def show(x):
        return f"{label[x]}  [-> {' -> '.join(label[p][:40] for p in up(x)[:3]) or '(top)'}]"
    def ctx(s):
        q = next((z["quote"] for z in N[s]["sources"] if z.get("quote")), "")
        outs = "; ".join(label[y] for y in out_links[s][:3] if y in label)
        return f"STEP: {label[s]}\nAuthor's words: {q[:240]}" + (f"\nAuthor's steps it leads to: {outs}" if outs else "")

    mv_log, flag_log, moved = [], [], set()
    for rnd in range(1, a.rounds + 1):
        kids = kids_of()
        flags = {}
        for s in steps:
            p = parent.get(s)
            if s in moved or not p or is_step.get(p):
                continue
            f = []
            if len(kids[p]) > a.crowd:
                f.append("crowd")
            sib = [y for y in kids[p] if y != s and is_step.get(y) and not (tocs_of[y] & tocs_of[s]) and float(V[y] @ V[s]) >= a.sib]
            if sib:
                f.append("sibling")
            nb = [parent.get(y) for y, sim in near[s][:5] if sim >= 0.6]
            top_p = collections.Counter(x for x in nb if x and x != p and x not in up(p)).most_common(1)
            if top_p and top_p[0][1] >= 3:
                f.append("neighbours")
            if N[s].get("role") == "direct" and in_sup(p):
                f.append("support")
            if f:
                flags[s] = f
        def cands(s):
            p = parent[s]; bad = subtree(s, kids) | {p} | set(up(p))
            o = []
            for y, _ in near[s]:
                for z in (y, parent.get(y)):
                    if z and z not in bad and z not in o and N[z]["label"] and (is_step.get(z) or N[z]["grouping"] or N[z]["taxonomy"]):
                        o.append(z)
            for y in kids[p]:   # siblings worded alike are candidates too
                if y != s and is_step.get(y) and y not in o and y not in bad and float(V[y] @ V[s]) >= a.sib:
                    o.append(y)
            return o[:a.k]
        todo = [(s, cands(s)) for s in sorted(flags)]
        todo = [(s, cs) for s, cs in todo if cs]
        def judge(item):
            s, cs = item
            u = ctx(s) + f"\n\nPARENT: {show(parent[s])}\nCANDIDATES:\n" + "\n".join(f"{i + 1}. {show(x)}" for i, x in enumerate(cs))
            r = c(RECON, u, RECON_S, "recon")
            if r["relation"] not in ("leads_to", "way_of") or not r["more_specific"] or not 1 <= r["candidate"] <= len(cs):
                return s, None, r, None, cs
            t = cs[r["candidate"] - 1]
            if N[s].get("role") == "direct" and in_sup(t) and not in_sup(parent[s]):   # p3j: a cross-branch check let these through
                return s, None, r, "direct step into Support", cs
            # --spec (off): a head-to-head check against the old parent, aimed at moves to a vaguer step (6 of 40 in p3h).
            # On p3h it blocked 13 of 30 good moves and only 3 of 6 bad ones, so it stays off
            two = [parent[s], t] if int(hashlib.sha1(s.encode()).hexdigest(), 16) % 2 else [t, parent[s]]
            sp = {"better": 1 + two.index(t)} if not a.spec else c(SPEC, ctx(s) + "\n\n" + "\n".join(f"{i + 1}. {show(x)}" for i, x in enumerate(two)), SPEC_S, "spec")
            if not 1 <= sp["better"] <= 2 or two[sp["better"] - 1] != t:
                return s, None, r, "head-to-head kept the parent", cs
            if branch(t) != branch(parent[s]):
                v = c(VER, f"STEP: {label[s]}\nTARGET: {label[parent[s]]}\nCHILD: {label[t]}", VER_S, "ver")
                if not v["accept"]:
                    return s, None, r, "cross-branch move rejected", cs
            return s, t, r, None, cs
        with ThreadPoolExecutor(a.workers) as ex:
            res = list(ex.map(judge, todo))
        n_mv = 0
        for s, t, r, note, cs in res:
            pick = cs[r["candidate"] - 1] if 1 <= r["candidate"] <= len(cs) else None
            row = {"round": rnd, "step": s, "label": label[s], "flags": " ".join(flags[s]), "from": label[parent[s]],
                   "to": label[pick] if pick else "", "relation": r["relation"],
                   "more_specific": r["more_specific"], "why": r["why"], "moved": False, "note": note or ""}
            if t:
                kids = kids_of()
                if t in subtree(s, kids):
                    row["note"] = "would make a loop"
                elif chain(t) + 1 + below(s, kids) > a.chain:
                    row["note"] = f"chain cap {a.chain}"
                else:
                    row["moved"] = True; row["cross_branch"] = branch(t) != branch(parent[s])
                    parent[s] = t; moved.add(s); n_mv += 1
                row["to"] = label[t]
            mv_log.append(row)
        flag_log.append({"round": rnd, "flagged": len(flags), "judged": len(todo), "moved": n_mv,
                         **{k: sum(1 for f in flags.values() if k in f) for k in ("crowd", "sibling", "neighbours", "support")}})
        print(f"round {rnd}: flagged {len(flags)} ({dict(collections.Counter(x for f in flags.values() for x in f))}), "
              f"judged {len(todo)}, moved {n_mv}", flush=True)
        if not n_mv:
            break

    outd = os.path.join(ROOT, "data", "graphs", a.set, "reconnect"); os.makedirs(outd, exist_ok=True)
    cols = ["round", "step", "label", "flags", "from", "to", "relation", "more_specific", "moved", "cross_branch", "note", "why"]
    with open(os.path.join(outd, "moves.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore"); w.writeheader(); w.writerows(mv_log)
    with open(os.path.join(outd, "flags.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(flag_log[0]) if flag_log else ["round"]); w.writeheader(); w.writerows(flag_log)
    # the map with the moves applied: a moved step's placer-added parent edge is replaced
    edges = []
    for e in m["edges"]:
        if not e.get("support") and e["source"] in moved and pedge.get(e["source"]) is e:
            e = dict(e, id=f"{e['source']}__{parent[e['source']]}", target=parent[e["source"]], reconnected=True)
        edges.append(e)
    site = os.path.join(ROOT, "site", f"{a.set}-rc-tax", "data"); os.makedirs(site, exist_ok=True)
    json.dump(dict(m, set=f"{a.set}-rc-tax", edges=edges), open(os.path.join(site, "toc-graph.json"), "w"), ensure_ascii=False)
    kids = kids_of()
    wide = sorted(((len([k for k in kids[x] if is_step.get(k) or N[k]["grouping"]]), label[x][:45]) for x in N), reverse=True)[:5]
    print(f"moved {len(moved)} of {len(steps)} steps; steps under another step {sum(1 for s in steps if is_step.get(parent.get(s)))}")
    print("widest:", wide)
    print(f"judge calls {dict(calls)}; tokens in {toks['in']}, out {toks['out']}; about ${toks['in'] / 1e6 + toks['out'] / 1e6 * 5:.2f} at standard prices")


if __name__ == "__main__":
    main()
