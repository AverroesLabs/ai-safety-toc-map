"""Last fixes before the map is published (laptop session, 2026-12-22; Jason left the judgment to Claude: "Please fix
any issues in the graph before we publish").

1. Hold out odd steps near the top. Dissolving the "Other steps toward" wrappers left small, often odd steps directly
   under hand-built nodes, where a reader sees them first ("Benevolent aliens arrive in time to save humanity" under Loss
   of control). For every model-placed step directly under a hand-built node of depth 1-3, two judges (terra, then sol)
   decide whether it is a real step. Where both say "hold", it leaves the tree for the map's "held" list, as fiction and
   April Fools' steps already do (group_move.hold_steps: its children move up to its parent).
2. Steps many authors state, hanging under one author's step. A step stated by --min-tocs or more theories of change
   whose tree parent is a step from a single source often sits in that author's chain ("Independent evaluators review
   capable models", 6 ToCs, under one organisation's call to strengthen the Paris Call). Two judges choose, among the
   parent and the nodes above it up to and including the nearest hand-built node, the most specific one the step belongs
   under. Where both pick the same node above the parent, the step moves there with everything below it; its link to the
   old parent stays as a second edge (kept_link), so no author link is lost. Moves only go up the step's own route.
3. Links missing from the hand-built layer (LINKS below), added as "also leads to" edges.

Usage (on the pod):
  python release_fixes.py --map IN.json --judge-dir data/graphs/<set>/release [--budget 40]
  python release_fixes.py --map IN.json --apply data/graphs/<set>/release --out OUT.json
The judge step writes hold.csv and moveup.csv there; apply reads them. Cache data/cache/release-fixes.sqlite.
"""
import argparse, collections, csv, hashlib, json, os, sqlite3, sys, threading
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.dirname(__file__))

# (source label starts with, target label starts with): hand-built links the placement tests found missing
LINKS = [("Chip verification:", "Export controls:")]

HOLD = """A map of AI safety theories of change places each STEP an author wrote under an AREA. The STEP below sits
directly under its AREA, near the top of the map, where every reader sees it. Should it stay in the map?
- "keep": a real change in the world that the author works toward or expects to help, stated clearly enough to read on
  its own, even if broad or speculative ("Labs share safety research", "AI development slows").
- "hold": it should not stand in the map as a step: fiction, a thought experiment or a joke; a far-fetched event no one
  can work toward ("Benevolent aliens arrive in time to save humanity"); a harm, a risk or a neutral fact rather than
  something wanted ("The AGI accumulates power", "Powerful AI is developed"); or a fragment that means nothing without
  its source ("Fellows integrate their three ongoing projects").
When unsure, answer "keep"."""
HOLD_S = {"type": "object", "additionalProperties": False, "required": ["why", "verdict"], "properties": {
    "why": {"type": "string", "description": "one sentence"}, "verdict": {"type": "string", "enum": ["keep", "hold"]}}}
UP = """A map of AI safety work is a tree: each STEP sits under the node it leads to or is part of. The STEP below is
stated by several authors, but it sits under a step from a single author (NODE 1), possibly only because that author
wrote the two in sequence. The NODES are the step's current parent (1) and the nodes above it, ending at a node written
by hand. Which numbered NODE should the STEP sit under?
- Pick the most specific node that the STEP is part of, an instance of, or directly works toward, as most of its authors
  would see it.
- Keep 1 if the STEP fits under it for most authors, not only for the one who wrote node 1."""
UP_S = {"type": "object", "additionalProperties": False, "required": ["why", "pick"], "properties": {
    "why": {"type": "string", "description": "one sentence"}, "pick": {"type": "integer"}}}


def load(path):
    g = json.load(open(path))
    N = {n["id"]: n for n in g["nodes"]}
    par, tree_e = {}, {}
    for e in g["edges"]:
        if not e.get("support") and e["source"] not in par and e["source"] in N and e["target"] in N:
            par[e["source"]] = e["target"]; tree_e[e["source"]] = e
    kids = collections.defaultdict(list)
    for c, p in par.items():
        kids[p].append(c)
    return g, N, par, tree_e, kids


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--map", required=True)
    ap.add_argument("--judge-dir"); ap.add_argument("--apply"); ap.add_argument("--out")
    ap.add_argument("--min-tocs", type=int, default=3); ap.add_argument("--hold-depth", type=int, default=3)
    ap.add_argument("--judge", default="gpt-6.1-terra"); ap.add_argument("--strong", default="gpt-6.2-sol")
    ap.add_argument("--budget", type=float, default=40.0); ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    g, N, par, tree_e, kids = load(a.map)
    hb = lambda k: bool(N[k].get("taxonomy")); grp = lambda k: bool(N[k].get("grouping"))
    step = lambda k: not hb(k) and not grp(k)
    ntoc = lambda k: len(N[k].get("tocs") or []) or N[k].get("n_tocs", 0)
    root = next(k for k, n in N.items() if hb(k) and n["label"].startswith("AI goes well"))
    depth, order = {root: 0}, [root]
    for x in order:
        for c in kids[x]:
            if hb(c) and c not in depth:
                depth[c] = depth[x] + 1; order.append(c)
    def up(x):
        o, seen = [], {x}
        while x in par and par[x] not in seen:
            x = par[x]; o.append(x); seen.add(x)
        return o
    quote = lambda k: next((s.get("quote", "") for s in N[k].get("sources", []) if s.get("quote")), "")[:300]
    holds = [k for H in order if 1 <= depth[H] <= a.hold_depth for k in kids[H] if step(k)]
    ups = []
    for k in N:
        p = par.get(k)
        if step(k) and p and step(p) and ntoc(k) >= a.min_tocs and ntoc(p) <= 1:
            chain = [p]
            for y in up(p):
                chain.append(y)
                if hb(y):
                    break
            if len(chain) > 1:
                ups.append((k, chain[:10]))
    print(f"{len(holds)} steps directly under hand-built nodes of depth 1-{a.hold_depth}; {len(ups)} steps with "
          f"{a.min_tocs}+ ToCs under a single-source step")

    if a.judge_dir:
        from merge import call, load_env
        from openai import OpenAI
        load_env(); client = OpenAI(); os.makedirs(a.judge_dir, exist_ok=True)
        cdb = sqlite3.connect(os.path.join(ROOT, "data", "cache", "release-fixes.sqlite"), check_same_thread=False)
        cdb.execute("create table if not exists c (k text primary key, v text)")
        lock = threading.Lock(); spend = collections.Counter()
        def judge(model, P, S, name, user):
            key = hashlib.sha1(f"{model}\0{P}\0{user}".encode()).hexdigest()
            with lock:
                row = cdb.execute("select v from c where k = ?", (key,)).fetchone()
            if row:
                return json.loads(row[0])
            with lock:
                if spend["usd"] > a.budget:
                    raise SystemExit(f"stopping: passed --budget ${a.budget}")
            r, u = call(client, model, P, user, S, name)
            w = 1.0 if "terra" in model else 5.0
            with lock:
                cdb.execute("insert or replace into c values (?, ?)", (key, json.dumps(r)))
                spend["usd"] += (u[0] / 1e6 + u[1] / 1e6 * 5) * w; spend["calls"] += 1
            return r
        def one_hold(k):
            H = par[k]; sub = sorted(kids[k], key=lambda c: -len(kids[c]))[:3]
            u = (f"AREA: {N[H]['label']}\n\nSTEP: {N[k]['label']}\n   author's words: {quote(k)}"
                 + (f"\n   steps beneath it: " + "; ".join(N[c]['label'] for c in sub) if sub else ""))
            t = judge(a.judge, HOLD, HOLD_S, "verdict", u); s = judge(a.strong, HOLD, HOLD_S, "verdict", u)
            both = t["verdict"] == s["verdict"] == "hold"
            return {"id": k, "label": N[k]["label"], "area": N[H]["label"], "terra": t["verdict"], "sol": s["verdict"],
                    "hold": "yes" if both else "", "reason": ("held before release: " + s["why"][:200]) if both else ""}
        def one_up(it):
            k, chain = it
            others = [s_.get("quote", "")[:160] for s_ in N[k].get("sources", [])[1:3] if s_.get("quote")]
            u = (f"STEP: {N[k]['label']}  (stated by {ntoc(k)} theories of change)\n   one author's words: {quote(k)}"
                 + "".join(f"\n   another author's words: {q}" for q in others)
                 + "\n\nNODES:\n" + "\n".join(f"{j + 1}. {N[c]['label']}" + ("  (written by hand)" if hb(c) else
                                                  "  (a group of steps)" if grp(c) else f"  (a step from {ntoc(c) or 1} source)")
                                              for j, c in enumerate(chain)))
            t = judge(a.judge, UP, UP_S, "pick", u); s = judge(a.strong, UP, UP_S, "pick", u)
            pk = lambda p: chain[p - 1] if 1 <= p <= len(chain) else ""
            tt, ss = pk(t["pick"]), pk(s["pick"])
            tgt = tt if tt and tt == ss and tt != chain[0] else ""
            return {"id": k, "label": N[k]["label"], "n_tocs": ntoc(k), "parent": N[chain[0]]["label"],
                    "terra": N[tt]["label"] if tt else t["pick"], "sol": N[ss]["label"] if ss else s["pick"],
                    "target": tgt, "target_label": N[tgt]["label"] if tgt else "", "why": s["why"][:300]}
        with ThreadPoolExecutor(a.workers) as ex:
            hold_rows = list(ex.map(one_hold, holds))
            up_rows = list(ex.map(one_up, ups))
        cdb.commit()
        for name, rows in (("hold.csv", hold_rows), ("moveup.csv", up_rows)):
            with open(os.path.join(a.judge_dir, name), "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
        print(f"hold: {sum(1 for r in hold_rows if r['hold'])} of {len(hold_rows)}; move up: "
              f"{sum(1 for r in up_rows if r['target'])} of {len(up_rows)}; new calls {spend['calls']}, about ${spend['usd']:.2f}")

    if a.apply:
        import group_move
        moves = [r for r in csv.DictReader(open(os.path.join(a.apply, "moveup.csv"))) if r["target"]]
        nm = 0
        for r in moves:
            k, t = r["id"], r["target"]
            if k not in N or t not in N or k in up(t) or t not in up(k):
                continue
            e = tree_e[k]; old = dict(e); old["kept_link"] = True
            kids[par[k]].remove(k); e["target"] = t; e["id"] = f"{k}__{t}"; e["added"] = True
            par[k] = t; kids[t].append(k); g["edges"].append(old); nm += 1
        print(f"moved up {nm} of {len(moves)} steps; the author link to the old parent kept as a second edge")
        group_move.hold_steps(g, N, par, [os.path.join(a.apply, "hold.csv")])
        have = {(e["source"], e["target"]) for e in g["edges"]}
        for s_, t_ in LINKS:
            S = [k for k, n in N.items() if n.get("taxonomy") and n["label"].startswith(s_)]
            T = [k for k, n in N.items() if n.get("taxonomy") and n["label"].startswith(t_)]
            if len(S) == 1 and len(T) == 1 and (S[0], T[0]) not in have:
                g["edges"].append({"id": f"{S[0]}__{T[0]}", "source": S[0], "target": T[0], "added": True,
                                   "n_tocs": 0, "n_voices": 0})
                print(f"added link: {N[S[0]]['label'][:60]} -> {N[T[0]]['label'][:60]}")
            else:
                print(f"link not added ({s_} -> {t_}): {len(S)} and {len(T)} matches, or it exists")
        json.dump(g, open(a.out, "w"))
        print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
