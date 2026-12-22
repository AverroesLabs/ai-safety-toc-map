"""Gate 2, wide nodes (Jason, 2026-12-18): can the children of the widest nodes be placed under each other, or grouped
along a shared dimension that tells them apart?

Usage (on the pod): python3 scripts/phase3/wide_nodes.py --set full [--top 20] [--min 60] [--pairs 5]
Reads site/<set>-tax/data/toc-graph.json. Writes data/graphs/<set>/gate2/wide_nodes.md and wide_nodes.json. A test only:
it changes nothing in the map.

For each of the widest nodes (most direct children; at least --min):
 1 nesting   each child against its --pairs most similar siblings (embeddings); a judge says whether one sits under the
             other (it leads to the other, or is one specific way of achieving it). Each child takes its best accepted
             parent among siblings, skipping any that would make a loop. Reports how many children would move down.
 2 dimension one call to a stronger judge with every child: the single dimension that best divides them into 3-8
             families that differ along it (who acts, which mechanism, which stage, ...), each child assigned to one family
             or none. Reports family sizes and how many children it covers.
 Width after both: children left directly under the node once nested children move down and families become nodes.
"""
import argparse, collections, hashlib, json, os, sqlite3, sys, threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.dirname(__file__))
from embed import embed  # noqa: E402
from merge import call, load_env  # noqa: E402

NEST = """A map of AI safety work places steps under the node they serve. Two steps sit side by side under the same node.
Should one of them sit under the other instead? A sits under B when A leads to B (A brings B about or makes it more
likely) or A is one specific way of achieving B. Answer "neither" if they are parallel pieces of work or only loosely
related, and also if the one that would become the parent is vague or only restates the NODE (a parent must be a
concrete step in its own right). Otherwise answer "a_under_b" or "b_under_a"."""
NEST_S = {"type": "object", "additionalProperties": False, "required": ["why", "answer"], "properties": {
    "why": {"type": "string"}, "answer": {"type": "string", "enum": ["a_under_b", "b_under_a", "neither"]}}}
DIM = """A map of AI safety work has a node with too many direct children to read. Find the single dimension that best
divides these children into 3 to 8 families that differ along it: for example who acts (labs, governments, researchers),
which mechanism or method, which stage of development or deployment, which risk pathway. The families must be distinct
from each other, each must be a recognisable kind of work, and none may just restate the node. Give each family a short
plain name (no invented jargon). Assign every child by its number to one family, or to none if it fits none. Also name
one other dimension you considered."""
DIM_S = {"type": "object", "additionalProperties": False, "required": ["dimension", "other_dimension", "families"],
         "properties": {"dimension": {"type": "string"}, "other_dimension": {"type": "string"},
                        "families": {"type": "array", "items": {"type": "object", "additionalProperties": False,
                                     "required": ["name", "members"], "properties": {
                                         "name": {"type": "string"},
                                         "members": {"type": "array", "items": {"type": "integer"}}}}}}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", required=True); ap.add_argument("--top", type=int, default=20)
    ap.add_argument("--min", type=int, default=60); ap.add_argument("--pairs", type=int, default=5)
    ap.add_argument("--judge", default="gpt-6.1-terra"); ap.add_argument("--dim-judge", default="gpt-6.2-sol")
    ap.add_argument("--workers", type=int, default=24)
    a = ap.parse_args()
    load_env()
    from openai import OpenAI
    client = OpenAI()
    g = json.load(open(os.path.join(ROOT, "site", f"{a.set}-tax", "data", "toc-graph.json")))
    N = {n["id"]: n for n in g["nodes"]}
    par = {}
    for e in g["edges"]:
        if not e.get("support") and e["source"] not in par and e["source"] in N and e["target"] in N:
            par[e["source"]] = e["target"]
    kids = collections.defaultdict(list)
    for c, p in par.items():
        kids[p].append(c)
    del g
    wide = sorted((k for k in kids if len(kids[k]) >= a.min), key=lambda k: -len(kids[k]))[:a.top]
    out_dir = os.path.join(ROOT, "data", "graphs", a.set, "gate2"); os.makedirs(out_dir, exist_ok=True)
    cdb = sqlite3.connect(os.path.join(ROOT, "data", "cache", f"wide-nodes-{a.set}.sqlite"), check_same_thread=False)
    cdb.execute("create table if not exists c (k text primary key, v text)")
    lock = threading.Lock()
    spend = collections.Counter()

    def judge(model, inst, user, schema, name):
        key = hashlib.sha1(f"{model}\0{inst}\0{user}".encode()).hexdigest()
        with lock:
            row = cdb.execute("select v from c where k = ?", (key,)).fetchone()
        if row:
            return json.loads(row[0])
        r, u = call(client, model, inst, user, schema, name)
        with lock:
            cdb.execute("insert or replace into c values (?, ?)", (key, json.dumps(r))); cdb.commit()
            spend["in"] += u[0]; spend["out"] += u[1]
        return r

    lab = lambda k: N[k]["label"]
    report, summary = [], []
    for w in wide:
        ch = kids[w]
        V = np.asarray(embed([lab(k) for k in ch]), dtype=np.float32)
        V /= np.linalg.norm(V, axis=1, keepdims=True) + 1e-9
        S = V @ V.T
        np.fill_diagonal(S, -1)
        pairs = set()
        for i in range(len(ch)):
            for j in np.argsort(-S[i])[:a.pairs]:
                pairs.add((min(i, int(j)), max(i, int(j))))
        pairs = sorted(pairs)
        def one(pr):
            i, j = pr
            u = f"NODE: {lab(w)}\n\nA: {lab(ch[i])}\nB: {lab(ch[j])}"
            return pr, judge(a.judge, NEST, u, NEST_S, "nest")
        with ThreadPoolExecutor(a.workers) as ex:
            res = list(ex.map(one, pairs))
        # each child takes its most similar accepted parent among its siblings, skipping loops
        cand = collections.defaultdict(list)
        for (i, j), r in res:
            if r["answer"] == "a_under_b":
                cand[i].append((float(S[i, j]), j, r["why"]))
            elif r["answer"] == "b_under_a":
                cand[j].append((float(S[i, j]), i, r["why"]))
        # one level only (2026-12-18, p3w test: chains A under B under C folded a node of 31 into one): a child moves
        # under a sibling that stays directly under the node, and a sibling that has taken children does not move
        up, has_kid = {}, set()
        for i in sorted(cand, key=lambda i: -max(c[0] for c in cand[i])):
            if i in has_kid:
                continue
            for sim, j, why in sorted(cand[i], reverse=True):
                if j not in up and j != i:
                    up[i] = j; has_kid.add(j); break
        # the dimension test, on every child at once
        listing = "\n".join(f"{n + 1}. {lab(k)}" for n, k in enumerate(ch))
        dim = judge(a.dim_judge, DIM, f"NODE: {lab(w)}\n\nCHILDREN ({len(ch)}):\n{listing}", DIM_S, "dimension")
        fam_of = {}
        for fi, fam in enumerate(dim["families"]):
            for m in fam["members"]:
                if 1 <= m <= len(ch) and (m - 1) not in fam_of:
                    fam_of[m - 1] = fi
        covered = len(fam_of)
        # width after both: nested children leave; the rest sit in a family (one node per family) or stay direct
        top_level = [i for i in range(len(ch)) if i not in up]
        direct_after = len({fam_of[i] for i in top_level if i in fam_of}) + sum(1 for i in top_level if i not in fam_of)
        summary.append(dict(node=lab(w), width=len(ch), pairs=len(pairs), nested=len(up), dimension=dim["dimension"],
                            other=dim["other_dimension"], families=[(f["name"], sum(1 for v in fam_of.values() if v == fi))
                                                                   for fi, f in enumerate(dim["families"])],
                            covered=covered, width_after_nesting=len(top_level), width_after_both=direct_after))
        r_ = [f"## {lab(w)}", "",
              f"- {len(ch)} direct children; {len(pairs)} sibling pairs judged; **{len(up)} children could sit under a sibling** "
              f"(width {len(ch)} -> {len(top_level)}).",
              f"- **Dimension:** {dim['dimension']} (also considered: {dim['other_dimension']}); {covered} of {len(ch)} children "
              f"assigned to {len(dim['families'])} families.",
              f"- **Width after both:** {direct_after}.", "", "Families:", ""]
        for fi, fam in enumerate(dim["families"]):
            mem = [i for i, v in fam_of.items() if v == fi]
            ex_ = "; ".join(lab(ch[i])[:80] for i in mem[:4])
            r_.append(f"- **{fam['name']}** ({len(mem)}): {ex_}")
        r_ += ["", "Nesting examples (child -> new parent):", ""]
        for i, j in list(up.items())[:8]:
            why = next(c[2] for c in cand[i] if c[1] == j)
            r_.append(f"- {lab(ch[i])[:90]}  ->  {lab(ch[j])[:90]}  ({why[:120]})")
        report.append("\n".join(r_) + "\n")
        print(f"{lab(w)[:60]}: width {len(ch)}, nested {len(up)}, families {len(dim['families'])} covering {covered}, "
              f"width after both {direct_after}", flush=True)
    cost = spend["in"] / 1e6 * 1.0 + spend["out"] / 1e6 * 5.0
    head = ["# Gate 2: the widest nodes", "",
            f"{len(wide)} nodes with at least {a.min} direct children. For each: could children sit under a sibling "
            f"(nesting, judge {a.judge} on each child's {a.pairs} most similar siblings), and does one dimension divide "
            f"them into families (judge {a.dim_judge})? A test only; the map is unchanged. New calls about ${cost:.2f} "
            "(terra prices).", "",
            "| Node | Width | Could nest | Families (covering) | Width after both |", "|---|---|---|---|---|"]
    for s_ in summary:
        head.append(f"| {s_['node'][:60]} | {s_['width']} | {s_['nested']} | {len(s_['families'])} ({s_['covered']}) | "
                    f"{s_['width_after_both']} |")
    open(os.path.join(out_dir, "wide_nodes.md"), "w").write("\n".join(head) + "\n\n" + "\n".join(report))
    json.dump(summary, open(os.path.join(out_dir, "wide_nodes.json"), "w"), indent=1)
    print(f"wrote {out_dir}/wide_nodes.md; about ${cost:.2f}", flush=True)


if __name__ == "__main__":
    main()
