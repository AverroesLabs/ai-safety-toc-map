"""Rebuild every node's full list of theories of change (laptop session, 2026-12-23).

Placement (place3.py) kept at most 12 sources per node (srcs[x][:12]) while counting all of them in n_tocs, and three
later passes (broad_group.py --merge-vague, rehome.py, replace_leftovers.py) then recounted n_tocs from that cut list.
So at 512 nodes the map lost about 70,000 of its theory-of-change links, mostly at broad hand-built nodes into which
placement merged restatements ("Control" kept 14 of about 4,200), and every "passes through" count built on them was low.

A node's members are rebuilt from wordings: every theory of change with an extracted step worded as the node, as one of
the wordings merged into it (its merged_steps, which later passes appended to without a cap), or as a wording that
placement merged into it (data/graphs/full/placed3/merges.csv, following chains: a step merged into a step that was
merged into a hand-built node belongs to the hand-built node), plus the ids of its kept sources. Placement joined every
step with an identical wording into one node before merging, so a wording stands for all its authors.

Usage: python rebuild_members.py MAP.json.gz OUT.json.gz [--graphs data/graphs/full/gpt-6.1-terra-ctx]
Writes OUT with node["tocs"] (every member, sorted) and n_tocs = len(tocs), and prints a check against the stored
counts of the nodes no later pass recounted.
"""
import argparse, collections, csv, gzip, json, os

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
csv.field_size_limit(10**9)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("map"); ap.add_argument("out")
    ap.add_argument("--graphs", default=os.path.join(ROOT, "data", "graphs", "full", "gpt-6.1-terra-ctx"))
    ap.add_argument("--merges", default=os.path.join(ROOT, "data", "graphs", "full", "placed3", "merges.csv"))
    a = ap.parse_args()
    norm = lambda l: " ".join((l or "").split()).lower()
    bylab = collections.defaultdict(set)                    # wording -> theories of change with a step worded so
    for fn in os.listdir(a.graphs):
        if not fn.endswith(".json") or fn == "endpoint_levels.json":
            continue
        g = json.load(open(os.path.join(a.graphs, fn)))
        for n in g["nodes"]:
            bylab[norm(n["label"])].add(g["toc_id"])
    G = json.load(gzip.open(a.map, "rt") if a.map.endswith(".gz") else open(a.map))
    N = G["nodes"]
    at = {}                                                 # wording -> the node that holds it now
    for n in N:
        if n.get("grouping"):
            continue
        for l in [n["label"], n.get("label_original")] + list(n.get("merged_steps", [])):
            if l:
                at.setdefault(norm(l), n["id"])
    for n in N:                                             # a node's own label wins over a merged wording elsewhere
        if not n.get("grouping"):
            at[norm(n["label"])] = n["id"]
    rows = list(csv.DictReader(open(a.merges)))
    nxt = {norm(r["label"]): norm(r["into"]) for r in rows}
    def home(l):                                            # follow merge chains to a wording a node holds now
        seen = set()
        while l not in at and l in nxt and l not in seen:
            seen.add(l); l = nxt[l]
        return at.get(l)
    extra = collections.defaultdict(set)                    # node id -> wordings placement merged into it
    unres = 0
    for r in rows:
        h = home(norm(r["into"]))
        if h is None:
            unres += 1; continue
        extra[h].add(norm(r["label"])); extra[h].add("#" + r["step"].split("#")[0])
    stored = {n["id"]: n.get("n_tocs", 0) for n in N}
    recounted = 0
    for n in N:
        if n.get("grouping"):
            n["tocs"] = []; continue
        ws = {norm(n["label"])} | {norm(m) for m in n.get("merged_steps", [])}
        if n.get("label_original"):
            ws.add(norm(n["label_original"]))
        own = {s["id"] for s in n.get("sources", []) if s.get("id")}
        for w in ws | extra.get(n["id"], set()):
            if w.startswith("#"):
                own.add(w[1:])
            elif at.get(w) in (None, n["id"]):              # a wording another node holds belongs there; one no
                own |= bylab.get(w, set())                  # node holds was cut from this node's merged_steps
        n["tocs"] = sorted(own)
        if len(own) != stored[n["id"]]:
            recounted += 1
        n["n_tocs"] = len(own)
    # check against nodes whose stored count no later pass touched: ordinary steps with a full source list
    ok = [n for n in N if not n.get("taxonomy") and not n.get("grouping") and len(n.get("sources", [])) < 12]
    exact = sum(1 for n in ok if n["n_tocs"] == stored[n["id"]])
    tot0 = sum(stored.values()); tot1 = sum(len(n["tocs"]) for n in N)
    print(f"{len(N)} nodes; merge rows unresolved {unres}; check on {len(ok)} steps with uncut source lists: "
          f"{exact} exact ({exact / len(ok):.1%}); memberships {tot0} stored -> {tot1} rebuilt; {recounted} nodes changed")
    big = sorted(((n["n_tocs"], stored[n["id"]], n["label"][:60]) for n in N if n.get("taxonomy")), reverse=True)[:12]
    for b in big:
        print(f"  {b[0]:6d} (was {b[1]:6d})  {b[2]}")
    G["members_rebuilt"] = "scripts/phase3/rebuild_members.py, 2026-12-23"
    with gzip.open(a.out, "wt") as f:
        json.dump(G, f)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
