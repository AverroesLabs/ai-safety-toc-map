"""Put the authors' own links back into the map, keeping only the ones no longer path already covers.

Jason, 2026-12-23: the authors' links are the data (decisions 2026-12-11), but place3 wrote only each step's primary
parent into the map's edges and kept the rest in original_edges, which the export dropped. Adding them all naively
would add links that skip steps the map already has. So:
  1. Graph = the map's tree edges (non-support) + every author link in original_edges (ends resolved to map nodes).
  2. Cycles (A -> B from one author, B -> A from another) are broken: inside each strongly connected component, author
     links are dropped weakest first (fewest theories of change); tree edges are never dropped here (the tree is
     acyclic on its own).
  3. Transitive reduction: an edge u -> v is removed when another path u -> w -> ... -> v exists. This removes links
     covered by the tree, by a more specific link, or by a chain of other authors' links, tree edges included.
  4. Each step's primary parent (for drawing) is its surviving tree edge if any, else its edge to the deepest target.
Reachability is unchanged by the reduction, so every theory of change passes through the same nodes as before.
scripts/phase3/refine_links.py uses these functions and adds the walk-down refinement between two reductions.

Usage (dry run, counts and a sample): python3 scripts/phase3/link_reduction.py MAP.json[.gz] [--sample 40]
"""
import argparse, collections, gzip, json, os, random

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


def load(p):
    return json.load(gzip.open(p, "rt") if p.endswith(".gz") else open(p))


def sccs(nodes, out):                                      # iterative Tarjan; returns components with more than one node
    idx, low, on, st, comps, k = {}, {}, set(), [], [], 0
    for v0 in nodes:
        if v0 in idx:
            continue
        work = [(v0, iter(out.get(v0, ())))]
        idx[v0] = low[v0] = k; k += 1; st.append(v0); on.add(v0)
        while work:
            v, it = work[-1]
            for w in it:
                if w not in idx:
                    idx[w] = low[w] = k; k += 1; st.append(w); on.add(w)
                    work.append((w, iter(out.get(w, ())))); break
                if w in on:
                    low[v] = min(low[v], idx[w])
            else:
                work.pop()
                if work:
                    low[work[-1][0]] = min(low[work[-1][0]], low[v])
                if low[v] == idx[v]:
                    c = []
                    while True:
                        w = st.pop(); on.discard(w); c.append(w)
                        if w == v:
                            break
                    if len(c) > 1:
                        comps.append(c)
    return comps


def prepare(G):
    """The map as a graph of tree edges plus author links, cycles broken. Returns N, tree, weight, E, out, support."""
    N = {n["id"]: n for n in G["nodes"]}
    tree, support = {}, []
    for e in G["edges"]:
        s, t = e["source"], e["target"]
        if s not in N or t not in N or s == t:
            continue
        if e.get("support"):
            support.append(e); continue
        tree.setdefault(s, t)
    w = collections.Counter()                              # author link -> number of theories of change stating it
    for e in G.get("original_edges", []):
        s, t = e["source"], e["target"]
        if s in N and t in N and s != t:
            w[(s, t)] += e.get("n_tocs", 1)
    E = {(s, t): "tree" for s, t in tree.items()}
    for q in w:
        E.setdefault(q, "author")
    out = collections.defaultdict(set)
    for s, t in E:
        out[s].add(t)
    dropped = break_cycles(N, out, E, w)
    print(f"graph: {len(tree)} tree edges, {len(w)} author links; {dropped} author links dropped to break cycles", flush=True)
    return N, tree, w, E, out, support


def break_cycles(N, out, E, w):
    dropped = 0
    for _ in range(60):
        comps = sccs(list(N), out)
        if not comps:
            return dropped
        for c in comps:
            cs = set(c)
            inner = sorted(((s, t) for s in c for t in out[s] if t in cs and E[(s, t)] != "tree"), key=lambda q: w[q])
            for q in inner[: max(1, len(inner) // 4)]:     # weakest quarter per round, then re-check
                out[q[0]].discard(q[1]); del E[q]; dropped += 1
    raise RuntimeError("cycles remain after 60 rounds")


def reduce(out, E):
    """Transitive reduction in place: u -> v goes when v is reachable from another out-neighbour of u."""
    def reach(src, target, skip):
        seen, st = {src}, [src]
        while st:
            x = st.pop()
            if x == target:
                return True
            for y in out[x]:
                if (x, y) != skip and y not in seen:
                    seen.add(y); st.append(y)
        return False
    removed = collections.Counter()
    for u in list(out):
        if len(out[u]) < 2:
            continue
        for v in sorted(out[u]):
            if any(reach(x, v, (u, v)) for x in out[u] if x != v):
                removed[E[(u, v)]] += 1
                out[u].discard(v); del E[(u, v)]
    return removed


def restore_tree(tree, out, E):
    """Give back a step's tree edge when it can no longer reach its old parent (its covering link was dropped later)."""
    def reach(src, target):
        seen, st = {src}, [src]
        while st:
            x = st.pop()
            if x == target:
                return True
            for y in out[x]:
                if y not in seen:
                    seen.add(y); st.append(y)
        return False
    n = 0
    for s, p in tree.items():
        if (s, p) not in E and not reach(s, p):
            E[(s, p)] = "tree"; out[s].add(p); n += 1
    return n


def helpers(N, tree):
    root = next(k for k, n in N.items() if n.get("taxonomy") and k not in tree)
    def dep(x):
        d, y = 0, x
        while y in tree and d < 300:
            y = tree[y]; d += 1
        return d
    def top(x):
        y = x
        while y in tree and tree[y] != root:
            y = tree[y]
        return y
    return root, dep, top


def report(N, tree, w, E, out, tag=""):
    root, dep, top = helpers(N, tree)
    kept = [(s, t) for (s, t), k in E.items() if k != "tree"]
    c = collections.Counter()
    for s, t in kept:
        c["to a hand-built node" if N[t].get("taxonomy") else "to a group" if N[t].get("grouping") else "to an author's step"] += 1
        c["crosses top branch" if top(s) != top(t) else "same top branch"] += 1
    tb = lambda x: N[top(x)]["label"].split(":")[0] if top(x) in N else "?"
    x = collections.Counter((tb(s), tb(t)) for s, t in kept)
    print(f"{tag}surviving author links: {len(kept)}; {dict(c)}")
    print(f"{tag}by top branch (from -> to): {dict((f'{k[0]} -> {k[1]}', v) for k, v in x.most_common(8))}")
    print(f"{tag}target depth (1 top branch, 2 area, 3 approach, 4 deeper): {dict(sorted(collections.Counter(min(dep(t), 4) for _, t in kept).items()))}")
    print(f"{tag}steps whose tree parent was bypassed: {sum(1 for s in tree if (s, tree[s]) not in E)}; "
          f"steps with more than one parent: {sum(1 for s in out if len(out[s]) > 1)}", flush=True)
    return kept


def write_map(G, N, tree, w, E, out, support, path, note):
    root, dep, top = helpers(N, tree)
    edges = []
    def reach(src, target):
        seen, st = {src}, [src]
        while st:
            x = st.pop()
            if x == target:
                return True
            for y in out[x]:
                if y not in seen:
                    seen.add(y); st.append(y)
        return False
    for s in N:
        # primary parent (first edge): the tree edge if it survived; else the deepest link through which the step still
        # reaches its old tree parent, so it stays in its part of the tree (scripts/phase3/primary_parent.py did this
        # for full-final12 after the fact); else the deepest link
        p = tree.get(s)
        ts = sorted(out.get(s, ()), key=lambda t: (E[(s, t)] != "tree", not (p is not None and reach(t, p)), -dep(t)))
        for t in ts:                                       # first edge = primary parent: the tree edge if it survived, else deepest
            edges.append({"id": f"{s}__{t}", "source": s, "target": t, "added": not N[s].get("taxonomy"),
                          "n_tocs": w.get((s, t), 1), **({"author_link": E[(s, t)]} if E[(s, t)] != "tree" else {}),
                          **({"taxonomy": True} if N[s].get("taxonomy") else {})})
    G["edges"] = edges + support
    G["links_reduced"] = note
    with gzip.open(path, "wt") as f:
        json.dump(G, f)
    print("wrote", path, flush=True)


def sample_sheet(N, tree, w, kept, path, title, n=40, extra=None):
    random.seed(1)
    smp = random.sample(kept, min(n, len(kept)))
    lab = lambda x: N[x]["label"].replace("|", "/")
    lines = [f"# {title}", "", "Each row: the step, where the author's link now points, the step's place in the tree, and how many "
             "theories of change state the link." + (" The last column is what the refinement did." if extra else ""), "",
             "| # | Step | Links to | Tree parent | ToCs |" + (" Refinement |" if extra else ""),
             "|---|---|---|---|---|" + ("---|" if extra else "")]
    for i, (s, t) in enumerate(smp, 1):
        lines.append(f"| {i} | {lab(s)} | {lab(t)} | {lab(tree[s]) if s in tree else ''} | {w.get((s, t), '')} |"
                     + (f" {extra.get((s, t), '')} |" if extra else ""))
    open(path, "w").write("\n".join(lines) + "\n")
    print("sample ->", path)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("map"); ap.add_argument("--sample", type=int, default=40)
    a = ap.parse_args()
    G = load(a.map)
    N, tree, w, E, out, support = prepare(G)
    removed = reduce(out, E)
    print(f"reduction removed {removed['tree']} tree edges and {removed['author']} author links")
    kept = report(N, tree, w, E, out)
    sample_sheet(N, tree, w, kept, os.path.join(ROOT, "research_notes", "link-reduction-sample.md"),
                 "Sample of author links that survive cycle breaking and transitive reduction (dry run, no refinement)", a.sample)


if __name__ == "__main__":
    main()
