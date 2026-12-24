"""Export the processed map for the public page's explorer and for the AI tool (Jason, 2026-12-19).

Usage: python3 pipeline/5_export.py --map-set full-clean2 [--out site/public/data]
Reads site/<map-set>-tax/data/toc-graph.json (about 230,000 nodes, 300 MB: too big to load in a browser) and writes:
- map/index.json: the hand-built nodes (about 280) as a tree, each with its label, description, step count and the
  number of the shard that holds the steps beneath it (down to the next hand-built node);
- map/t/<shard>.json: one shard's tree, {number: [label, kind (t hand-built, f family, g group, s step), nodes in its subtree,
  authors, ToCs, flag, children biggest first, parent]}, loaded when the explorer opens that part of the map;
- map/d/<shard>.json: the same nodes' details (sources with quotes, links and ToC ids, other authors' wordings, other
  steps each leads to, and the theories of change passing through: their number "nt" and the first 10 database row numbers
  "t", most steps at or beneath the node first; each source also carries its row number), loaded when a node is opened;
- map/th/<shard>.json: every theory of change passing through each node, as database row numbers, most steps first
  (loaded when the explorer shows more than the first 10, or the database shows them all);
- map/search.json: every label with its id and shard, loaded on the first search;
- toc-graph-slim.json.gz: the whole map in the original format, sources trimmed, for toc-dag/tocmap.py; each node also
  lists "tocs" (the ToC ids with a step merged into it) and "tocs_through" (every ToC id with a step at it or beneath
  it, most steps first);
- where.json.gz: for each ToC, where each of its extracted steps sits in the map (read by export_grid.py; not served).
Left out: sources from coefficientgiving.org (round 1, fetched against that site's wishes); a step whose only sources
were those is left out and its children move up to its parent.
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "lib"))
import argparse, collections, csv, gzip, json, os, re, sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
PRIVATE = ("coefficientgiving.org",)
# research agendas the hand-built descriptions cite by code (research_notes/research-areas/technical.md)
AGENDAS = {"SR2025": "the 2025 Shallow Review of technical AI safety", "SC2025": "the 2025 Singapore Consensus",
           "SC2026": "the 2026 Singapore Consensus", "AISI-AP2025": "the AISI Alignment Project agenda",
           "AISI-RA2025": "the AISI research agenda", "AISI-CF2025": "the AISI Challenge Fund priorities",
           "GDM2025": "Google DeepMind's approach to AGI safety (2025)",
           "CG2025": "Open Philanthropy's 2025 technical AI safety request for proposals",
           "ANT2025": "Anthropic's 2025 recommended research directions", "ANWAR2024": "Anwar et al. (2024)",
           # governance agendas (research_notes/research-areas/governance.md)
           "TAIG": "Open Problems in Technical AI Governance", "SC25": "the 2025 Singapore Consensus",
           "SC26": "the 2026 Singapore Consensus", "IASR25": "the International AI Safety Report 2025",
           "IASR26": "the International AI Safety Report 2026", "Dafoe18": "Dafoe's AI Governance: A Research Agenda (2018)",
           "80k-problems": "80,000 Hours' problem profiles",
           "80k-careers": "80,000 Hours' career reviews", "Atlas-gov": "the AI Safety Atlas governance chapter",
           "AISafety-map": "the AISafety.com field map",
           "CG-gov-RFP": "Open Philanthropy's AI governance request for proposals",
           "CG-approach": "Open Philanthropy's approach to AI safety and security"}
# sentences that record how a node was made (who decided, when, which review), not what it means
PROVENANCE = re.compile(r"Jason|\b20\d\d-\d\d-\d\d\b|\bv1\.\d|labelling round|gap review|Held pool|data/graphs|"
                        r"promoted from|From the research areas|Governance draft|suggestion|Data clusters?:|% of ToCs|\(sample of|\d ToCs\b")


def public_description(d):
    """A hand-built node's note for readers: no editing history, agenda codes spelt out."""
    if not d:
        return ""
    head, sep, threats = d.partition("Threats authors name:")
    keep = [x for x in re.split(r"(?<=[.!?)])\s+", head.strip()) if x and not PROVENANCE.search(x)]
    out = " ".join(keep)
    codes = "|".join(re.escape(c) for c in sorted(AGENDAS, key=len, reverse=True))   # one pass, longest first, so an
    out = re.sub(rf"(?<![\w-])({codes})(?![\w-])", lambda m: AGENDAS[m.group(1)], out)  # expanded name is not expanded again
    out = re.sub(r"(^|[.!?]\s+)(the|an|a) ", lambda m: m.group(1) + m.group(2).capitalize() + " ", out)
    out = re.sub(r"\s+([,.;])", r"\1", out).strip()
    return (out + ("  " + sep + threats if sep else "")).strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--map-set", required=True)
    ap.add_argument("--out", default=os.path.join(ROOT, "site", "data"))
    ap.add_argument("--quote", type=int, default=300); ap.add_argument("--max-sources", type=int, default=6)
    a = ap.parse_args()
    mp = os.path.join(ROOT, "site", f"{a.map_set}-tax", "data", "toc-graph.json")
    g = json.load(open(mp) if os.path.exists(mp) else gzip.open(mp + ".gz", "rt"))
    N = {n["id"]: n for n in g["nodes"]}
    edges = g["edges"]
    del g
    private = lambda s: any(p in (s.get("url") or "") for p in PRIVATE)
    drop = set()
    for k, n in N.items():
        if n.get("taxonomy"):
            n["description"] = public_description(n.get("description", ""))
        src = n.get("sources") or []
        if src and all(private(s) for s in src) and not n.get("taxonomy"):
            drop.add(k)
        n["sources"] = [s for s in src if not private(s)]
    par, also = {}, collections.defaultdict(list)
    for e in edges:
        s, t = e["source"], e["target"]
        if s not in N or t not in N or s == t or e.get("support"):
            continue
        if s not in par:
            par[s] = t
        elif t != par[s] and t not in also[s]:
            also[s].append(t)
    def up(x):                                               # first ancestor not dropped
        seen = set()
        while x in drop and x in par and x not in seen:
            seen.add(x); x = par[x]
        return x
    for k in list(par):
        if k in drop:
            continue
        par[k] = up(par[k])
    for k in drop:
        par.pop(k, None); N.pop(k, None); also.pop(k, None)
    for k in also:
        also[k] = [t for t in also[k] if t in N]
    kids = collections.defaultdict(list)
    for c, p in par.items():
        kids[p].append(c)
    root = next(k for k, n in N.items() if n.get("taxonomy") and k not in par)
    kind = lambda k: "t" if N[k].get("taxonomy") else ("f" if str(N[k].get("description", "")).startswith("Family along")
                                                      else "g" if N[k].get("grouping") else "s")
    # steps beneath each node (iterative, children before parents)
    order, st = [], [root]
    while st:
        x = st.pop(); order.append(x); st.extend(kids[x])
    size = {}
    for x in reversed(order):
        size[x] = (1 if kind(x) == "s" else 0) + sum(size[c] for c in kids[x])
    sub = {}                                                 # nodes beneath each node (its subtree, not counting itself)
    for x in reversed(order):
        sub[x] = sum(1 + sub[c] for c in kids[x])
    unreached = [k for k in N if k not in size]
    # rows of the database table (scripts/public/export_grid.py keeps tocs.csv's order, without the private round-1 rows):
    # the explorer refers to theories of change by row number, which is far shorter than their ids
    csv.field_size_limit(10**9)
    row_of, i_, toc_info = {}, 0, {}
    priv_ids = set()
    for r in csv.DictReader(open(os.path.join(ROOT, "data", "release", "tocs.csv"))):
        if r["round"] == "1" and "coefficientgiving.org" in r["url"]:
            priv_ids.add(r["toc_id"]); continue
        row_of[r["toc_id"]] = i_; i_ += 1
        toc_info[r["toc_id"]] = [r["title"], r["author"].replace("_", " "), r["url"]]
    # the theories of change that pass through each node (a step at the node or beneath it), most steps here first
    # every theory of change with a step merged into the node: the full list rebuild_members.py stores in "tocs" (the
    # "sources" list is cut at 12), or the sources where a map has no such list
    own = {x: set(N[x]["tocs"]) if "tocs" in N[x] else {s_.get("id") for s_ in N[x].get("sources", []) if s_.get("id")}
           for x in order}
    # private sources stay private: the 27 round-1 Coefficient Giving theories of change are left out of every list and
    # count (their ids name the pages; 2026-12-24, they had reached the public map's "tocs" lists through rebuild_members)
    pub_ids = set(row_of)
    import hashlib as _h                                     # a node named after a private theory of change's step (a merged
    pid = lambda x: ("step-" + _h.md5(x.encode()).hexdigest()[:12]) if x.split("#")[0] in priv_ids else x   # node keeps public sources) gets a neutral id
    own = {x: {t for t in v if t in pub_ids} for x, v in own.items()}
    # (steps from one ToC at or beneath the node, counted; ties broken by row number so the order is stable)
    # A theory of change passes through every node one of its steps can reach, by its tree parent or by any other
    # parent (the authors' own links, scripts/phase3/refine_links.py, 2026-12-23). Accumulated in topological order
    # over all edges; a node's counter is freed once every node it leads to has taken it.
    # (a hand-built node's own extra links are routes for tocmap.py, not membership: following them would put a whole
    # subtree, such as all of Alignment, in a second branch)
    # Counted along the tree only: a theory of change passes through the nodes its own steps sit in and their ancestors.
    # Following the authors' links as well would chain authors together (a step another author linked into Misuse
    # would put every theory of change beneath it in Misuse); the links stay in the map as routes ("also leads to").
    ups = {x: ([par[x]] if x in par else []) for x in order}
    indeg = collections.Counter(t for x in order for t in ups[x])
    left_ = {x: len(ups[x]) for x in order}
    through_n, through_ids = {}, {}
    acc = {}
    q = collections.deque(x for x in order if indeg[x] == 0)
    seen_ = 0
    while q:
        x = q.popleft(); seen_ += 1
        c = acc.pop(x, collections.Counter())
        c.update({t: 1 for t in own[x]})
        through_n[x] = len(c)
        through_ids[x] = [t for t, _ in sorted(c.items(), key=lambda kv: (-kv[1], row_of.get(kv[0], 10**9)))]
        for t in ups[x]:
            acc.setdefault(t, collections.Counter()).update(c)
            indeg[t] -= 1
            if indeg[t] == 0:
                q.append(t)
    if seen_ != len(order):
        raise SystemExit(f"the map has a cycle: {len(order) - seen_} nodes never reached in topological order")
    del acc
    through_rows = {x: [row_of[t] for t in through_ids[x] if t in row_of] for x in order}
    TOP = 10                                                 # shown first in the explorer; the rest is in map/th/
    hb = [k for k in order if kind(k) == "t"]
    shard_of_hb = {k: i for i, k in enumerate(hb)}
    num = {x: i for i, x in enumerate(order)}                # the browser files use these numbers, not the long ids
    shard = {}
    for x in order:                                          # parents come before children in `order`
        shard[x] = shard_of_hb[x] if kind(x) == "t" else shard[par[x]]
    for sd in ("t", "d", "th"):
        os.makedirs(os.path.join(a.out, "map", sd), exist_ok=True)
    srt = lambda xs: sorted(xs, key=lambda c: (-size[c], N[c]["label"]))
    # index: the hand-built tree
    idx = {"root": num[root], "n_steps": size[root], "n_nodes": len(size), "nodes": {}}
    for k in hb:
        n = N[k]
        idx["nodes"][num[k]] = {"l": n["label"], "d": (n.get("description") or "")[:600], "n": size[k], "s": shard_of_hb[k],
                                "nt": through_n[k], "t": through_rows[k][:TOP],
                                "p": num.get(par.get(k)), "c": [num[c] for c in srt(kids[k]) if kind(c) == "t"]}
    json.dump(idx, open(os.path.join(a.out, "map", "index.json"), "w"), separators=(",", ":"))
    # shards
    trees, dets = collections.defaultdict(dict), collections.defaultdict(dict)
    for x in order:
        n = N[x]; s_ = shard[x]
        trees[s_][num[x]] = [n["label"], kind(x), sub[x], n.get("n_voices", 0), n.get("n_tocs", 0), n.get("flag", ""),
                             [num[c] for c in srt(kids[x])], num[par[x]] if x in par else None]
        if kind(x) == "t":
            continue
        seen, src = set(), []
        for s in n.get("sources", []):
            key = s.get("url") or s.get("title")
            if key in seen:
                continue
            seen.add(key)
            q = (s.get("quote") or "")
            src.append([s.get("title", ""), s.get("by", ""), s.get("date", ""), s.get("url", ""),
                        q if len(q) <= a.quote else q[:a.quote].rsplit(" ", 1)[0] + "…", row_of.get(s.get("id", ""), -1)])
        dets[s_][num[x]] = {"src": src[:a.max_sources], "ns": len(seen), "m": (n.get("merged_steps") or [])[:8],
                       "a": [[num[t], N[t]["label"], shard.get(t)] for t in also.get(x, [])[:8] if t in num],
                       "id": pid(x), "nt": through_n[x], "t": through_rows[x][:TOP],
                       "o": n.get("label_original", ""), "d": (n.get("description") or "")[:300] if kind(x) != "s" else ""}
    for s_, t in trees.items():
        json.dump(t, open(os.path.join(a.out, "map", "t", f"{s_}.json"), "w"), separators=(",", ":"))
    for s_, d in dets.items():
        json.dump(d, open(os.path.join(a.out, "map", "d", f"{s_}.json"), "w"), separators=(",", ":"))
    ths = collections.defaultdict(dict)                      # every ToC passing through each node, as database rows
    for x in order:
        if through_rows[x]:
            ths[shard[x]][num[x]] = through_rows[x]
    for s_, d in ths.items():
        json.dump(d, open(os.path.join(a.out, "map", "th", f"{s_}.json"), "w"), separators=(",", ":"))
    json.dump([[N[x]["label"], shard[x], kind(x), sub[x]] for x in order],   # position in the list = node number
              open(os.path.join(a.out, "map", "search.json"), "w"), separators=(",", ":"))
    # where each extracted step ended up: {toc_id: {step label: [node number, shard]}}, from each node's sources and the
    # wordings merged into it (for the data viewer's "see it in the map" links; not served)
    where = collections.defaultdict(dict)
    # every node's full membership (own), hand-built nodes too: a theory of change whose steps only restate a hand-built
    # node is in the map there (2026-12-23; the sources list is cut at 12 and left hand-built nodes out)
    for x in order:
        labs = [N[x]["label"], N[x].get("label_original", "")] + list(N[x].get("merged_steps") or [])
        for t in own[x]:
            w_ = where[t]
            for l_ in labs:
                if l_ and l_ not in w_:
                    w_[l_] = [num[x], shard[x]]
    with gzip.open(os.path.join(a.out, "where.json.gz"), "wt") as f:
        json.dump(where, f, separators=(",", ":"))
    # the slim map for tocmap.py
    slim_nodes = []
    for x in order:
        n = dict(N[x]); n["id"] = pid(x)
        n["sources"] = [{k: (v[:200] if k == "quote" and isinstance(v, str) else v) for k, v in s.items()
                         if k in ("id", "title", "url", "by", "date", "quote")} for s in n.get("sources", [])[:4]]
        n["merged_steps"] = (n.get("merged_steps") or [])[:10]
        n["tocs"] = sorted(own[x])                               # ToCs with a step merged into this node
        n["tocs_through"] = through_ids[x]                       # ToCs with a step here or beneath, most steps first
        slim_nodes.append(n)
    slim_edges = [{"source": pid(x), "target": pid(par[x])} for x in order if x in par] + \
                 [{"source": pid(x), "target": pid(t)} for x in order for t in also.get(x, [])]
    with gzip.open(os.path.join(a.out, "toc-graph-slim.json.gz"), "wt") as f:
        used = {t for n in slim_nodes for t in n.get("tocs", [])}
        json.dump({"set": a.map_set, "tocs": {t: toc_info[t] for t in sorted(used) if t in toc_info},
                   "nodes": slim_nodes, "edges": slim_edges}, f, separators=(",", ":"))
    big = sorted(((len(t), s_) for s_, t in trees.items()), reverse=True)[:3]
    print(f"{len(order)} nodes ({size[root]} steps) in {len(trees)} shards (largest {big}); left out {len(drop)} private-only "
          f"steps; {len(unreached)} nodes not under the root were skipped")


if __name__ == "__main__":
    main()
