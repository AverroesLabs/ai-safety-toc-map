#!/usr/bin/env python3
"""Look things up in the Averroes Labs map of AI safety theories of change, and draw a theory of change against it.

Made for Claude (or a person) following toc-dag/PROMPT.md. Standard library only.

  python3 toc-dag/tocmap.py search "chain of thought monitoring" [-n 12]   find map steps by words
  python3 toc-dag/tocmap.py node ID                    one step: route to the top, what feeds it, merged wordings, sources
  python3 toc-dag/tocmap.py up ID                      the routes from a step to "AI goes well" (main route first)
  python3 toc-dag/tocmap.py down ID [--depth 2]        what feeds a step, a few levels down (biggest first)
  python3 toc-dag/tocmap.py top                        the hand-built top of the map, two levels down
  python3 toc-dag/tocmap.py entry ID [ID ...]          ready-made nodes for your my-toc.json, with exact labels
  python3 toc-dag/tocmap.py render dag.json [--out my-toc.html]   check and draw your DAG (format in PROMPT.md)

In the map an arrow A -> B means A leads to B (A makes B more likely, or is one way of achieving it). "Feeds" means
"leads to". Every step has one main parent (the route most authors take) and may have more; where a hand-built step
serves two branches, every route through it is printed. IDs are printed in
[brackets]; quote them in the shell, since many contain "#" (tocmap.py node 'r2-...#s3'). The map file is found at
data/toc-graph.json.gz (the processed map; gzipped JSON is read directly) or site/public/data/toc-graph-slim.json.gz
(override with --map FILE before the command, or TOCMAP=FILE).
"""
import argparse, collections, gzip, html, json, math, os, re, statistics, sys, textwrap

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_MAPS = [os.environ.get("TOCMAP", ""), os.path.join(HERE, "..", "data", "toc-graph.json.gz"),
                os.path.join(HERE, "..", "data", "toc-graph.json"),
                os.path.join(HERE, "..", "site", "public", "data", "toc-graph-slim.json.gz"),
                os.path.join(HERE, "..", "site", "public", "data", "toc-graph.json")]
TOCS = {}
STOP = set("a an the of to and or in on for by with is are be is was were it its their this that as at from into than more less".split())


def load(path):
    p = next((x for x in [path] + DEFAULT_MAPS if x and os.path.exists(x)), None)
    if not p:
        sys.exit("map file not found: pass --map path/to/toc-graph.json")
    g = json.load(gzip.open(p, "rt") if p.endswith(".gz") else open(p))
    TOCS.update(g.get("tocs") or {})                         # toc_id -> [title, author, url]
    N = {n["id"]: n for n in g["nodes"]}
    parents, kids = collections.defaultdict(list), collections.defaultdict(list)
    for e in g["edges"]:
        s, t = e["source"], e["target"]
        if s in N and t in N and s != t and t not in parents[s]:
            parents[s].append(t); kids[t].append(s)
    size = {}
    def count(x, seen):
        if x in size:
            return size[x]
        seen = seen | {x}
        size[x] = (0 if N[x].get("taxonomy") else 1) + sum(count(c, seen) for c in kids[x] if c not in seen and parents[c][:1] == [x])
        return size[x]
    for x in N:
        count(x, frozenset())
    return N, parents, kids, size


def stem(w):
    for suf in ("ations", "ation", "ions", "ion", "ing", "ers", "er", "ies", "es", "ed", "s"):
        if len(w) > len(suf) + 3 and w.endswith(suf):
            return w[: -len(suf)] + ("y" if suf == "ies" else "")
    return w


def toks(s):
    """Words, lower-case and roughly stemmed, so "regulators", "regulation" and "regulate" meet."""
    return [stem(w) for w in re.findall(r"[a-z0-9]+", s.lower()) if w not in STOP]


def kind(n):
    return "hand-built" if n.get("taxonomy") else ("group" if n.get("grouping") else ("model-written" if n.get("inferred") else "step"))


def tag(N, x):
    """A step's label with its kind when that matters for the drawing (PROMPT.md keeps hand-built steps)."""
    k = kind(N[x])
    return N[x]["label"] + (f" ({k})" if k in ("hand-built", "group") else "")


def route(N, parents, x):
    out, seen = [], set()
    while x in parents and parents[x] and x not in seen:
        seen.add(x); x = parents[x][0]; out.append(x)
    return out


def routes(N, parents, x, cap=40):
    """The routes to the top: the main route (main parents only) first, then, where a hand-built step on the way also
    leads to a hand-built step in another top branch, the shortest route through each such branch (44 hand-built steps
    serve two branches; for example biosecurity evaluations serve both Loss of control and Misuse)."""
    found, todo = [], [(x, [], frozenset())]
    while todo and len(found) < cap:
        y, path, seen = todo.pop(0)
        while y in parents and parents[y] and y not in seen:
            seen = seen | {y}
            if N[y].get("taxonomy"):
                for q in parents[y][1:]:
                    if N[q].get("taxonomy") and q not in seen:
                        todo.append((q, path + [q], seen))
            y = parents[y][0]; path = path + [y]
        found.append(path)
    out, branches = [found[0]], {branch(N, found[0])}
    for r in sorted(found[1:], key=len):
        b = branch(N, r)
        if b not in branches:
            branches.add(b); out.append(r)
    return out


def branch(N, r):
    """The top branch a route passes through, by its short name (Misuse, Loss of control, Flourishing, ...)."""
    names = [N[p]["label"] for p in reversed(r) if N[p].get("taxonomy") and p != "goal-good-future"]
    if len(names) > 1 and names[0].lower().startswith("x-risk"):
        names = names[1:]
    return names[0].split(":")[0] if names else "?"


def short(N, x, n=70):
    l = N[x]["label"]
    return l if len(l) <= n else l[:n - 1] + "…"


def cmd_search(a, N, parents, kids, size):
    docs = {x: toks(n["label"] + " " + " ".join(n.get("merged_steps", [])) + " " + n.get("description", "")[:300]) for x, n in N.items()}
    df = collections.Counter(w for d in docs.values() for w in set(d))
    avg = sum(len(d) for d in docs.values()) / max(1, len(docs))
    q = toks(a.query)
    def bm25(d):
        tf = collections.Counter(d); s = 0.0
        for w in q:
            if w in tf:
                idf = math.log(1 + (len(docs) - df[w] + 0.5) / (df[w] + 0.5))
                s += idf * tf[w] * 2.2 / (tf[w] + 1.2 * (0.25 + 0.75 * len(d) / avg))
        return s
    # word match first; among close matches, prefer steps with more beneath them (more central in the map)
    hits = sorted(((bm25(d) * (1 + 0.08 * math.log1p(size[x])), x) for x, d in docs.items()), reverse=True)
    hits = [h for h in hits if h[0] > 0][: a.n]
    qs = set(q)
    if not hits:
        print("no match; try other words, or walk down from the top with `top` and `down`"); return
    for s, x in hits:
        r = route(N, parents, x)
        got = len(qs & set(docs[x]))
        weak = f"  [weak match: {got} of {len(qs)} words]" if got < max(1, 0.5 * len(qs)) else ""
        nt = len(N[x].get("tocs_through") or [])
        rs = routes(N, parents, x)
        more = (f"\n    also reaches the top through: " + "; ".join(branch(N, q) for q in rs[1:])) if len(rs) > 1 else ""
        print(f"[{x}] {N[x]['label']}{weak}\n    {kind(N[x])}; {size[x]} steps beneath; {nt} theories of change pass through; route" + (f" ({branch(N, r)})" if r else "") + ": " +
              (" -> ".join(f"{tag(N, p)} [{p}]" for p in r[:3]) + (f" -> … ({len(r) - 3} more)" if len(r) > 3 else "") if r else "(not connected to the map yet)") + more)


def cmd_node(a, N, parents, kids, size):
    x = a.id
    if x not in N:
        sys.exit(f"no step with id {x}")
    n = N[x]
    th = n.get("tocs_through") or []
    print(f"[{x}] {n['label']}\n  kind: {kind(n)}; {size[x]} steps beneath it; " +
          (f"{len(th)} theories of change pass through it (have a step here or beneath)" if th else ""))
    if n.get("description"):
        about = n["description"].split("Threats authors name:")[0].strip()
        if about:
            print("  about:", textwrap.shorten(about, 600))
    rs = routes(N, parents, x)
    if not rs[0]:
        print("  route to the top:", "(this is the top)" if x == "goal-good-future" else "(not connected to the map yet: do not use it as a join point)")
    for i, r in enumerate(rs):
        if r:
            print((f"  route to the top ({branch(N, r)}):" if i == 0 else f"  also reaches the top through {branch(N, r)}:"),
                  " -> ".join(f"{tag(N, p)} [{p}]" for p in r))
    if len(parents[x]) > 1:
        print("  also leads to:", "; ".join(f"{N[p]['label']} [{p}]" for p in parents[x][1:]))
    ks = sorted(kids[x], key=lambda c: -size[c])
    if ks:
        print(f"  fed by ({len(ks)}" + (f"; first {a.kids}, --kids N for more" if len(ks) > a.kids else "") + "):")
        for c in ks[: a.kids]:
            print(f"    [{c}] {short(N, c, 90)}  ({kind(N[c])}, {size[c]} beneath)")
    if n.get("merged_steps"):
        print("  other authors' wordings merged here:", "; ".join(n["merged_steps"][:10]))
    own = n.get("tocs") or []
    quotes = {s.get("id"): s.get("quote", "") for s in n.get("sources", []) if s.get("quote")}
    def line(ts):                                   # one source document, which may hold several theories of change
        t = ts[0]; ti = TOCS.get(t)
        if not ti:
            return f"    {t}"
        who = [w.strip() for w in ti[1].split(";") if w.strip()]
        who = "; ".join(who[:3]) + (" et al." if len(who) > 3 else "")
        title = " ".join(ti[0].split()) or "(untitled page on " + re.sub(r"^https?://(www\.)?([^/]+).*", r"\2", ti[2]) + ")"
        more = f" ({len(ts)} theories of change in it)" if len(ts) > 1 else ""
        q = next((f'\n      quote: "{textwrap.shorten(quotes[x], 200)}"' for x in ts if x in quotes), "")
        return f"    {title} — {who} {ti[2]}{more}{q}"
    def docs(ts):                                   # group theories of change from the same document, keeping order
        g = {}
        for t in ts:
            ti = TOCS.get(t); g.setdefault((ti[0], ti[2]) if ti else t, []).append(t)
        return list(g.values())
    if own:
        d_ = docs(sorted(own, key=lambda t: t not in quotes))
        print(f"  stated by ({len(own)} theories of change in {len(d_)} documents; first {min(len(d_), a.tocs)}, "
              f"--tocs N for more; quotes are kept for the first 12):")
        for ts in d_[: a.tocs]:
            print(line(ts))
    deeper = [t for t in th if t not in set(own)]
    if deeper:
        d_ = docs(deeper)
        print(f"  passing through beneath it ({len(deeper)} more theories of change in {len(d_)} documents, with a step "
              f"under this one, most steps here first; first {min(len(d_), a.tocs)}):")
        for ts in d_[: a.tocs]:
            print(line(ts))


def cmd_up(a, N, parents, kids, size):
    rs = routes(N, parents, a.id)
    for i, r in enumerate(rs):
        if len(rs) > 1:
            print((f"main route, through {branch(N, r)}" if i == 0 else f"route {i + 1}, through {branch(N, r)}") + ":")
        for p in ([a.id] if i == 0 else []) + r:
            print(f"[{p}] {tag(N, p)}")


def cmd_down(a, N, parents, kids, size):
    def walk(x, d, seen):
        for c in sorted(kids[x], key=lambda c: -size[c])[: a.max]:
            if c in seen:
                continue
            nt = len(N[c].get("tocs_through") or [])
            print("  " * d + f"[{c}] {short(N, c, 100)}  ({size[c]} beneath, {nt} theories of change pass through)")
            if d < a.depth:
                walk(c, d + 1, seen | {c})
    print(f"[{a.id}] {N[a.id]['label']}")
    walk(a.id, 1, {a.id})


def cmd_entry(a, N, parents, kids, size):
    import hashlib
    for i in a.ids:
        if i not in N:
            print(f"no step with id {i}", file=sys.stderr); continue
        print(json.dumps({"id": "m" + hashlib.sha1(i.encode()).hexdigest()[:5], "label": N[i]["label"], "kind": "map", "map_id": i,
                          "map_kind": kind(N[i])}, ensure_ascii=False) + ",")


def cmd_top(a, N, parents, kids, size):
    root = "goal-good-future" if "goal-good-future" in N else max((x for x in N if not parents[x]), key=lambda x: size[x])
    a.id, a.depth, a.max = root, 2, 12
    cmd_down(a, N, parents, kids, size)


# --- render ---------------------------------------------------------------------------------------------------------
# In the Averroes Labs site's figure style (averroeslabs.org): white boxes with black hairlines, the user's own steps in
# the site's green with a faint tint, missing steps dashed, the goal heavy, steps opened from the map grey and dotted.
STY = {"user": ("#eef4f0", "#1f6b3a", ""), "map": ("#ffffff", "#000000", ""), "bridge": ("#ffffff", "#000000", "5,4"),
       "goal": ("#ffffff", "#000000", "")}
# The page `render` writes. The drawing is made in the page (left to right, layered, with waypoint lanes for long
# links, median placement and aimed arrow ends), so it can be redrawn when the reader opens (+) or closes (−) a step.
PAGE = r'''<!doctype html><html lang="en"><head><meta charset="utf-8"><title>@TITLE@</title>
<link rel="stylesheet" href="https://averroeslabs.org/ai-safety-toc-map/files/site.css">
<style>html{color-scheme:light}body{background:#fff;font:17px/1.55 "LM Roman","Latin Modern Roman","CMU Serif","Times New Roman",serif;color:#000;margin:32px auto;max-width:76rem;padding:0 1.5rem;-webkit-font-smoothing:antialiased}
h1{font-family:"LM Roman Display","LM Roman","Latin Modern Roman","CMU Serif",serif;font-weight:400;font-size:2rem;line-height:1.15;margin:0 0 1.2rem}
h2{font-weight:700;font-size:1.1rem;margin:1.6rem 0 .4rem}p{max-width:46rem}a{color:#000;text-decoration-color:#1f6b3a;text-underline-offset:3px}
.wrap{overflow:auto;border:0.6px solid #000;padding:10px}.lg span{display:inline-block;width:14px;height:14px;margin:0 6px -2px 14px}
.lg span:first-child{margin-left:0}.hint{color:#4d4d4d;font-size:14px;margin-top:-6px}.tg{cursor:pointer}.tg:hover rect{fill:#f5f5f3}
.foot{color:#4d4d4d;font-size:14px;border-top:0.6px solid #000;padding-top:.5rem;margin-top:2rem}</style></head><body>
<h1>@TITLE@</h1>@SUMMARY@@LEGEND@<div class="wrap" id="wrap"></div>@NOTES@
<p class="foot">Arrows mean "leads to". Built against the <a href="https://averroeslabs.org/ai-safety-toc-map/">Averroes Labs map of AI safety theories of change</a>.</p>
<script>
const D = @DATA@;
const M = D.map, MI = {}; M.id.forEach((x, i) => MI[x] = i);
let nodes = D.nodes.map(n => ({...n})), edges = D.edges.map(([a, b, v]) => ({a, b, via: v}));
const STY = {user: ["#eef4f0", "#1f6b3a", ""], map: ["#ffffff", "#000000", ""], bridge: ["#ffffff", "#000000", "5,4"],
             goal: ["#ffffff", "#000000", ""], more: ["#ffffff", "#9a9a9a", "2,3"]};
const opened = new Set();
const esc = s => String(s).replace(/[&<>"]/g, c => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;"}[c]));
const kidsOf = n => n.map_id && MI[n.map_id] !== undefined ? M.kids[MI[n.map_id]] : [];
function expand(id) {   // add everything in the map that feeds this step
  const n = nodes.find(z => z.id === id);
  kidsOf(n).forEach(ci => {
    const mid = M.id[ci];
    let c = nodes.find(z => z.map_id === mid);
    if (!c) { c = {id: "e:" + mid, label: M.label[ci], kind: "more", map_id: mid, by: id, size: M.size[ci]}; nodes.push(c); }
    if (c.id !== id && !edges.some(e => e.a === c.id && e.b === id)) edges.push({a: c.id, b: id, via: 0, by: id});
  });
  opened.add(id);
}
function collapse(id) {   // remove what opening it added, and everything opened beneath that
  nodes.filter(n => n.by === id && opened.has(n.id)).forEach(n => collapse(n.id));
  edges = edges.filter(e => e.by !== id);
  const linked = new Set(edges.flatMap(e => [e.a, e.b]));
  nodes = nodes.filter(n => !(n.by === id && !linked.has(n.id)));
  opened.delete(id);
}
function draw() {
  const BW = 210, BH = 64, CG = 70, RG = 22, DH = 10;
  const ids = nodes.map(n => n.id), N = {}; nodes.forEach(n => N[n.id] = n);
  const succ = {}, pred = {}; ids.forEach(x => { succ[x] = []; pred[x] = []; });
  edges.forEach(e => { succ[e.a].push(e.b); pred[e.b].push(e.a); });
  const col = {};
  const depth = (x, seen) => { if (col[x] !== undefined) return col[x]; seen.add(x);
    const ps = pred[x].filter(p => !seen.has(p)); const v = ps.length ? 1 + Math.max(...ps.map(p => depth(p, seen))) : 0;
    seen.delete(x); return col[x] = v; };
  ids.forEach(x => depth(x, new Set()));
  for (let k = 0; k < ids.length; k++) {   // pull steps right, next to what they lead to
    let moved = false;
    ids.forEach(x => { if (succ[x].length) { const w = Math.min(...succ[x].map(y => col[y])) - 1; if (w > col[x]) { col[x] = w; moved = true; } } });
    if (!moved) break;
  }
  const cols = {}; ids.forEach(x => (cols[col[x]] ||= []).push(x));
  // a link that skips columns gets a waypoint in each column it crosses, so it runs in its own lane between boxes
  const paths = [];
  edges.forEach((e, k) => {
    const p = [e.a];
    for (let c = col[e.a] + 1; c < col[e.b]; c++) { const d = `~${k}~${c}`; (cols[c] ||= []).push(d); col[d] = c; p.push(d); }
    p.push(e.b); paths.push({p, e});
  });
  const isD = x => x[0] === "~", hgt = x => isD(x) ? DH : BH;
  const L = {}, R = {};
  paths.forEach(({p}) => { for (let i = 0; i + 1 < p.length; i++) { (R[p[i]] ||= []).push(p[i + 1]); (L[p[i + 1]] ||= []).push(p[i]); } });
  const cs = Object.keys(cols).map(Number).sort((a, b) => a - b);
  // order within columns: barycentres of neighbours, sweeping right and left
  const at = {}; cs.forEach(c => cols[c].forEach((x, i) => at[x] = i / Math.max(1, cols[c].length - 1)));
  for (let s = 0; s < 8; s++) {
    (s % 2 ? [...cs].reverse() : cs).forEach(c => {
      const nb = x => (s % 2 ? R[x] : L[x]) || [];
      const b = x => { const q = nb(x); return q.length ? q.reduce((t, y) => t + at[y], 0) / q.length : at[x]; };
      cols[c].sort((x, y) => b(x) - b(y)); cols[c].forEach((x, i) => at[x] = i / Math.max(1, cols[c].length - 1));
    });
  }
  // vertical placement by centres: pull each step and waypoint towards its neighbours (median), keeping gaps
  const cy = {}; cs.forEach(c => cols[c].forEach((x, i) => cy[x] = i * (BH + RG)));
  for (let it = 0; it < 40; it++) cs.forEach(c => {
    const xs = cols[c], want = {};
    xs.forEach(x => { const q = (L[x] || []).concat(R[x] || []).map(z => cy[z]).sort((a, b) => a - b), h = q.length >> 1;
      want[x] = !q.length ? cy[x] : q.length % 2 ? q[h] : (q[h - 1] + q[h]) / 2; });
    xs.sort((a, b) => want[a] - want[b]);
    // closest positions to `want` that keep order and gaps, from a forward and a backward pass averaged, so loosely
    // joined groups cannot drift apart (a one-sided pass did, 2026-12-08)
    const m = xs.length, A = [], B = [], gap = i => (hgt(xs[i - 1]) + hgt(xs[i])) / 2 + RG;
    for (let i = 0; i < m; i++) A[i] = i ? Math.max(want[xs[i]], A[i - 1] + gap(i)) : want[xs[i]];
    for (let i = m - 1; i >= 0; i--) B[i] = i < m - 1 ? Math.min(want[xs[i]], B[i + 1] - gap(i + 1)) : want[xs[i]];
    xs.forEach((x, i) => cy[x] = (A[i] + B[i]) / 2);
    for (let i = 1; i < m; i++) cy[xs[i]] = Math.max(cy[xs[i]], cy[xs[i - 1]] + gap(i));
  });
  { // close empty horizontal bands across all columns
    const iv = Object.keys(cy).map(x => [cy[x] - hgt(x) / 2, cy[x] + hgt(x) / 2]).sort((a, b) => a[0] - b[0]);
    const cuts = []; let end = iv[0][1];
    iv.forEach(([l, r]) => { if (l - end > 3 * RG) cuts.push([end, l - end - 3 * RG]); end = Math.max(end, r); });
    Object.keys(cy).forEach(x => { cy[x] -= cuts.filter(([at]) => cy[x] > at).reduce((t, c) => t + c[1], 0); });
  }
  const y0 = Math.min(...Object.keys(cy).map(x => cy[x] - hgt(x) / 2)) - 24;
  const mid = {}; Object.keys(cy).forEach(x => mid[x] = cy[x] - y0);
  const cx0 = x => 14 + col[x] * (BW + CG);
  const H = Math.max(...Object.keys(mid).map(x => mid[x] + hgt(x) / 2)) + 20, W = (cs[cs.length - 1] + 1) * (BW + CG) + 20;
  const top = x => mid[x] - BH / 2;
  // arrow ends spread along each box's right (out) and left (in) edge, aimed at the box at the other end
  const outp = {}, inp = {}, py = {};
  paths.forEach((q, k) => { (outp[q.p[0]] ||= []).push(k); (inp[q.p[q.p.length - 1]] ||= []).push(k); });
  const aim = (ks, x, key, side) => {
    const lo = top(x) + 8, hi = top(x) + BH - 8, sep = Math.min(10, (hi - lo) / Math.max(1, ks.length - 1));
    ks.sort((a, b) => key(a) - key(b));
    const want = ks.map(k => Math.max(lo, Math.min(hi, key(k)))), A = [], B = [];
    want.forEach((w, i) => A.push(i ? Math.max(w, A[i - 1] + sep) : w));
    for (let i = ks.length - 1; i >= 0; i--) B[i] = i < ks.length - 1 ? Math.min(want[i], B[i + 1] - sep) : want[i];
    ks.forEach((k, i) => py[k + side] = Math.max(lo, Math.min(hi, (A[i] + B[i]) / 2)));
  };
  Object.entries(outp).forEach(([x, ks]) => aim(ks, x, k => mid[paths[k].p[1]], "o"));
  Object.entries(inp).forEach(([x, ks]) => aim(ks, x, k => paths[k].p.length > 2 ? mid[paths[k].p[paths[k].p.length - 2]] : py[k + "o"], "i"));
  const o = [`<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${W} ${H}" width="${W}" height="${H}" font-family="LM Roman, Latin Modern Roman, CMU Serif, Times New Roman, serif">`,
    '<defs><marker id="ar" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0,0L10,5L0,10z" fill="#000"/></marker></defs>'];
  paths.forEach(({p, e}, k) => {
    const a = p[0], b = p[p.length - 1];
    if (col[b] <= col[a]) return;   // only a cycle could do this; render refuses cycles in the file
    const pts = [[cx0(a) + BW, py[k + "o"]]];
    p.slice(1, -1).forEach(d => pts.push([cx0(d), mid[d]], [cx0(d) + BW, mid[d]]));
    pts.push([cx0(b) - 3, py[k + "i"]]);
    let dp = `M${pts[0][0]},${pts[0][1]}`;
    for (let i = 0; i + 1 < pts.length; i++) {
      const [x1, y1] = pts[i], [x2, y2] = pts[i + 1];
      if (i % 2) dp += ` L${x2},${y2}`; else { const kk = (x2 - x1) / 2; dp += ` C${x1 + kk},${y1} ${x2 - kk},${y2} ${x2},${y2}`; }
    }
    const ka = N[a].kind, kb = N[b].kind;
    const dash = ka === "bridge" || kb === "bridge" ? ' stroke-dasharray="5,4"' : e.via ? ' stroke-dasharray="2,3"' : "";
    const stroke = ka === "more" ? "#9a9a9a" : "#000";
    o.push(`<path d="${dp}" fill="none" stroke="${stroke}" stroke-width="0.9"${dash} marker-end="url(#ar)"/>`);
    if (e.via) o.push(`<text x="${(pts[0][0] + pts[1][0]) / 2}" y="${(pts[0][1] + pts[1][1]) / 2 - 5}" font-size="12" text-anchor="middle" fill="#4d4d4d">+${e.via} steps</text>`);
  });
  const wrap = t => { const out = []; let line = "";
    t.split(" ").forEach(w => { if ((line + " " + w).trim().length > 30) { if (line) out.push(line); line = w; } else line = (line + " " + w).trim(); });
    if (line) out.push(line); if (out.length > 3) { out.length = 3; out[2] += "…"; } return out; };
  nodes.forEach(n => {
    const x = cx0(n.id), y = top(n.id);
    const k = !succ[n.id].length && n.kind === "map" ? "goal" : n.kind;
    const [fill, line, dash] = STY[k] || STY.user, sw = k === "goal" ? 2.4 : n.kind === "user" ? 1.6 : 0.8;
    const tip = n.label + (n.note ? " — " + n.note : "") + (n.kind === "more" ? ` (opened from the map; ${n.size} steps beneath it)` : "");
    o.push(`<g><title>${esc(tip)}</title><rect x="${x}" y="${y}" width="${BW}" height="${BH}" rx="4" fill="${fill}" stroke="${line}" stroke-width="${sw}"${dash ? ` stroke-dasharray="${dash}"` : ""}/>`);
    const ls = wrap(n.label), c0 = y + BH / 2 - (ls.length - 1) * 7.5;
    ls.forEach((l, i) => o.push(`<text x="${x + BW / 2}" y="${c0 + i * 15 + 4.5}" font-size="12.5" text-anchor="middle" fill="${n.kind === "more" ? "#4d4d4d" : "#000"}">${esc(l)}</text>`));
    o.push("</g>");
    const nk = kidsOf(n).length;
    if (nk) {   // open or close what feeds it
      const t = opened.has(n.id) ? "−" : "+" + nk, w = 12 + 7 * t.length;
      o.push(`<g class="tg" data-id="${esc(n.id)}"><title>${opened.has(n.id) ? "Close what was opened here" : "Show everything in the map that feeds this step (" + nk + ")"}</title>` +
             `<rect x="${x + 8}" y="${y - 9}" width="${w}" height="18" rx="0" fill="#fff" stroke="#000" stroke-width="0.6"/>` +
             `<text x="${x + 8 + w / 2}" y="${y + 4}" font-size="12" text-anchor="middle" fill="#000">${t}</text></g>`);
    }
  });
  o.push("</svg>");
  const box = document.getElementById("wrap"), sx = box.scrollLeft, sy = box.scrollTop;
  box.innerHTML = o.join("");
  box.scrollLeft = sx; box.scrollTop = sy;
  box.querySelectorAll(".tg").forEach(g => g.addEventListener("click", () => {
    const id = g.dataset.id; opened.has(id) ? collapse(id) : expand(id); draw(); }));
}
draw();
</script></body></html>'''


def cmd_render(a, N, parents, kids, size):
    d = json.load(open(a.dag))
    nodes = {n["id"]: n for n in d["nodes"]}
    errors, warns = [], []
    for n in d["nodes"]:
        if n.get("kind") not in ("user", "map", "bridge"):
            errors.append(f"node {n['id']}: kind must be user, map or bridge")
        if n.get("map_id"):
            if n["map_id"] not in N:
                errors.append(f"node {n['id']}: map_id {n['map_id']} is not in the map")
            elif n.get("kind") == "map" and n.get("label") != N[n["map_id"]]["label"]:
                if n.get("label"):
                    warns.append(f"node {n['id']}: label replaced by the map's exact label")
                n["label"] = N[n["map_id"]]["label"]
        elif n.get("kind") == "map":
            errors.append(f"node {n['id']}: a map node needs a map_id")
    for e in d["edges"]:
        for k in ("from", "to"):
            if e[k] not in nodes:
                errors.append(f"edge {e['from']} -> {e['to']}: no node {e[k]}")
    E = [(e["from"], e["to"]) for e in d["edges"] if e["from"] in nodes and e["to"] in nodes and e["from"] != e["to"]]
    via = {(e["from"], e["to"]): e.get("via", 0) for e in d["edges"]}
    succ, pred = collections.defaultdict(list), collections.defaultdict(list)
    for x, y in E:
        succ[x].append(y); pred[y].append(x)
    state = {}
    def cyc(x, stack):
        state[x] = 1
        for y in succ[x]:
            if state.get(y) == 1:
                errors.append(f"cycle: {' -> '.join(stack + [x, y])}")
            elif not state.get(y):
                cyc(y, stack + [x])
        state[x] = 2
    for x in nodes:
        if not state.get(x):
            cyc(x, [])
    ends = [x for x in nodes if not succ[x]]
    tops = [x for x in ends if nodes[x].get("map_id") == "goal-good-future"]
    if not tops:
        warns.append('the graph does not end at "AI goes well" (map_id goal-good-future)')
    for x in ends:
        if x not in tops:
            warns.append(f"loose end: {nodes[x]['label']!r} leads nowhere")
    for w in warns:
        print("warning:", w, file=sys.stderr)
    if errors:
        for e in errors:
            print("error:", e, file=sys.stderr)
        sys.exit(1)
    # the map below the graph's map steps, so the reader can open any of them layer by layer (+), in the page
    # (up to DEPTH layers below each, the KIDS biggest children of each step; enough to explore, small enough to share)
    DEPTH, KIDS = 4, 30
    want = [n["map_id"] for n in d["nodes"] if n.get("map_id")]
    top_kids = {x: sorted(kids[x], key=lambda c: -size[c])[:KIDS] for x in N if kids[x]} if want else {}
    idx, layer = {}, list(dict.fromkeys(want))
    for x in layer:
        idx.setdefault(x, len(idx))
    for _ in range(DEPTH):
        nxt = []
        for x in layer:
            for c in top_kids.get(x, []):
                if c not in idx:
                    idx[c] = len(idx); nxt.append(c)
        layer = nxt
    ids = sorted(idx, key=idx.get)
    M = {"id": ids, "label": [N[x]["label"] for x in ids], "kind": [kind(N[x])[0] for x in ids],
         "kids": [[idx[c] for c in top_kids.get(x, []) if c in idx] for x in ids], "size": [size[x] for x in ids],
         "more": [max(0, len(kids[x]) - len([c for c in top_kids.get(x, []) if c in idx])) for x in ids]}
    data = {"nodes": [{k: n.get(k) for k in ("id", "label", "kind", "map_id", "note") if n.get(k) is not None} for n in d["nodes"]],
            "edges": [[x, y, via.get((x, y), 0)] for x, y in E], "map": M}
    legend = ('<p class="lg"><span style="background:#eef4f0;border:1.6px solid #1f6b3a"></span>Your steps '
              '<span style="background:#fff;border:0.8px solid #000"></span>Steps already in the map '
              '<span style="background:#fff;border:1px dashed #000"></span>Missing steps written to connect them '
              '<span style="background:#fff;border:2.4px solid #000"></span>Where the map ends '
              '<span style="background:#fff;border:1px dotted #9a9a9a"></span>Opened from the map</p>'
              '<p class="hint">Press <b>+</b> on a map step to add everything in the map that feeds it; the added steps can be opened in turn. <b>−</b> closes them again.</p>')
    notes = "".join(f"<li><b>{html.escape(n['label'])}</b>: {html.escape(n['note'])}</li>" for n in d["nodes"] if n.get("note"))
    summary = "".join(f"<p>{html.escape(p)}</p>" for p in d.get("summary", []))
    page = (PAGE.replace("@TITLE@", html.escape(d.get("title", "Theory of change"))).replace("@SUMMARY@", summary).replace("@LEGEND@", legend)
            .replace("@NOTES@", f'<h2 style="font-size:17px">Notes</h2><ul>{notes}</ul>' if notes else "")
            .replace("@DATA@", json.dumps(data, ensure_ascii=False).replace("</", "<\\/")))
    out = a.out or os.path.splitext(a.dag)[0] + ".html"
    open(out, "w").write(page)
    mm = ["flowchart LR"] + [f'  {x}["{n["label"].replace(chr(34), chr(39))}"]' for x, n in nodes.items()] + [f'  {x} -. "+{via[(x, y)]} steps" .-> {y}' if via.get((x, y)) else f"  {x} --> {y}" for x, y in E]
    open(os.path.splitext(out)[0] + ".mmd", "w").write("\n".join(mm) + "\n")
    print(f"wrote {out} and {os.path.splitext(out)[0]}.mmd ({len(nodes)} steps, {len(E)} links)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--map", default="")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("search"); s.add_argument("query"); s.add_argument("-n", type=int, default=12)
    s = sub.add_parser("node"); s.add_argument("id"); s.add_argument("--tocs", type=int, default=10)
    s.add_argument("--kids", type=int, default=25, help="how many of the steps that feed it to list")
    s = sub.add_parser("up"); s.add_argument("id")
    s = sub.add_parser("down"); s.add_argument("id"); s.add_argument("--depth", type=int, default=2); s.add_argument("--max", type=int, default=10)
    sub.add_parser("top")
    s = sub.add_parser("entry"); s.add_argument("ids", nargs="+")
    s = sub.add_parser("render", help="check and draw a DAG file: nodes [{id, label, kind: user|map|bridge, map_id, note}], "
                       "edges [{from, to, via}] pointing along 'leads to'; see PROMPT.md"); s.add_argument("dag"); s.add_argument("--out")
    a = ap.parse_args()
    N, parents, kids, size = load(a.map)
    {"search": cmd_search, "node": cmd_node, "up": cmd_up, "down": cmd_down, "top": cmd_top, "entry": cmd_entry, "render": cmd_render}[a.cmd](a, N, parents, kids, size)


if __name__ == "__main__":
    main()
