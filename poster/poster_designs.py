"""Three poster designs for the full map (Jason, 2026-12-15), drawn from a map JSON (the full-size mock until the real
map exists).

Usage: python scripts/phase3/poster_designs.py --graph MAP.json --design burst|fan|rosettes [--out DIR] [--inches 40] [--dpi 150]
Writes DIR/poster-<design>.pdf (print) and .png.

Brief (Jason): white ground, a chosen colour scheme; straight, natural-looking lines (the Opte Project map of the
Internet, The Great Tree of Life); space between areas; each labelled group coloured so its size can be seen; labels
only on the root, the four branches and their children (27), short name (before the colon) where there is one,
otherwise the full label. Below the labelled levels the data may be a mock: only the shape matters there.

- burst (Opte): each labelled group is an organic burst of straight lines around its own centre; the bursts sit
  apart, around their branch hub, around the root. Saturated colours on white.
- fan (The Great Tree of Life): the tree fans up from the root at the bottom; each labelled group owns an angular band
  with a pale wash behind it, gaps between groups and wider gaps between branches; lines thin with depth.
- rosettes (Posavec, Literary Organism and (En)tangled Word Bank): each labelled group is its own rosette, area
  proportional to its steps, crisp radial geometry, muted coral, sage, sand and slate colouring the next level down;
  rosettes are grouped under their branch.
"""
import argparse, collections, colorsys, json, math, os, random, textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.collections import LineCollection, PolyCollection  # noqa: E402
from matplotlib import patheffects  # noqa: E402

plt.rcParams.update({"font.family": "serif", "font.serif": ["cmr10", "DejaVu Serif"], "mathtext.fontset": "cm",
                     "axes.formatter.use_mathtext": True, "axes.unicode_minus": False})
ROOT_ID = "goal-good-future"
BRANCH_ORDER = ["Support", "S-risk", "X-risk", "Flourishing"]   # the tiny S-risk sits between the two big branches, so branch labels have room


def short(label):
    return label.split(":")[0].strip() if ":" in label else label


# ---------------------------------------------------------------- data
def load(path):
    g = json.load(open(path))
    N = {n["id"]: n for n in g["nodes"]}
    parent = {}
    for e in g["edges"]:
        s, t = e["source"], e["target"]
        if s in N and t in N and s not in parent and s != t:
            parent[s] = t
    kids = collections.defaultdict(list)
    for c, p in parent.items():
        kids[p].append(c)
    size = {}
    order = [ROOT_ID]
    for x in order:
        order.extend(kids[x])
    for x in reversed(order):
        # "hidden": steps a thinned map left out beneath this node (if any), so line widths still show the full sizes
        size[x] = (0 if N[x].get("taxonomy") else 1) + N[x].get("hidden", 0) + sum(size[c] for c in kids[x])
    for p in list(kids):
        kids[p] = [c for c in kids[p] if size.get(c, 0) > 0]
    depth = {ROOT_ID: 0}
    for x in order:
        for c in kids[x]:
            depth[c] = depth[x] + 1
    return N, kids, size, depth


def groups(N, kids, size):
    """The labelled structure: branches (level 1) in a fixed order, each with its groups (level 2). Steps placed
    directly under a branch form one unlabelled group of their own."""
    out = []
    lvl1 = {short(N[b]["label"]): b for b in kids[ROOT_ID] if N[b].get("taxonomy")}
    for name in BRANCH_ORDER:
        b = lvl1.get(name)
        if not b:
            continue
        gs = [c for c in kids[b] if N[c].get("taxonomy")]
        loose = [c for c in kids[b] if not N[c].get("taxonomy")]
        items = [{"id": c, "label": short(N[c]["label"]), "members": kids[c] or [c], "size": size[c]} for c in gs]
        if loose:
            items.append({"id": b + "#loose", "label": "", "members": loose, "size": sum(size[c] for c in loose)})
        out.append({"id": b, "name": name, "items": items, "size": sum(i["size"] for i in items)})
    return out


def sub_colour(base, k, n, spread=0.30):
    """Shade k of n around a base colour, so the next level down shows inside a group."""
    r, g, b = matplotlib.colors.to_rgb(base)
    h, l, s = colorsys.rgb_to_hls(r, g, b)
    if n <= 1:
        return (r, g, b)
    t = (k / (n - 1)) - 0.5
    return colorsys.hls_to_rgb(h, min(0.88, max(0.18, l + spread * t)), s)


def wrap(text, width):
    return "\n".join(textwrap.wrap(text, width)) if len(text) > width else text


# ---------------------------------------------------------------- palettes (one colour per labelled group)
PALETTES = {
    # saturated, for the burst on white (Opte's luminous colours, toned for paper)
    "burst": {"Loss of control": "#d1345b", "Misuse": "#f08a24", "Concentration of power": "#9c2f6b", "Disempowerment": "#e3b505",
              "War": "#7a1f2b", "Accidents": "#ef6f6c",
              "People": "#1b9aaa", "Resources": "#4e8a3e", "Time and labour": "#2a6f97", "Knowledge": "#3a5ba0",
              "Influence": "#06a77d", "Governance": "#5f4bb6",
              "S-risk": "#6c3483", "Flourishing": "#b8860b", "Support": "#1b6f8a", "X-risk": "#b8233c"},
    # Great Tree of Life pastels, deeper for lines
    "fan": {"Loss of control": "#c8553d", "Misuse": "#e08e45", "Concentration of power": "#b0496b", "Disempowerment": "#d4a24c",
            "War": "#8c4a5c", "Accidents": "#e17a6a",
            "People": "#4f9d8e", "Resources": "#7aa35a", "Time and labour": "#3f7f9f", "Knowledge": "#5b7fbf",
            "Influence": "#45a07a", "Governance": "#7a6bb3",
            "S-risk": "#8a63a8", "Flourishing": "#c39b2e", "Support": "#3f8a8a", "X-risk": "#b85042"},
    # (En)tangled Word Bank: coral, sage, sand, slate (the level below is shaded inside each rosette)
    "rosettes": {"X-risk": "#e07a5f", "Support": "#6a9f8a", "Flourishing": "#c9a66b", "S-risk": "#7d6b91"},
}
FALLBACK = {"Support": ["#4f9d8e", "#7aa35a", "#3f7f9f", "#5b7fbf", "#45a07a", "#7a6bb3"],
            "Flourishing": ["#c39b2e", "#b5873a", "#a8a04a", "#d4b25e", "#9c7a2e", "#c7a878", "#8c8a3a", "#b89c4e"],
            "S-risk": ["#8a63a8", "#a07cc5", "#5d4b8a"], "X-risk": ["#c8553d", "#e08e45", "#b0496b", "#d4a24c", "#8c4a5c", "#e17a6a"]}


def colour_of(design, branch, item, k):
    pal = PALETTES[design]
    if item["label"] in pal:
        return pal[item["label"]]
    if design == "rosettes":
        return pal.get(branch, "#888888")
    if not item["label"]:
        return "#9a9a9a"
    fb = FALLBACK.get(branch, ["#888888"])
    return fb[k % len(fb)]


# ---------------------------------------------------------------- shared radial layout of one subtree
def radial(kids, size, members, a0, a1, r0, r1, rng, jitter=0.35, rlen=None, crisp=False, taper=None):
    """Lay out the subtrees `members` inside the angular wedge [a0, a1] between radii r0 and r1 (polar coordinates).
    Each node's children share its wedge in proportion to their sizes; radius grows by depth. Returns segments
    (x1, y1, x2, y2, depth_from_top, subtree size, index of the member subtree it belongs to)."""
    segs = []
    depthmax = 1
    stack = [(m, 1) for m in members]
    while stack:
        x, d = stack.pop()
        depthmax = max(depthmax, d)
        stack.extend((c, d + 1) for c in kids[x])
    step = (r1 - r0) / depthmax
    if taper:
        q = taper
        rlen = lambda d: (r1 - r0) * (1 - q) * q ** (d - 1) / (1 - q ** depthmax)
    def place(xs, lo, hi, pr, pa, d, top):
        tot = sum(size[c] for c in xs) or 1
        a = lo
        order = sorted(xs, key=lambda c: -size[c])
        if not crisp:   # alternate big and small so wedges do not read as a sorted fan
            order = order[0::2] + order[1::2][::-1]
        for i, c in enumerate(order):
            w = (hi - lo) * size[c] / tot
            pad = w * 0.06
            mid = a + w / 2
            ca = mid if crisp else pa + (mid - pa) * 0.65 + rng.uniform(-jitter, jitter) * w / 2
            cr = pr + step * (1 if crisp else rng.uniform(0.7, 1.3)) if rlen is None else pr + rlen(d) * (1 if crisp else rng.uniform(0.75, 1.25))
            t = i if top is None else top
            segs.append((pr * math.cos(pa), pr * math.sin(pa), cr * math.cos(ca), cr * math.sin(ca), d, size[c], t))
            if kids[c]:
                place(kids[c], a + pad, a + w - pad, cr, ca, d + 1, t)
            a += w
    import sys
    sys.setrecursionlimit(100000)
    place(members, a0, a1, r0, (a0 + a1) / 2, 1, None)
    return segs, depthmax


def draw_segments(ax, segs, colours, base_lw, alpha, maxsize):
    lines = [((s[0], s[1]), (s[2], s[3])) for s in segs]
    widths = [base_lw * max(0.06, (s[5] / maxsize) ** 0.42) for s in segs]
    order = sorted(range(len(segs)), key=lambda i: -segs[i][5])   # thick first, fine lines on top
    ax.add_collection(LineCollection([lines[i] for i in order], colors=[colours[i] for i in order],
                                     linewidths=[widths[i] for i in order], alpha=alpha, capstyle="round", zorder=3))


HALO = [patheffects.withStroke(linewidth=4, foreground="white")]


# ---------------------------------------------------------------- design B: fan
def design_fan(N, kids, size, G, fig, ax, rng):
    PT = fig.get_size_inches()[0] * 72 / 3.2   # points per layout unit (x range 3.2)
    total = sum(b["size"] for b in G)
    span0, span1 = math.radians(174), math.radians(6)
    gap_item, gap_branch = math.radians(0.7), math.radians(3.2)
    n_items = sum(len(b["items"]) for b in G)
    free = (span0 - span1) - gap_item * (n_items - len(G)) - gap_branch * (len(G) - 1)
    minw = math.radians(1.1)
    weights = {i["id"]: i["size"] ** 0.92 for b in G for i in b["items"]}
    wsum = sum(weights.values())
    R0, R1, R = 0.10, 0.36, 1.0
    a = span0
    segs, cols, bands, labels = [], [], [], []
    for bi, b in enumerate(G):
        b_lo = a
        for k, it in enumerate(b["items"]):
            w = max(minw, free * weights[it["id"]] / wsum)
            lo, hi = a - w, a
            base = colour_of("fan", b["name"], it, k)
            s, dm = radial(kids, size, it["members"], hi, lo, R1, R, rng, jitter=0.55, taper=0.84)   # angles run clockwise
            subs = sorted({x[6] for x in s})
            for x in s:
                segs.append(x); cols.append(sub_colour(base, subs.index(x[6]), len(subs), 0.22))
            mid = (lo + hi) / 2
            # trunk: branch hub to the group's base
            bands.append((lo, hi, base))
            it.update(lo=lo, hi=hi, mid=mid, colour=base)
            a = lo - gap_item
        a = a + gap_item - gap_branch
        b.update(lo=a + gap_branch, hi=b_lo)
    trunk = []
    for b in G:
        bm = (b["lo"] + b["hi"]) / 2
        hub = (R0 * math.cos(bm), R0 * math.sin(bm))
        trunk.append(((0, 0), hub, 7.5 * (b["size"] / total) ** 0.5 + 1.2, "#4a4a4a"))
        for it in b["items"]:
            trunk.append((hub, (R1 * math.cos(it["mid"]), R1 * math.sin(it["mid"])), 5.5 * (it["size"] / total) ** 0.5 + 0.6, it["colour"]))
        b["hub"] = hub
    # pale washes behind each group (Great Tree of Life's coloured clades)
    polys = []
    for lo, hi, c in bands:
        n = 40
        outer = [((R + 0.012) * math.cos(lo + (hi - lo) * t / n), (R + 0.012) * math.sin(lo + (hi - lo) * t / n)) for t in range(n + 1)]
        inner = [((R1 - 0.01) * math.cos(hi - (hi - lo) * t / n), (R1 - 0.01) * math.sin(hi - (hi - lo) * t / n)) for t in range(n + 1)]
        polys.append((outer + inner, c))
    ax.add_collection(PolyCollection([p for p, _ in polys], facecolors=[matplotlib.colors.to_rgba(c, 0.10) for _, c in polys],
                                     edgecolors="none", zorder=1))
    for (p, q, lw, c) in trunk:
        ax.plot([p[0], q[0]], [p[1], q[1]], color=c, lw=lw, solid_capstyle="round", zorder=4, alpha=0.9)
    draw_segments(ax, segs, cols, 3.6, 0.6, max(s[5] for s in segs))
    # labels: groups at the rim, radial; branches near their hubs; the root below
    for b in G:
        for it in b["items"]:
            if not it["label"]:
                continue
            ang = it["mid"]
            share = it["size"] / total
            txt = wrap(it["label"], 34)
            nl = txt.count("\n") + 1
            arc_pt = abs(it["hi"] - it["lo"]) * (R + 0.03) * PT
            fs = max(9, min(34, 13 + 120 * share ** 0.5, arc_pt / (nl * 1.25)))
            deg = math.degrees(ang)
            right = deg < 90
            rot = deg if right else deg - 180
            ax.text((R + 0.03) * math.cos(ang), (R + 0.03) * math.sin(ang), txt, rotation=rot, rotation_mode="anchor",
                    ha="left" if right else "right", va="center", fontsize=fs, color=matplotlib.colors.to_rgb(it["colour"]),
                    linespacing=0.95, zorder=6)
        bm = (b["lo"] + b["hi"]) / 2
        bd = math.degrees(bm)
        right = bd < 90   # set along the branch's trunk, reading outward
        ax.text((R0 + 0.02) * math.cos(bm), (R0 + 0.02) * math.sin(bm), b["name"], ha="left" if right else "right", va="center",
                fontsize=28, color="#222222", rotation=bd if right else bd - 180, rotation_mode="anchor", zorder=7, path_effects=HALO)
    ax.text(0, -0.045, "AI goes well", ha="center", va="top", fontsize=58, color="#111111", zorder=7)
    ax.set_xlim(-1.6, 1.6); ax.set_ylim(-0.16, 1.55)


# ---------------------------------------------------------------- design A: burst
def relax(discs, fixed, iters=3000, margin=0.06, spring=0.02):
    """Push discs apart (keeping `margin` between them) while springs pull each to its anchor."""
    for _ in range(iters):
        moved = 0
        for i, a in enumerate(discs):
            if i in fixed:
                continue
            fx = (a["ax"] - a["x"]) * spring; fy = (a["ay"] - a["y"]) * spring
            for j, b in enumerate(discs):
                if i == j:
                    continue
                dx, dy = a["x"] - b["x"], a["y"] - b["y"]
                d = math.hypot(dx, dy) or 1e-6
                need = a["r"] + b["r"] + margin
                if d < need:
                    push = (need - d) * (0.5 if j not in fixed else 1.0)
                    fx += dx / d * push; fy += dy / d * push
            a["x"] += fx * 0.5; a["y"] += fy * 0.5
            moved = max(moved, abs(fx) + abs(fy))
        if moved < 1e-5:
            break


def design_burst(N, kids, size, G, fig, ax, rng):
    total = sum(b["size"] for b in G)
    k = 1.55 / math.sqrt(total)            # disc radius per sqrt(step)
    discs = [{"x": 0, "y": 0, "r": 0.55, "ax": 0, "ay": 0, "kind": "root"}]
    a = math.pi * 0.85
    hubs = []
    for b in G:
        share = b["size"] / total
        bm = a - math.pi * share
        a -= 2 * math.pi * share
        hub = {"x": 1.05 * math.cos(bm), "y": 1.05 * math.sin(bm), "r": 0.3, "ax": 1.05 * math.cos(bm), "ay": 1.05 * math.sin(bm), "kind": "hub", "b": b}
        discs.append(hub); hubs.append(hub)
        n = len(b["items"])
        for j, it in enumerate(sorted(b["items"], key=lambda i: -i["size"])):
            ang = bm + (j - (n - 1) / 2) * min(0.5, 2 * math.pi * share / max(1, n))
            dist = 1.05 + 0.45 + k * math.sqrt(it["size"])
            fs = max(13, min(34, 13 + 110 * (it["size"] / total) ** 0.5)); lab = wrap(it["label"], 26) if it["label"] else ""
            lab = wrap(it["label"], 22) if it["label"] else ""
            lw_ = max((len(l) for l in lab.split("\n")), default=0) * fs * 0.5 / 480; lh = (lab.count("\n") + 1) * fs * 1.2 / 480 if lab else 0
            rb = max(0.07, k * math.sqrt(it["size"]))
            it.update(rb=rb, lh=lh, fs=fs)
            discs.append({"x": dist * math.cos(ang), "y": dist * math.sin(ang), "r": max(rb, lw_ / 2) + lh + 0.04,
                          "ax": hub["x"] + 0.45 * math.cos(ang), "ay": hub["y"] + 0.45 * math.sin(ang), "kind": "item", "it": it, "b": b, "hub": hub})
    relax(discs, fixed={0}, margin=0.03, iters=3000)
    relax(discs, fixed={0}, margin=0.03, iters=3000, spring=0.0)   # then separate only, so nothing overlaps
    bad = sum(1 for i, a in enumerate(discs) for b in discs[i + 1:] if math.hypot(a["x"] - b["x"], a["y"] - b["y"]) < a["r"] + b["r"] - 1e-3)
    print("burst: overlapping discs after packing:", bad)
    segs, cols, trunk = [], [], []
    for d in discs:
        if d["kind"] == "hub":
            trunk.append(((0, 0), (d["x"], d["y"]), 7 * (d["b"]["size"] / total) ** 0.5 + 1.5, "#3a3a3a"))
        if d["kind"] != "item":
            continue
        it, b = d["it"], d["b"]
        base = colour_of("burst", b["name"], it, b["items"].index(it))
        it["colour"] = base
        trunk.append(((d["hub"]["x"], d["hub"]["y"]), (d["x"], d["y"]), 5 * (it["size"] / total) ** 0.5 + 0.8, base))
        rr = it["rb"]
        s, dm = radial(kids, size, it["members"], 0, 2 * math.pi, 0, rr, rng, jitter=0.9,
                       rlen=lambda dd, r=rr: r * 0.22 * 0.82 ** (dd - 1))
        subs = sorted({x[6] for x in s})
        for x in s:
            segs.append((x[0] + d["x"], x[1] + d["y"], x[2] + d["x"], x[3] + d["y"], x[4], x[5], x[6]))
            cols.append(sub_colour(base, subs.index(x[6]), len(subs), 0.26))
    for (p, q, lw, c) in trunk:
        ax.plot([p[0], q[0]], [p[1], q[1]], color=c, lw=lw, solid_capstyle="round", zorder=2, alpha=0.85)
    draw_segments(ax, segs, cols, 3.4, 0.6, max(s[5] for s in segs))
    for d in discs:
        if d["kind"] == "item" and d["it"]["label"]:
            it = d["it"]
            fs = it["fs"]
            ax.text(d["x"], d["y"] - it["rb"] - 0.02, wrap(it["label"], 22), ha="center", va="top",
                    fontsize=fs, color=matplotlib.colors.to_rgb(it["colour"]), linespacing=0.95, zorder=6, path_effects=HALO)
        if d["kind"] == "hub":
            ax.text(d["x"], d["y"], d["b"]["name"], ha="center", va="center", fontsize=40, color="#1f1f1f", zorder=7, path_effects=HALO)
    ax.text(0, 0, "AI goes well", ha="center", va="center", fontsize=46, color="#111111", zorder=7, path_effects=HALO)
    xs = [d["x"] - d["r"] for d in discs] + [d["x"] + d["r"] for d in discs]
    ys = [d["y"] - d["r"] for d in discs] + [d["y"] + d["r"] for d in discs]
    pad = 0.35
    cx, cy = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
    half = max(max(xs) - min(xs), (max(ys) - min(ys)) * 1.4) / 2 + pad
    ax.set_xlim(cx - half, cx + half); ax.set_ylim(cy - half / 1.4, cy + half / 1.4)


# ---------------------------------------------------------------- design C: rosettes
def design_rosettes(N, kids, size, G, fig, ax, rng):
    total = sum(b["size"] for b in G)
    k = 1.45 / math.sqrt(total)
    W = 4.6
    G = sorted(G, key=lambda b: -b["size"])                                  # page width in layout units
    x, y = 0.0, 0.0
    rows = []
    placed = []
    for b in G:
        items = sorted(b["items"], key=lambda i: -i["size"])
        y -= 0.20
        ax.text(0, y, b["name"], ha="left", va="top", fontsize=46, color=PALETTES["rosettes"].get(b["name"], "#333"))
        y -= 0.20
        x, rowh, row = 0.0, 0.0, []
        for it in items:
            r = max(0.09, k * math.sqrt(it["size"]))
            cell = 2 * r + 0.22
            if x + cell > W and row:
                y -= rowh; x, rowh, row = 0.0, 0.0, []
            placed.append((x + cell / 2, y - r - 0.03, r, it, b))
            row.append(it); x += cell; rowh = max(rowh, 2 * r + 0.30)
        y -= rowh
    segs, cols = [], []
    for cx, cy, r, it, b in placed:
        base = PALETTES["rosettes"].get(b["name"], "#888")
        s, dm = radial(kids, size, it["members"], 0, 2 * math.pi, 0, r, rng, crisp=True)
        subs = sorted({x[6] for x in s})
        # Posavec's colouring: each first-level sub-branch its own muted hue, from the branch's family
        fam = ["#d9603f", "#4f8a73", "#c08a3e", "#5d7596", "#b56d88", "#7f8c3d", "#8a8a8a", "#cf8f55"]
        start = {"X-risk": 0, "Support": 1, "Flourishing": 2, "S-risk": 3}.get(b["name"], 0)
        for xseg in s:
            c = fam[(start + subs.index(xseg[6])) % len(fam)]
            segs.append((xseg[0] + cx, xseg[1] + cy, xseg[2] + cx, xseg[3] + cy, xseg[4], xseg[5], xseg[6]))
            cols.append(c)
        if it["label"]:
            fs = max(13, min(30, 12 + 100 * (it["size"] / total) ** 0.5))
            ax.text(cx, cy - r - 0.05, wrap(it["label"], max(16, int(2 * r * 34))), ha="center", va="top", fontsize=fs, color="#2b2b2b", linespacing=0.95)
    draw_segments(ax, segs, cols, 3.4, 1.0, max(s[5] for s in segs))
    ax.text(W, 0.02, "AI goes well", ha="right", va="bottom", fontsize=64, color="#111111")
    ax.set_xlim(-0.1, W + 0.1); ax.set_ylim(y - 0.1, 0.30)


DESIGNS = {"burst": design_burst, "fan": design_fan, "rosettes": design_rosettes}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--graph", required=True); ap.add_argument("--design", required=True, choices=list(DESIGNS))
    ap.add_argument("--out", default="site/poster-designs"); ap.add_argument("--inches", type=float, default=40)
    ap.add_argument("--dpi", type=int, default=150); ap.add_argument("--seed", type=int, default=3)
    a = ap.parse_args()
    N, kids, size, depth = load(a.graph)
    G = groups(N, kids, size)
    rng = random.Random(a.seed)
    aspect = {"burst": 1 / 1.4, "fan": 1.48 / 2.84, "rosettes": None}[a.design]
    fig = plt.figure(figsize=(a.inches, a.inches * (aspect or 1.3)))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_axis_off(); ax.set_aspect("equal")
    DESIGNS[a.design](N, kids, size, G, fig, ax, rng)
    if aspect is None:   # rosettes: page height follows the layout
        x0, x1 = ax.get_xlim(); y0, y1 = ax.get_ylim()
        fig.set_size_inches(a.inches, a.inches * (y1 - y0) / (x1 - x0))
    os.makedirs(a.out, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(a.out, f"poster-{a.design}.{ext}"), dpi=a.dpi, facecolor="white")
    print("wrote", os.path.join(a.out, f"poster-{a.design}.pdf/png"), sum(b["size"] for b in G), "steps")


if __name__ == "__main__":
    main()
