"""The "flow" poster of the map (Jason, 2026-12-17).

Usage: python scripts/phase3/poster_flow.py --graph MAP.json [--out DIR] [--inches 40] [--dpi 150] [--name poster-flow]
Writes DIR/<name>.pdf (print) and .png.

Brief (Jason): white background; pastel colours; text only for the top few nodes; white space between sections;
natural flowing lines; colour roughly shows the group.

- The map surrounds "AI goes well" on every side. Each branch (X-risk, Support, Flourishing, S-risk) owns a sector of
  the circle, with wide gaps between branches and narrower gaps between the labelled groups inside one.
- Every edge is a smooth curve that leaves its parent and reaches its child heading outward (polar interpolation with
  an eased angle), so the subtrees flow like grass or river deltas instead of straight spokes.
- Each labelled group (the branches' children, 27 or so) gets its own pastel hue, taken from its place around the
  circle so neighbours shade into each other; the subtrees one level down vary the shade slightly. Colours are set in
  OKLCH so every hue has the same lightness on white.
- Labels: the root, the four branches and their groups only (short name before the colon where there is one); groups
  holding under 0.3% of the steps stay unlabelled.
"""
import argparse, math, os, random, sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402
from matplotlib import patheffects  # noqa: E402

sys.path.insert(0, os.path.dirname(__file__))
from poster_designs import ROOT_ID, groups, load, wrap  # noqa: E402

plt.rcParams.update({"font.family": "serif", "font.serif": ["cmr10", "DejaVu Serif"], "mathtext.fontset": "cm",
                     "axes.formatter.use_mathtext": True, "axes.unicode_minus": False})
MIN_LABEL = 0.003                                           # label groups holding at least 0.3% of the steps
HUES = {"X-risk": (0, 70), "Flourishing": (105, 165), "S-risk": (320, 345), "Support": (190, 290)}
HALO = [patheffects.withStroke(linewidth=5, foreground="white")]


# ---------------------------------------------------------------- colour
def oklch(L, C, h_deg):
    """OKLCH to an sRGB tuple (clipped)."""
    h = math.radians(h_deg)
    a, b = C * math.cos(h), C * math.sin(h)
    l_ = L + 0.3963377774 * a + 0.2158037573 * b
    m_ = L - 0.1055613458 * a - 0.0638541728 * b
    s_ = L - 0.0894841775 * a - 1.2914855480 * b
    l, m, s = l_ ** 3, m_ ** 3, s_ ** 3
    rgb = (4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s,
           -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s,
           -0.0041960863 * l - 0.7034186147 * m + 1.7076127010 * s)
    f = lambda x: 12.92 * x if x <= 0.0031308 else 1.055 * x ** (1 / 2.4) - 0.055
    return tuple(min(1.0, max(0.0, f(c))) for c in rgb)


# ---------------------------------------------------------------- layout
def lay_group(kids, size, members, lo, hi, r0, rad_of, rng):
    """Place the subtrees `members` in the wedge [lo, hi] starting at radius r0. Returns edges
    (r_parent, a_parent, r_child, a_child, subtree size, index of the level-3 subtree)."""
    edges = []
    sys.setrecursionlimit(100000)

    def place(xs, lo, hi, pr, pa, d, top):
        tot = sum(size[c] for c in xs) or 1
        order = sorted(xs, key=lambda c: -size[c])
        order = order[0::2][::-1] + order[1::2]          # biggest in the middle, smaller to each side
        a = lo
        for i, c in enumerate(order):
            w = (hi - lo) * size[c] / tot
            ca = a + w / 2
            cr = rad_of(d) + rng.uniform(-0.35, 0.35) * (rad_of(d + 1) - rad_of(d))
            t = i if top is None else top
            edges.append((pr, pa, cr, ca, size[c], t))
            if kids[c]:
                pad = w * 0.04
                place(kids[c], a + pad, a + w - pad, cr, ca, d + 1, t)
            a += w

    place(members, lo, hi, r0, (lo + hi) / 2, 1, None)
    return edges


def curve(r0, a0, r1, a1, n):
    """A flowing curve from (r0, a0) to (r1, a1): radius moves evenly, the angle eases in and out, so the line leaves
    and arrives heading outward."""
    t = np.linspace(0, 1, n)
    s = t * t * (3 - 2 * t)
    r = r0 + (r1 - r0) * t
    a = a0 + (a1 - a0) * s
    return np.column_stack([r * np.cos(a), r * np.sin(a)])


def max_depth(kids, xs):
    best, stack = 0, [(x, 1) for x in xs]
    while stack:
        x, d = stack.pop()
        best = max(best, d)
        stack.extend((c, d + 1) for c in kids[x])
    return best


# ---------------------------------------------------------------- the poster
def draw(N, kids, size, G, ax, rng, inches):
    f = inches / 40                                          # type scales with the page
    PT = inches * 72 / 2.84                                  # points per layout unit (the page spans 2.84 units)
    total = sum(b["size"] for b in G)
    gap_branch, gap_item = math.radians(8.0), math.radians(2.4)
    n_items = sum(len(b["items"]) for b in G)
    free = 2 * math.pi - gap_branch * len(G) - gap_item * (n_items - len(G))
    minw = math.radians(1.2)
    weights = {i["id"]: max(1, i["size"]) ** 0.85 for b in G for i in b["items"]}
    wsum = sum(weights.values())
    widths = {k: max(minw, free * v / wsum) for k, v in weights.items()}
    scale = free / sum(widths.values())
    widths = {k: v * scale for k, v in widths.items()}

    R_HUB, R_GROUP, R = 0.13, 0.30, 1.0
    D = max(max_depth(kids, it["members"]) for b in G for it in b["items"])
    q = 0.80                                                 # each level a little shorter than the one above

    def rad_maker(Dg):
        end = R_GROUP + (R - R_GROUP) * (Dg / D) ** 0.35     # shallow groups end a little short of the rim
        return lambda d: R_GROUP + (end - R_GROUP) * (1 - q ** d) / (1 - q ** (Dg + 1))

    # sectors, starting at the top and running clockwise; X-risk (the largest) is centred at the top
    order = sorted(G, key=lambda b: ["X-risk", "Flourishing", "S-risk", "Support"].index(b["name"])
                   if b["name"] in ("X-risk", "Flourishing", "S-risk", "Support") else 9)
    xr = order[0]
    xr_w = sum(widths[i["id"]] for i in xr["items"]) + gap_item * (len(xr["items"]) - 1)
    a = math.pi / 2 + xr_w / 2
    hue_pos = []                                             # (angle, item) for colouring around the wheel
    for b in order:
        b["hi"] = a
        for it in b["items"]:
            w = widths[it["id"]]
            it["hi"], it["lo"] = a, a - w
            it["mid"] = a - w / 2
            a -= w + gap_item
        a += gap_item
        b["lo"] = a
        a -= gap_branch
        b["mid"] = (b["lo"] + b["hi"]) / 2

    # colour: each branch owns a band of hues (X-risk corals to apricot, Flourishing greens, S-risk mauves, Support
    # aquas to periwinkle); its groups spread across that band in their order around the circle
    for b in order:
        h0, h1 = HUES.get(b["name"], (60, 60))
        n = len(b["items"])
        for k, it in enumerate(b["items"]):
            hue = h0 + (h1 - h0) * (k / (n - 1) if n > 1 else 0.5)
            it["hue"] = hue
            it["line"] = oklch(0.75, 0.10, hue)
            it["deep"] = oklch(0.50, 0.090, hue)
            if not it["label"]:
                it["line"], it["deep"] = oklch(0.82, 0.0, 0), oklch(0.5, 0.0, 0)

    # edges: root -> branch hubs -> groups -> subtrees
    paths, cols, lws = [], [], []
    maxsize = max(it["size"] for b in G for it in b["items"])
    lw_of = lambda s: max(0.3, 9.0 * f * (s / total) ** 0.55)
    for b in order:
        paths.append(curve(0.0, b["mid"], R_HUB, b["mid"], 8)); cols.append(oklch(0.72, 0.02, 60)); lws.append(lw_of(b["size"]) * 1.25)
        for it in b["items"]:
            paths.append(curve(R_HUB, b["mid"], R_GROUP, it["mid"], 40)); cols.append(it["line"]); lws.append(lw_of(it["size"]) * 1.1)
            es = lay_group(kids, size, it["members"], it["lo"], it["hi"], R_GROUP, rad_maker(max_depth(kids, it["members"])), rng)
            it["reach"] = max([e[2] for e in es] + [R_GROUP])
            nsub = max([e[5] for e in es] + [0]) + 1
            for (r0, a0, r1, a1, s, t) in es:
                n = 6 + int(min(30, abs(a1 - a0) * 140 + abs(r1 - r0) * 40))
                paths.append(curve(r0, a0, r1, a1, n))
                k = (t / max(1, nsub - 1)) - 0.5 if nsub > 1 else 0.0
                cols.append(oklch(0.75 + 0.06 * k, 0.10 if it["label"] else 0.0, it["hue"] + 18 * k))
                lws.append(lw_of(s))
    idx = sorted(range(len(paths)), key=lambda i: -lws[i])   # thick first, fine lines on top
    ax.add_collection(LineCollection([paths[i] for i in idx], colors=[cols[i] for i in idx],
                                     linewidths=[lws[i] for i in idx], capstyle="round", joinstyle="round", zorder=3))

    # labels: groups just past the end of their lines, set horizontally and pushed apart on each side, with a hairline
    # back to the group where a label had to move; branches beside their hubs; the root in the centre
    labs = []
    for b in order:
        for it in b["items"]:
            share = it["size"] / total
            if not it["label"] or share < MIN_LABEL:        # the smallest groups stay unlabelled, so the labels can breathe
                continue
            txt = wrap(it["label"], 24)
            fs = f * max(15, min(38, 13 + 160 * share ** 0.6))
            ang = it["mid"]
            rr = it["reach"] + 0.05
            h = fs * (txt.count("\n") + 1) * 1.18 / PT
            labs.append(dict(txt=txt, fs=fs, it=it, ax=rr * math.cos(ang), ay=rr * math.sin(ang),
                             ex=it["reach"] * math.cos(ang), ey=it["reach"] * math.sin(ang), h=h, right=math.cos(ang) >= 0))
    pad = 0.012
    for side in (True, False):
        L = sorted([l for l in labs if l["right"] == side], key=lambda l: -l["ay"])
        for l in L:
            l["y"] = l["ay"]
        for _ in range(200):                                 # push neighbours apart until none overlap
            moved = False
            for u, v in zip(L, L[1:]):
                need = (u["h"] + v["h"]) / 2 + pad
                if u["y"] - v["y"] < need:
                    d = (need - (u["y"] - v["y"])) / 2
                    u["y"] += d; v["y"] -= d; moved = True
            if not moved:
                break
        for l in L:
            # keep the label clear of the drawing: move it outward along x to the rim's circle at its new height
            yy = max(-0.99, min(0.99, l["y"] / 1.08))
            xr = math.sqrt(max(0.0, 1.08 ** 2 - (yy * 1.08) ** 2)) if abs(l["y"]) < 1.08 else 0.0
            x = max(abs(l["ax"]), min(xr, abs(l["ax"]) + 0.6)) if abs(l["y"] - l["ay"]) > 0.02 else abs(l["ax"])
            l["x"] = x if side else -x
            c = l["it"]["deep"]
            if math.hypot(l["x"] - l["ax"], l["y"] - l["ay"]) > 0.02:
                ax.plot([l["ex"], l["x"] - (0.008 if side else -0.008)], [l["ey"], l["y"]], color=c, lw=0.6 * f, alpha=0.6, zorder=5)
            ax.text(l["x"], l["y"], l["txt"], ha="left" if side else "right", va="center", fontsize=l["fs"], color=c,
                    linespacing=1.0, zorder=6, multialignment="left" if side else "right")
    for b in order:
        bm = b["mid"]
        rr = R_HUB + 0.05
        ax.text(rr * math.cos(bm), rr * math.sin(bm), b["name"], ha="center", va="center", fontsize=30 * f,
                color="#3a3a3a", zorder=7, path_effects=[patheffects.withStroke(linewidth=6 * f, foreground="white")])
    ax.text(0, 0, "AI goes well", ha="center", va="center", fontsize=44 * f, color="#222222", zorder=8,
            path_effects=[patheffects.withStroke(linewidth=8 * f, foreground="white")])
    ax.set_xlim(-1.42, 1.42); ax.set_ylim(-1.42, 1.42)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--graph", required=True); ap.add_argument("--out", default="site/poster-designs")
    ap.add_argument("--inches", type=float, default=40); ap.add_argument("--dpi", type=int, default=150)
    ap.add_argument("--seed", type=int, default=3); ap.add_argument("--name", default="poster-flow")
    ap.add_argument("--png-only", action="store_true")
    a = ap.parse_args()
    N, kids, size, depth = load(a.graph)
    G = groups(N, kids, size)
    rng = random.Random(a.seed)
    fig = plt.figure(figsize=(a.inches, a.inches))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_axis_off(); ax.set_aspect("equal")
    draw(N, kids, size, G, ax, rng, a.inches)
    os.makedirs(a.out, exist_ok=True)
    for ext in (("png",) if a.png_only else ("pdf", "png")):
        fig.savefig(os.path.join(a.out, f"{a.name}.{ext}"), dpi=a.dpi, facecolor="white")
    print("wrote", os.path.join(a.out, a.name), sum(b["size"] for b in G), "steps")


if __name__ == "__main__":
    main()
