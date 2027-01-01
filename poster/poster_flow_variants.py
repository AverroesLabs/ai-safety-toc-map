"""Variants of the flow poster, to explore the look (Jason, 2026-12-17).

Usage: python poster/poster_flow_variants.py --graph MAP.json --design petals|swirl|blooms|tendrils [--out DIR]
       [--inches 40] [--dpi 100] [--png-only]
Writes DIR/flow-<design>.pdf and .png.

Shared brief (Jason): white ground; pastel colours, one hue per group, hues of a branch in one family; text only on the
top nodes; Support is left out; more white space between groups than between nodes inside a group; lines may curve
any way that looks natural but never overlap; a small dot on every node, a little larger the nearer it is to the root;
the outline need not be a circle, so larger groups reach further out.

- petals:   the map surrounds the root; each group is a petal-shaped fan whose length grows with its size.
- swirl:    petals under a gentle twist, so every line bends sideways like wind-swept grass (the twist is the same
            at each radius, so nothing crosses).
- blooms:   each group is its own round bloom (area follows its size), open on the side its stem comes from; blooms
            float apart around the root, closer within a branch than between branches.
- tendrils: petals relaxed by a spring model (edges keep their length, nodes push each other away, harder across
            groups), drawn as curves that continue their parent's heading, so subtrees wander like tendrils.
"""
import argparse, collections, json, math, os, random, sys

import numpy as np
import matplotlib
import matplotlib.patches
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.collections import LineCollection, PolyCollection  # noqa: E402
from matplotlib import patheffects  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402

sys.path.insert(0, os.path.dirname(__file__))
from poster_designs import groups, load, short, wrap  # noqa: E402
from poster_flow import max_depth, oklch  # noqa: E402

plt.rcParams.update({"font.family": "serif", "font.serif": ["cmr10", "DejaVu Serif"], "mathtext.fontset": "cm",
                     "axes.formatter.use_mathtext": True, "axes.unicode_minus": False})
BRANCHES = ["X-risk", "Flourishing", "S-risk"]               # Support is left out (Jason, 2026-12-17)
HUES = {"X-risk": (5, 80), "Flourishing": (125, 195), "S-risk": (290, 330)}
LEAF_FS = 18                                                 # example text, points on a 40-inch-wide page (15 pt on A0)
LINE_ALPHA = 1.0   # --line-alpha: transparency of every edge (1 = opaque)
LABEL_SHARE = 0.06                                           # tendrils: label any node holding at least 6% of the steps
MIN_LABEL = 0.004                                            # label groups holding at least 0.4% of the steps
sys.setrecursionlimit(100000)

# Tendrils styles (Jason, 2026-12-17: explore flows, rotation, clumping and white space). "base" is the approved look.
#   gap_b, gap_g  degrees of empty angle between branches / between groups at the start
#   rg0, rg1      a group starts rg0 + rg1 * (its share of the largest group) ** 0.5 from the root
#   inner, leaf   edge length ranges (fractions of a level's step) for children with and without children
#   twist         radians the layout turns per unit radius ** 1.5 (everything turns together, so nothing crosses)
#   same, cross   how far apart nodes are pushed: within a group, across groups
#   shrink        edges relax to this fraction of their first length (smaller: tighter clumps)
#   noise         random jostling while relaxing (larger: wilder, more wandering lines)
#   bend          how far an edge carries on along its parent's heading before turning (larger: more sweeping)
#   nest          gaps kept between sibling subtrees one, two and three levels below a group (shrinking with depth,
#                 so zooming in still shows sub-groups apart); nodes deeper in one subtree keep only `same`
#   (airy, with wider gaps and longer edges, was dropped: too much white space)
STYLES = {
    "base":      dict(gap_b=22, gap_g=10, rg0=0.18, rg1=0.30, inner=(0.85, 1.15), leaf=(0.3, 1.3), twist=0.0,
                      same=0.016, cross=0.10, shrink=0.92, noise=0.0008, bend=0.5, nest=(0.060, 0.038, 0.024)),
    "clumps":    dict(gap_b=26, gap_g=12, rg0=0.28, rg1=0.32, inner=(0.8, 1.0), leaf=(0.2, 0.8), twist=0.0,
                      same=0.011, cross=0.18, shrink=0.78, noise=0.0008, bend=0.5, nest=(0.050, 0.032, 0.020)),
    "windswept": dict(gap_b=22, gap_g=10, rg0=0.18, rg1=0.30, inner=(0.85, 1.15), leaf=(0.3, 1.3), twist=0.7,
                      same=0.016, cross=0.10, shrink=0.92, noise=0.0008, bend=0.7, nest=(0.060, 0.038, 0.024)),
    "wild":      dict(gap_b=20, gap_g=9, rg0=0.16, rg1=0.30, inner=(0.6, 1.5), leaf=(0.15, 1.9), twist=0.0,
                      same=0.014, cross=0.09, shrink=0.95, noise=0.0030, bend=0.65, nest=(0.060, 0.038, 0.024)),
    "dense":     dict(gap_b=14, gap_g=5, rg0=0.14, rg1=0.22, inner=(0.85, 1.05), leaf=(0.3, 1.0), twist=0.0,
                      same=0.011, cross=0.06, shrink=0.85, noise=0.0008, bend=0.5, nest=(0.045, 0.029, 0.019)),
}
STYLES["base-untangled"] = dict(STYLES["base"], untangle=True)
STYLES["wild-untangled"] = dict(STYLES["wild"], untangle=True)
# tufts: after relaxing, each parent's leaves are laid out again as a small fan just beyond it, along its heading, so
# leaf edges stay short and in order instead of reaching across neighbouring subtrees; leaf_labels: a sample of the first
# steps (activities at the leaves) is written around the outside of the map with hairlines to their dots
STYLES["base-tufts"] = dict(STYLES["base"], tufts=True, leaf_labels=True)
STYLES["wild-tufts"] = dict(STYLES["wild"], tufts=True, leaf_labels=True)
ST = dict(STYLES["base"])

# Colour palettes (Jason, 2026-12-17: the light lines on white read as an almost blank poster from afar).
#   line, dot, deep   (OKLCH lightness, chroma) for edges, node dots and label text; hub and root colours follow
#   minw              the finest line width in points
#   bg, ink, sub      page colour, title and root ink, secondary text
PALETTES = {
    "pastel": dict(line=(0.76, 0.10), dot=(0.64, 0.11), deep=(0.48, 0.09), minw=0.30, bg="#ffffff", ink="#2a2a2a",
                   sub="#6a6a6a", branch="#222222", root_ink="#1a1a1a", label=(0.30, 0.08), example=(0.38, 0.09), trunk=(0.70, 0.02), hubline=(0.76, 0.06),
                   hubdot=(0.55, 0.06), rootdot=(0.35, 0.02)),
    # mid-tone: the same hues a step darker, so the lines carry from across a room
    "deeper": dict(line=(0.64, 0.12), dot=(0.52, 0.12), deep=(0.42, 0.10), minw=0.35, bg="#ffffff", ink="#222222",
                   sub="#5a5a5a", branch="#1c1c1c", label=(0.27, 0.08), example=(0.35, 0.09), root_ink="#141414", trunk=(0.58, 0.02), hubline=(0.64, 0.07),
                   hubdot=(0.45, 0.06), rootdot=(0.28, 0.02)),
    # vivid: lighter than deeper but much more colour, and slightly heavier fine lines
    "vivid": dict(line=(0.70, 0.16), dot=(0.58, 0.17), deep=(0.45, 0.12), minw=0.45, bg="#ffffff", ink="#222222",
                  sub="#5a5a5a", branch="#1c1c1c", label=(0.28, 0.09), example=(0.36, 0.10), root_ink="#141414", trunk=(0.62, 0.03), hubline=(0.70, 0.09),
                  hubdot=(0.48, 0.08), rootdot=(0.30, 0.02)),
    # night: the pastels on a dark charcoal ground (breaks the white-ground brief on purpose, for comparison)
    "night": dict(line=(0.80, 0.10), dot=(0.88, 0.08), deep=(0.88, 0.07), minw=0.30, bg="#1c1f26", ink="#f1ede6",
                  sub="#a9a59d", branch="#f4f1ea", label=(0.94, 0.05), example=(0.90, 0.06), root_ink="#ffffff", trunk=(0.78, 0.02), hubline=(0.80, 0.06),
                  hubdot=(0.90, 0.04), rootdot=(0.96, 0.01)),
}
# Variants on vivid for the cool colours, which read faintly on white (Jason, 2026-12-18):
#   cool_dL  greens, teals, blues and purples (hue 120-330) a step darker; warm colours unchanged
#   hues     the branches' hue bands moved away from pale blue (Flourishing to greens and olive, S-risk to plum)
#   bold     every line heavier and a little darker
PALETTES["vivid-cool"] = dict(PALETTES["vivid"], cool_dL=0.13, cool_dC=0.02)
PALETTES["vivid-shift"] = dict(PALETTES["vivid"], hues={"X-risk": (5, 80), "Flourishing": (100, 150), "S-risk": (330, 358)})
PALETTES["vivid-bold"] = dict(PALETTES["vivid"], line=(0.64, 0.16), dot=(0.52, 0.17), minw=0.75)
# night with the cool colours lifted instead (on a dark ground the greens, blues and purples read dimmest)
PALETTES["night-cool"] = dict(PALETTES["night"], cool_dL=-0.06, cool_dC=0.02)
PAL = dict(PALETTES["pastel"])


def hue_of(rgb):
    """The OKLCH hue (degrees) of an sRGB colour, so a colour stored with a saved layout can be redrawn in another palette's
    lightness and chroma (Jason, 2026-12-22: the night poster's text was in the day colours)."""
    r, g, b = [((c / 12.92) if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4) for c in matplotlib.colors.to_rgb(rgb)]
    l_ = (0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b) ** (1 / 3)
    m_ = (0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b) ** (1 / 3)
    s_ = (0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b) ** (1 / 3)
    a = 1.9779984951 * l_ - 2.4285922050 * m_ + 0.4505937099 * s_
    bb = 0.0259040371 * l_ + 0.7827717662 * m_ - 0.8086757660 * s_
    return math.degrees(math.atan2(bb, a)) % 360


def lc(L, C, hue):
    """A palette colour, with the cool-hue adjustment where the palette asks for one."""
    if PAL.get("cool_dL") and 120 <= hue % 360 <= 330:
        L, C = L - PAL["cool_dL"], C + PAL.get("cool_dC", 0)
    return oklch(L, C, hue)


# ---------------------------------------------------------------- shared pieces
class Canvas:
    """Everything drawn: curves (polyline, colour, width) and dots (x, y, depth, colour)."""
    def __init__(self, f):
        self.f, self.paths, self.cols, self.cols1, self.lws, self.ends, self.dots, self.labels = f, [], [], [], [], [], [], []
        self.frame = None
        self.page_h = None
        self.leaf_labels = []
        self.suffix = ""

    def line(self, pts, col, lw, w1=None, col1=None):
        """A curve of width lw (points); with w1 it is a ribbon whose width runs from lw at its start to w1 at its end,
        and whose colour runs from col to col1."""
        self.paths.append(np.asarray(pts)); self.cols.append(col); self.lws.append(lw); self.ends.append(w1)
        self.cols1.append(col1 if col1 is not None else col)

    def dot(self, x, y, depth, col, diam=None):
        self.dots.append((x, y, depth, col, diam))


def prepare(N, kids, size):
    G = [b for b in groups(N, kids, size) if b["name"] in BRANCHES]
    G.sort(key=lambda b: BRANCHES.index(b["name"]))
    for b in G:
        h0, h1 = PAL.get("hues", HUES)[b["name"]]
        its = sorted(b["items"], key=lambda i: -i["size"])
        go = ST.get("group_order", "middle")
        if go == "random":                                   # --set group_order=random (with --seed)
            random.Random(ST.get("order_seed", 3) + len(b["name"])).shuffle(its)
        elif go != "desc":
            its = its[0::2][::-1] + its[1::2]                # biggest group in the middle of its branch
        b["items"] = its
        for k, it in enumerate(its):
            it["hue"] = h0 + (h1 - h0) * (k / (len(its) - 1) if len(its) > 1 else 0.5)
            grey = not it["label"]
            it["line"] = lc(PAL["line"][0], 0.0 if grey else PAL["line"][1], it["hue"])
            it["dotc"] = lc(PAL["dot"][0], 0.0 if grey else PAL["dot"][1], it["hue"])
            it["deep"] = oklch(PAL["deep"][0], 0.0 if grey else PAL["deep"][1], it["hue"])
            it["D"] = max_depth(kids, it["members"])
    return G


def shade(it, top, ntop, dot=False):
    """Line or dot colour for a level-3 subtree: a small step in hue and lightness around the group's colour."""
    k = (top / (ntop - 1) - 0.5) if ntop > 1 else 0.0
    C = 0.10 if it["label"] else 0.0
    L0_, C0_ = PAL["dot"] if dot else PAL["line"]
    C = C0_ if it["label"] else 0.0
    return lc(L0_ + 0.06 * k, C, it["hue"] + 16 * k)


def fan(kids, size, members, lo, hi, r0, a0, rad_of, rng, jit=0.3, varied=False):
    """Nested wedges: each node's children share its wedge by size. Returns records
    (node, parent node or None, parent (r, a), child (r, a), subtree size, level-3 index, depth below the group)."""
    out = []

    def place(xs, lo, hi, pr, pa, par, d, top):
        tot = sum(size[c] for c in xs) or 1
        order = sorted(xs, key=lambda c: -size[c])
        co = ST.get("child_order", "middle")
        if co == "random":                                   # --set child_order=random (with --seed)
            rng.shuffle(order)
        elif co != "desc":
            order = order[0::2][::-1] + order[1::2]          # biggest child in the middle
        a = lo
        for i, c in enumerate(order):
            w = (hi - lo) * size[c] / tot
            ca = a + w / 2
            if varied:
                # edge lengths differ: a child with a large subtree reaches further, and a leaf sits a random short or
                # long step out at a random angle within its slot, so leaves form a loose cloud, not an arc
                step = max(1e-3, rad_of(d) - rad_of(d - 1))
                big_sib = max(size[x] for x in xs)
                if kids[c]:
                    cr = pr + step * rng.uniform(*ST["inner"]) * (0.7 + 0.6 * math.sqrt(size[c] / big_sib))
                else:
                    cr = pr + step * rng.uniform(*ST["leaf"])
                    ca = a + w * rng.uniform(0.2, 0.8)
            else:
                cr = rad_of(d) + rng.uniform(-jit, jit) * (rad_of(d + 1) - rad_of(d))
            t = i if top is None else top
            out.append((c, par, (pr, pa), (cr, ca), size[c], t, d))
            if kids[c]:
                pad = w * (min(0.22, 0.14 * 0.75 ** (d - 1)) if varied else 0.05)   # wider gaps between shallow subtrees
                place(kids[c], a + pad, a + w - pad, cr, ca, c, d + 1, t)
            a += w

    place(members, lo, hi, r0, a0, None, 1, None)
    return out


def polar_curve(apex, r0, a0, r1, a1, n, twist=None):
    t = np.linspace(0, 1, n)
    s = t * t * (3 - 2 * t)
    r = r0 + (r1 - r0) * t
    a = a0 + (a1 - a0) * s
    if twist:
        a = a + twist(r)
    return np.column_stack([apex[0] + r * np.cos(a), apex[1] + r * np.sin(a)])


def lw_of(s, total, f):
    # lw_k and lw_exp (Jason, 2026-12-21): a little thicker near the root, thinner at the edges
    return max(PAL["minw"], ST.get("lw_k", 8.0) * (s / total) ** ST.get("lw_exp", 0.55)) * f


def dot_diam(depth, f):
    return max(1.1, 10.0 * 0.80 ** depth) * f              # points; root 10, a group 6.4, deep leaves about 1


# ---------------------------------------------------------------- petals and swirl
def angular_plan(G, gap_branch, gap_item, pw=0.75, minw_deg=3.0):
    total_w = 2 * math.pi - gap_branch * len(G) - gap_item * sum(len(b["items"]) - 1 for b in G)
    w = {it["id"]: max(1, it["size"]) ** pw for b in G for it in b["items"]}
    minw = math.radians(minw_deg)
    s = sum(w.values())
    w = {k: max(minw, total_w * v / s) for k, v in w.items()}
    sc = total_w / sum(w.values())
    w = {k: v * sc for k, v in w.items()}
    xr = G[0]
    xr_w = sum(w[i["id"]] for i in xr["items"]) + gap_item * (len(xr["items"]) - 1)
    a = math.pi / 2 + xr_w / 2                               # X-risk centred at the top, then clockwise
    for b in G:
        b["hi"] = a
        for it in b["items"]:
            it["hi"], it["lo"] = a, a - w[it["id"]]
            it["mid"] = a - w[it["id"]] / 2
            a -= w[it["id"]] + gap_item
        a += gap_item
        b["lo"] = a
        b["mid"] = (b["lo"] + b["hi"]) / 2
        a -= gap_branch


def design_petals(N, kids, size, G, cv, rng, twist_amt=0.0, keep=None):
    total = sum(b["size"] for b in G)
    big = max(it["size"] for b in G for it in b["items"])
    # tendrils (keep=True) open wider gaps, so the groups are clearly apart where they leave the root
    angular_plan(G, math.radians(ST["gap_b"] if keep else 16), math.radians(ST["gap_g"] if keep else 5))
    R_HUB, R_GROUP, q = 0.12, 0.27, 0.80
    tw = (lambda r: twist_amt * r ** 1.5) if twist_amt else None
    P = lambda r, a: ((r * math.cos(a + (tw(r) if tw else 0))), (r * math.sin(a + (tw(r) if tw else 0))))
    cv.dot(0, 0, 0, "#6b6b6b")
    nodes = {"ROOT": dict(pos=(0.0, 0.0), par=None, fixed=True, depth=0, it=None)}
    for b in G:
        cv.line(polar_curve((0, 0), 0.0, b["mid"], R_HUB, b["mid"], 10, tw), oklch(0.70, 0.02, 60), lw_of(b["size"], total, cv.f) * 1.2)
        hx, hy = P(R_HUB, b["mid"]); cv.dot(hx, hy, 1, oklch(0.55, 0.02, 60))
        b["hub"] = (hx, hy)
        nodes[b["id"]] = dict(pos=(hx, hy), par="ROOT", fixed=True, depth=1, it=None)
        for it in b["items"]:
            # each group starts at its own distance from the root: larger groups further out, so they grow out and
            # take more room, and small groups sit close in, filling the space between
            RG = R_GROUP if not keep else ST["rg0"] + ST["rg1"] * (it["size"] / big) ** 0.5
            reach = RG + 0.78 * (it["size"] / big) ** 0.3
            Dg = max(1, it["D"])
            rad_of = (lambda reach, Dg, RG: (lambda d: RG + (reach - RG) * (1 - q ** d) / (1 - q ** (Dg + 1))))(reach, Dg, RG)
            cv.line(polar_curve((0, 0), R_HUB, b["mid"], RG, it["mid"], 40, tw), it["line"], lw_of(it["size"], total, cv.f) * 1.1)
            gx, gy = P(RG, it["mid"])
            nodes[it["id"]] = dict(pos=(gx, gy), par=b["id"], fixed=True, depth=2, it=it)
            recs = fan(kids, size, it["members"], it["lo"], it["hi"], RG, it["mid"], rad_of, rng, varied=bool(keep))
            ntop = max([r[5] for r in recs] + [0]) + 1
            far = RG
            for (c, par, (pr, pa), (cr, ca), s, t, d) in recs:
                n = 6 + int(min(30, abs(ca - pa) * 120 + abs(cr - pr) * 40))
                col = shade(it, t, ntop)
                if keep is None:
                    cv.line(polar_curve((0, 0), pr, pa, cr, ca, n, tw), col, lw_of(s, total, cv.f))
                    x, y = P(cr, ca); cv.dot(x, y, 2 + d, shade(it, t, ntop, dot=True))
                nodes[c] = dict(pos=P(cr, ca), par=par or it["id"], fixed=False, depth=2 + d, it=it, col=col,
                                dcol=shade(it, t, ntop, dot=True), size=s)
                far = max(far, cr)
            if keep is None:
                cv.dot(gx, gy, 2, it["dotc"])
            it["anchor"] = P(far + 0.05, it["mid"]); it["end"] = P(far, it["mid"])
    return nodes


def design_swirl(N, kids, size, G, cv, rng):
    return design_petals(N, kids, size, G, cv, rng, twist_amt=0.85)


# ---------------------------------------------------------------- tendrils
_PUSH_LIB = []


def _push_lib():
    """The C version of within_push (poster_push.c, next to this file), compiled once into ~/.cache/poster_push/ keyed by
    the source's hash; None if there is no compiler (the numpy version is used then)."""
    if not _PUSH_LIB:
        import ctypes, hashlib, subprocess
        lib = None
        try:
            src = os.path.join(os.path.dirname(os.path.abspath(__file__)), "poster_push.c")
            h = hashlib.sha1(open(src, "rb").read()).hexdigest()[:12]
            d = os.path.join(os.path.expanduser("~"), ".cache", "poster_push"); os.makedirs(d, exist_ok=True)
            so = os.path.join(d, f"poster_push-{h}.so")
            if not os.path.exists(so):
                tmp = so + f".{os.getpid()}"
                subprocess.run(["gcc", "-O3", "-shared", "-fPIC", src, "-o", tmp, "-lm"], check=True,
                               capture_output=True)
                os.replace(tmp, so)
            lib = ctypes.CDLL(so)
            P = ctypes.c_void_p
            lib.within_push.argtypes = [ctypes.c_int64, P, P, P, P, ctypes.c_double, ctypes.c_double, P, ctypes.c_int, ctypes.c_int64]
            lib.within_push.restype = ctypes.c_int
        except Exception as e:                                     # noqa: BLE001
            print(f"poster_push.c not used ({e}); numpy push instead", flush=True)
        _PUSH_LIB.append(lib)
    return _PUSH_LIB[0]


def within_push(X, F, r, gid, A, nest, k_, chunk=4000, shape=0):
    """Push apart pairs of one group closer than their nested gap (at most r), adding to F. Uses the C cell list in
    poster_push.c (same forces, about 50x faster on the full map) when it compiles, else within_push_np."""
    lib = _push_lib()
    if lib is not None:
        Xc = np.ascontiguousarray(X, dtype=np.float64); Fc = np.ascontiguousarray(F, dtype=np.float64)
        g = np.ascontiguousarray(gid, dtype=np.int64); Ac = np.ascontiguousarray(A, dtype=np.int64)
        nc = np.ascontiguousarray(nest, dtype=np.float64)
        rc = lib.within_push(len(Xc), Xc.ctypes.data, g.ctypes.data, Ac.ctypes.data, nc.ctypes.data, float(r),
                             float(k_), Fc.ctypes.data, int(shape), int(Ac.shape[1]))
        if rc == 0:
            if Fc is not F:
                F[...] = Fc
            return
    within_push_np(X, F, r, gid, A, nest, k_, chunk, shape)


def within_push_np(X, F, r, gid, A, nest, k_, chunk=4000, shape=0):
    """Push apart pairs of one group closer than their nested gap (at most r), adding to F. Points are sorted by x; each
    chunk is searched only against the points from its own start up to r beyond its end, so each pair is found once and
    memory stays bounded (the same forces as one query_pairs call over all points)."""
    order = np.argsort(X[:, 0], kind="stable")
    xs = X[order, 0]
    for s0 in range(0, len(order), chunk):
        e0 = min(s0 + chunk, len(order))
        e1 = int(np.searchsorted(xs, xs[e0 - 1] + r, side="right"))
        c, w = order[s0:e0], order[s0:e1]
        sd = cKDTree(X[c]).sparse_distance_matrix(cKDTree(X[w]), r, output_type="ndarray")
        if not len(sd):
            continue
        pi, pj = sd["i"].astype(np.int64), sd["j"].astype(np.int64)    # positions in c and in w (c is w's start)
        m = pj > pi
        i, j = c[pi[m]], w[pj[m]]
        m = gid[i] == gid[j]
        i, j = i[m], j[m]
        if not len(i):
            continue
        differ = A[i] != A[j]                                    # where along depths 3, 4, 5 the two part
        need = nest[np.where(differ.any(axis=1), differ.argmax(axis=1), A.shape[1])]
        d = X[j] - X[i]
        dist = np.linalg.norm(d, axis=1) + 1e-9
        m_ = need - dist
        if shape == 1:
            m_ = np.minimum(need * (need / dist - 1.0), 2.0 * need)
        elif shape == 2:
            m_ = (need - dist) * (1.0 + need / dist) / 2.0
        push = (m_ / dist * (dist < need))[:, None] * d * k_
        for ax in (0, 1):                                        # np.add.at's sums, much faster
            F[:, ax] += np.bincount(j, push[:, ax], len(F)) - np.bincount(i, push[:, ax], len(F))


def set_frame(cv):
    """The page frame in layout units, from the map's extent (cv.map_ext): on a fixed print page with first steps along
    the edges, side columns as wide as the edge text needs (leaf_fs), the map centred below the title. Called after
    layout and again at drawing time, so the edge text size can change without laying the map out again."""
    x0, x1, y0, y1 = cv.map_ext
    if ST.get("leaf_labels") and cv.page_h:
        # A fixed print page (Jason, 2026-12-17: A0 portrait). Side columns of examples take a fixed width in points at
        # each page edge; the map fills the width between them, centred in the height left below the title, and the page
        # grows in layout units (never squashes) if the map is too tall for the width.
        f_ = cv.inches / 40
        Wpt, Hpt = cv.inches * 72, cv.page_h * 72
        col_pt = 30 * 0.50 * ST.get("leaf_fs", LEAF_FS) * f_ + 60 * f_   # one column: 30 characters of example text, plus air
        title_pt = 0.025 * Hpt + (112 + 44 + 22 + 20 + 30) * f_
        Wd, Hd = (x1 - x0) + 0.06, (y1 - y0) + 0.06
        fw = Wd * Wpt / (Wpt - 2 * col_pt)                   # width in layout units, so the map spans the middle
        fw = max(fw, (Hd + 0.10) / (Hpt / Wpt - title_pt / Wpt))   # tall maps widen the page in layout units instead
        fh = fw * Hpt / Wpt
        tb = title_pt * fw / Wpt
        free = fh - tb - Hd
        top = y1 + 0.03 + free / 2 + tb
        cx = (x0 + x1) / 2
        cv.frame = (cx - fw / 2, cx + fw / 2, top - fh, top)
    elif ST.get("leaf_labels"):                              # room all round for the first steps' text
        cv.frame = (x0 - 0.70, x1 + 0.70, y0 - 0.12, y1 + 0.55)
    else:
        cv.frame = (x0 - 0.12, x1 + 0.12, y0 - 0.10, y1 + 0.34)   # room at the top for the title


def design_tendrils(N, kids, size, G, cv, rng, iters=260):
    total = sum(b["size"] for b in G)
    nodes = design_petals(N, kids, size, G, Canvas(cv.f), rng, twist_amt=ST["twist"], keep=True)
    ids = list(nodes)
    ix = {k: i for i, k in enumerate(ids)}
    X = np.array([nodes[k]["pos"] for k in ids], dtype=float)
    # free_groups (Jason, 2026-12-21: Misuse's edges ran over Accidents): the groups' own nodes move too, so each settles
    # in front of its plume instead of at the angle the starting plan gave it
    fixed = np.array([nodes[k]["fixed"] and not (ST.get("free_groups") and nodes[k]["depth"] == 2) for k in ids])
    gnum = {it["id"]: n_ for n_, it in enumerate(it for b in G for it in b["items"])}   # stable across runs (not hash())
    gid = np.array([gnum[nodes[k]["it"]["id"]] if nodes[k]["it"] else -1 for k in ids])
    E = np.array([(ix[nodes[k]["par"]], ix[k]) for k in ids if nodes[k]["par"]])
    L0 = np.linalg.norm(X[E[:, 1]] - X[E[:, 0]], axis=1) * ST["shrink"]
    X_start = X.copy()
    has_kids = np.zeros(len(ids), bool); has_kids[E[:, 0]] = True
    if ST.get("untangle"):                                   # leaves pulled in closer to their parents
        L0 = np.where(has_kids[E[:, 1]], L0, L0 * 0.8)
    nrng = np.random.default_rng(3)
    same_gap, cross_gap = ST["same"], ST["cross"]                      # wide clear channels between groups
    groups_u = [g_ for g_ in np.unique(gid) if g_ != -1]
    # each node's ancestors at depths 3, 4 and 5 (the group's children, grandchildren, great-grandchildren); a node above a
    # depth stands for itself there. Two nodes of one group that first part at depth k keep nest[k - 3] apart.
    depth_of = np.array([nodes[k]["depth"] for k in ids])
    parent_ix = np.array([ix[nodes[k]["par"]] if nodes[k]["par"] else -1 for k in ids])
    levels = list(range(3, 3 + int(ST.get("nest_levels", 3))))
    A = np.zeros((len(ids), len(levels)), dtype=np.int64)
    for col, dk in enumerate(levels):
        a_ = np.arange(len(ids))
        dd_ = depth_of.copy()
        for _ in range(64):
            up = dd_ > dk
            if not up.any():
                break
            a_ = np.where(up, parent_ix[a_], a_); dd_ = np.where(up, depth_of[a_], dd_)
        A[:, col] = np.where(depth_of >= dk, a_, -(np.arange(len(ids)) + 1))
    if ST.get("nest_levels", 3) != 3 or ST.get("nest_g0"):
        # gaps between subtrees that part at depth 3, 4, ...: g0 at the top, shrinking by `nest_ratio` a level, never
        # below the gap between siblings' own nodes (Jason, 2026-12-21: channels visible at every level, narrowing down
        # the tree)
        g0, rt = ST.get("nest_g0", 0.060), ST.get("nest_ratio", 0.72)
        nest = np.array([max(same_gap * 1.05, g0 * rt ** k) for k in range(len(levels))] + [same_gap])
        print("gaps by level", [round(float(v), 4) for v in nest], flush=True)
    else:
        nest = np.array(list(ST["nest"]) + [same_gap])
    assert len(nest) == A.shape[1] + 1, "one gap per ancestor level, plus the sibling gap"
    # subtree sizes (nodes, itself included); ids run in depth-first order below the groups, so a node's subtree is the
    # run of ids starting at it
    cnt = np.ones(len(ids))
    for k in reversed(ids):
        p_ = parent_ix[ix[k]]
        if p_ >= 0:
            cnt[p_] += cnt[ix[k]]
    sp = None
    from scipy.spatial import ConvexHull
    sp_m = math.sqrt(ConvexHull(X).volume * 0.55 / len(X))  # the room per node, for the crossing count
    if ST.get("fit"):
        # Gaps that fit (Jason, 2026-12-21: the poster looked like a solid block). The map's area holds about one node
        # per sp x sp; the fixed gaps asked for 3 to 12 times that, so nodes jammed into a lattice. Here every gap is a
        # multiple of sp.
        from scipy.spatial import ConvexHull
        sp = math.sqrt(ConvexHull(X).volume * ST.get("fill", 0.55) / len(X))
        same_gap = sp * ST["fit"]
        g0f, rtf = ST.get("fit_g0", 3.0), ST.get("nest_ratio", 0.75)
        nest = np.array([max(same_gap * 1.05, sp * g0f * rtf ** k) for k in range(len(levels))] + [same_gap])
        assert len(nest) == A.shape[1] + 1
        cross_gap = sp * ST.get("cross_mult", 4.0)
        print(f"spacing {sp:.5f}: gaps {[round(float(v), 5) for v in nest]}, across groups {cross_gap:.4f}", flush=True)
        if ST.get("edge_len") == "size":
            # edges as long as their subtree needs: a leaf one short step out, a big subtree further, never longer
            # than in the starting layout (which keeps the shape)
            want = sp * (ST.get("leaf_len", 1.3) + ST.get("len_k", 0.7) * np.sqrt(cnt[E[:, 1]] - 1))
            L0 = np.minimum(L0, want)
    if ST.get("len_boost") or ST.get("height_boost"):
        # longer edges into big or deep subtrees (Jason, 2026-12-21): larger trees are pushed out a little, and long
        # branches keep going past the outline instead of ending on a smooth boundary
        hgt = np.zeros(len(ids))
        for k in reversed(ids):
            p_ = parent_ix[ix[k]]
            if p_ >= 0:
                hgt[p_] = max(hgt[p_], hgt[ix[k]] + 1)
        ch_ = E[:, 1]
        boost = 1 + ST.get("len_boost", 0.0) * np.log10(cnt[ch_]) + ST.get("height_boost", 0.0) * hgt[ch_] / max(1.0, hgt.max())
        L0 = L0 * boost
        print(f"edge boost: median {np.median(boost):.2f}, 99th {np.percentile(boost, 99):.2f}", flush=True)
    if ST.get("branch_len") or ST.get("branch_height"):
        # per branch (Jason, 2026-12-21: Flourishing looked pressed against a barrier): edges of a branch made longer,
        # and longer still into deep subtrees, so the branch reaches out with a jagged edge
        bname = {it["id"]: b["name"] for b in G for it in b["items"]}
        hg = np.zeros(len(ids))
        for k in reversed(ids):
            p_ = parent_ix[ix[k]]
            if p_ >= 0:
                hg[p_] = max(hg[p_], hg[ix[k]] + 1)
        br = np.array([bname.get(nodes[ids[c]]["it"]["id"], "") if nodes[ids[c]]["it"] else "" for c in E[:, 1]])
        fl = np.array([ST.get("branch_len", {}).get(b_, 1.0) for b_ in br])
        fh = np.array([ST.get("branch_height", {}).get(b_, 0.0) for b_ in br])
        L0 = L0 * (fl + fh * hg[E[:, 1]] / max(1.0, hg.max()))
    far_in = float(nest.max())
    shape = int(ST.get("shape", 0))
    kids_ix = {}
    for a_, b_ in E:
        kids_ix.setdefault(int(a_), []).append(int(b_))
    # depth-first order, so each subtree is one run of it: subtree of c = dfs[at[c] : at[c] + cnt[c]]
    dfs, stack = [], [ix["ROOT"]]
    while stack:
        x_ = stack.pop(); dfs.append(x_); stack.extend(reversed(kids_ix.get(x_, [])))
    dfs = np.array(dfs); at = np.empty(len(ids), dtype=np.int64); at[dfs] = np.arange(len(dfs))

    def macro_push(F, col, mult, k_):
        """Subtrees (rooted at depth 3, 4 or 5: column col of A) as disks of radius sp * mult * sqrt(nodes), pushed apart
        whole when two of one group overlap, so subtrees keep to their own patch instead of growing through each other."""
        a_ = A[:, col]; ok = a_ >= 0
        if not ok.any():
            return
        u, inv = np.unique(a_[ok], return_inverse=True)
        mem = np.flatnonzero(ok)
        n_ = np.bincount(inv, minlength=len(u)).astype(float)
        C = np.column_stack([np.bincount(inv, X[mem, 0], len(u)), np.bincount(inv, X[mem, 1], len(u))]) / n_[:, None]
        R = sp * mult * np.sqrt(n_)
        g_ = gid[u]
        pr = cKDTree(C).query_pairs(2 * R.max(), output_type="ndarray")
        if not len(pr):
            return
        i, j = pr[:, 0], pr[:, 1]
        m = g_[i] == g_[j]
        i, j = i[m], j[m]
        d = C[j] - C[i]; dist = np.linalg.norm(d, axis=1) + 1e-9; need = R[i] + R[j]
        m = dist < need
        i, j, d, dist, need = i[m], j[m], d[m], dist[m], need[m]
        push = ((need - dist) / dist)[:, None] * d * k_
        G_ = np.zeros_like(C)
        np.add.at(G_, i, -push); np.add.at(G_, j, push)
        F[mem] += G_[inv]

    def untangle_all():
        """Top down, each parent's children go back into their starting order around it (seen along the edge into the
        parent), each child taking one of the places the children now hold, its whole subtree moved with it."""
        moved = 0
        for p_ in sorted(kids_ix):
            cs = kids_ix[p_]
            if len(cs) < 2 or fixed[p_] and depth_of[p_] < 2:
                continue
            g0 = parent_ix[p_]
            def ang(P, Q, ref):
                d = Q - P
                return (math.atan2(d[1], d[0]) - ref + math.pi) % (2 * math.pi)
            ref_now = math.atan2(*(X[p_] - (X[g0] if g0 >= 0 else np.zeros(2)))[::-1])
            ref_start = math.atan2(*(X_start[p_] - (X_start[g0] if g0 >= 0 else np.zeros(2)))[::-1])
            order_start = sorted(cs, key=lambda c: ang(X_start[p_], X_start[c], ref_start))
            spots = sorted((X[c].copy() for c in cs), key=lambda q: ang(X[p_], q, ref_now))
            for c, q in zip(order_start, spots):
                dlt = q - X[c]
                if np.any(dlt):
                    X[dfs[at[c]:at[c] + int(cnt[c])]] += dlt; moved += 1
        return moved

    def crossings():
        """Pairs of straight parent-child segments (below the groups) that cross, among segments no longer than 6 sp;
        the share of segments left out is printed with it."""
        seg = np.array([(a_, b_) for a_, b_ in E if depth_of[b_] >= 3])
        P0, P1 = X[seg[:, 0]], X[seg[:, 1]]
        Ls = np.linalg.norm(P1 - P0, axis=1)
        cut = 6 * sp_m
        keep = Ls <= cut
        seg, P0, P1 = seg[keep], P0[keep], P1[keep]
        pr = cKDTree((P0 + P1) / 2).query_pairs(cut, output_type="ndarray")
        i, j = pr[:, 0], pr[:, 1]
        share = (seg[i][:, :, None] == seg[j][:, None, :]).any(axis=(1, 2))
        i, j = i[~share], j[~share]
        def orient(a, b, c):
            return np.sign((b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0]))
        x = ((orient(P0[i], P1[i], P0[j]) != orient(P0[i], P1[i], P1[j])) &
             (orient(P0[j], P1[j], P0[i]) != orient(P0[j], P1[j], P1[i])))
        return int(x.sum()), len(seg), float(1 - keep.mean())

    iters = int(ST.get("iters", iters))
    schedule = {int(iters * f_) for f_ in (0.5, 0.62, 0.74, 0.84, 0.92)} if ST.get("untangle_all") else set()
    cross_pairs = np.zeros((0, 2), int)
    def grow():
        """Grow the tree (Jason, 2026-12-21): place the core, then add one depth at a time, each new node one edge out
        from its parent in the direction it had in the starting layout, and settle the nodes placed so far before the
        next depth. Older nodes stay movable (at `grow_mobility`), so new growth can push them outwards; no node keeps
        a fixed distance from the root."""
        maxd = int(depth_of.max())
        start_d = 3
        act = depth_of < start_d
        loc = -np.ones(len(ids), dtype=np.int64)
        per = int(ST.get("grow_iters", 30))
        mob = ST.get("grow_mobility", 0.35)
        for d in range(start_d, maxd + 1):
            new = np.flatnonzero(depth_of == d)
            if not len(new):
                continue
            p_ = parent_ix[new]
            u = X_start[new] - X_start[p_]
            u /= (np.linalg.norm(u, axis=1, keepdims=True) + 1e-12)
            if ST.get("dense_jitter"):
                # crowded parents give their new children random extra length (Jason, 2026-12-21: dense spots pushed
                # out to breathe); sparse places keep their edges as planned
                placed = np.flatnonzero(act)
                r_ = ST.get("dense_r", 8.0) * (sp or sp_m)
                dens = cKDTree(X[placed]).query_ball_point(X[p_], r_, return_length=True).astype(float)
                ref = max(1.0, np.percentile(dens, 90))
                extra = 1 + ST["dense_jitter"] * grng.uniform(0, 1, len(new)) * np.clip(dens / ref, 0, 1)
                L0_of[new] *= extra
                L0[edge_of[new]] = L0_of[new]
            X[new] = X[p_] + u * (L0_of[new] * ST.get("grow_seed", 0.6))[:, None]
            act[new] = True
            ia = np.flatnonzero(act); loc[:] = -1; loc[ia] = np.arange(len(ia))
            em = act[E[:, 1]]
            Ea = loc[E[em]]; L0a = L0[em]
            ga, Aa = gid[ia], A[ia]
            fixed_a = fixed[ia]
            m_ = np.where(depth_of[ia] == d, 1.0, mob)
            for k in range(per):
                Xa = X[ia]
                F = np.zeros_like(Xa)
                v = Xa[Ea[:, 1]] - Xa[Ea[:, 0]]
                L = np.linalg.norm(v, axis=1) + 1e-9
                if ST.get("spring_band"):
                    lo_, hi_ = ST["spring_band"]
                    dev = np.where(L > L0a * hi_, L - L0a * hi_, np.where(L < L0a * lo_, L - L0a * lo_, 0.0))
                else:
                    dev = L - L0a
                g = (dev / L)[:, None] * v * 0.25
                np.add.at(F, Ea[:, 0], g); np.add.at(F, Ea[:, 1], -g)
                if w_straight is not None:
                    pg = parent_ix[ia[Ea[:, 0]]]
                    gl = np.where(pg >= 0, loc[np.maximum(pg, 0)], -1)
                    mm = gl >= 0
                    e_p, e_c, e_g = Ea[mm, 0], Ea[mm, 1], gl[mm]
                    hd_ = Xa[e_p] - Xa[e_g]; hd_ /= (np.linalg.norm(hd_, axis=1, keepdims=True) + 1e-12)
                    tgt = Xa[e_p] + hd_ * np.linalg.norm(Xa[e_c] - Xa[e_p], axis=1, keepdims=True)
                    F[e_c] += (tgt - Xa[e_c]) * w_straight[em][mm][:, None]
                within_push(Xa, F, far_in, ga, Aa, nest, 0.25, shape=shape)
                if ST.get("outward"):
                    rr = np.linalg.norm(Xa, axis=1) + 1e-9
                    deficit = rr[Ea[:, 0]] + ST.get("out_step", 0.004) - rr[Ea[:, 1]]
                    mm = (deficit > 0) & (depth_of[ia[Ea[:, 0]]] >= 2)
                    np.add.at(F, Ea[mm, 1], (deficit[mm] / rr[Ea[mm, 1]])[:, None] * Xa[Ea[mm, 1]] * ST["outward"])
                if k % 5 == 0:
                    cp = []
                    for g_ in np.unique(ga[ga >= 0]):
                        mine, other = np.flatnonzero(ga == g_), np.flatnonzero((ga != g_) & (ga >= 0))
                        if not len(mine) or not len(other):
                            continue
                        dd, jj = cKDTree(Xa[other]).query(Xa[mine], k=4, distance_upper_bound=cross_gap)
                        ok = np.isfinite(dd)
                        cp.append(np.column_stack([np.repeat(mine[:, None], 4, axis=1)[ok], other[jj[ok]]]))
                    cpa = np.vstack(cp) if cp else np.zeros((0, 2), int)
                if len(cpa):
                    i_, j_ = cpa[:, 0], cpa[:, 1]
                    dv = Xa[j_] - Xa[i_]; dist = np.linalg.norm(dv, axis=1) + 1e-9
                    push = ((cross_gap - dist) / dist * (dist < cross_gap))[:, None] * dv * 0.125
                    np.add.at(F, i_, -push); np.add.at(F, j_, push)
                if ST.get("edge_push") and k % 2 == 0:
                    # lines keep off other groups (Jason, 2026-12-21: Society's defences ran through Concentration of
                    # power): each edge's midpoint and the nearest nodes of other groups push apart; the edge's two ends
                    # share the push
                    eg = sp * ST.get("edge_gap", 10.0)
                    Mid = (Xa[Ea[:, 0]] + Xa[Ea[:, 1]]) / 2
                    eg_g = ga[Ea[:, 1]]
                    dd, jj = cKDTree(Xa).query(Mid, k=6, distance_upper_bound=eg)
                    ok = np.isfinite(dd)
                    ei = np.repeat(np.arange(len(Ea))[:, None], 6, axis=1)[ok]; nj = jj[ok]
                    m2 = (ga[nj] != eg_g[ei]) & (ga[nj] >= 0) & (eg_g[ei] >= 0)
                    ei, nj = ei[m2], nj[m2]
                    if len(ei):
                        dv = Mid[ei] - Xa[nj]; dist = np.linalg.norm(dv, axis=1) + 1e-9
                        push = ((eg - dist) / dist)[:, None] * dv * ST["edge_push"]
                        np.add.at(F, Ea[ei, 0], push / 2); np.add.at(F, Ea[ei, 1], push / 2); np.add.at(F, nj, -push)
                F *= m_[:, None]
                F[fixed_a] = 0
                stp = ST.get("step", 0.01) * (1 - 0.7 * k / per)
                nF = np.linalg.norm(F, axis=1)
                X[ia] = Xa + F * np.minimum(1.0, stp / (nF + 1e-12))[:, None]
            print(f"grew depth {d}: {len(ia)} nodes placed", flush=True)

    w_straight = None
    if ST.get("straight") or ST.get("straight_branch"):
        # a tree, not a tangle (Jason, 2026-12-21): each node is pulled onto the line its parent's edge continues, so
        # branches keep their heading; per branch weights (straight_branch) and more for deep subtrees, so some
        # branches run out straight and texture the edge
        bname_ = {it["id"]: b["name"] for b in G for it in b["items"]}
        hg_ = np.zeros(len(ids))
        for k_ in reversed(ids):
            p__ = parent_ix[ix[k_]]
            if p__ >= 0:
                hg_[p__] = max(hg_[p__], hg_[ix[k_]] + 1)
        brn = [bname_.get(nodes[ids[c]]["it"]["id"], "") if nodes[ids[c]]["it"] else "" for c in E[:, 1]]
        base_ = np.array([ST.get("straight_branch", {}).get(b_, ST.get("straight", 0.0)) for b_ in brn])
        w_straight = base_ * (0.4 + 0.6 * hg_[E[:, 1]] / max(1.0, hg_.max()))
    L0_of = np.zeros(len(ids)); L0_of[E[:, 1]] = L0
    edge_of = np.zeros(len(ids), dtype=np.int64); edge_of[E[:, 1]] = np.arange(len(E))
    grng = np.random.default_rng(int(ST.get("seed_jitter", 17)))
    if ST.get("grow"):
        grow()
    thick = None
    if ST.get("thick_push"):
        # room for thick edges (Jason, 2026-12-21: make the edges clearer): each edge drawn wider than thick_min points
        # keeps nodes and other thick edges at least thick_push x its drawn width from its middle, so trunks and big
        # branches get clear space in proportion to their width; thin outer edges are left alone
        tot_ = sum(b["size"] for b in G)
        def ssize(k_):
            n_ = nodes[k_]
            return n_["size"] if n_.get("size") is not None else n_["it"]["size"] if n_.get("it") else tot_
        wpt = np.array([lw_of(ssize(ids[c]), tot_, 1.0) for c in E[:, 1]])
        thick = np.flatnonzero(wpt > ST.get("thick_min", 0.6))
        print(f"thick edges: {len(thick)} of {len(E)} wider than {ST.get('thick_min', 0.6)} pt", flush=True)
    for it_ in range(int(ST.get("after_iters", 0)) if ST.get("grow") else iters):
        if it_ in schedule:
            print(f"iteration {it_}: untangled {untangle_all()} subtrees", flush=True)
        F = np.zeros_like(X)
        v = X[E[:, 1]] - X[E[:, 0]]
        L = np.linalg.norm(v, axis=1) + 1e-9
        if ST.get("spring_band"):
            # loose edges: no pull or push while an edge is between lo and hi times its planned length, so edges can
            # stretch, shrink and curve to fill the space
            lo_, hi_ = ST["spring_band"]
            dev = np.where(L > L0 * hi_, L - L0 * hi_, np.where(L < L0 * lo_, L - L0 * lo_, 0.0))
            g = (dev / L)[:, None] * v * 0.25
        else:
            g = ((L - L0) / L)[:, None] * v * 0.25
        np.add.at(F, E[:, 0], g); np.add.at(F, E[:, 1], -g)
        if ST.get("angle_k"):
            # edges kept from facing the root (Jason, 2026-12-21): where an edge's direction is within less than
            # angle_min (a cosine) of pointing outwards from the root at its parent, the child is nudged outwards, more as
            # the run goes on, so branches grow away from the root instead of being bent afterwards
            pa_, ch_ = E[:, 0], E[:, 1]
            mk = depth_of[pa_] >= 2
            pa_, ch_ = pa_[mk], ch_[mk]
            rh = X[pa_] / (np.linalg.norm(X[pa_], axis=1, keepdims=True) + 1e-12)
            dv_ = X[ch_] - X[pa_]; Ld = np.linalg.norm(dv_, axis=1) + 1e-12
            cs = np.sum(dv_ * rh, axis=1) / Ld
            lack = ST.get("angle_min", 0.0) - cs
            mm = (lack > 0) & (Ld > ST.get("angle_minlen", 0.0))   # angle_minlen: only edges long enough to see
            ramp = min(1.0, (it_ + 1) / max(1.0, ST.get("angle_ramp", 0.3) * iters))
            F[ch_[mm]] += (lack[mm] * Ld[mm])[:, None] * rh[mm] * ST["angle_k"] * ramp
        if ST.get("outward"):
            # no path runs backwards: a child closer to the root than its parent plus a small step is pushed outwards
            rr = np.linalg.norm(X, axis=1) + 1e-9
            pa, ch = E[:, 0], E[:, 1]
            deficit = rr[pa] + ST.get("out_step", 0.004) - rr[ch]
            m = (deficit > 0) & (depth_of[pa] >= 2)
            np.add.at(F, ch[m], (deficit[m] / rr[ch[m]])[:, None] * X[ch[m]] * ST["outward"])
        # within a group: pairs closer than the widest nested gap; each pair's gap depends on where the two part
        # (in spatial chunks: on the full map the first iterations hold about 250 million close pairs, too many for
        # memory at once; the forces are the same as from one query_pairs call)
        within_push(X, F, far_in, gid, A, nest, 0.25, shape=shape)
        if thick is not None and len(thick) and it_ % 2 == 0:
            ext = float((X.max(axis=0) - X.min(axis=0)).max()) + 0.24
            unit_ = ext / (cv.inches * 72)                     # layout units per point, about as the page will draw
            Et = E[thick]
            M = (X[Et[:, 0]] + X[Et[:, 1]]) / 2
            R = ST["thick_push"] * wpt[thick] * unit_ + ST.get("thick_pad", 0.0)
            # thick edge against nodes (not its own two ends)
            tree_ = cKDTree(X)
            hits = tree_.query_ball_point(M, R)
            ei = np.repeat(np.arange(len(Et)), [len(h) for h in hits]); nj = np.fromiter((j for h in hits for j in h), dtype=np.int64, count=len(ei))
            mm = (nj != Et[ei, 0]) & (nj != Et[ei, 1])
            ei, nj = ei[mm], nj[mm]
            if len(ei):
                dv = M[ei] - X[nj]; dist = np.linalg.norm(dv, axis=1) + 1e-9
                push = ((R[ei] - dist) / dist)[:, None] * dv * ST.get("thick_k", 0.15)
                np.add.at(F, Et[ei, 0], push / 2); np.add.at(F, Et[ei, 1], push / 2); np.add.at(F, nj, -push)
            # thick edge against thick edge
            pr = cKDTree(M).query_pairs(2 * float(R.max()), output_type="ndarray")
            if len(pr):
                a_, b_ = pr[:, 0], pr[:, 1]
                share_ = (Et[a_] [:, :, None] == Et[b_][:, None, :]).any(axis=(1, 2))
                a_, b_ = a_[~share_], b_[~share_]
                dv = M[b_] - M[a_]; dist = np.linalg.norm(dv, axis=1) + 1e-9; need = R[a_] + R[b_]
                m2 = dist < need
                a_, b_, dv, dist, need = a_[m2], b_[m2], dv[m2], dist[m2], need[m2]
                push = ((need - dist) / dist)[:, None] * dv * ST.get("thick_k", 0.15)
                np.add.at(F, Et[a_, 0], -push / 2); np.add.at(F, Et[a_, 1], -push / 2)
                np.add.at(F, Et[b_, 0], push / 2); np.add.at(F, Et[b_, 1], push / 2)
        if ST.get("macro") and sp:
            for col, mult in ((0, ST.get("macro_mult", 0.8)), (1, ST.get("macro_mult", 0.8) * 0.9)):
                macro_push(F, col, mult, ST.get("macro_k", 0.10))
        pairs = []
        # across groups: each node against its nearest few nodes in other groups (memory stays small at any spacing)
        if it_ % 2 == 0:
            cross = []
            for g_ in groups_u:
                mine, other = np.flatnonzero(gid == g_), np.flatnonzero(gid != g_)
                if not len(mine) or not len(other):
                    continue
                dd, jj = cKDTree(X[other]).query(X[mine], k=4, distance_upper_bound=cross_gap)
                ok = np.isfinite(dd)
                ii = np.repeat(mine[:, None], 4, axis=1)[ok]
                cross.append(np.column_stack([ii, other[jj[ok]]]))
            cross_pairs = np.vstack(cross) if cross else np.zeros((0, 2), int)
        if len(cross_pairs):
            pairs.append((cross_pairs, cross_gap, 0.125))
        for pr, need, k_ in pairs:
            i, j = pr[:, 0], pr[:, 1]
            d = X[j] - X[i]
            dist = np.linalg.norm(d, axis=1) + 1e-9
            m = dist < need
            push = ((need - dist) / dist)[:, None] * d * k_ * m[:, None]
            np.add.at(F, i, -push); np.add.at(F, j, push)
        if ST.get("anchor"):
            # a pull back towards the starting layout (where groups are clean, nested bundles that never cross), so the
            # push only spreads nodes locally; with anchor_decay it fades over the run
            F += ST["anchor"] * (1 - ST.get("anchor_decay", 0.0) * it_ / iters) * (X_start * ST.get("expand", 1.0) - X)
        F += nrng.normal(0, ST["noise"] * (1 - it_ / iters), X.shape)
        F[fixed] = 0
        step_ = ST.get("step", 0.01) * ((1 - 0.8 * it_ / iters) if ST.get("anneal") else 1.0)
        if ST.get("clip") == "norm":
            # cap each node's move by its length, keeping its direction (clipping x and y apart sends every jammed node
            # exactly one step along both axes, which packs nodes into square clumps on an x/y grid)
            nF = np.linalg.norm(F, axis=1)
            X += F * np.minimum(1.0, step_ / (nF + 1e-12))[:, None]
        else:
            X += np.clip(F, -step_, step_)
    # No edge points back towards the centre (Jason, 2026-12-21: "the most extreme is perpendicular"): counted, and with
    # outward_hard, every child closer to the root than its parent is moved straight out to its parent's distance
    # (along its own direction from the root), parents before children, so the rule holds for every edge.
    rr_ = np.linalg.norm(X, axis=1)
    inward = int(np.sum((rr_[E[:, 1]] < rr_[E[:, 0]] - 1e-9) & (depth_of[E[:, 0]] >= 2)))
    print(f"edges pointing inwards: {inward} of {len(E)}", flush=True)
    if ST.get("outward_hard") in ("heading", "radial_subtree"):
        # the whole subtree moves with the child, so the branch keeps its own shape. heading: an edge may turn at most
        # 90 degrees from the edge into its parent (a branch never doubles back); radial_subtree: a child never closer to
        # the root than its parent
        moved_ = 0
        for c in dfs:
            p_ = parent_ix[c]
            if p_ < 0 or depth_of[p_] < 2:
                continue
            v = X[c] - X[p_]; L_ = np.linalg.norm(v)
            if L_ < 1e-12:
                continue
            if ST["outward_hard"] == "heading":
                g_ = parent_ix[p_]
                h_ = X[p_] - (X[g_] if g_ >= 0 else np.zeros(2)); hn = np.linalg.norm(h_)
                if hn < 1e-12:
                    continue
                h_ = h_ / hn
            else:
                h_ = X[p_] / (np.linalg.norm(X[p_]) + 1e-12)
            comp = float(v @ h_)
            if comp >= 0:
                continue
            w_ = v - comp * h_                               # the part across the heading: the edge turned to perpendicular
            wn = np.linalg.norm(w_)
            w_ = w_ / wn * L_ if wn > 1e-12 else np.array([-h_[1], h_[0]]) * L_
            sub_ = dfs[at[c]:at[c] + int(cnt[c])]
            X[sub_] += (X[p_] + w_) - X[c]; moved_ += 1
        print(f"subtrees turned: {moved_}", flush=True)
    elif ST.get("outward_hard"):
        moved_ = 0
        for c in dfs:
            p_ = parent_ix[c]
            if p_ < 0 or depth_of[p_] < 2:
                continue
            rp, rc = np.linalg.norm(X[p_]), np.linalg.norm(X[c])
            need_ = rp + ST.get("out_step_hard", 0.0)
            if rc < need_:
                X[c] = X[c] * (need_ / max(rc, 1e-12)); moved_ += 1
        print(f"moved outwards: {moved_}", flush=True)
    if True:
        c_, n_, out_ = crossings()
        print(f"crossings: {c_} among {n_} short segments ({out_:.1%} longer ones not checked)", flush=True)
    if ST.get("untangle"):
        # Leaves of one parent swap places so that, seen from the parent, they run in the same order as in the
        # starting layout (where siblings never cross); their positions stay where the relaxing put them.
        par_ix = {}
        for a_, b_ in E:
            par_ix[b_] = a_
        leaves_of = {}
        for b_, a_ in par_ix.items():
            if not has_kids[b_]:
                leaves_of.setdefault(a_, []).append(b_)
        def ang(P, Q, ref):
            d = Q - P
            return (math.atan2(d[1], d[0]) - ref + math.pi) % (2 * math.pi)
        for a_, lv in leaves_of.items():
            if len(lv) < 2:
                continue
            g_ = par_ix.get(a_)
            ref_now = math.atan2(*(X[a_] - (X[g_] if g_ is not None else np.zeros(2)))[::-1])
            ref_start = math.atan2(*(X_start[a_] - (X_start[g_] if g_ is not None else np.zeros(2)))[::-1])
            order_start = sorted(lv, key=lambda b_: ang(X_start[a_], X_start[b_], ref_start))
            spots = sorted((X[b_].copy() for b_ in lv), key=lambda q: ang(X[a_], q, ref_now))
            for b_, q in zip(order_start, spots):
                X[b_] = q
    if ST.get("tufts"):
        par_ix = {b_: a_ for a_, b_ in E}
        leaves_of = {}
        for b_, a_ in par_ix.items():
            if not has_kids[b_]:
                leaves_of.setdefault(a_, []).append(b_)
        trng = np.random.default_rng(11)
        for a_, lv in leaves_of.items():
            g_ = par_ix.get(a_)
            base_pt = X[g_] if g_ is not None else np.zeros(2)
            hd = X[a_] - base_pt
            span_in = np.linalg.norm(hd)
            if span_in < 1e-9:
                continue
            hd = hd / span_in
            # the tuft's reach: a fraction of the parent's own edge, within bounds; wider fans for more leaves
            reach = float(np.clip(0.45 * span_in, 1.5 * sp, 6 * sp)) if sp else float(np.clip(0.45 * span_in, 0.012, 0.05))
            n_ = len(lv)
            width = math.radians(min(150.0, 18.0 * n_ + 10.0))
            order_start = sorted(lv, key=lambda b_: math.atan2(*(X_start[b_] - X_start[a_])[::-1]))
            h_ang = math.atan2(hd[1], hd[0])
            for m_, b_ in enumerate(order_start):
                t_ = (m_ + 0.5) / n_ - 0.5
                an = h_ang + width * t_ + trng.uniform(-0.15, 0.15) * width / max(n_, 1)
                r_ = reach * trng.uniform(0.55, 1.0) * (1 - 0.35 * abs(t_) * 2)   # the fan's sides a little shorter
                X[b_] = X[a_] + r_ * np.array([math.cos(an), math.sin(an)])
    pos = {k: X[ix[k]] for k in ids}
    for k in ids:
        nodes[k]["pos"] = pos[k]
    # The page frame is fixed now, so ribbon widths (in points) can be turned into layout units while placing edges.
    x0, y0 = X.min(axis=0); x1, y1 = X.max(axis=0)
    cv.map_ext = (float(x0), float(x1), float(y0), float(y1))
    set_frame(cv)
    unit = (cv.frame[1] - cv.frame[0]) / (cv.inches * 72)  # layout units per point
    # Every node has a width W (points) that grows with the steps beneath it. The edge into a node arrives exactly W
    # wide. At a node the edges to its children leave side by side, each taking its share of W (its subtree's share of
    # the node's steps), ordered by the side they turn to, so together they fill the node's width; each then grows or
    # narrows smoothly to its own child's W. Each edge leaves along the heading the edge into its parent arrived with,
    # so every path is smooth from the root to its leaf, and its colour runs from its parent's colour to its child's.
    kids_of = {}
    for k in ids:
        if nodes[k]["par"]:
            kids_of.setdefault(nodes[k]["par"], []).append(k)
    bsize = {b["id"]: b["size"] for b in G}
    def sub(k):
        n = nodes[k]
        return total if n["depth"] == 0 else bsize[k] if n["depth"] == 1 else n["it"]["size"] if n["depth"] == 2 else n["size"]
    W = {k: lw_of(sub(k), total, cv.f) for k in ids}
    bhue = {b["id"]: sum(PAL.get("hues", HUES)[b["name"]]) / 2 for b in G}
    def ncol(k):
        n = nodes[k]
        return (oklch(*PAL["trunk"], 60) if n["depth"] == 0 else oklch(*PAL["hubline"], bhue[k]) if n["depth"] == 1
                else n["it"]["line"] if n["depth"] == 2 else n["col"])
    heading = {}
    w_root = max(W[c] for c in kids_of["ROOT"])           # the root's edges all leave at this width, in the root's colour
    cv.dot(0, 0, 0, oklch(*PAL["rootdot"], 60), diam=max(w_root * 2.2, 22 * cv.f))   # the root: the largest dot on the page
    for pk in ids:                                           # ids run parents before children (built top-down)
        cs = kids_of.get(pk, [])
        if not cs:
            continue
        P = np.asarray(nodes[pk]["pos"], dtype=float)
        hp = heading.get(pk)
        if hp is not None:                                   # order the children by the side they turn to
            nrm = np.array([-hp[1], hp[0]])
            def turn(c):
                d = np.asarray(nodes[c]["pos"], dtype=float) - P
                return math.atan2(hp[0] * d[1] - hp[1] * d[0], hp[0] * d[0] + hp[1] * d[1])
            cs = sorted(cs, key=turn)
        acc = -W[pk] / 2
        for c in cs:
            n = nodes[c]
            P2 = np.asarray(n["pos"], dtype=float)
            share = W[pk] * sub(c) / max(1, sub(pk))
            w_start = max(0.2 * cv.f, share)
            if hp is None:                                   # the root: its edges all start at its centre
                P0, h = P, (P2 - P) / (np.linalg.norm(P2 - P) + 1e-9)
                w_start = w_root
            else:
                P0, h = P + nrm * (acc + share / 2) * unit, hp
                acc += share
            L = np.linalg.norm(P2 - P0) + 1e-9
            bend = ST["bend"]
            if ST.get("untangle") and not kids_of.get(c):
                # a leaf behind or beside its parent's heading gets a gentler bend, so its edge does not loop round
                cos_t = float(np.dot(h, (P2 - P0) / L))
                bend *= max(0.15, cos_t)
            P1 = P0 + h * bend * L
            t = np.linspace(0, 1, 20)[:, None]
            pts = (1 - t) ** 2 * P0 + 2 * (1 - t) * t * P1 + t ** 2 * P2
            a = P2 - P1
            heading[c] = a / (np.linalg.norm(a) + 1e-9)
            dc = (oklch(*PAL["hubdot"], bhue[c]) if n["depth"] == 1 else n["it"]["dotc"] if n["depth"] == 2 else n["dcol"])
            # dot_k (Jason, 2026-12-21): dots as wide as dot_k times the line arriving at them, so they shrink
            # steadily from the root outwards instead of only the root standing out
            dd = max(ST.get("dot_min", 1.3) * cv.f, ST["dot_k"] * W[c]) if ST.get("dot_k") else None
            cv.line(pts, ncol(pk), w_start, W[c], ncol(c)); cv.dot(P2[0], P2[1], n["depth"], dc, diam=dd)
    for b in G:
        b["hub"] = tuple(pos[b["id"]])
    # labels: every hand-built node or group holding at least LABEL_SHARE of the steps, at any depth, beside its node
    # label candidates (Jason, 2026-12-21: choose the labels in the editor): every hand-built node and model-made group
    # down to label_cand_depth holding at least label_cand_share of the steps; the ones the rule above picks are the
    # defaults (cv.labels), all of them go in cv.cands for the editor and label_file
    cv.cands = []
    for k in ids:
        n = nodes[k]
        if n["depth"] < 2 or k not in N or not N[k].get("label"):
            continue
        hb_ = N[k].get("taxonomy") or n["depth"] == 2
        if not (hb_ or N[k].get("grouping")):
            continue
        share = sub(k) / total
        xrisk_group = n["depth"] == 2 and any(b["name"] == "X-risk" and n["it"] in b["items"] for b in G)
        default_ = hb_ and not ((share < LABEL_SHARE and not xrisk_group) or n["depth"] > 4)
        if not default_ and (share < ST.get("label_cand_share", 0.002) or n["depth"] > ST.get("label_cand_depth", 7)):
            continue
        g = np.asarray(pos[k], dtype=float)
        u = heading.get(k, g / (np.linalg.norm(g) + 1e-9))
        # every candidate place for the label (Jason, 2026-12-21: placed to look good, close enough to be reasonable);
        # render() picks one by label_place, so labels can be moved without laying the map out again
        mem, st_ = [], [k]
        while st_:
            x_ = st_.pop(); mem.append(x_); st_.extend(kids_of.get(x_, []))
        cen = np.mean([pos[x_] for x_ in mem], axis=0)
        if "_lab_tree" not in ST:
            ST["_lab_tree"] = cKDTree(np.array([pos[x_] for x_ in ids]))
        best = None
        for rr_ in (0.03, 0.06, 0.10, 0.15):
            for a_ in np.linspace(0, 2 * math.pi, 24, endpoint=False):
                c_ = g + rr_ * np.array([math.cos(a_), math.sin(a_)])
                sc = len(ST["_lab_tree"].query_ball_point(c_, 0.03)) + 40 * rr_   # fewest nodes near, then nearest
                if best is None or sc < best[0]:
                    best = (sc, c_)
        anchor = g + u * 0.02
        cand_ = dict(txt=short(N[k]["label"]), share=share, end=tuple(g), anchor=tuple(anchor),
                     node_anchor=tuple(anchor), g=tuple(g), cen=tuple(cen), empty=tuple(best[1]),
                     col=oklch(*PAL["label"], n["it"]["hue"]),   # darker than the lines, to read easily
                     node=k, par=n["par"], depth=n["depth"], kind="hand-built" if hb_ else "group", default=default_,
                     full=N[k]["label"])
        cv.cands.append(cand_)
        if default_:
            cv.labels.append(cand_)
    cand_ids = {c["node"] for c in cv.cands}
    for c in cv.cands:                                      # the nearest candidate above, for the editor's tree
        p_ = c["par"]
        while p_ and p_ not in cand_ids:
            p_ = nodes[p_]["par"] if p_ in nodes else None
        c["up"] = p_
    if ST.get("leaf_labels") and ST.get("leaf_final"):
        # The published poster's first steps as a fixed list by area (poster_first_steps_final.json). The judge picks
        # from a shortlist that depends on the layout, and the layout on the version of the map, so a poster drawn from
        # a later version (the poster's layout is from 2026-12-22) would otherwise show other steps.
        fin = json.load(open(ST["leaf_final"]))
        by_label = {N[k]["label"]: k for k in ids if k in N}
        cv.leaf_jobs, missing = [], []
        for area_, txts in fin.items():
            ks = [by_label[t] for t in txts if t in by_label]
            missing += [t for t in txts if t not in by_label]
            cv.leaf_jobs.append(dict(area=area_, picks=[N[k]["label"] for k in ks],
                                     pool=[dict(txt=N[k]["label"], leaf=tuple(float(v) for v in pos[k]),
                                                col=oklch(*PAL["example"], nodes[k]["it"]["hue"])) for k in ks]))
        if missing:
            print(f"first steps not in this map, left out: {len(missing)}: " + "; ".join(missing), flush=True)
        leaf_build(cv)
    elif ST.get("leaf_labels"):
        # First steps by impact area (Jason: concrete, and covering the areas representatively). Each area (a branch's
        # group, split into its own sub-areas) gets a share of LEAF_N slots that grows with the square root of its steps,
        # at least one; in each area the judge picks that many distinct, concrete actions from a shortlist of its leaf
        # activities (more authors first, then longer wording; leaves in the area's outer half, so hairlines stay short).
        LEAF_N = ST.get("leaf_n", 90)
        leaf_ok = lambda k: (nodes[k]["depth"] >= 3 and not kids_of.get(k) and k in N and N[k].get("type") == "activity"
                             and 12 <= len(N[k].get("label", "")) <= 95)
        def top3(k):                                         # the node's ancestor at depth 3 (its sub-area)
            while nodes[k]["depth"] > 3:
                k = nodes[k]["par"]
            return k
        areas = collections.defaultdict(list)
        for k in ids:
            if leaf_ok(k):
                areas[(nodes[k]["it"]["id"], top3(k))].append(k)
        gsize = {it["id"]: it["size"] for b in G for it in b["items"]}
        glabel = {it["id"]: (b["name"], it["label"] or b["name"]) for b in G for it in b["items"]}
        groups_ = collections.defaultdict(list)
        for (g_, a_), ks in areas.items():
            groups_[g_].append((a_, ks))
        wsum = sum(math.sqrt(gsize[g_]) for g_ in groups_)
        jobs = []
        for g_, subs in groups_.items():
            q_g = max(1, round(LEAF_N * math.sqrt(gsize[g_]) / wsum))
            subs.sort(key=lambda t: -len(t[1]))
            ssum = sum(math.sqrt(len(ks)) for _, ks in subs)
            alloc = [(a_, ks, max(0, round(q_g * math.sqrt(len(ks)) / ssum))) for a_, ks in subs]
            given = sum(n_ for _, _, n_ in alloc)
            alloc = [(a_, ks, n_ + (1 if given < q_g and ix_ < q_g - given else 0)) for ix_, (a_, ks, n_) in enumerate(alloc)]
            for a_, ks, n_ in alloc:
                if n_ <= 0:
                    continue
                gp = np.asarray(pos[g_], dtype=float)
                d_ = {k: float(np.linalg.norm(np.asarray(pos[k], dtype=float) - gp)) for k in ks}
                med = float(np.median(list(d_.values())))
                pool = [k for k in ks if d_[k] >= med] or ks
                pool = sorted(pool, key=lambda k: (-N[k].get("n_voices", 1), -len(N[k]["label"])))[:max(30, 4 * n_)]
                sub_name = short(N[a_]["label"]) if a_ in N and a_ != g_ else ""
                area = " > ".join(x for x in (*glabel[g_], sub_name) if x)
                jobs.append((area, min(n_, len(pool)), pool))
        chosen = pick_first_steps(N, jobs)
        # every area's shortlist and the judge's picks, kept with the layout, so render() can swap or thin them
        cv.leaf_jobs = []
        for (area_, n_, pool_), ks in zip(jobs, chosen):
            cv.leaf_jobs.append(dict(area=area_, picks=[N[k]["label"] for k in ks],
                                     pool=[dict(txt=N[k]["label"], leaf=tuple(float(v) for v in pos[k]),
                                                col=oklch(*PAL["example"], nodes[k]["it"]["hue"])) for k in pool_]))
        leaf_build(cv)


def leaf_build(cv):
    """The first steps for the edges from cv.leaf_jobs: the judge's picks, with leaf_exclude's steps swapped for the next
    unused step of the same shortlist (poster/poster_edge_exclude.json) and leaf_keep thinning them (each area
    its share, at least one, the judge's first picks first). No judge calls."""
    fixed = bool(ST.get("leaf_final"))                       # a fixed list is already swapped and thinned
    excl = set(json.load(open(ST["leaf_exclude"]))["exclude"]) if ST.get("leaf_exclude") and not fixed else set()
    used, chosen, swapped = set(), [], []
    for j in cv.leaf_jobs:
        used.update(j["picks"])
    for j in cv.leaf_jobs:
        keep = [t for t in j["picks"] if t not in excl]
        for c in j["pool"]:
            if len(keep) >= len(j["picks"]):
                break
            if c["txt"] not in used and c["txt"] not in excl:
                keep.append(c["txt"]); used.add(c["txt"]); swapped.append(c["txt"])
        chosen.append(keep)
    if excl:
        print(f"first steps: {len(excl)} excluded, {len(swapped)} swapped in: " + "; ".join(swapped), flush=True)
    if ST.get("leaf_keep") and not fixed:
        tot_ = sum(len(ks) for ks in chosen)
        r_ = ST["leaf_keep"] / max(1, tot_)
        chosen = [ks[:max(1, round(len(ks) * r_))] for ks in chosen]
        print(f"first steps kept: {sum(len(ks) for ks in chosen)} of {tot_}", flush=True)
    by_txt = {c["txt"]: c for j in cv.leaf_jobs for c in j["pool"]}
    P_ = np.array([by_txt[t]["leaf"] for ks in chosen for t in ks], dtype=float)
    ctr = (P_.min(axis=0) + P_.max(axis=0)) / 2
    cv.leaf_labels = []
    for ks in chosen:
        for t in ks:
            c = by_txt[t]
            d = np.asarray(c["leaf"]) - ctr
            cv.leaf_labels.append(dict(txt=t, leaf=c["leaf"], theta=math.atan2(d[1], d[0]), ctr=tuple(ctr), col=c["col"]))

PICKQ = """These are first steps (activities) from AI-safety theories of change, all from one impact area of a map of the
field. A poster shows a few of them as examples of what someone who wants to work on this area could actually start
doing. Pick the requested number of steps that are concrete first actions: each names who acts and a specific thing
they do (a method, tool, test, policy, dataset, programme or institution). Together your picks should cover different
kinds of work within the area, not near-copies of one idea. Avoid vague or generic steps (for example "Developers
improve AI capabilities", "Humanity regulates AI systems", "The lab changes model behavior"). When two are equally
concrete, prefer the one more authors share. Return the numbers of your picks."""
PICKQ_S = {"type": "object", "additionalProperties": False, "required": ["picks", "why"],
           "properties": {"picks": {"type": "array", "items": {"type": "integer"}}, "why": {"type": "string"}}}


NO_JUDGE = False   # --no-judge: the shortlist's first picks, no API calls (test renders)


def pick_first_steps(N, jobs, model="gpt-6.2-sol"):
    """jobs: (area name, how many, shortlist of leaf activities). Returns the judge's picks for each (cached in
    data/cache/poster-first-steps.json). Without an API key it falls back to the shortlist's first (most shared, longest)."""
    import hashlib
    from concurrent.futures import ThreadPoolExecutor
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    cpath = os.path.join(root, ST["picks_cache"]) if ST.get("picks_cache") else os.path.join(root, "poster", "poster_first_steps.json")
    cache = json.load(open(cpath)) if os.path.exists(cpath) else {}
    try:
        if NO_JUDGE:
            raise RuntimeError("--no-judge")
        from merge import call, load_env
        load_env()
        from openai import OpenAI
        client = OpenAI()
    except Exception:  # noqa: BLE001
        client = None
    def one(job):
        area, n_, sl = job
        key = hashlib.sha1((model + "\0v2\0" + area + f"\0{n_}\0" + "\0".join(sl)).encode()).hexdigest()
        if key in cache:
            return cache[key]
        if client is None or len(sl) <= n_:
            return sl[:n_]
        user = (f"Impact area: {area}\nPick {n_}.\n\n"
                + "\n".join(f"{i + 1}. {N[k]['label']}  (authors: {N[k].get('n_voices', 1)})" for i, k in enumerate(sl)))
        r, _ = call(client, model, PICKQ, user, PICKQ_S, "picks")
        got = []
        for x in r["picks"]:
            if 1 <= int(x) <= len(sl) and sl[int(x) - 1] not in got:
                got.append(sl[int(x) - 1])
        got = (got + [k for k in sl if k not in got])[:n_]
        cache[key] = got
        return got
    with ThreadPoolExecutor(8) as ex:
        out = list(ex.map(one, jobs))
    os.makedirs(os.path.dirname(cpath), exist_ok=True)
    json.dump(cache, open(cpath, "w"), indent=0)
    return out

# ---------------------------------------------------------------- blooms
def design_blooms(N, kids, size, G, cv, rng):
    total = sum(b["size"] for b in G)
    big = max(it["size"] for b in G for it in b["items"])
    items = [(b, it) for b in G for it in b["items"]]
    for b, it in items:
        it["Rb"] = 0.07 + 0.50 * (it["size"] / big) ** 0.5
    # anchors: each branch a sector in proportion to its blooms' widths, blooms spread along it
    angular_plan(G, math.radians(30), math.radians(2), pw=0.5, minw_deg=6)
    C = np.array([[(0.45 + it["Rb"]) * math.cos(it["mid"]), (0.45 + it["Rb"]) * math.sin(it["mid"])] for b, it in items])
    A = C.copy()
    Rb = np.array([it["Rb"] for b, it in items])
    br = np.array([BRANCHES.index(b["name"]) for b, it in items])
    for _ in range(4000):                                     # push blooms apart, springs back to their anchors
        F = (A - C) * 0.03
        for i in range(len(C)):
            d = C - C[i]
            dist = np.linalg.norm(d, axis=1) + 1e-9
            need = Rb + Rb[i] + np.where(br == br[i], 0.05, 0.16)
            m = (dist < need); m[i] = False
            F[m] += (((need - dist) / dist)[m, None] * d[m]) * 0.5
        dist0 = np.linalg.norm(C, axis=1) + 1e-9             # keep clear of the root and its hubs
        need0 = Rb + 0.22
        m0 = dist0 < need0
        F[m0] += ((need0 - dist0) / dist0)[m0, None] * C[m0] * 0.5
        C += F
    cv.dot(0, 0, 0, "#6b6b6b")
    R_HUB = 0.12
    for b in G:
        hx, hy = R_HUB * math.cos(b["mid"]), R_HUB * math.sin(b["mid"])
        b["hub"] = (hx, hy)
        cv.line(polar_curve((0, 0), 0, b["mid"], R_HUB, b["mid"], 8), oklch(0.70, 0.02, 60), lw_of(b["size"], total, cv.f) * 1.2)
        cv.dot(hx, hy, 1, oklch(0.55, 0.02, 60))
    q = 0.85
    for k, (b, it) in enumerate(items):
        cx, cy = C[k]
        out = math.atan2(cy, cx)
        # stem: from the hub, leaving along the hub's heading, into the bloom's centre
        H = np.array(b["hub"]); P2 = np.array([cx, cy])
        hd = H / np.linalg.norm(H)
        P1 = H + hd * 0.55 * np.linalg.norm(P2 - H)
        t = np.linspace(0, 1, 40)[:, None]
        cv.line((1 - t) ** 2 * H + 2 * (1 - t) * t * P1 + t ** 2 * P2, it["line"], lw_of(it["size"], total, cv.f) * 1.1)
        # the stem arrives heading along P2 - P1; leave that side open
        arrive = math.atan2(*(P2 - P1)[::-1])
        Dg = max(1, it["D"])
        rad_of = (lambda R, Dg: (lambda d: R * (1 - q ** d) / (1 - q ** (Dg + 1))))(it["Rb"], Dg)
        lo, hi = arrive - math.radians(150), arrive + math.radians(150)
        recs = fan(kids, size, it["members"], lo, hi, 0.0, arrive, rad_of, rng, jit=0.25)
        ntop = max([r[5] for r in recs] + [0]) + 1
        for (c, par, (pr, pa), (cr, ca), s, t_, d) in recs:
            n = 6 + int(min(30, abs(ca - pa) * 60 + abs(cr - pr) * 60))
            cv.line(polar_curve((cx, cy), pr, pa, cr, ca, n), shade(it, t_, ntop), lw_of(s, total, cv.f))
            cv.dot(cx + cr * math.cos(ca), cy + cr * math.sin(ca), 2 + d, shade(it, t_, ntop, dot=True))
        cv.dot(cx, cy, 2, it["dotc"])
        it["end"] = (cx + it["Rb"] * math.cos(out), cy + it["Rb"] * math.sin(out))
        it["anchor"] = (cx + (it["Rb"] + 0.04) * math.cos(out), cy + (it["Rb"] + 0.04) * math.sin(out))
        it["mid"] = out


DESIGNS = {"petals": design_petals, "swirl": design_swirl, "blooms": design_blooms, "tendrils": design_tendrils}


# ---------------------------------------------------------------- render
def render(cv, G, design, inches, dpi, out, png_only):
    f = cv.f
    cv.export = []                                           # labels on the map, for the label editor (label_json)
    if ST.get("leaf_pt"):                                    # edge text size in printed points on the page
        ST["leaf_fs"] = ST["leaf_pt"] / cv.f
    if getattr(cv, "leaf_jobs", None) and ST.get("leaf_labels"):
        leaf_build(cv)                                       # first steps and side columns chosen at drawing time
        if getattr(cv, "map_ext", None):
            set_frame(cv)
    if cv.frame:
        x0, x1, y0, y1 = cv.frame
    else:
        pts = np.vstack(cv.paths + [np.array([[d[0], d[1]] for d in cv.dots])])
        x0, y0 = pts.min(axis=0); x1, y1 = pts.max(axis=0)
        x0, x1, y0, y1 = x0 - 0.42, x1 + 0.42, y0 - 0.14, y1 + 0.14
    PT = inches * 72 / (x1 - x0)
    fig = plt.figure(figsize=(inches, inches * (y1 - y0) / (x1 - x0)))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_axis_off(); ax.set_aspect("equal")
    ax.set_xlim(x0, x1); ax.set_ylim(y0, y1)
    idx = sorted(range(len(cv.paths)), key=lambda i: -cv.lws[i])
    plain = [i for i in idx if cv.ends[i] is None]
    ribbons = [i for i in idx if cv.ends[i] is not None]
    if plain:
        ax.add_collection(LineCollection([cv.paths[i] for i in plain], colors=[cv.cols[i] for i in plain],
                                         linewidths=[cv.lws[i] for i in plain], capstyle="round", joinstyle="round", zorder=3, alpha=LINE_ALPHA))
    # Seeing the tree in the colour (Jason, 2026-12-21: "a ball of colour"): shade_dark darkens lines by their width (the
    # trunk most), shade_light pales the thin outer lines towards the page; outline puts a rim in the page colour round
    # every line and dot wider than outline_min points; thick_on_top draws the trunk and branches over the plumes.
    sh_k, sh_l, ol = ST.get("shade_dark", 0.0), ST.get("shade_light", 0.0), ST.get("outline", 0.0)
    ol_min = ST.get("outline_min", 1.0) * f
    bgc = np.array(matplotlib.colors.to_rgb(PAL["bg"]))
    wmax = max(cv.lws) if cv.lws else 1.0
    def shade(c, w):
        if not (sh_k or sh_l):
            return np.asarray(c)
        t = (max(w, 0.0) / wmax) ** ST.get("shade_gamma", 0.35)
        c = np.asarray(c[:3]) * (1 - sh_k * t)
        return c + (bgc - c) * sh_l * (1 - t)
    if ST.get("thick_on_top"):
        ribbons = ribbons[::-1]
    if ribbons:
        unit = 1 / PT                                        # layout units per point
        polys, pcols = [], []
        for i in ribbons:
            p = cv.paths[i]
            tg = np.gradient(p, axis=0)
            nm = np.column_stack([-tg[:, 1], tg[:, 0]]) / (np.linalg.norm(tg, axis=1)[:, None] + 1e-12)
            w = np.linspace(cv.lws[i], cv.ends[i], len(p))[:, None] * unit / 2
            left, right = p + nm * w, p - nm * w
            if ol and max(cv.lws[i], cv.ends[i]) > ol_min:   # a rim in the page colour, just under this line
                w2 = w + ol * f * unit
                polys.append(np.vstack([p + nm * w2, (p - nm * w2)[::-1]])); pcols.append(tuple(bgc))
            c0, c1 = shade(cv.cols[i], cv.lws[i]), shade(cv.cols1[i], cv.ends[i])
            nseg = 1 if np.abs(c0 - c1).max() < 0.01 else 6 if max(cv.lws[i], cv.ends[i]) > 1.0 * f else 3
            cut = np.linspace(0, len(p) - 1, nseg + 1).round().astype(int)
            for j in range(nseg):                            # colour steps along the ribbon, parent's to child's
                a, b = cut[j], cut[j + 1]
                polys.append(np.vstack([left[a:b + 1], right[a:b + 1][::-1]]))
                tm = (a + b) / 2 / (len(p) - 1)
                pcols.append(tuple(c0 + (c1 - c0) * tm))
        ax.add_collection(PolyCollection(polys, facecolors=pcols, edgecolors=pcols, linewidths=0.12 * f, zorder=3, alpha=LINE_ALPHA))
    D = sorted(cv.dots, key=lambda d: d[2], reverse=True)
    dd_ = [(d[4] or dot_diam(d[2], f)) for d in D]
    ax.scatter([d[0] for d in D], [d[1] for d in D], s=[x_ ** 2 for x_ in dd_],
               c=[tuple(shade(d[3], dd_[k] / ST.get("dot_k", 1.8))) for k, d in enumerate(D)],
               edgecolors=tuple(bgc), linewidths=[ol * f if (ol and dd_[k] > 2 * ol_min) else 0 for k in range(len(D))], zorder=4)
    # labels: beside each group's outer end, pushed apart on each side, a hairline back where one had to move
    total = sum(b["size"] for b in G)
    labs = []
    man_ = {m["key"]: m for m in json.load(open(ST["label_file"]))["labels"]} if ST.get("label_file") else {}
    src_ = getattr(cv, "cands", None) or cv.labels
    for l in src_:
        if "g" in l:                                        # label_place: node, centroid (label_t of the way), empty
            lp = ST.get("label_place", "node")
            g_, c_ = np.array(l["g"]), np.array(l["cen"])
            l["anchor"] = (tuple(g_ + ST.get("label_t", 0.5) * (c_ - g_)) if lp == "centroid"
                           else l["empty"] if lp == "empty" else l["node_anchor"])
        txt = wrap(l["txt"], 22)
        fs = f * min(ST.get("label_max", 40), ST.get("label_min", 13) + ST.get("label_k", 70) * l["share"])   # small categories get small type
        key_ = "L:" + txt.replace("\n", " ")
        if ST.get("label_names"):                            # poster-only names (poster/poster_label_names.json)
            if "_names" not in ST:
                ST["_names"] = {k_: v_ for k_, v_ in json.load(open(ST["label_names"])).items() if not k_.startswith("_")}
            t_ = l["txt"]
            if t_ in ST["_names"]:                           # a whole label ("X-risk" -> "Reduce X-risk")
                t_ = ST["_names"][t_]
            else:                                            # a long phrase inside a label
                for o_, n_ in ST["_names"].items():
                    if len(o_) > 25:
                        t_ = t_.replace(o_, n_)
            txt = wrap(t_, 22)
        if man_.get(key_, {}).get("name"):                   # renamed in the label editor (2026-12-24)
            txt = wrap(man_[key_]["name"], 22)
        show_ = man_.get(key_, {}).get("show", l.get("default", True))
        col_ = oklch(*PAL["label"], hue_of(l["col"]))           # in this palette, whatever palette the layout was made in
        labs.append(dict(txt=txt, fs=fs, it=dict(deep=col_, near_node=True), ax=l["anchor"][0], ay=l["anchor"][1],
                         ex=l["end"][0], ey=l["end"][1], h=fs * (txt.count("\n") + 1) * 1.2 / PT, right=l["anchor"][0] >= 0,
                         show=show_, src=l, key=key_))
    for b in G if not cv.labels else []:
        for it in b["items"]:
            share = it["size"] / total
            if not it["label"] or share < MIN_LABEL:
                continue
            txt = wrap(it["label"], 24)
            fs = f * max(16, min(40, 14 + 160 * share ** 0.6))
            labs.append(dict(txt=txt, fs=fs, it=it, ax=it["anchor"][0], ay=it["anchor"][1], ex=it["end"][0], ey=it["end"][1],
                             h=fs * (txt.count("\n") + 1) * 1.2 / PT, right=it["anchor"][0] >= 0))
    if cv.labels:
        # labels beside their nodes: move only labels whose boxes overlap, a little at a time, in two dimensions
        for l in labs:
            nch = max(len(x) for x in l["txt"].split("\n"))
            l["w"] = nch * 0.50 * l["fs"] / PT
            l["x"], l["y"] = l["ax"], l["ay"]
        if ST.get("label_align", "side") == "center":
            box = lambda l: (l["x"] - l["w"] / 2, l["y"] - l["h"] / 2, l["w"], l["h"])
        else:
            box = lambda l: ((l["x"] if l["right"] else l["x"] - l["w"]), l["y"] - l["h"] / 2, l["w"], l["h"])
        shown_ix = [i for i in range(len(labs)) if labs[i].get("show", True)]
        for _ in range(400):
            moved = False
            for i in shown_ix:
                for j in [j_ for j_ in shown_ix if j_ > i]:
                    ax_, ay_, aw, ah = box(labs[i]); bx, by, bw, bh = box(labs[j])
                    ox = min(ax_ + aw, bx + bw) - max(ax_, bx); oy = min(ay_ + ah, by + bh) - max(ay_, by)
                    if ox > 0 and oy > 0:
                        moved = True
                        if oy <= ox:                         # separate along the shorter overlap
                            d = (oy / 2 + 0.003) * (1 if labs[i]["y"] >= labs[j]["y"] else -1)
                            labs[i]["y"] += d; labs[j]["y"] -= d
                        else:
                            d = (ox / 2 + 0.003) * (1 if labs[i]["x"] >= labs[j]["x"] else -1)
                            labs[i]["x"] += d; labs[j]["x"] -= d
            if not moved:
                break
        manual = {m["key"]: m for m in json.load(open(ST["label_file"]))["labels"]} if ST.get("label_file") else {}
        for l in labs:
            c = l["it"]["deep"]
            ba = ST.get("label_box", 0.90)                  # 0: no box, a halo in the page colour instead
            ha_ = ST.get("label_align", "side")
            hal = ("left" if l["right"] else "right") if ha_ == "side" else "center"
            key = l.get("key") or "L:" + l["txt"].replace("\n", " ")
            w_ = l.get("w", 0.0)
            cx_ = l["x"] + (w_ / 2 if hal == "left" else -w_ / 2 if hal == "right" else 0.0)
            if key in manual:                                # placed by hand in the label editor
                cx_, l["y"] = manual[key]["x"], manual[key]["y"]; hal = "center"; l["x"] = cx_
            src = l.get("src", {})
            cv.export.append(dict(key=key, kind="label", txt=l["txt"], x=cx_, y=l["y"], nx=l["ex"], ny=l["ey"], fs=l["fs"],
                                  color=matplotlib.colors.to_hex(c), box=ba, show=bool(l.get("show", True)),
                                  default=bool(src.get("default", True)), share=src.get("share", 0.0),
                                  depth=src.get("depth", 0), node=src.get("node"), up=src.get("up"),
                                  cand=src.get("kind", "hand-built"), full=src.get("full", l["txt"])))
            if ST.get("labels_off") or not l.get("show", True):
                continue
            if math.hypot(cx_ - l["ax"], l["y"] - l["ay"]) > 0.03 or key in manual:
                ax.plot([l["ex"], cx_], [l["ey"], l["y"]], color=c, lw=0.6 * f, alpha=0.5, zorder=2.5)
            ax.text(l["x"], l["y"], l["txt"], ha=hal, va="center", fontsize=l["fs"], color=c,
                    linespacing=1.0, zorder=6, multialignment=hal,
                    bbox=dict(boxstyle="round,pad=0.25", fc=PAL["bg"], ec="none", alpha=ba) if ba > 0 else None,
                    path_effects=None if ba > 0 else [patheffects.withStroke(linewidth=ST.get("label_halo", 5) * f,
                                                                             foreground=PAL["bg"])])
    for side in ((True, False) if not cv.labels else ()):
        L = sorted([l for l in labs if l["right"] == side], key=lambda l: -l["ay"])
        for l in L:
            l["y"] = l["ay"]
        for _ in range(300):
            moved = False
            for u, v in zip(L, L[1:]):
                need = (u["h"] + v["h"]) / 2 + 0.012
                if u["y"] - v["y"] < need:
                    d = (need - (u["y"] - v["y"])) / 2
                    u["y"] += d; v["y"] -= d; moved = True
            if not moved:
                break
        for l in L:
            c = l["it"]["deep"]
            if abs(l["y"] - l["ay"]) > 0.02:
                ax.plot([l["ex"], l["ax"]], [l["ey"], l["y"]], color=c, lw=0.6 * f, alpha=0.5, zorder=2.5)   # under the lines and the labels
            ax.text(l["ax"], l["y"], l["txt"], ha="left" if side else "right", va="center", fontsize=l["fs"], color=c,
                    linespacing=1.0, zorder=6, multialignment="left" if side else "right",
                    bbox=dict(boxstyle="round,pad=0.25", fc=PAL["bg"], ec="none", alpha=0.82) if l["it"].get("near_node") else None)
    cv.title_depth = 0.025 * fig.get_size_inches()[1] * 72 + (112 + 44 + 22 + 20 + 10) * f
    if cv.leaf_labels and not ST.get("plain"):            # plain: the map and its labels only (blog figure, 2026-12-24)
        # first steps along the poster's edges, clear of the drawing: each goes to the left margin, the right margin or
        # the bottom edge, whichever its region faces (the top belongs to the title); labels on one edge are spread out
        # so none overlap, and a faint hairline runs from each to its dot
        fs = ST.get("leaf_fs", LEAF_FS) * f              # leaf_fs: larger edge text (Jason, 2026-12-22)
        m_ = 0.05                                            # distance from the page edge
        ll = []
        for l in cv.leaf_labels:
            l["col"] = oklch(*PAL["example"], hue_of(l["col"]))   # in this palette (see hue_of)
            th = l["theta"]
            c_, s_ = math.cos(th), math.sin(th)
            edge = "bottom" if s_ < -0.85 else ("right" if c_ >= 0 else "left")
            txt = wrap(l["txt"].replace("\u2013", "-").replace("\u2014", "-"), 20 if edge == "bottom" else 30)   # cmr10 has no en dash
            nl = txt.count("\n") + 1
            w_ = max(len(t) for t in txt.split("\n")) * 0.50 * fs / PT
            ll.append(dict(txt=txt, edge=edge, ex=l["leaf"][0], ey=l["leaf"][1], col=l["col"], w=w_, h=nl * fs * 1.15 / PT, fs=fs))
        def fit(L, size, lo, hi, pad):
            """Shrink the type of one edge's labels if they cannot all fit in [lo, hi]."""
            need_all = sum(l[size] for l in L) + pad * max(0, len(L) - 1)
            if L and need_all > (hi - lo):
                k_ = max(0.55, (hi - lo - pad * (len(L) - 1)) / sum(l[size] for l in L))
                for l in L:
                    l["fs"] *= k_; l["w"] *= k_; l["h"] *= k_
        def positions(order, key, size, lo, hi, pad, even=False):
            """Labels in this fixed order along an edge: with even, spread over the whole edge with equal gaps (Jason:
            side columns without gaps); otherwise each as near its dot as it can be without overlapping."""
            if even and order:
                gap = max(pad, ((hi - lo) - sum(l[size] for l in order)) / max(1, len(order) - 1))
                at = lo
                for l in order:
                    l["p"] = at + l[size] / 2
                    at += l[size] + gap
                return
            for l in order:
                l["p"] = min(max(l[key], lo + l[size] / 2), hi - l[size] / 2)
            for _ in range(800):
                moved = False
                for u, v in zip(order, order[1:]):
                    need = (u[size] + v[size]) / 2 + pad
                    if v["p"] - u["p"] < need:
                        d = (need - (v["p"] - u["p"])) / 2
                        u["p"] -= d; v["p"] += d; moved = True
                for l in order:
                    l["p"] = min(max(l["p"], lo + l[size] / 2), hi - l[size] / 2)
                if not moved:
                    break
        def end_of(l):
            if l["edge"] == "left":
                return (x0 + m_ + l["w"] + 0.01, l["p"])
            if l["edge"] == "right":
                return (x1 - m_ - l["w"] - 0.01, l["p"])
            return (l["p"], y0 + m_ + l["h"] + 0.01)
        def crosses(a, b):
            """Do the hairlines of labels a and b cross?"""
            p1, p2, p3, p4 = (a["ex"], a["ey"]), end_of(a), (b["ex"], b["ey"]), end_of(b)
            o = lambda p, q, r: (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])
            return (o(p1, p2, p3) * o(p1, p2, p4) < 0) and (o(p3, p4, p1) * o(p3, p4, p2) < 0)
        def place(L, key, size, lo, hi, pad, even=False):
            """Order one edge's labels so no two hairlines cross: start in the order of their dots, then swap any pair
            whose lines cross and lay them out again, until none do."""
            fit(L, size, lo, hi, pad)
            order = sorted(L, key=lambda l: l[key])
            for _ in range(400):
                positions(order, key, size, lo, hi, pad, even)
                bad = next(((a_, b_) for a_ in range(len(order)) for b_ in range(a_ + 1, len(order))
                            if crosses(order[a_], order[b_])), None)
                if bad is None:
                    break
                a_, b_ = bad
                order[a_], order[b_] = order[b_], order[a_]
            positions(order, key, size, lo, hi, pad, even)
        # Side columns only (Jason: no text along the bottom): equal numbers left and right, each column evenly spaced
        # from just below the title (left) or the top (right) down to the bottom of the page. Labels fill the slots in
        # the order their dots go round the map (anticlockwise from the top: left column top to bottom, then right
        # column bottom to top), so hairlines to the two sides do not cross.
        top_free = y1 - cv.title_depth / PT - 0.04          # the left column starts below the title, year and logo
        xl_, xr_, yb_ = x0 + m_, x1 - m_, y0 + m_
        n_left = len(ll) // 2
        n_right = len(ll) - n_left
        step_l = (top_free - yb_) / max(1, n_left)
        step_r = ((y1 - 0.10) - yb_) / max(1, n_right)
        for l in ll:
            l["txt"] = wrap(l["txt"].replace("\n", " "), 30)
            nl = l["txt"].count("\n") + 1
            l["w"] = max(len(t) for t in l["txt"].split("\n")) * 0.50 * l["fs"] / PT
            l["h"] = nl * l["fs"] * 1.15 / PT
        step = min(step_l, step_r)
        k_ = min(1.0, 0.92 * step / max(l["h"] for l in ll))   # type shrinks only if a label is taller than its slot
        for l in ll:
            l["fs"] *= k_; l["w"] *= k_; l["h"] *= k_
        def slot(n_):
            if n_ < n_left:
                return "left", top_free - step_l * (n_ + 0.5)
            return "right", yb_ + step_r * (n_ - n_left + 0.5)
        cx_ = sum(l["ex"] for l in ll) / len(ll); cy_ = sum(l["ey"] for l in ll) / len(ll)
        ring = sorted(ll, key=lambda l: (math.atan2(l["ey"] - cy_, l["ex"] - cx_) - math.pi / 2) % (2 * math.pi))
        slots = [slot(n_) for n_ in range(len(ring))]
        def end_of(l):
            if l["edge"] == "left":
                return (xl_ + l["w"] + 0.01, l["p"])
            if l["edge"] == "right":
                return (xr_ - l["w"] - 0.01, l["p"])
            return (l["p"], yb_ + l["w"] + 0.01)
        def crosses(a, b):
            p1, p2, p3, p4 = (a["ex"], a["ey"]), end_of(a), (b["ex"], b["ey"]), end_of(b)
            o = lambda p, q, r: (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])
            return (o(p1, p2, p3) * o(p1, p2, p4) < 0) and (o(p3, p4, p1) * o(p3, p4, p2) < 0)
        order = list(ring)
        for _ in range(600):                                 # swap any two labels whose hairlines cross
            for (e_, p_), l in zip(slots, order):
                l["edge"], l["p"] = e_, p_
            bad = next(((a_, b_) for a_ in range(len(order)) for b_ in range(a_ + 1, len(order))
                        if crosses(order[a_], order[b_])), None)
            if bad is None:
                break
            order[bad[0]], order[bad[1]] = order[bad[1]], order[bad[0]]
        for (e_, p_), l in zip(slots, order):
            l["edge"], l["p"] = e_, p_
        n_cross = sum(crosses(a, b) for i_, a in enumerate(ll) for b in ll[i_ + 1:])
        print(f"  first steps: {sum(l['edge'] == 'left' for l in ll)} left, {sum(l['edge'] == 'right' for l in ll)} right; "
              f"slots {step_l * PT:.0f} / {step_r * PT:.0f} pt; type x{k_:.2f}; crossing hairlines {n_cross}")
        for l in ll:
            rot = 0
            if l["edge"] == "left":
                tx, ty, ha, va = xl_, l["p"], "left", "center"
            elif l["edge"] == "right":
                tx, ty, ha, va = xr_, l["p"], "right", "center"
            else:
                tx, ty, ha, va, rot = l["p"], yb_, "left", "center", 90
            end = end_of(l)
            # leader lines from the edge text to its dot (2026-12-23: readers found 0.45 / 35% hard to see, and 0.9 / 75%
            # made the poster busy, so halfway between)
            ax.plot([l["ex"], end[0]], [l["ey"], end[1]], color=l["col"], lw=ST.get("leaf_line_lw", 0.65) * f,
                    alpha=ST.get("leaf_line_alpha", 0.55), zorder=2.6)
            under_ = False                                   # a leader line's end dot under a map label would read as
            for b_ in cv.export:                             # punctuation in the label: leave the dot out there
                if b_.get("kind") != "label" or not b_.get("show", True):
                    continue
                lines_ = b_["txt"].split("\n")
                w_ = max(len(x_) for x_ in lines_) * 0.5 * b_["fs"] / PT; h_ = len(lines_) * b_["fs"] * 1.2 / PT
                pad_ = 0.4 * b_["fs"] / PT
                if abs(l["ex"] - b_["x"]) < w_ / 2 + pad_ and abs(l["ey"] - b_["y"]) < h_ / 2 + pad_:
                    under_ = True; break
            if not under_:
                ax.scatter([l["ex"]], [l["ey"]], s=(4.5 * f) ** 2, c=[l["col"]], linewidths=0, zorder=4.5)
            txt_ = l["txt"].replace("\u2019", "'").replace("\u2018", "'").replace("\u201c", '"').replace("\u201d", '"')
            ax.text(tx, ty, txt_, ha=ha, va=va, fontsize=l["fs"], color=l["col"], linespacing=1.0, zorder=6,   # cmr10 lacks curly quotes
                    multialignment=ha if ha != "center" else "center", rotation=rot, rotation_mode="anchor")
    halo = lambda w: [patheffects.withStroke(linewidth=w * f, foreground=PAL["bg"])]
    manual = {m["key"]: m for m in json.load(open(ST["label_file"]))["labels"]} if ST.get("label_file") else {}
    for b in G:
        hx, hy = b["hub"]
        u = math.hypot(hx, hy) or 1
        bx, by = hx + 0.07 * hx / u, hy + 0.07 * hy / u
        key = "B:" + b["name"]
        bname_ = ST.get("_names", {}).get(b["name"], b["name"])   # poster-only name ("X-risk" -> "Reduce X-risk")
        if key in manual:
            bx, by = manual[key]["x"], manual[key]["y"]
            bname_ = manual[key].get("name") or bname_         # renamed in the label editor (2026-12-24)
        fsb = f * ST.get("branch_scale", 1.0) * (18 + 24 * (b["size"] / total) ** 0.5)
        cv.export.append(dict(key=key, kind="branch", txt=bname_, x=bx, y=by, nx=hx, ny=hy, fs=fsb,
                              color=matplotlib.colors.to_hex(PAL["branch"]), box=0))
        if not ST.get("labels_off"):
            bb_ = ST.get("branch_box", 0.0)                 # branch_box: the same see-through box as the other labels
            ax.text(bx, by, bname_, ha="center", va="center", fontsize=fsb, color=PAL["branch"], zorder=7,
                    bbox=dict(boxstyle="round,pad=0.25", fc=PAL["bg"], ec="none", alpha=bb_) if bb_ > 0 else None,
                    path_effects=None if bb_ > 0 else halo(6))
    ax.text(0, 0.022, "AI goes well", ha="center", va="bottom", fontsize=ST.get("root_fs", 46) * f, color=PAL["root_ink"], zorder=8, fontname="cmb10",
            bbox=dict(boxstyle="round,pad=0.2", fc=PAL["bg"], ec="none", alpha=0.85))
    # title, top left, with the year and the Averroes Labs mark beneath (the logo's boxed A begins the name)
    ink = PAL["ink"]
    # (2026-12-23, reader feedback: capitalise Change, and say what the map is for readers who do not know the term)
    if ST.get("plain"):                                     # no title, year or logo either
        for ext in (("png",) if png_only else ("pdf", "png")):
            fig.savefig(os.path.join(out, f"flow-{design}{cv.suffix}.{ext}"), dpi=dpi, facecolor=PAL["bg"])
        return
    fig.text(0.035, 0.975, ST.get("title", "Making AI Go Well"), ha="left", va="top", fontsize=96 * f, color=ink)
    fig.text(0.037, 0.975 - 112 * f / (72 * fig.get_size_inches()[1]), ST.get("subtitle", "The Collective Theory of Change of AI Safety, 2026"),
             ha="left", va="top", fontsize=44 * f, color=PAL["sub"])
    H = fig.get_size_inches()[1] * 72                        # page height in points
    Wp = fig.get_size_inches()[0] * 72
    side = 20 * f                                            # the logo square, in points
    year_top = 0.975 * H - 112 * f                           # points from the page bottom
    x0p, y0p = 0.036 * Wp, year_top - 44 * f - 22 * f - side
    fig.add_artist(matplotlib.patches.Rectangle((x0p / Wp, y0p / H), side / Wp, side / H, transform=fig.transFigure,
                                                fill=False, ec=ink, lw=1.4 * f))
    fig.text((x0p + side / 2) / Wp, (y0p + side * 0.47) / H, "A", ha="center", va="center", fontsize=15 * f, color=ink)
    fig.text((x0p + side * 1.12) / Wp, (y0p + side * 0.20) / H, "verroes Labs", ha="left", va="baseline", fontsize=15 * f, color=ink)
    for ext in (("png",) if png_only else ("pdf", "png")):
        fig.savefig(os.path.join(out, f"flow-{design}{cv.suffix}.{ext}"), dpi=dpi, facecolor=PAL["bg"])
    if ST.get("label_json"):
        # the labels in layout units, with the map from layout units to the PNG's pixels, for the label editor
        ax.apply_aspect(); pos_ = ax.get_position()
        Wpx, Hpx = fig.get_size_inches()[0] * dpi, fig.get_size_inches()[1] * dpi
        (xa, xb), (ya, yb) = ax.get_xlim(), ax.get_ylim()
        a_ = pos_.width * Wpx / (xb - xa); b_ = pos_.x0 * Wpx - a_ * xa
        c_ = -pos_.height * Hpx / (yb - ya); d_ = Hpx - pos_.y0 * Hpx - c_ * ya
        json.dump(dict(image=f"flow-{design}{cv.suffix}.png", width=round(Wpx), height=round(Hpx), dpi=dpi,
                       affine=[a_, b_, c_, d_], bg=PAL["bg"], labels=cv.export), open(ST["label_json"], "w"), indent=1)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--graph"); ap.add_argument("--design", required=True, choices=list(DESIGNS) + ["all"])
    ap.add_argument("--out", default="site/poster-designs"); ap.add_argument("--inches", type=float, default=40)
    ap.add_argument("--page", choices=["a0"], help="a fixed print page: a0 = A0 portrait, 33.1 x 46.8 inches")
    ap.add_argument("--dpi", type=int, default=100); ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--png-only", action="store_true")
    ap.add_argument("--palette", default="pastel", choices=list(PALETTES))
    ap.add_argument("--style", default="base", help="tendrils style: " + ", ".join(STYLES) + ", or all")
    ap.add_argument("--no-judge", action="store_true", help="no judge calls for the first steps (test renders)")
    ap.add_argument("--minw", type=float, help="finest line width in points (overrides the palette's minw)")
    ap.add_argument("--line-alpha", type=float, default=1.0, help="edge opacity, 0-1")
    ap.add_argument("--tag", default="", help="added to the output file names")
    ap.add_argument("--set", action="append", default=[], help="layout setting KEY=VALUE (JSON value), e.g. fit=0.9")
    ap.add_argument("--save-layout", help="write the finished layout (a pickle) here, to redraw it with other settings")
    ap.add_argument("--load-layout", help="redraw a layout saved with --save-layout (labels, colours, dpi) without laying out")
    a = ap.parse_args()
    global NO_JUDGE, LINE_ALPHA
    NO_JUDGE, LINE_ALPHA = a.no_judge, a.line_alpha
    if a.page == "a0":
        a.inches = 33.1
    N, kids, size, depth = load(a.graph) if not a.load_layout else (None, None, None, None)
    os.makedirs(a.out, exist_ok=True)
    styles = list(STYLES) if a.style == "all" else [a.style]
    runs = [(d, st) for d in (DESIGNS if a.design == "all" else [a.design]) for st in (styles if d == "tendrils" else ["base"])]
    for d, st in runs:
        ST.clear(); ST.update(STYLES[st]); PAL.clear(); PAL.update(PALETTES[a.palette])
        if a.minw is not None:
            PAL["minw"] = a.minw
        ST["order_seed"] = a.seed
        for kv in a.set:
            k_, v_ = kv.split("=", 1)
            try:
                ST[k_] = json.loads(v_)
            except ValueError:
                ST[k_] = v_
        if a.load_layout:
            import pickle
            cv, G = pickle.load(open(a.load_layout, "rb"))
            cv.suffix = ("" if st == "base" else f"-{st}") + ("" if a.palette == "pastel" else f"-{a.palette}") + (f"-{a.page}" if a.page else "") + (f"-{a.tag}" if a.tag else "")
            render(cv, G, d, a.inches, a.dpi, a.out, a.png_only)
            print("redrew", os.path.join(a.out, f"flow-{d}{cv.suffix}"), flush=True)
            continue
        G = prepare(N, kids, size)
        cv = Canvas(a.inches / 40)
        cv.inches = a.inches
        cv.page_h = 46.8 if a.page == "a0" else None
        cv.suffix = ("" if st == "base" else f"-{st}") + ("" if a.palette == "pastel" else f"-{a.palette}") + (f"-{a.page}" if a.page else "") + (f"-{a.tag}" if a.tag else "")
        DESIGNS[d](N, kids, size, G, cv, random.Random(a.seed))
        if a.save_layout:
            import pickle
            pickle.dump((cv, G), open(a.save_layout, "wb"))
        render(cv, G, d, a.inches, a.dpi, a.out, a.png_only)
        print("wrote", os.path.join(a.out, f"flow-{d}{cv.suffix}"), sum(b["size"] for b in G), "steps", len(cv.dots), "nodes")


if __name__ == "__main__":
    main()
