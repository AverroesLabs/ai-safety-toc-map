"""Write the poster's colours for the web explorer (Jason, 2026-12-22: "color code the interactive rows by their colors
on the poster").

Usage: python scripts/phase3/poster_colours.py LAYOUT.pkl site/public/data/poster-colours.json
Reads a layout saved by poster_flow_variants.py --save-layout (make_poster.sh keeps it as $WORK/layout.pkl) and writes
{"line": [L, C], "cool": [h0, h1, dL, dC], "branches": {short name: hue}, "hues": {label: hue}}: the OKLCH hue of every
node the poster can name (hand-built nodes and groups), the hue band's middle for each top branch, and the day palette's
line lightness and chroma with its adjustment for cool hues. The explorer colours each row by its own hue, or else by its
nearest coloured ancestor's; Support is not on the poster, so its rows stay uncoloured.
"""
import json, os, pickle, sys, __main__

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import poster_flow_variants as P  # noqa: E402

for k in dir(P):                    # the layout was pickled from the script run as __main__
    if isinstance(getattr(P, k), type):
        setattr(__main__, k, getattr(P, k))
cv, _ = pickle.load(open(sys.argv[1], "rb"))
pal = P.PALETTES["vivid-cool"]
out = {"line": list(pal["line"]), "cool": [120, 330, pal["cool_dL"], pal["cool_dC"]],
       "branches": {b: round(sum(h) / 2, 1) for b, h in P.HUES.items()},
       "hues": {c["full"]: round(P.hue_of(c["col"]), 1) for c in cv.cands}}
json.dump(out, open(sys.argv[2], "w"), indent=0)
print(f"{len(out['hues'])} node hues, branches {out['branches']} -> {sys.argv[2]}")
