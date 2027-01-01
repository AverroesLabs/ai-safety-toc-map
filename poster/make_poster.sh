#!/bin/bash
# Rebuild the A0 poster of the AI safety theory-of-change map, day and night, PNG and PDF (see the README).
# Run from anywhere; paths are relative to the repository. Needs about 8 GB of memory (the layout step) and 10-20 minutes.
#   poster/make_poster.sh [MAP.json] [OUT_DIR]
# MAP defaults to data/toc-graph.json.gz (the finished map).
set -euo pipefail
cd "$(dirname "$0")/.."
MAP=${1:-data/toc-graph.json.gz}
OUT=${2:-poster/out}
WORK=${WORK:-$HOME/.cache/toc-poster}           # the slim map and the saved layout (kept, so redraws are quick)
PY=${PY:-python3}
mkdir -p "$WORK" "$OUT"
export PYTHONPATH=poster

# 1. A slim copy of the map (only what the poster reads).
[ -s "$WORK/slim.json" ] || $PY poster/slim_map.py "$MAP" "$WORK/slim.json"

# 2. The layout (about 8 minutes): the force layout with moves capped by length (no grid), fine steps, and edges kept
#    from facing the root. The first steps for the edges come from the judge's cached picks (poster_first_steps.json),
#    so no API calls are made; the published poster's final list (poster_first_steps_final.json) fixes which are shown.
#    Saved, so steps 3 and 4 only redraw.
LAYOUT="--minw 0.22 --set lw_k=14 --set lw_exp=0.5 --set clip=norm --set step=0.005 --set angle_k=4.0 --set angle_min=0.1 \
 --set angle_minlen=0.015 --set leaf_labels=true --set dot_k=1.8 --set picks_cache=poster/poster_first_steps.json --set leaf_final=poster/poster_first_steps_final.json"
[ -s "$WORK/layout.pkl" ] || $PY -u poster/poster_flow_variants.py --graph "$WORK/slim.json" --design tendrils \
  --style base --page a0 --dpi 40 --palette vivid-cool --png-only --out "$WORK" --tag layout-preview $LAYOUT \
  --save-layout "$WORK/layout.pkl"

# 3. The drawing settings: labels as placed in the label editor (positions-final.json), poster-only label names,
#    first steps swapped or left out by hand (poster_edge_exclude.json) at 20 pt printed, the root text largest.
DRAW="--design tendrils --style base --page a0 --minw 0.22 --set lw_k=14 --set lw_exp=0.5 --set dot_k=1.8 \
 --set leaf_labels=true --set label_min=24 --set label_k=120 --set label_max=60 --set branch_scale=1.5 \
 --set label_place=centroid --set label_t=0.5 --set label_box=0.75 --set label_align=center --set branch_box=0.75 \
 --set root_fs=72 --set label_file=poster/label-positions.json \
 --set label_names=poster/poster_label_names.json --set leaf_exclude=poster/poster_edge_exclude.json \
 --set leaf_pt=20 --set leaf_keep=50 --set leaf_final=poster/poster_first_steps_final.json --load-layout $WORK/layout.pkl"

# 4. Day and night, 300 dpi, PNG and PDF.
for PAL in vivid-cool night-cool; do
  $PY -u poster/poster_flow_variants.py $DRAW --palette $PAL --dpi 300 --out "$WORK" --tag final
  name=$([ $PAL = vivid-cool ] && echo day || echo night)
  mv "$WORK/flow-tendrils-$PAL-a0-final.png" "$OUT/poster-$name.png"
  mv "$WORK/flow-tendrils-$PAL-a0-final.pdf" "$OUT/poster-$name.pdf"
done
ls -la "$OUT"

# 5. The poster's colours for the web explorer, which colours each row as its part of the map is on the poster.
$PY poster/poster_colours.py "$WORK/layout.pkl" $OUT/poster-colours.json

