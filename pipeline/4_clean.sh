#!/bin/bash
# Step 4: clean the placed map. The main passes, in the order we ran them; each writes a new map set
# (site/<set>-tax/data/toc-graph.json). Our run also had smaller checks between them, left out here.
set -euo pipefail
cd "$(dirname "$0")/.."
L=pipeline/lib
python3 $L/family_pass.py --set full --out-set full-fam                 # split wide nodes into families of similar work
python3 $L/cleanup_pass.py --set full-fam --out-set full-clean          # merge duplicates, turn round reversed links, move misplaced steps
M=site/full-clean-tax/data/toc-graph.json
python3 $L/lift_other.py --map $M --judge-out lift.csv                  # judge the steps left directly under broad nodes
python3 $L/lift_other.py --map $M --apply lift.csv --out lifted.json
python3 $L/replace_leftovers.py --map lifted.json --judge-out leftovers.csv
python3 $L/replace_leftovers.py --map lifted.json --apply leftovers.csv --out placed.json
python3 $L/release_fixes.py --map placed.json --judge-dir release       # hold out odd steps; move multi-author steps off one author's chain
python3 $L/release_fixes.py --map placed.json --apply release --out final.json
python3 $L/rebuild_members.py final.json final.json.gz                 # every node's full list of theories of change
python3 $L/refine_links.py final.json.gz --out linked.json.gz --batch  # put the authors' own links back: links a longer path
                                                                         # covers removed, the rest walked down to the most specific step
