"""Write a slim copy of a map for the poster (pod agent, 2026-12-20, pass 4).

Usage: python slim_map.py MAP.json OUT.json
poster_flow_variants.py (through poster_designs.load) reads only the nodes' id, label, taxonomy, type and n_voices and the
edges' source and target, but loading the whole map (sources, quotes, flags) takes about 4 GB more and the A0 render
was killed at the pod's 16 GB limit. This keeps those fields (and grouping, support) in the same node and edge order;
nothing is added, removed or reworded."""
import gzip, json, sys

NODE = ("id", "label", "taxonomy", "type", "n_voices", "grouping")
EDGE = ("source", "target", "support")


def main():
    src, out = sys.argv[1], sys.argv[2]
    g = json.load(gzip.open(src, "rt") if src.endswith(".gz") else open(src))
    s = {"set": g.get("set"), "slim_of": src,
         "nodes": [{k: n[k] for k in NODE if k in n} for n in g["nodes"]],
         "edges": [{k: e[k] for k in EDGE if k in e} for e in g["edges"]]}
    del g
    json.dump(s, open(out, "w"))
    print(f"{len(s['nodes'])} nodes, {len(s['edges'])} edges -> {out}")


if __name__ == "__main__":
    main()
