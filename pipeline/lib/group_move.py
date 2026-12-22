"""Move drifted model groups to the hand-built node both judges pick (pod agent pass 7, 2026-12-20).

Input: group_judge.py's csv (rows with a target). Each group moves as a unit (its steps, sources and quotes unchanged)
to sit directly under target_id. A row is skipped when the group is gone, or its nearest hand-built ancestor no longer
has the csv's home label (an earlier stage already moved it), or the target is inside the group, or the target already has --max-groups model groups directly under it.
Hand read on full-final3 (52 proposals, each with 8 judged and 10 unseen steps): 39 R, 11 B, 2 W; on the 13 proposals
for child groups of the groups neither judge kept home (group-judge-kids.csv): 10 R, 3 B, 0 W. Several csvs apply in
the order given.

Pass 9 (--collapse-same): after the moves, a model group directly under a model group with the same label (case and
spaces ignored) is dissolved into it: its children move up one level, the inner group node goes. No step changes.
full-final3 has 16 such pairs, all from the family pass (a second-level family named like the first-level family it
holds, e.g. "Research agenda design" inside "Research agenda design"); all 16 read right to collapse.

Pass 10 (--hold-steps CSV): steps that te_step_judge.py's two judges both call an event inside a thought experiment
(hold=yes) leave the tree for the map's "held" list, as finish_map.py does for fiction; their children move up to their
parent. On full-final3: 86 of the 101 steps flagged "from a thought experiment"; all 86 read, 76 R, 10 B, 0 W.
Pass 13: --hold-steps takes several csvs; joke_scan.py's csv holds steps whose every source is an April Fools' post.

Pass 11 (--hub-moves CSV ...): group_judge.py's csv for hub STEPS (author steps with 15+ steps below them, flagged by
group_drift.py --hubs). The hub moves with everything below it. Guard: a hub never moves to a target with more than
--hub-max-hb-kids (4) hand-built children: such broad targets read worst (the 55 proposals on full-final3 read 36 R,
15 B, 4 W; all 4 W went to broad nodes such as "Alignment" or "Loss of control"; with the guard 44 left, 31 R, 13 B,
0 W; on a fresh sample of 8-14-step hubs, 45 read 31 R, 13 B, 1 W). The hub's old parent link stays in the map as a
second parent edge (kept_link), so no author link is lost. The same option and guard take group_judge.py's csv for small
model groups (8-29 steps; three random samples, 49 guarded moves read 29 R, 19 B, 1 W); a group also keeps the
--max-groups guard and its old parent edge is not kept (a model group is not an author's link).

Usage: python group_move.py --set IN --out-set OUT --moves group-judge.csv [more.csv ...] [--out-json PATH] [--dry-run]
       [--collapse-same] [--hold-steps te-steps.csv] [--hub-moves hub-judge.csv ...] [--hub-max-hb-kids 4]
"""
import argparse, collections, csv, json, os

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", required=True); ap.add_argument("--out-set", required=True); ap.add_argument("--out-json")
    ap.add_argument("--moves", required=True, nargs="+"); ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--collapse-same", action="store_true", help="dissolve model groups into a same-label parent group")
    ap.add_argument("--hold-steps", nargs="+", help="te_step_judge.py or joke_scan.py csvs: hold the steps with hold=yes")
    ap.add_argument("--hub-moves", nargs="*", default=[], help="group_judge.py csvs for hub steps and small model groups (pass 11)")
    ap.add_argument("--hub-max-hb-kids", type=int, default=4, help="skip hub moves to targets with more hand-built children")
    ap.add_argument("--max-groups", type=int, default=20, help="skip a move that would put more model groups than this "
                    "directly under the target (the gate's group spread limit)")
    a = ap.parse_args()
    g = json.load(open(os.path.join(ROOT, "site", f"{a.set}-tax", "data", "toc-graph.json")))
    N = {n["id"]: n for n in g["nodes"]}
    par, tree_e = {}, {}
    for e in g["edges"]:
        if not e.get("support") and e["source"] not in par and e["source"] in N and e["target"] in N:
            par[e["source"]] = e["target"]; tree_e[e["source"]] = e
    hb = lambda k: bool(N[k].get("taxonomy"))
    def anc(k):
        o, seen = [], {k}
        while k in par and par[k] not in seen:
            k = par[k]; o.append(k); seen.add(k)
        return o
    gk = collections.Counter(par[x] for x, n in N.items() if n.get("grouping") and x in par)
    moved, skipped, steps = 0, collections.Counter(), 0
    hbk = collections.Counter(par[x] for x in N if hb(x) and x in par)
    jobs = [(r, False) for f in a.moves for r in csv.DictReader(open(f))]
    jobs += [(r, True) for f in a.hub_moves for r in csv.DictReader(open(f))]
    hubs_moved = 0
    for r, is_hub in jobs:
        k, t = r["group"], r.get("target_id", "")
        if not t:
            continue
        if k not in N or k not in tree_e or t not in N or not hb(t):
            skipped["gone"] += 1; continue
        if r.get("label") and N[k]["label"] != r["label"]:
            skipped["label changed"] += 1; continue           # pass 11: ids can be reused by a later family pass
        H = next((x for x in anc(k) if hb(x)), None)
        if H is None or N[H]["label"] != r["home"]:
            skipped["home changed"] += 1; continue
        if k in anc(t):
            skipped["target inside group"] += 1; continue
        is_grp = bool(N[k].get("grouping"))
        if is_hub and hbk[t] > a.hub_max_hb_kids:
            skipped["hub target broad"] += 1; continue
        if is_grp and gk[t] + 1 > a.max_groups:
            skipped["target full"] += 1; continue
        e = tree_e[k]
        if is_grp:
            gk[par[k]] -= 1; gk[t] += 1
            N[k]["moved_by"] = "group_move" + (" small" if is_hub else "")
        else:
            old = dict(e); old["kept_link"] = True; g["edges"].append(old); hubs_moved += 1
            N[k]["moved_by"] = "group_move hub"
        e["target"] = t; e["id"] = f"{k}__{t}"; e["added"] = True; par[k] = t
        moved += 1; steps += int(r["steps"])
        print(f"  {r['steps']:>5} steps  {N[k]['label'][:55]}  ->  {N[t]['label'][:60]}")
    print(f"moved {moved} groups ({steps} steps; {hubs_moved} of them hub steps); skipped {dict(skipped)}")
    if a.hold_steps:
        hold_steps(g, N, par, a.hold_steps)
    if a.collapse_same:
        collapse_same(g, N, par, gk)
    top = max(gk.items(), key=lambda kv: kv[1])
    print(f"most model groups directly under one node: {top[1]} under {N[top[0]]['label'][:60]} (gate limit 20)")
    if a.dry_run:
        return
    g["set"] = f"{a.out_set}-tax"
    link = os.path.join(ROOT, "site", f"{a.out_set}-tax", "data", "toc-graph.json")
    out_json = a.out_json or link
    os.makedirs(os.path.dirname(out_json), exist_ok=True)
    json.dump(g, open(out_json, "w"))
    if os.path.abspath(out_json) != link:
        os.makedirs(os.path.dirname(link), exist_ok=True)
        if os.path.lexists(link):
            os.remove(link)
        os.symlink(os.path.abspath(out_json), link)
    print(f"wrote {out_json}")


def hold_steps(g, N, par, paths):
    """Move the steps with hold=yes in PATHS to g["held"]; their tree children move up to the step's parent."""
    want, seen = [], set()
    for path in paths:
        for r in csv.DictReader(open(path)):
            if r["hold"] == "yes" and r["id"] not in seen:
                want.append(r); seen.add(r["id"])
    g.setdefault("held", [])
    gone, lifted, miss = set(), 0, 0
    for r in want:
        k = r["id"]
        if k not in N or N[k].get("taxonomy") or N[k].get("grouping") or k not in par:
            miss += 1; continue
        p = par[k]
        while p in gone:
            p = par[p]
        for e in g["edges"]:
            if e["target"] == k and not e.get("support") and par.get(e["source"]) == k:
                e["target"] = p; e["id"] = f"{e['source']}__{p}"; par[e["source"]] = p; lifted += 1
        g["held"].append({"id": k, "label": N[k]["label"], "parent": N[p]["label"],
                          "why": r.get("reason") or "event inside a thought experiment (te_step_judge.py: terra and sol)"})
        gone.add(k)
    for k in gone:
        par.pop(k, None); N.pop(k)
    g["edges"] = [e for e in g["edges"] if e["source"] not in gone and e["target"] not in gone]
    g["nodes"] = [n for n in g["nodes"] if n["id"] not in gone]
    kids = collections.Counter(par.values())
    empty = [k for k, n in N.items() if n.get("grouping") and not n.get("taxonomy") and not kids[k]]
    print(f"held {len(gone)} steps (thought experiments, April Fools' posts; {lifted} children lifted, {miss} not found); "
          f"model groups left empty: {len(empty)}")


def collapse_same(g, N, par, gk):
    """Dissolve each model group whose tree parent is a model group with the same label (deepest first)."""
    norm = lambda s: " ".join(s.lower().split())
    grp = lambda k: bool(N[k].get("grouping")) and not N[k].get("taxonomy")
    def depth(k):
        d, seen = 0, {k}
        while k in par and par[k] not in seen:
            k = par[k]; d += 1; seen.add(k)
        return d
    inner = [k for k, p in par.items() if grp(k) and grp(p) and norm(N[k]["label"]) == norm(N[p]["label"])]
    inner.sort(key=depth, reverse=True)
    gone, lifted = set(), 0
    for k in inner:
        outer = par[k]
        for e in g["edges"]:
            if e["target"] == k and not e.get("support"):
                e["target"] = outer; e["id"] = f"{e['source']}__{outer}"
                if par.get(e["source"]) == k:
                    par[e["source"]] = outer; lifted += 1
                    if N[e["source"]].get("grouping"):
                        gk[outer] += 1
        gk[outer] -= 1; gk.pop(k, None); par.pop(k); gone.add(k)
        print(f"  collapsed {k} into {outer}: {N[k]['label'][:60]}")
    left = [e for e in g["edges"] if (e["source"] in gone or e["target"] in gone)]
    left_bad = [e for e in left if e["target"] in gone]
    if left_bad:
        raise SystemExit(f"collapse: {len(left_bad)} edges still point to a removed group, e.g. {left_bad[0]}")
    g["edges"] = [e for e in g["edges"] if e["source"] not in gone]
    g["nodes"] = [n for n in g["nodes"] if n["id"] not in gone]
    for k in gone:
        N.pop(k)
    top = max(gk.items(), key=lambda kv: kv[1])
    print(f"collapsed {len(gone)} same-label groups ({lifted} children lifted); most model groups directly under one "
          f"node now {top[1]}")


if __name__ == "__main__":
    main()
