"""Remove the "Other steps toward <node>" wrappers (Jason, 2026-12-22: the wrapper "doesn't fit at all"; "Lift families,
judge rest").

broad_group.py put every model-placed child of a broad hand-built node H into one group "Other steps toward <H>". The
family pass then split the group, so a wrapper now holds H's real method families (for example "Validate methods and
verify claims", 1,503 steps, under Evaluations) behind a label that says nothing. This script:
1. lifts every child of a wrapper with at least --min-lift steps beneath it (families, groups and large steps) up to H;
2. for each smaller child, asks two judges (terra, then sol) which of H's other children it belongs inside: H's
   hand-built children and the families and groups just lifted. Where both pick the same one, the child moves there;
3. what is left (the judges disagree, or neither picks one) stays in a smaller wrapper under H, which now holds only
   steps about H as a whole. A wrapper left empty is removed.

Usage (on the pod; the map needs several GB of memory):
  python lift_other.py --map IN.json --judge-out data/graphs/<set>/lift.csv [--budget 15]     # judges only; writes csv
  python lift_other.py --map IN.json --apply data/graphs/<set>/lift.csv --out OUT.json        # lift and move
Moves no step out of the hand-built node it sits under, merges nothing and changes no label. Cache data/cache/lift.sqlite.
"""
import argparse, collections, csv, hashlib, json, os, sqlite3, sys, threading
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.dirname(__file__))

PICK = """A map of AI safety work is a tree. Under the AREA below sit several OPTIONS: narrower areas written by hand,
and families of steps that authors propose (each shown with a few of its steps). The STEP below, from an author's theory
of change, sits directly under the AREA. Which numbered OPTION should it go inside?
- Pick the option whose subject the STEP is an instance, part or method of: the step should read naturally among that
  option's steps, and a reader looking for it would look there.
- Do not pick an option only because the step could help it or lead to it, or because it is the largest option.
- Answer -1 if the STEP is about the AREA as a whole, or about something none of the options covers, or is too unclear
  to tell. -1 is a normal answer: the step then stays directly under the AREA."""
PICK_S = {"type": "object", "additionalProperties": False, "required": ["why", "pick"], "properties": {
    "why": {"type": "string", "description": "one sentence"}, "pick": {"type": "integer"}}}


def load(path):
    g = json.load(open(path))
    N = {n["id"]: n for n in g["nodes"]}
    par, tree_e = {}, {}
    for e in g["edges"]:
        if not e.get("support") and e["source"] not in par and e["source"] in N and e["target"] in N:
            par[e["source"]] = e["target"]; tree_e[e["source"]] = e
    kids = collections.defaultdict(list)
    for c, p in par.items():
        kids[p].append(c)
    return g, N, par, tree_e, kids


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--map", required=True)
    ap.add_argument("--judge-out"); ap.add_argument("--apply"); ap.add_argument("--out")
    ap.add_argument("--min-lift", type=int, default=5)
    ap.add_argument("--judge", default="gpt-6.1-terra"); ap.add_argument("--strong", default="gpt-6.2-sol")
    ap.add_argument("--budget", type=float, default=15.0); ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    g, N, par, tree_e, kids = load(a.map)
    hb = lambda k: bool(N[k].get("taxonomy")); grp = lambda k: bool(N[k].get("grouping"))
    memo = {}
    def size(x):
        if x not in memo:
            st, n = [x], 0
            while st:
                y = st.pop(); st += kids[y]; n += 0 if (hb(y) or grp(y)) else 1
            memo[x] = n
        return memo[x]
    wraps = [k for k, n in N.items() if n.get("broad_group") or (grp(k) and n["label"].startswith("Other steps toward"))]
    lift, small = {}, {}
    for w in wraps:
        lift[w] = [c for c in kids[w] if size(c) >= a.min_lift]
        small[w] = [c for c in kids[w] if size(c) < a.min_lift]
    print(f"{len(wraps)} wrappers: {sum(map(len, lift.values()))} children to lift, "
          f"{sum(map(len, small.values()))} smaller children to place ({sum(size(c) for v in small.values() for c in v)} steps)")

    def options(w):
        H = par[w]
        return [c for c in kids[H] if c != w and (hb(c) or c in lift[w]) and not N[c].get("broad_group")] + list(lift[w])

    def show(c):
        n = N[c]
        if hb(c):
            return f"{n['label']}  (written by hand)" + (f"\n   about: {n['description'][:220]}" if n.get("description") else "")
        ex = sorted(kids[c], key=lambda k: -size(k))[:4]
        return f"{n['label']}  ({size(c)} steps)" + ("\n   its steps include: " + "; ".join(N[k]["label"] for k in ex) if ex else "")

    if a.judge_out:
        from merge import call, load_env
        from openai import OpenAI
        load_env(); client = OpenAI()
        os.makedirs(os.path.join(ROOT, "data", "cache"), exist_ok=True)
        cdb = sqlite3.connect(os.path.join(ROOT, "data", "cache", "lift.sqlite"), check_same_thread=False)
        cdb.execute("create table if not exists c (k text primary key, v text)")
        lock = threading.Lock(); spend = collections.Counter()
        def judge(model, user):
            key = hashlib.sha1(f"{model}\0{PICK}\0{user}".encode()).hexdigest()
            with lock:
                row = cdb.execute("select v from c where k = ?", (key,)).fetchone()
            if row:
                return json.loads(row[0])
            with lock:
                if spend["usd"] > a.budget:
                    raise SystemExit(f"stopping: passed --budget ${a.budget}")
            r, u = call(client, model, PICK, user, PICK_S, "pick")
            w = 1.0 if "terra" in model else 5.0
            with lock:
                cdb.execute("insert or replace into c values (?, ?)", (key, json.dumps(r)))
                spend["usd"] += (u[0] / 1e6 + u[1] / 1e6 * 5) * w; spend["calls"] += 1
            return r
        items = [(w, c) for w in wraps for c in small[w]]
        def one(it):
            w, c = it; H = par[w]; opts = options(w)
            if not opts:
                return {"wrapper": w, "item": c, "label": N[c]["label"], "area": N[H]["label"], "terra": "", "sol": "",
                        "target": "", "target_label": "", "why": "no options"}
            sub = sorted(kids[c], key=lambda k: -size(k))[:3]
            u = (f"AREA: {N[H]['label']}\n\nSTEP: {N[c]['label']}" + (f"\n   with beneath it: " + "; ".join(N[k]['label'] for k in sub) if sub else "")
                 + "\n\nOPTIONS:\n" + "\n".join(f"{j + 1}. {show(o)}" for j, o in enumerate(opts)))
            t = judge(a.judge, u); s = judge(a.strong, u)
            pk = lambda p: opts[p - 1] if 1 <= p <= len(opts) else ""
            tt, ss = pk(t["pick"]), pk(s["pick"])
            return {"wrapper": w, "item": c, "label": N[c]["label"], "area": N[H]["label"], "terra": tt, "sol": ss,
                    "target": tt if tt and tt == ss else "", "target_label": N[tt]["label"] if tt and tt == ss else "",
                    "why": s["why"][:300]}
        with ThreadPoolExecutor(a.workers) as ex:
            out = list(ex.map(one, items))
        cdb.commit()
        with open(a.judge_out, "w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=list(out[0].keys())); wr.writeheader(); wr.writerows(out)
        print(f"{len(out)} smaller children: {sum(1 for o in out if o['target'])} placed by both judges, "
              f"{sum(1 for o in out if not o['target'])} stay under their area; new calls {spend['calls']}, about ${spend['usd']:.2f}")

    if a.apply:
        moves = {r["item"]: r["target"] for r in csv.DictReader(open(a.apply)) if r["target"]}
        def move(c, p):
            e = tree_e[c]; kids[par[c]].remove(c); e["target"] = p; e["id"] = f"{c}__{p}"; e["added"] = True
            par[c] = p; kids[p].append(c)
        nl = nm = nk = 0; drop = set()
        for w in wraps:
            H = par[w]
            for c in lift[w]:
                move(c, H); nl += 1
            for c in small[w]:
                if moves.get(c) and moves[c] in N:
                    move(c, moves[c]); nm += 1
            if not kids[w]:
                drop.add(w)
            else:
                nk += len(kids[w])
                N[w]["description"] = (f"Steps about {N[H]['label'].split(':')[0].strip()} as a whole: none of the narrower "
                                       "areas or families under it took them (lift_other.py, two judges).")
        g["nodes"] = [n for n in g["nodes"] if n["id"] not in drop]
        g["edges"] = [e for e in g["edges"] if e["source"] not in drop and e["target"] not in drop]
        if "original_edges" in g:
            g["original_edges"] = [e for e in g["original_edges"] if e["source"] not in drop and e["target"] not in drop]
        print(f"lifted {nl}, moved {nm} into a family or area, {nk} stay in {len(wraps) - len(drop)} smaller wrappers, "
              f"{len(drop)} wrappers removed")
        json.dump(g, open(a.out, "w"))
        print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
