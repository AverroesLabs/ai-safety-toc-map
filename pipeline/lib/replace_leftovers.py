"""Find a home anywhere in the map for the steps left in the "Other steps toward <node>" wrappers, then dissolve every
wrapper (Jason, 2026-12-22: "I still see an Other steps in S-risk ... and loss of control ... please fix").

After lift_other.py, 86 small wrappers held 634 pieces its judges could not place among their node's own children.
Many belong elsewhere: research about s-risks belongs under Support, and some only restate their node in looser words.
For each piece two judges (terra, then sol) choose among: the node H it sits under, H's hand-built ancestors and
children, the larger families directly under H, and the --near hand-built nodes nearest in meaning anywhere in the map.
They also say whether the piece only restates the node they picked.
- Both pick the same node and both say "restates": the piece is merged into that node (its wording goes to the node's
  merged_steps, its sources to the node's sources, its children to the node).
- Both pick the same node otherwise: the piece moves under that node.
- They disagree: the piece stays at H.
Then every wrapper is dissolved: what is left in it goes directly under H. No "Other steps toward" node remains.

Usage (on the pod; the map needs several GB of memory):
  python replace_leftovers.py --map IN.json --judge-out data/graphs/<set>/leftovers.csv [--budget 25]
  python replace_leftovers.py --map IN.json --apply data/graphs/<set>/leftovers.csv --out OUT.json
Cache data/cache/leftovers.sqlite. Labels and author wordings are never changed.
"""
import argparse, collections, csv, hashlib, json, os, sqlite3, sys, threading
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.dirname(__file__))

PICK = """A map of AI safety work is a tree under "AI goes well". Its upper NODES were written by hand; below them sit
families of steps that authors propose. The STEP below, from an author's theory of change, has no good home yet: it
sits loosely under the node marked "(where it sits now)". Which numbered NODE should it go under?
- Pick the most specific node whose subject the STEP is an instance, part or method of, wherever it is in the map.
  Research, funding, training people or advocacy ABOUT a topic usually belongs under the node for that kind of support
  work (knowledge, strategy, people, money, influence), not under the topic itself.
- Do not pick a node only because the step could help it or lead to it.
- Pick the node marked "(where it sits now)" if the step is about that area as a whole and no narrower node fits.
- Set "restates" to true only if the step says nothing the node you picked does not already say: it is the same aim in
  looser or more general words ("S-risk interventions are carried out" restates a node about avoiding s-risks). A step
  that names an actor, method or mechanism the node lacks does not restate it."""
PICK_S = {"type": "object", "additionalProperties": False, "required": ["why", "pick", "restates"], "properties": {
    "why": {"type": "string", "description": "one sentence"}, "pick": {"type": "integer"},
    "restates": {"type": "boolean"}}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--map", required=True)
    ap.add_argument("--judge-out"); ap.add_argument("--apply"); ap.add_argument("--out")
    ap.add_argument("--near", type=int, default=16); ap.add_argument("--families", type=int, default=8)
    ap.add_argument("--judge", default="gpt-6.1-terra"); ap.add_argument("--strong", default="gpt-6.2-sol")
    ap.add_argument("--budget", type=float, default=25.0); ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    g = json.load(open(a.map))
    N = {n["id"]: n for n in g["nodes"]}
    par, tree_e = {}, {}
    for e in g["edges"]:
        if not e.get("support") and e["source"] not in par and e["source"] in N and e["target"] in N:
            par[e["source"]] = e["target"]; tree_e[e["source"]] = e
    kids = collections.defaultdict(list)
    for c, p in par.items():
        kids[p].append(c)
    hb = lambda k: bool(N[k].get("taxonomy")); grp = lambda k: bool(N[k].get("grouping"))
    lab = lambda k: N[k]["label"]
    memo = {}
    def size(x):
        if x not in memo:
            st, n = [x], 0
            while st:
                y = st.pop(); st += kids[y]; n += 0 if (hb(y) or grp(y)) else 1
            memo[x] = n
        return memo[x]
    root = next(k for k, n in N.items() if hb(k) and n["label"].startswith("AI goes well"))
    def up(x):
        o, seen = [], {x}
        while x in par and par[x] not in seen:
            x = par[x]; o.append(x); seen.add(x)
        return o
    wraps = [k for k, n in N.items() if n.get("broad_group") or (grp(k) and n["label"].startswith("Other steps toward"))]
    items = [(w, c) for w in wraps for c in kids[w]]
    print(f"{len(wraps)} wrappers holding {len(items)} pieces ({sum(size(c) for _, c in items)} steps)")

    if a.judge_out:
        import numpy as np
        from embed import embed
        from merge import call, load_env
        from openai import OpenAI
        load_env(); client = OpenAI()
        homes = [k for k in N if hb(k) and k != root]
        HV = np.asarray(embed([lab(k) + ". " + str(N[k].get("description", ""))[:200] for k in homes]), dtype=np.float32)
        IV = np.asarray(embed([lab(c) for _, c in items]), dtype=np.float32)
        path = lambda x: " > ".join(lab(y).split(":")[0][:40] for y in reversed([y for y in up(x) if y != root][:3]))
        def show(o, H):
            n = N[o]; s = f"{n['label']}" + ("  (where it sits now)" if o == H else "") + f"  [in: {path(o)}]"
            if hb(o) and n.get("description"):
                s += f"\n   about: {str(n['description'])[:200]}"
            elif not hb(o):
                ex = sorted(kids[o], key=lambda k: -size(k))[:3]
                s += f"  ({size(o)} steps" + ("; e.g. " + "; ".join(lab(k) for k in ex) if ex else "") + ")"
            return s
        def cands(i):
            w, c = items[i]; H = par[w]
            fam = sorted((k for k in kids[H] if not hb(k) and k != w and grp(k)), key=lambda k: -size(k))[:a.families]
            near = [homes[j] for j in np.argsort(-(HV @ IV[i]))[:a.near]]
            opts = [H] + [y for y in up(H) if y != root] + [k for k in kids[H] if hb(k)] + fam + near
            opts = list(dict.fromkeys(o for o in opts if o != root))
            rnd = int(hashlib.md5(lab(c).encode()).hexdigest(), 16)
            return sorted(opts, key=lambda o: int(hashlib.md5((o + str(rnd)).encode()).hexdigest(), 16))
        os.makedirs(os.path.join(ROOT, "data", "cache"), exist_ok=True)
        cdb = sqlite3.connect(os.path.join(ROOT, "data", "cache", "leftovers.sqlite"), check_same_thread=False)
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
            wgt = 1.0 if "terra" in model else 5.0
            with lock:
                cdb.execute("insert or replace into c values (?, ?)", (key, json.dumps(r)))
                spend["usd"] += (u[0] / 1e6 + u[1] / 1e6 * 5) * wgt; spend["calls"] += 1
            return r
        def one(i):
            w, c = items[i]; H = par[w]; opts = cands(i)
            src = next((s.get("quote", "") for s in N[c].get("sources", []) if s.get("quote")), "")[:260]
            sub = sorted(kids[c], key=lambda k: -size(k))[:3]
            u = (f"STEP: {lab(c)}" + (f"\n   author's words: {src}" if src else "")
                 + (f"\n   with beneath it: " + "; ".join(lab(k) for k in sub) if sub else "")
                 + "\n\nNODES:\n" + "\n".join(f"{j + 1}. {show(o, H)}" for j, o in enumerate(opts)))
            t = judge(a.judge, u); s = judge(a.strong, u)
            pk = lambda p: opts[p - 1] if 1 <= p <= len(opts) else ""
            tt, ss = pk(t["pick"]), pk(s["pick"])
            agree = tt if tt and tt == ss else ""
            act = ("merge" if agree and t["restates"] and s["restates"] else "move" if agree and agree != H else "stay")
            return {"wrapper": w, "item": c, "label": lab(c), "area": lab(H), "terra": tt, "sol": ss, "target": agree,
                    "target_label": lab(agree) if agree else "", "action": act, "why": s["why"][:300]}
        with ThreadPoolExecutor(a.workers) as ex:
            out = list(ex.map(one, range(len(items))))
        cdb.commit()
        with open(a.judge_out, "w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=list(out[0].keys())); wr.writeheader(); wr.writerows(out)
        c = collections.Counter(o["action"] for o in out)
        print(f"{len(out)} pieces: {c['move']} move, {c['merge']} merge into the node they restate, {c['stay']} stay at "
              f"their area; new calls {spend['calls']}, about ${spend['usd']:.2f}")

    if a.apply:
        rows = {r["item"]: r for r in csv.DictReader(open(a.apply))}
        def move(c, p):
            e = tree_e[c]; kids[par[c]].remove(c); e["target"] = p; e["id"] = f"{c}__{p}"; e["added"] = True
            par[c] = p; kids[p].append(c)
        gone = set(); nmv = nmg = nst = 0; into = {}
        for w, c in items:
            r = rows.get(c); H = par[w]
            if r and r["action"] == "merge" and r["target"] in N and c not in up(r["target"]):
                K = N[r["target"]]
                K["merged_steps"] = list(K.get("merged_steps", [])) + [lab(c)] + list(N[c].get("merged_steps", []))
                have = {x["id"] for x in K.get("sources", [])}
                K["sources"] = list(K.get("sources", [])) + [x for x in N[c].get("sources", []) if x["id"] not in have]
                K["n_tocs"] = len({x["id"] for x in K["sources"]})
                for k in ("tocs",):
                    if k in N[c] or k in K:
                        K[k] = list(dict.fromkeys(list(K.get(k, [])) + list(N[c].get(k, []))))
                for cc in list(kids[c]):
                    move(cc, r["target"])
                kids[par[c]].remove(c); gone.add(c); into[c] = r["target"]; nmg += 1
            elif r and r["action"] == "move" and r["target"] in N and c not in up(r["target"]):
                move(c, r["target"]); nmv += 1
            else:
                move(c, H); nst += 1
        for w in wraps:
            for cc in list(kids[w]):
                move(cc, par[w])
            gone.add(w)
        # other steps' "also leads to" links into a merged piece now point at the node it was merged into
        have = {(e["source"], e["target"]) for e in g["edges"]}
        for e in g["edges"]:
            t = into.get(e["target"])
            if t and e["source"] not in gone and e["source"] != t and (e["source"], t) not in have:
                e["target"] = t; e["id"] = f"{e['source']}__{t}"; have.add((e["source"], t))
        g["nodes"] = [n for n in g["nodes"] if n["id"] not in gone]
        g["edges"] = [e for e in g["edges"] if e["source"] not in gone and e["target"] not in gone]
        if "original_edges" in g:
            g["original_edges"] = [e for e in g["original_edges"] if e["source"] not in gone and e["target"] not in gone]
        print(f"moved {nmv}, merged {nmg}, {nst} directly under their area; {len(wraps)} wrappers dissolved")
        json.dump(g, open(a.out, "w"))
        print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
