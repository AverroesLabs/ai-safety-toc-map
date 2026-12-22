"""Family pass and label translation on a finished map (Jason, 2026-12-18, after Gate 2).

Usage (on the pod): python3 scripts/phase3/family_pass.py --set full [--min 40] [--out-set full-fam] [--out-json PATH]
Reads site/<set>-tax/data/toc-graph.json; writes a new map for <out-set> (by default site/<out-set>-tax/data/
toc-graph.json, or --out-json with a link from there), and data/graphs/<set>/gate2/family_pass.csv (every change).
The input map is not changed.

1 Wide nodes (more than --min direct children), widest first; a new family that is itself wider than --min is split
  again (at most --depth levels of families). With --spread N, nodes with more than N model groups directly under them
  are split too, however few children they have (pass 8: the gate's group-spread limit is 20):
   a nesting  each movable child (a step or a model-made group; hand-built nodes never move) against its 5 most similar
              movable siblings (scripts/phase3/wide_nodes.py, same prompts and judge cache): it moves under a sibling it
              leads to or is a specific way of, one level only, never under a vague sibling.
   b families the children left are divided along the one dimension a stronger judge names; each family of at least 3
              becomes a group node under the node ("grouping": true, with the dimension in its description) and its
              members move beneath it. Children in no family, and hand-built children, stay directly under the node.
2 Labels not in English (from non-English sources) are translated, 25 to a call; the original stays in
  "label_original".
"""
import argparse, collections, csv, hashlib, json, os, re, sqlite3, sys, threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.dirname(__file__))
from embed import embed  # noqa: E402
from merge import call, load_env  # noqa: E402
from wide_nodes import DIM, DIM_S, NEST, NEST_S  # noqa: E402
from quality_prompts import NEST2, NEST2_S, nest_user  # noqa: E402

TRQ = """These are labels of steps in a map of AI safety work. Some are not in English. For each label, give it in English:
translate a non-English label faithfully, keeping its style (who acts, then what they do or what becomes true) and any
technical terms; return an English label exactly as it is."""
TRQ_S = {"type": "object", "additionalProperties": False, "required": ["labels"], "properties": {
    "labels": {"type": "array", "items": {"type": "object", "additionalProperties": False, "required": ["n", "english"],
                                          "properties": {"n": {"type": "integer"}, "english": {"type": "string"}}}}}}
NON_EN = re.compile(r"[Ѐ-ӿ֐-ۿ฀-๿⺀-鿿가-힯]|[àâçéèêëîïôûùüÿœæñ¿¡äößãõ]", re.I)
STOP = re.compile(r"\b(le|la|les|des|du|une|et|est|sur|pour|avec|el|los|las|del|una|por|para|con|der|die|das|und|mit|"
                  r"für|ist|não|uma|com|il|gli|della|che|het|een|van)\b", re.I)


LEFTOVER = {"none", "other", "others", "unassigned", "miscellaneous", "misc", "no family", "not assigned", "n/a"}


def is_leftover(name):
    """A family the judge made of the children that fit no family ("None", "Other", and, quality loop cycle 1, names
    such as "None: outcomes without a specific approach", which the exact match let through: 10 on the full map)."""
    n = name.strip().lower().rstrip(".")
    return n in LEFTOVER or bool(re.match(r"(none|other|others|misc|miscellaneous|unassigned)\b", n))


def looks_foreign(t):
    return bool(NON_EN.search(t)) or len(STOP.findall(t)) >= 2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", required=True); ap.add_argument("--out-set"); ap.add_argument("--out-json")
    ap.add_argument("--min", type=int, default=40); ap.add_argument("--depth", type=int, default=2)
    ap.add_argument("--pairs", type=int, default=5); ap.add_argument("--min-family", type=int, default=3)
    ap.add_argument("--judge", default="gpt-6.1-terra"); ap.add_argument("--dim-judge", default="gpt-6.2-sol")
    ap.add_argument("--cache-set", help="judge cache to share (default: --set)"); ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--budget", type=float, default=80.0, help="stop before new calls pass this many dollars (terra prices)")
    ap.add_argument("--no-families-above", type=int, default=-1, help="no families at hand-built nodes this shallow that have hand-built children")
    ap.add_argument("--spread", type=int, default=0, help="also split nodes with more than this many model groups "
                    "directly under them, however few children they have (the gate's group-spread limit is 20; pass 8)")
    ap.add_argument("--no-confirm", action="store_true", help="nest on the first judge alone (before 2026-12-19: 23 of 40 right)")
    a = ap.parse_args()
    out_set = a.out_set or a.set + "-fam"
    load_env()
    from openai import OpenAI
    client = OpenAI()
    src = os.path.join(ROOT, "site", f"{a.set}-tax", "data", "toc-graph.json")
    g = json.load(open(src))
    N = {n["id"]: n for n in g["nodes"]}
    tree_edge = {}                                           # child -> index of its tree-parent edge
    for i, e in enumerate(g["edges"]):
        if not e.get("support") and e["source"] not in tree_edge and e["source"] in N and e["target"] in N:
            tree_edge[e["source"]] = i
    par = {c: g["edges"][i]["target"] for c, i in tree_edge.items()}
    kids = collections.defaultdict(list)
    for c, p in par.items():
        kids[p].append(c)

    cdb = sqlite3.connect(os.path.join(ROOT, "data", "cache", f"wide-nodes-{a.cache_set or a.set}.sqlite"), check_same_thread=False)
    cdb.execute("create table if not exists c (k text primary key, v text)")
    lock = threading.Lock()
    spend = collections.Counter()

    def judge(model, inst, user, schema, name):
        key = hashlib.sha1(f"{model}\0{inst}\0{user}".encode()).hexdigest()
        with lock:
            row = cdb.execute("select v from c where k = ?", (key,)).fetchone()
        if row:
            return json.loads(row[0])
        with lock:
            if spend["in"] / 1e6 * 1.0 + spend["out"] / 1e6 * 5.0 > a.budget:
                raise SystemExit(f"stopping: new calls passed --budget ${a.budget}; the cache keeps them, rerun with more")
        r, u = call(client, model, inst, user, schema, name)
        with lock:
            cdb.execute("insert or replace into c values (?, ?)", (key, json.dumps(r))); cdb.commit()
            spend["in"] += u[0]; spend["out"] += u[1]
        return r

    log = []
    lab = lambda k: N[k]["label"]
    movable = lambda k: not N[k].get("taxonomy")

    def reparent(c, new_p, why):
        e = g["edges"][tree_edge[c]]
        old = e["target"]
        e["target"] = new_p; e["id"] = f"{c}__{new_p}"; e["added"] = True
        kids[old].remove(c); kids[new_p].append(c); par[c] = new_p
        log.append({"kind": why[0], "node": lab(old), "child": lab(c), "from": lab(old), "to": lab(new_p), "note": why[1]})

    # family ids continue after any already in the map (a second pass on a first pass's map must not reuse them)
    n_fam = [max([int(k[3:]) for k in N if k.startswith("fam") and k[3:].isdigit()] + [0])]
    too_spread = lambda k: a.spread > 0 and sum(1 for c in kids[k] if N[c].get("grouping")) > a.spread
    def split(w, level):
        ch = [k for k in kids[w] if movable(k)]
        if (len(kids[w]) <= a.min and not too_spread(w)) or len(ch) < 6:
            return []
        # a nesting among movable siblings, one level only
        V = np.asarray(embed([lab(k) for k in ch]), dtype=np.float32)
        V /= np.linalg.norm(V, axis=1, keepdims=True) + 1e-9
        S = V @ V.T; np.fill_diagonal(S, -1)
        pairs = sorted({(min(i, int(j)), max(i, int(j))) for i in range(len(ch)) for j in np.argsort(-S[i])[:a.pairs]})
        def one(pr):
            i, j = pr
            return pr, judge(a.judge, NEST, f"NODE: {lab(w)}\n\nA: {lab(ch[i])}\nB: {lab(ch[j])}", NEST_S, "nest")
        with ThreadPoolExecutor(a.workers) as ex:
            res = list(ex.map(one, pairs))
        cand = collections.defaultdict(list)
        for (i, j), r in res:
            if r["answer"] == "a_under_b":
                cand[i].append((float(S[i, j]), j, r["why"]))
            elif r["answer"] == "b_under_a":
                cand[j].append((float(S[i, j]), i, r["why"]))
        up, has_kid = {}, set()
        for i in sorted(cand, key=lambda i: -max(c[0] for c in cand[i])):
            if i in has_kid:
                continue
            for sim, j, why in sorted(cand[i], reverse=True):
                if j not in up and j != i:
                    up[i] = (j, why); has_kid.add(j); break
        if not a.no_confirm and up:
            # quality loop 2026-12-19: a nesting stands only if the stricter judge, with the authors' words, puts the
            # child under the sibling in both orders
            def conf(item):
                i, (j, why) = item
                r1 = judge(a.judge, NEST2, nest_user(lab(w), N[ch[i]], N[ch[j]]), NEST2_S, "nest")["answer"]
                r2 = judge(a.judge, NEST2, nest_user(lab(w), N[ch[j]], N[ch[i]]), NEST2_S, "nest")["answer"]
                return i, r1 == "a_under_b" and r2 == "b_under_a"
            with ThreadPoolExecutor(a.workers) as ex:
                ok_ = dict(ex.map(conf, list(up.items())))
            up = {i: v for i, v in up.items() if ok_[i]}
        for i, (j, why) in up.items():
            reparent(ch[i], ch[j], ("nest", why[:200]))
        # b families along one dimension, over the movable children left
        rest = [k for k in kids[w] if movable(k)]
        listing = "\n".join(f"{n + 1}. {lab(k)}" for n, k in enumerate(rest))
        dim = judge(a.dim_judge, DIM, f"NODE: {lab(w)}\n\nCHILDREN ({len(rest)}):\n{listing}", DIM_S, "dimension")
        seen, made = set(), []
        for fam in dim["families"]:
            mem = [rest[m - 1] for m in fam["members"] if 1 <= m <= len(rest) and rest[m - 1] not in seen]
            seen.update(mem)
            # the judge sometimes lists the leftovers as a family called "None" or "Other": they stay under the node
            if len(mem) < a.min_family or is_leftover(fam["name"]):
                continue
            n_fam[0] += 1
            fid = f"fam{n_fam[0]:05d}"
            assert fid not in N, f"family id {fid} already in the map"
            N[fid] = {"id": fid, "label": fam["name"], "type": "outcome", "area": N[w].get("area", "strategy"),
                      "taxonomy": False, "grouping": True,
                      "description": f"Family along: {dim['dimension']} (added by the family pass).",
                      "n_tocs": 0, "n_voices": 0, "sources": [], "merged_steps": []}
            g["nodes"].append(N[fid])
            g["edges"].append({"id": f"{fid}__{w}", "source": fid, "target": w, "added": True, "n_tocs": 0, "n_voices": 0})
            tree_edge[fid] = len(g["edges"]) - 1; par[fid] = w; kids[w].append(fid)
            for k in mem:
                reparent(k, fid, ("family", dim["dimension"][:200]))
            made.append(fid)
        print(f"{'  ' * level}{lab(w)[:60]}: nested {len(up)}, families {len(made)}, now {len(kids[w])} direct children",
              flush=True)
        return made

    # no families at shallow hand-built nodes that have hand-built children (Jason, 2026-12-20: model groups beside
    # hand-built children hide routing failures; their members are re-routed by rehome.py and the rest stay in view)
    hdepth = {}
    rootk = next((k for k, n in N.items() if n.get("taxonomy") and n["label"].startswith("AI goes well")), None)
    if rootk:
        hdepth[rootk] = 0; q_ = [rootk]
        for x in q_:
            for c in kids[x]:
                if N[c].get("taxonomy") and c not in hdepth:
                    hdepth[c] = hdepth[x] + 1; q_.append(c)
    shallow = lambda k: (N[k].get("taxonomy") and hdepth.get(k, 99) <= a.no_families_above
                         and any(N[c].get("taxonomy") for c in kids[k]))
    queue = sorted((k for k in list(kids) if (len(kids[k]) > a.min or too_spread(k)) and not shallow(k)),
                   key=lambda k: -len(kids[k]))
    for w in queue:
        todo, level = [w], 0
        while todo and level < a.depth:
            nxt = []
            for x in todo:
                nxt += [f for f in split(x, level) if len(kids[f]) > a.min or too_spread(f)]
            todo, level = nxt, level + 1

    # 2 translation
    foreign = [k for k, n in N.items() if n.get("label") and looks_foreign(n["label"])]
    def tr(batch):
        user = "\n".join(f"{i + 1}. {lab(k)}" for i, k in enumerate(batch))
        r = judge(a.judge, TRQ, user, TRQ_S, "translate")
        return batch, {x["n"]: x["english"] for x in r["labels"]}
    with ThreadPoolExecutor(a.workers) as ex:
        res = list(ex.map(tr, [foreign[i:i + 25] for i in range(0, len(foreign), 25)]))
    n_tr = 0
    for batch, m in res:
        for i, k in enumerate(batch):
            en = (m.get(i + 1) or "").strip()
            if en and en != lab(k):
                log.append({"kind": "translate", "node": "", "child": en, "from": lab(k), "to": en, "note": ""})
                N[k]["label_original"] = N[k]["label"]; N[k]["label"] = en; n_tr += 1

    g["set"] = f"{out_set}-tax"
    out_json = a.out_json or os.path.join(ROOT, "site", f"{out_set}-tax", "data", "toc-graph.json")
    os.makedirs(os.path.dirname(out_json), exist_ok=True)
    json.dump(g, open(out_json, "w"))
    link = os.path.join(ROOT, "site", f"{out_set}-tax", "data", "toc-graph.json")
    if a.out_json and os.path.abspath(a.out_json) != link:
        os.makedirs(os.path.dirname(link), exist_ok=True)
        if os.path.lexists(link):
            os.remove(link)
        os.symlink(os.path.abspath(a.out_json), link)
    lp = os.path.join(ROOT, "data", "graphs", a.set, "gate2", "family_pass.csv"); os.makedirs(os.path.dirname(lp), exist_ok=True)
    with open(lp, "w", newline="") as f:
        w_ = csv.DictWriter(f, fieldnames=["kind", "node", "child", "from", "to", "note"]); w_.writeheader(); w_.writerows(log)
    width = collections.Counter(par.values())
    top = width.most_common(6)
    cost = spend["in"] / 1e6 * 1.0 + spend["out"] / 1e6 * 5.0
    ids_ = [n["id"] for n in g["nodes"]]
    assert len(ids_) == len(set(ids_)), "duplicate node ids in the output map"
    print(f"families up to fam{n_fam[0]:05d}; nested {sum(1 for x in log if x['kind'] == 'nest')}; moved into families "
          f"{sum(1 for x in log if x['kind'] == 'family')}; translated {n_tr} of {len(foreign)} flagged labels")
    print("widest now: " + "; ".join(f"{v} under {lab(k)[:50]}" for k, v in top))
    print(f"wrote {out_json} and {lp}; new calls about ${cost:.2f} (terra prices)")


if __name__ == "__main__":
    main()
