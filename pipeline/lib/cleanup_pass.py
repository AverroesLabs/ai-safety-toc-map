"""Cleanup pass over a finished map (Jason, 2026-12-19: "the main thing is to clean up the ToC").

Usage (on the pod): python3 scripts/phase3/cleanup_pass.py --set full-fam2 --out-set full-clean [--out-json PATH]
Reads site/<set>-tax/data/toc-graph.json; writes the cleaned map for <out-set> and data/graphs/<out-set>/cleanup.csv
(one row per change: check, node, what, from, to, why). The input map is not changed. Judge answers are cached in
data/cache/cleanup-<cache-set>.sqlite, so a rerun after a stop repeats nothing.

Checks, in this order (each on the map as the earlier ones left it):
 1 dups       siblings from different ToCs worded almost the same (cosine >= 0.90), and near-identical steps in
              different top branches (>= 0.90): a judge decides whether they are the same change; if so they merge (the
              one more authors share keeps its place; the other's sources, merged steps and children move to it).
 2 harms      goal and outcome steps judged to describe a harm, threat or neutral fact are flagged ("flag" on the node),
              not removed: swept over every step the judge flags many aims (2026-12-19, 16 of 40 removals were real).
 3 scope      steps mentioning extinction, takeover or replacement that welcome it leave the tree the same way.
 4 links      every step under a step: does the child lead to the parent? Reversed links are turned round (the child
              takes the parent's place, the parent goes beneath it); parallel ones are lifted to sit beside the parent.
 5 vague      every step with children that is vague or only restates its hand-built ancestor: its children move up
              to its parent (the step stays, as a leaf).
 6 strays     steps and groups under a hand-built node or group whose label is far from both the node and their
              siblings (the least-fitting --stray-share of them): a judge asks whether they belong; if not, it picks a
              better home among the nearest hand-built nodes and groups (or none: the node stays, flagged).
 7 groups     groups with 1-2 members dissolve; groups that restate their parent dissolve (judge); family names are
              checked against their members; a better name is stored as "name_suggestion", not applied ("mixed" flagged).
 8 structure  duplicate edges and self-links dropped; loops broken; nodes that cannot reach the root reported.
"""
import argparse, collections, csv, hashlib, json, os, re, sqlite3, sys, threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.dirname(__file__))
from embed import embed  # noqa: E402
from merge import call, load_env  # noqa: E402
from audit_sample import HARM, HARM_S, REV, REV_S, SCOPE, VAG, VAG_S  # noqa: E402
from quality_prompts import (HOME2, HOME2_S, LINK4, LINK4_S, NEST2, NEST2_S, VAG2, VAG2_S, home2_user,  # noqa: E402
                             link4_user, nest_user, vague_user)

SAME = """Two steps from different authors' AI safety theories of change sit near each other in a map. Are they the same
change in the world, so that one node could stand for both without losing anything either author meant? Answer "same"
only if so; "different" if one is narrower, broader, a different actor, or a different change."""
SAME_S = {"type": "object", "additionalProperties": False, "required": ["why", "verdict"], "properties": {
    "why": {"type": "string"}, "verdict": {"type": "string", "enum": ["same", "different"]}}}
WELCOME = """A step from an AI safety theory of change mentions extinction, takeover, replacement or similar. Does the step,
as worded, welcome or aim for human extinction, an AI or group takeover, humanity being replaced, or permanent
unaccountable power? Answer "welcomes" only if the step itself is an aim of that kind; "opposes" if it works against it
or only discusses it."""
WELCOME_S = {"type": "object", "additionalProperties": False, "required": ["why", "verdict"], "properties": {
    "why": {"type": "string"}, "verdict": {"type": "string", "enum": ["welcomes", "opposes"]}}}
BELONG = """A map of AI safety work places each step under the node it serves. Does this step belong under this node: is it
part of that area of work, or does it lead to what the node describes? Answer "belongs" or "misplaced"."""
BELONG_S = {"type": "object", "additionalProperties": False, "required": ["why", "verdict"], "properties": {
    "why": {"type": "string"}, "verdict": {"type": "string", "enum": ["belongs", "misplaced"]}}}
HOME = """A step in a map of AI safety work is misplaced. Which of these nodes is the best home for it: the most specific
node whose area of work it is part of, or that it leads to? Give the number, or 0 if none of them fits."""
HOME_S = {"type": "object", "additionalProperties": False, "required": ["why", "pick"], "properties": {
    "why": {"type": "string"}, "pick": {"type": "integer"}}}
RESTATE = """A model-made group sits directly under a node in a map of AI safety work. Does the group only restate the node
(the same thing in other words), or is it a distinct, narrower part of it?"""
RESTATE_S = {"type": "object", "additionalProperties": False, "required": ["why", "verdict"], "properties": {
    "why": {"type": "string"}, "verdict": {"type": "string", "enum": ["restates", "distinct"]}}}
FAMNAME = """A family node groups the steps listed below under a parent node in a map of AI safety work. Does the family's
name describe what its members have in common? Answer "good"; or "rename" with a better short plain name (no invented
jargon) if the members share something the name misses; or "mixed" if the members have no clear common thread."""
FAMNAME_S = {"type": "object", "additionalProperties": False, "required": ["why", "verdict", "name"], "properties": {
    "why": {"type": "string"}, "verdict": {"type": "string", "enum": ["good", "rename", "mixed"]},
    "name": {"type": "string"}}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", required=True); ap.add_argument("--out-set", required=True); ap.add_argument("--out-json")
    ap.add_argument("--cache-set"); ap.add_argument("--judge", default="gpt-6.1-terra")
    ap.add_argument("--workers", type=int, default=48); ap.add_argument("--budget", type=float, default=200.0)
    ap.add_argument("--stray-share", type=float, default=0.08); ap.add_argument("--only", help="comma list of checks")
    ap.add_argument("--no-confirm", action="store_true", help="act on the first judge alone (the 2026-12-19 behaviour)")
    ap.add_argument("--confirm-judge", default="gpt-6.1-terra")
    ap.add_argument("--link-judge", default="gpt-6.2-sol", help="judge of authors' links against their passage (LINK4)")
    ap.add_argument("--tocs", default="data/release/tocs.csv", help="ToC passages for LINK4")
    ap.add_argument("--fixups", help="place3 fixups.csv whose link-check and vague-parent moves the undo check re-judges")
    ap.add_argument("--family-logs", help="comma list of family_pass.csv files whose nestings the undo check re-judges")
    a = ap.parse_args()
    only = set(a.only.split(",")) if a.only else None
    run = lambda name: only is None or name in only
    load_env()
    from openai import OpenAI
    client = OpenAI()
    g = json.load(open(os.path.join(ROOT, "site", f"{a.set}-tax", "data", "toc-graph.json")))
    N = {n["id"]: n for n in g["nodes"]}
    g.setdefault("removed", [])
    root = next(k for k, n in N.items() if n.get("taxonomy") and n["label"].startswith("AI goes well"))
    out_dir = os.path.join(ROOT, "data", "graphs", a.out_set); os.makedirs(out_dir, exist_ok=True)
    cdb = sqlite3.connect(os.path.join(ROOT, "data", "cache", f"cleanup-{a.cache_set or a.set}.sqlite"), check_same_thread=False)
    cdb.execute("create table if not exists c (k text primary key, v text)")
    lock = threading.Lock()
    spend = collections.Counter()
    log = []

    def judge(inst, user, schema, name, model=None):
        model = model or a.judge
        key = hashlib.sha1(f"{model}\0{inst}\0{user}".encode()).hexdigest()
        with lock:
            row = cdb.execute("select v from c where k = ?", (key,)).fetchone()
        if row:
            return json.loads(row[0])
        with lock:
            if spend["in"] / 1e6 * 1.0 + spend["out"] / 1e6 * 5.0 > a.budget:
                raise SystemExit(f"stopping: new calls passed --budget ${a.budget}; rerun with more (the cache keeps them)")
        r, u = call(client, model, inst, user, schema, name)
        with lock:
            cdb.execute("insert or replace into c values (?, ?)", (key, json.dumps(r)))
            w_ = 1.0 if "terra" in model else 5.0             # sol counted at a cautious 5x terra
            spend["in"] += u[0] * w_; spend["out"] += u[1] * w_; spend["calls"] += 1
            if spend["calls"] % 500 == 0:
                cdb.commit()
            if spend["calls"] % 5000 == 0:
                print(f"    {spend['calls']} new calls; about ${spend['in'] / 1e6 + spend['out'] / 1e6 * 5:.2f}", flush=True)
        return r

    def pmap(f, xs):
        with ThreadPoolExecutor(a.workers) as ex:
            out = list(ex.map(f, xs))
        with lock:
            cdb.commit()
        return out

    # ---- the tree: each node's first ordinary edge is its parent ------------------------------------------------
    par, kids, tree_e = {}, collections.defaultdict(list), {}
    def rebuild():
        par.clear(); kids.clear(); tree_e.clear()
        for e in g["edges"]:
            s, t = e["source"], e["target"]
            if not e.get("support") and s not in par and s in N and t in N:
                par[s] = t; tree_e[s] = e
        for c_, p_ in par.items():
            kids[p_].append(c_)
    rebuild()
    par0 = dict(par)                                          # the input map's tree, for breaking loops
    lab = lambda k: N[k]["label"]
    is_step = lambda k: k in N and not N[k].get("taxonomy") and not N[k].get("grouping")
    is_hb = lambda k: k in N and N[k].get("taxonomy")
    def anc(x):
        o, seen = [], set()
        while x in par and x not in seen:
            seen.add(x); x = par[x]; o.append(x)
        return o
    def path(x, n=3):
        return " > ".join(lab(p)[:60] for p in reversed(anc(x)[:n]))
    def hb_of(x):
        return next((p for p in anc(x) if is_hb(p)), None)
    def top_branch(x):
        ch = [x] + anc(x)
        return ch[-2] if len(ch) >= 2 else x
    toc_of = lambda k: {s["id"] for s in N[k].get("sources", [])} or {k.split("#")[0]}
    def quote(k):
        return next((z.get("quote", "") for z in N[k].get("sources", []) if z.get("quote")), "")[:240]
    def set_parent(c_, p_, check, why):
        """Move c_ under p_ by retargeting its first ordinary edge (its tree edge). A move under c_'s own subtree is
        refused: checks decide in parallel, so two moves could otherwise make a loop (cycle 2: two leftover families
        each moved under the other, and the loop was broken by hanging one under the root)."""
        y, seen_ = p_, set()
        while y is not None and y not in seen_:
            if y == c_:
                log.append({"check": check, "node": lab(c_), "what": "refused", "from": lab(par[c_]) if c_ in par else "",
                            "to": lab(p_), "why": "would make a loop"})
                return
            seen_.add(y); y = par.get(y)
        old = par.get(c_)
        e = tree_e.get(c_)
        if e is None:                                        # no tree edge yet: add one
            e = {"id": f"{c_}__{p_}", "source": c_, "target": p_, "added": True, "n_tocs": 0, "n_voices": 0}
            g["edges"].insert(0, e); tree_e[c_] = e
        e["target"] = p_; e["id"] = f"{c_}__{p_}"; e["added"] = True
        if old is not None:
            kids[old].remove(c_)
        par[c_] = p_; kids[p_].append(c_)
        log.append({"check": check, "node": lab(c_), "what": "move", "from": lab(old) if old else "",
                    "to": lab(p_), "why": why[:300]})
    def detach(x, check, why):
        """Take x out of the tree: its children move up to its parent; x and its edges go; it is listed as removed."""
        p_ = par.get(x)
        for c_ in list(kids.get(x, [])):
            if p_:
                set_parent(c_, p_, check, f"lifted: parent removed ({why[:120]})")
        g["removed"].append({"id": x, "label": lab(x), "check": check, "why": why[:300], "parent": lab(p_) if p_ else ""})
        log.append({"check": check, "node": lab(x), "what": "remove", "from": lab(p_) if p_ else "", "to": "", "why": why[:300]})
        del N[x]
        if p_:
            kids[p_].remove(x)
        par.pop(x, None); kids.pop(x, None); tree_e.pop(x, None)
    merge_map = {}
    def merge_into(x, keep, why):
        """x and keep are the same step: keep takes x's sources and merged steps now; its edges move to keep when
        apply_merges runs (once, after all merges are decided)."""
        K, X = N[keep], N[x]
        K["merged_steps"] = list(K.get("merged_steps", [])) + [X["label"]] + list(X.get("merged_steps", []))
        K["sources"] = list(K.get("sources", [])) + [s for s in X.get("sources", []) if s not in K.get("sources", [])]
        K["n_tocs"] = K.get("n_tocs", 0) + X.get("n_tocs", 0); K["n_voices"] = K.get("n_voices", 0) + X.get("n_voices", 0)
        merge_map[x] = keep
        log.append({"check": "dups", "node": X["label"], "what": "merge", "from": lab(par[x]) if x in par else "",
                    "to": K["label"], "why": why[:300]})
    def apply_merges():
        def to(k):
            seen = set()
            while k in merge_map and k not in seen:
                seen.add(k); k = merge_map[k]
            return k
        gone_parent = {x: par.get(x) for x in merge_map}
        have, new_edges = set(), []
        for e in g["edges"]:
            s, t = e["source"], e["target"]
            s2, t2 = to(s), to(t)
            if s in merge_map and gone_parent.get(s) == t:   # the merged-away step's own parent edge is dropped
                continue
            if s2 == t2 or (s2, t2, bool(e.get("support"))) in have:
                continue
            if (s2, t2) != (s, t):
                e = dict(e, source=s2, target=t2, id=f"{s2}__{t2}")
            have.add((s2, t2, bool(e.get("support")))); new_edges.append(e)
        g["edges"] = new_edges
        for x in merge_map:
            N.pop(x, None)
        rebuild()

    print(f"map {a.set}: {len(N)} nodes, {sum(1 for k in N if is_step(k))} steps", flush=True)
    keys = list(N)
    VM = np.asarray(embed([lab(k) for k in keys]), dtype=np.float32)
    VM /= np.linalg.norm(VM, axis=1, keepdims=True) + 1e-9
    VI = {k: i for i, k in enumerate(keys)}
    V = {k: VM[i] for k, i in VI.items()}                    # row views, not copies
    cos = lambda x, y: float(V[x] @ V[y])
    cj = a.confirm_judge
    confirm = not a.no_confirm
    def subtree(x):
        sub, st_ = set(), [x]
        while st_:
            y = st_.pop()
            if y not in sub:
                sub.add(y); st_ += kids.get(y, [])
        return sub
    restored = set()          # steps the undo check put back under their author's step: not re-judged by links
    lj = a.link_judge
    _pass = {}
    def load_passages(tocs):
        """The ToC passages of these ToCs, from the release file (read once, only the rows needed)."""
        need = set(tocs) - set(_pass)
        if not need:
            return
        csv.field_size_limit(10 ** 9)
        for r_ in csv.DictReader(l_.replace("\0", "") for l_ in open(os.path.join(ROOT, a.tocs), errors="replace")):
            if r_["toc_id"] in need:
                _pass[r_["toc_id"]] = (r_["title"], r_["text"])
        print(f"    passages loaded for {len(need & set(_pass))} of {len(need)} ToCs", flush=True)
    def faith(s_, p_):
        """LINK4: is the author's link s_ -> p_ faithful to the ToC passage? stated / reversed / listed (None: no passage)."""
        t_ = _pass.get(s_.split("#")[0])
        if not t_:
            return None
        return judge(LINK4, link4_user(N[s_], N[p_], t_[1], t_[0]), LINK4_S, "faith", lj)

    # ---- 0 undo: first-generation moves the context-rich judges do not confirm (quality loop, 2026-12-19) --------
    # place3's link check and vague-parent check and the family pass's nesting used label-only judges; read by hand on
    # the full map their moves were right 17, 22 and 23 times in 40. Each recorded move is judged again with the authors'
    # words (quality_prompts.py) and undone unless the new judge agrees.
    if run("undo") and (a.fixups or a.family_logs):
        oe = collections.defaultdict(set)
        for e in g.get("original_edges", []):
            oe[e["source"]].add(e["target"])
        def author_parent(s_, plabel):
            return next((y for y in sorted(oe.get(s_, ())) if y in N and (lab(y) == plabel or plabel in N[y].get("merged_steps", []))), None)
        fx = list(csv.DictReader(open(os.path.join(ROOT, a.fixups)))) if a.fixups else []
        # a link check: the step left its author's parent for its route node
        cand = []
        for r_ in fx:
            if r_["stage"] not in ("link check", "link check after groups"):
                continue
            s_ = r_["step"]
            if s_ not in N or is_step(par.get(s_)):         # gone, or re-placed under a step since
                continue
            p_ = author_parent(s_, r_["from"])
            if p_ and p_ not in subtree(s_):
                cand.append((s_, p_))
        load_passages(s_.split("#")[0] for s_, _ in cand)
        res = pmap(lambda sp: (sp, faith(*sp)), cand)
        n_l = 0
        for (s_, p_), r_ in res:
            if r_ and r_["verdict"] == "stated" and s_ in N and p_ in N and p_ not in subtree(s_):
                set_parent(s_, p_, "undo", f"author link kept (place3 link check undone): {r_['why']}"); restored.add(s_); n_l += 1
        # place3's vague-parent verdicts are left as they are: read by hand they were mostly right, and VAG2 is lenient,
        # so as an undo judge it would restore the wrong ones too (cycle 1)
        n_v = n_vk = 0
        n_restate = sum(1 for r_ in fx if r_["stage"] == "vague parents" and r_["note"] == "restates_ancestor")
        # c nestings from the family pass
        by_lab = collections.defaultdict(list)
        for k in N:
            by_lab[lab(k)].append(k)
        cand = []
        for path_ in (a.family_logs.split(",") if a.family_logs else []):
            for r_ in csv.DictReader(open(os.path.join(ROOT, path_))):
                if r_["kind"] != "nest":
                    continue
                c_ = next((k for k in by_lab.get(r_["child"], []) if par.get(k) in N and lab(par[k]) == r_["to"]), None)
                if not c_:
                    continue
                home_ = next((y for y in anc(c_)[1:4] if lab(y) == r_["node"]), None)
                if home_:
                    cand.append((c_, par[c_], home_))
        def nq0(item):
            c_, sib, home_ = item
            r1 = judge(NEST2, nest_user(lab(home_), N[c_], N[sib]), NEST2_S, "nest", cj)["answer"]
            r2 = judge(NEST2, nest_user(lab(home_), N[sib], N[c_]), NEST2_S, "nest", cj)["answer"]
            return item, (r1 == "a_under_b" and r2 == "b_under_a"), f"{r1}/{r2}"
        n_n = 0
        for (c_, sib, home_), ok, why in pmap(nq0, cand):
            if not ok and c_ in N and home_ in N and par.get(c_) == sib:
                set_parent(c_, home_, "undo", f"nesting undone ({why})"); n_n += 1
        print(f"0 undo: {n_l} of the place3 link-check moves undone (author link kept); {n_v} vague-parent verdicts undone "
              f"({n_vk} children back); {n_restate} restatement merges left as they are; {n_n} of {len(cand)} nestings "
              f"undone", flush=True)

    # ---- 1 duplicates ------------------------------------------------------------------------------------------
    if run("dups"):
        pairs = set()
        for p_, ks in list(kids.items()):
            st = [k for k in ks if is_step(k)]
            if len(st) < 2:
                continue
            M = np.stack([V[k] for k in st]); S = M @ M.T
            for i, j in zip(*np.where(np.triu(S, 1) >= 0.90)):
                if not (toc_of(st[i]) & toc_of(st[j])):
                    pairs.add((st[i], st[j], "siblings"))
        steps_ = [k for k in N if is_step(k)]
        rows = np.array([VI[k] for k in steps_]); br = {k: top_branch(k) for k in steps_}
        is_st_col = np.zeros(len(keys), bool); is_st_col[rows] = True
        for lo in range(0, len(steps_), 512):
            S = VM[rows[lo:lo + 512]] @ VM.T                 # against every node, then kept to steps
            for r_, c_ in zip(*np.where((S >= 0.90) & is_st_col[None, :])):
                x, y = steps_[lo + int(r_)], keys[int(c_)]
                if x < y and br[x] != br[y] and not (toc_of(x) & toc_of(y)):
                    pairs.add((x, y, "branches"))
            del S
        pairs = sorted(pairs)
        res = pmap(lambda pr: (pr, judge(SAME, f"A: {lab(pr[0])}\n   (under: {path(pr[0])})\nB: {lab(pr[1])}\n   (under: {path(pr[1])})",
                                         SAME_S, "same")), pairs)
        merged = 0
        for (x, y, kind), r in res:
            if r["verdict"] != "same" or x in merge_map or y in merge_map:
                continue
            keep, go = (x, y) if (N[x].get("n_voices", 0), len(kids.get(x, []))) >= (N[y].get("n_voices", 0), len(kids.get(y, []))) else (y, x)
            if keep in anc(go) or go in anc(keep):
                continue
            merge_into(go, keep, f"{kind}: {r['why']}"); merged += 1
        apply_merges()
        print(f"1 dups: {len(pairs)} pairs judged, {merged} merged", flush=True)

    # ---- 2 harms and 3 scope -------------------------------------------------------------------------------
    if run("harms"):
        cand = [k for k in N if is_step(k) and N[k].get("type") in ("goal", "outcome")]
        res = pmap(lambda k: (k, judge(HARM, f"STEP: {lab(k)}\nAuthor's words: {quote(k)}", HARM_S, "harm")), cand)
        # only harms leave (p3w test, 2026-12-19: "neutral" caught background conditions in authors' chains, such as
        # "An AI plans ahead"; removing them cut the authors' reasoning, so they stay, flagged)
        # flags only (full run, 2026-12-19: of 40 removals read by hand only 16 were real harms; swept over every
        # step, the judge flags many aims, such as "Evaluations identify models with dangerous weapons capabilities")
        n_, n_neu = 0, 0
        for k, r in res:
            if r["kind"] == "harm" and k in N:
                N[k]["flag"] = "possible harm"; n_ += 1
                log.append({"check": "harms", "node": lab(k), "what": "flag", "from": lab(par[k]) if k in par else "",
                            "to": "", "why": f"harm: {r['why'][:280]}"})
            elif r["kind"] == "neutral" and k in N:
                N[k]["flag"] = "neutral fact"; n_neu += 1
                log.append({"check": "harms", "node": lab(k), "what": "flag", "from": lab(par[k]) if k in par else "",
                            "to": "", "why": f"neutral: {r['why'][:280]}"})
        print(f"2 harms: {len(cand)} goal and outcome steps judged, {n_} possible harms and {n_neu} neutral facts flagged",
              flush=True)
    if run("scope"):
        cand = [k for k in N if is_step(k) and re.search(SCOPE, lab(k), re.I)]
        res = pmap(lambda k: (k, judge(WELCOME, f"STEP: {lab(k)}\nUnder: {path(k)}", WELCOME_S, "welcome")), cand)
        n_ = 0
        for k, r in res:
            if r["verdict"] == "welcomes" and k in N:
                # flagged, not removed (quality loop, 2026-12-19): of the 2 removals on the full map one was a threat the
                # plan watches for ("AI switches to a harder, unmonitored takeover plan"); too few to show 37 of 40
                N[k]["flag"] = (N[k]["flag"] + "; " if N[k].get("flag") else "") + "may welcome takeover"
                log.append({"check": "scope", "node": lab(k), "what": "flag", "from": lab(par[k]) if k in par else "",
                            "to": "", "why": r["why"][:300]}); n_ += 1
        print(f"3 scope: {len(cand)} steps judged, {n_} flagged as possibly welcoming takeover, extinction or replacement", flush=True)

    # ---- 4 step-under-step links ----------------------------------------------------------------------------
    if run("links"):
        cand = [k for k in N if is_step(k) and is_step(par.get(k))]
        if confirm:
            # only authors' own links (a re-connection link was chosen by its own judge, and REV rejects way-of links),
            # and not the links the undo check just judged
            cand = [k for k in cand if toc_of(k) & toc_of(par[k]) and k not in restored]
        res = pmap(lambda k: (k, par[k], judge(REV, f"A: {lab(k)}\nB: {lab(par[k])}", REV_S, "rev")), cand)
        if confirm:
            want = {"b_to_a": "reverse", "neither": "unrelated"}
            # REV only proposes; LINK4 (the passage) decides: reversed -> turned round, listed -> lifted, stated -> kept
            todo = [(k, p0, r) for k, p0, r in res if r["direction"] in want]
            load_passages(k.split("#")[0] for k, _, _ in todo)
            c2 = dict(pmap(lambda t: (t[0], faith(t[0], t[1])), todo))
            dir_ = {"reversed": "b_to_a", "listed": "neither"}
            res = [(k, p0, dict(r, direction=dir_[c2[k]["verdict"]], why=c2[k]["why"])) for k, p0, r in res
                   if r["direction"] in want and c2.get(k) and c2[k]["verdict"] in dir_]
        rev_, lift = 0, 0
        for k, p0, r in res:
            if k not in N or par.get(k) != p0 or p0 not in N:
                continue
            d = r["direction"]
            if d == "b_to_a" and p0 in par:
                gp = par[p0]
                set_parent(k, gp, "links", f"reversed: {r['why']}")
                set_parent(p0, k, "links", f"reversed: {r['why']}"); rev_ += 1
            elif d == "neither" and p0 in par and not confirm:
                set_parent(k, par[p0], "links", f"parallel: {r['why']}"); lift += 1
            elif d == "neither":
                # cycle 1 (p3w): lifts confirmed by LINK4 read 14 of 25 right (stages of one procedure read as "listed"),
                # so they are flagged, and the author's chain stays
                N[k]["flag"] = (N[k]["flag"] + "; " if N[k].get("flag") else "") + "author link doubtful"
                log.append({"check": "links", "node": lab(k), "what": "flag", "from": lab(p0), "to": "",
                            "why": f"listed side by side in the passage: {r['why'][:250]}"}); lift += 1
        print(f"4 links: {len(cand)} step-under-step links judged, {rev_} reversed, {lift} lifted to sit beside{' (flagged, not moved)' if confirm else ''}", flush=True)

    # ---- 5 vague parents --------------------------------------------------------------------------------------
    if run("vague"):
        cand = [k for k in N if is_step(k) and kids.get(k)]
        def vq(k):
            h = hb_of(k)
            u = (f"STEP: {lab(k)}\nHand-written node above it: {lab(h) if h else '(none)'}\nSteps under it: "
                 + "; ".join(lab(c_) for c_ in kids[k][:4]))
            return k, judge(VAG, u, VAG_S, "vague")
        res = pmap(vq, cand)
        if confirm:
            todo = [k for k, r in res if r["verdict"] != "useful"]
            def vq2(k):
                h = hb_of(k)
                return k, judge(VAG2, vague_user(N[k], N[h] if h else None, [N[c_] for c_ in kids[k][:4]]), VAG2_S, "vague", cj)
            c2 = dict(pmap(vq2, todo))
            res = [(k, r) for k, r in res if r["verdict"] != "useful" and c2[k]["verdict"] != "useful"]
        n_ = 0
        for k, r in res:
            if r["verdict"] != "useful" and k in N and k in par:
                if confirm:
                    # cycle 1 (p3w): emptying read 29 of 40 right even with VAG2 confirming (22 of 27 with sol), so the
                    # parent is flagged and keeps its children
                    N[k]["flag"] = (N[k]["flag"] + "; " if N[k].get("flag") else "") + "vague parent"
                    log.append({"check": "vague", "node": lab(k), "what": "flag", "from": lab(par[k]), "to": "",
                                "why": f"{r['verdict']} parent: {r['why'][:250]}"})
                else:
                    for c_ in list(kids.get(k, [])):
                        set_parent(c_, par[k], "vague", f"{r['verdict']} parent: {r['why']}")
                n_ += 1
        print(f"5 vague: {len(cand)} steps with children judged, {n_} vague parents {'flagged' if confirm else 'emptied'}", flush=True)

    # ---- 6 strays ---------------------------------------------------------------------------------------------
    if run("strays"):
        cand, score = [], {}
        for p_, ks in list(kids.items()):
            if p_ not in N or not (is_hb(p_) or N[p_].get("grouping")) or len(ks) < 4:
                continue
            mv = [k for k in ks if not is_hb(k)]
            if not mv:
                continue
            M = np.stack([V[k] for k in ks]); S = M @ M.T; np.fill_diagonal(S, -1)
            for i, k in enumerate(ks):
                if is_hb(k):
                    continue
                sib = float(np.sort(S[i])[-3:].mean())
                score[k] = max(cos(k, p_), sib)
        ranked = sorted(score, key=score.get)
        cand = ranked[:int(len(ranked) * a.stray_share)]
        res = pmap(lambda k: (k, par[k], judge(BELONG, f"STEP: {lab(k)}\nNODE: {lab(par[k])}\n   (path: {path(par[k])})",
                                                BELONG_S, "belong")), cand)
        mis = [(k, p0) for k, p0, r in res if r["verdict"] == "misplaced" and k in N and par.get(k) == p0]
        homes = [k for k in N if is_hb(k) or N[k].get("grouping")]
        HM = np.stack([V[k] for k in homes])
        def home(item):
            k, p0 = item
            sub, st_ = set(), [k]
            while st_:
                y = st_.pop()
                if y not in sub:
                    sub.add(y); st_ += kids.get(y, [])
            sims = HM @ V[k]
            opts = [homes[j] for j in np.argsort(-sims)[:40] if homes[j] not in sub and homes[j] != p0 and homes[j] != root][:12]
            u = f"STEP: {lab(k)}\nAuthor's words: {quote(k)}\n\nNODES:\n" + "\n".join(
                f"{i + 1}. {lab(o)}  (path: {path(o, 2)})" for i, o in enumerate(opts))
            return k, opts, judge(HOME, u, HOME_S, "home")
        homed = pmap(home, mis)
        if confirm:
            # the new home must beat the old one head to head, in both orders (cycle 0: lateral moves)
            def h2(t):
                k, opts, r = t
                if not (1 <= r["pick"] <= len(opts)) or opts[r["pick"] - 1] not in N:
                    return t, True
                o, n_ = par[k], opts[r["pick"] - 1]
                v1 = judge(HOME2, home2_user(N[k], N[o], N[n_], path(o), path(n_)), HOME2_S, "home", cj)["better"]
                v2 = judge(HOME2, home2_user(N[k], N[n_], N[o], path(n_), path(o)), HOME2_S, "home", cj)["better"]
                return t, v1 == "second" and v2 == "first"
            homed2 = []
            for (k, opts, r), ok in pmap(h2, homed):
                homed2.append((k, opts, r) if ok else (k, opts, dict(r, pick=-1)))
            homed = homed2
        moved, stuck = 0, 0
        for k, opts, r in homed:
            if k not in N:
                continue
            if 1 <= r["pick"] <= len(opts) and opts[r["pick"] - 1] in N:
                set_parent(k, opts[r["pick"] - 1], "strays", r["why"]); moved += 1
            elif r["pick"] == -1:
                N[k].setdefault("flag", "possible stray")
                log.append({"check": "strays", "node": lab(k), "what": "flag", "from": lab(par[k]), "to": "",
                            "why": "misplaced by the first judge; the head-to-head check did not prefer the new home"}); stuck += 1
            else:
                N[k].setdefault("flag", "possible stray")
                log.append({"check": "strays", "node": lab(k), "what": "flag", "from": lab(par[k]), "to": "",
                            "why": "misplaced, no better home among the nearest nodes"}); stuck += 1
        print(f"6 strays: {len(cand)} least-fitting of {len(ranked)} judged, {len(mis)} misplaced: {moved} moved, "
              f"{stuck} flagged", flush=True)

    # ---- 7 groups ---------------------------------------------------------------------------------------------
    if run("groups"):
        rebuild()
        def dissolve(x, why):
            p_ = par.get(x)
            for c_ in list(kids.get(x, [])):
                set_parent(c_, p_, "groups", f"group dissolved: {why[:150]}")
            detach(x, "groups", why)
        from family_pass import is_leftover
        for x in [x for x in list(N) if str(N[x].get("description", "")).startswith("Family along") and x in par
                  and is_leftover(lab(x))]:
            if x in N:
                dissolve(x, "a leftover family (its name says its members share no family)")
        small = [x for x in list(N) if N[x].get("grouping") and len(kids.get(x, [])) <= 2 and x in par]
        for x in small:
            if x in N:
                dissolve(x, f"only {len(kids.get(x, []))} member(s)")
        cand = [x for x in N if N[x].get("grouping") and x in par and par[x] in N and cos(x, par[x]) >= 0.85]
        res = pmap(lambda x: (x, judge(RESTATE, f"GROUP: {lab(x)}\nNODE: {lab(par[x])}", RESTATE_S, "restate")), cand)
        n_rest = 0
        for x, r in res:
            if r["verdict"] == "restates" and x in N:
                dissolve(x, f"restates its parent: {r['why']}"); n_rest += 1
        fams = [x for x in N if str(N[x].get("description", "")).startswith("Family along") and kids.get(x)]
        def fq(x):
            u = (f"PARENT: {lab(par[x])}\nFAMILY: {lab(x)}\nMEMBERS ({len(kids[x])}):\n"
                 + "\n".join(f"- {lab(c_)}" for c_ in kids[x][:30]))
            return x, judge(FAMNAME, u, FAMNAME_S, "famname")
        ren, mixed = 0, 0
        for x, r in pmap(fq, fams):
            # suggestions only (full run, 2026-12-19: new names were often vaguer than the dimension step's, which saw all
            # the siblings, e.g. "Deployment limits and trusted alternatives" -> "Safety measures for AI development")
            if r["verdict"] == "rename" and r["name"].strip() and r["name"].strip() != lab(x):
                log.append({"check": "groups", "node": lab(x), "what": "suggest name", "from": lab(x), "to": r["name"].strip(),
                            "why": r["why"][:300]})
                N[x]["name_suggestion"] = r["name"].strip(); ren += 1
            elif r["verdict"] == "mixed":
                N[x]["flag"] = "mixed family"; mixed += 1
                log.append({"check": "groups", "node": lab(x), "what": "flag", "from": lab(par[x]), "to": "",
                            "why": f"mixed family: {r['why'][:250]}"})
        print(f"7 groups: {len(small)} small groups dissolved, {n_rest} restating groups dissolved, {len(fams)} family "
              f"names checked: {ren} other names suggested (not applied), {mixed} flagged mixed", flush=True)

    # ---- 8 structure ------------------------------------------------------------------------------------------
    seen, edges = set(), []
    for e in g["edges"]:
        s, t = e["source"], e["target"]
        if s == t or s not in N or t not in N or (s, t, bool(e.get("support"))) in seen:
            continue
        seen.add((s, t, bool(e.get("support")))); edges.append(e)
    dropped = len(g["edges"]) - len(edges)
    g["edges"] = edges
    rebuild()
    loops = 0
    for x in list(par):
        ch, cur = set(), x
        while cur in par:
            if cur in ch:
                loops += 1
                h0, y, seen0 = None, par0.get(cur), set()
                while y is not None and y not in seen0 and h0 is None:
                    seen0.add(y); h0 = y if (y in N and is_hb(y)) else None; y = par0.get(y)
                tgt = hb_of(cur) or h0
                if tgt is None:
                    print(f"    loop at {lab(cur)[:60]}: no hand-built ancestor, left as it is", flush=True); break
                set_parent(cur, tgt, "structure", "loop broken"); break
            ch.add(cur); cur = par[cur]
    rebuild()
    orphans = [k for k in N if k != root and root not in anc(k)]
    at_top = [k for k, p_ in par.items() if p_ in (root, "goal-xrisk") and not is_hb(k)]
    if at_top:
        print(f"    WARNING: {len(at_top)} nodes that are not hand-built hang directly under the root or X-risk: "
              + "; ".join(lab(k)[:50] for k in at_top[:5]), flush=True)
    print(f"8 structure: {dropped} duplicate or dangling edges dropped, {loops} loops broken, {len(orphans)} nodes not "
          f"reaching the root", flush=True)
    for k in orphans[:2000]:
        log.append({"check": "structure", "node": lab(k), "what": "flag", "from": "", "to": "", "why": "does not reach the root"})

    # ---- write ------------------------------------------------------------------------------------------------
    g["nodes"] = [n for n in g["nodes"] if n["id"] in N]
    ids_ = [n["id"] for n in g["nodes"]]
    assert len(ids_) == len(set(ids_)), "duplicate node ids"
    g["set"] = f"{a.out_set}-tax"
    out_json = a.out_json or os.path.join(ROOT, "site", f"{a.out_set}-tax", "data", "toc-graph.json")
    os.makedirs(os.path.dirname(out_json), exist_ok=True)
    json.dump(g, open(out_json, "w"))
    link = os.path.join(ROOT, "site", f"{a.out_set}-tax", "data", "toc-graph.json")
    if a.out_json and os.path.abspath(a.out_json) != link:
        os.makedirs(os.path.dirname(link), exist_ok=True)
        if os.path.lexists(link):
            os.remove(link)
        os.symlink(os.path.abspath(a.out_json), link)
    with open(os.path.join(out_dir, "cleanup.csv"), "w", newline="") as f:
        w_ = csv.DictWriter(f, fieldnames=["check", "node", "what", "from", "to", "why"]); w_.writeheader(); w_.writerows(log)
    width = collections.Counter(par.values())
    print(f"done: {len(N)} nodes, {sum(1 for k in N if is_step(k))} steps; widest {width.most_common(1)[0][1]}; "
          f"{len(log)} changes logged; new calls {spend['calls']}, about ${spend['in'] / 1e6 + spend['out'] / 1e6 * 5:.2f}"
          f" (terra prices)", flush=True)


if __name__ == "__main__":
    main()
