"""Sample the finished map for the mistakes we know to look for, as a review sheet (2026-12-13).

Usage (on the pod for big sets): python3 scripts/phase3/audit_sample.py --set p3h [--rc] [--n 15] [--judge-n 120]
Reads site/<set>-tax (or <set>-rc-tax with --rc, after reconnect.py), data/graphs/<set>/placed3/ and the extraction
graphs data/graphs/<set>/<graphs>/. Writes data/graphs/<set>/audit/review.md (a count and --n random examples per
check, for review by hand) and counts.json.

Checks (research_notes/trial-lessons.md, "Audit sampler"):
 1 harm      a placed step describes a harm or threat happening, not a change that helps (judge, random sample: a rate)
 2 reverse   a step under another step where the parent leads to the child, not the other way (judge, random sample)
 3 vague     a step with children that is vague or only restates its hand-built ancestor (judge on steps with children)
 4 unmerged  siblings from different ToCs worded almost the same (cosine >= 0.90)
 5 overmerge cross-author merges, lowest similarity first (for review)
 6 split     near-identical steps (cosine >= 0.88) in different top branches
 7 wide      the widest nodes; groups with 1-2 members; groups that restate their parent (cosine >= 0.85)
 8 deep      runs of 4 or more steps under steps; the largest step subtrees
 9 scattered ToCs whose steps sit in 3 or more top branches
10 unfaithful placed steps whose quote was not found in the source, or that the extraction marked inferred
11 labels    labels naming an organisation or person, over 110 characters, or not in English
12 scope     placed steps that might welcome extinction, takeover or replacement (keyword pass)
13 pool      the held pool in clusters (cosine >= 0.80): taxonomy gaps
"""
import argparse, collections, csv, hashlib, json, os, random, re, sqlite3, sys, threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.dirname(__file__))
from embed import embed  # noqa: E402
from merge import call, load_env  # noqa: E402

HARM = """A map of AI safety work collects the changes that AI safety plans aim for. Is this step, as worded, a change the author's plan aims to bring about (or an action toward one), or does it describe a harm, threat, risk or bad trend happening (something the plan works against), or neither (a neutral fact or background condition)?"""
HARM_S = {"type": "object", "additionalProperties": False, "required": ["why", "kind"], "properties": {
    "why": {"type": "string"}, "kind": {"type": "string", "enum": ["aim", "harm", "neutral"]}}}
REV = """A map of AI safety work links steps by "leads to": A -> B means A brings B about, makes it more likely, or is one specific way of achieving it. Which direction is right for these two steps?"""
REV_S = {"type": "object", "additionalProperties": False, "required": ["why", "direction"], "properties": {
    "why": {"type": "string"}, "direction": {"type": "string", "enum": ["a_to_b", "b_to_a", "both", "neither"]}}}
VAG = """A map of AI safety work has hand-written nodes and, beneath them, steps from authors' theories of change. Other steps hang under the step below. Is it a useful node in its own right, or is it vague (names no concrete change: "AI governance is effective", "Developers improve AI systems") or only a restatement of the hand-written node above it?"""
VAG_S = {"type": "object", "additionalProperties": False, "required": ["why", "verdict"], "properties": {
    "why": {"type": "string"}, "verdict": {"type": "string", "enum": ["useful", "vague", "restates_ancestor"]}}}
ORGS = r"\b(OpenAI|Anthropic|DeepMind|Google|Meta|Microsoft|xAI|MIRI|Redwood|METR|Apollo|ARC|Conjecture|FLI|CAIS|GovAI|Open Philanthropy|Coefficient|Manifund|LessWrong|EA Forum|Rethink|Epoch|UK AISI|US AISI|Claude|GPT-\d|Gemini|Llama|Eliezer|Yudkowsky|Christiano|Altman|Amodei|Hassabis|Bostrom|Zvi)\b"
SCOPE = r"\b(extinct\w*|takeover|take over|replace[sd]? (humanity|humans)|successor (species|AI)|post-?human|human disempowerment|AI rule|dictator\w*)\b"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--set", required=True); ap.add_argument("--rc", action="store_true")
    ap.add_argument("--graphs", default="gpt-6.1-terra-ctx"); ap.add_argument("--n", type=int, default=15)
    ap.add_argument("--judge-n", type=int, default=120); ap.add_argument("--judge", default="gpt-6.1-terra")
    ap.add_argument("--workers", type=int, default=16); ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--v2", action="store_true", help="also judge links and parents with the quality loop's context-rich "
                    "prompts (LINK4, VAG2; 2026-12-19), reported as reverse2 and vague2")
    ap.add_argument("--link-judge", default="gpt-6.2-sol"); ap.add_argument("--tocs", default="data/release/tocs.csv")
    a = ap.parse_args()
    load_env()
    from openai import OpenAI
    client = OpenAI()
    rnd = random.Random(a.seed)
    tag = f"{a.set}-rc-tax" if a.rc else f"{a.set}-tax"
    m = json.load(open(os.path.join(ROOT, "site", tag, "data", "toc-graph.json")))
    N = {n["id"]: n for n in m["nodes"]}; label = {k: n["label"] for k, n in N.items()}
    parent = {}
    for e in m["edges"]:
        if not e.get("support") and e["source"] not in parent:
            parent[e["source"]] = e["target"]
    kids = collections.defaultdict(list)
    for c_, p_ in parent.items():
        kids[p_].append(c_)
    is_step = {k: not n["taxonomy"] and not n["grouping"] for k, n in N.items()}
    steps = sorted(k for k in N if is_step[k])
    def up(x):
        o, seen = [], {x}
        while parent.get(x) and parent[x] not in seen:
            x = parent[x]; o.append(x); seen.add(x)
        return o
    def branch(x):
        p = [x] + up(x)
        return p[-3] if len(p) >= 3 else p[-1]
    def hb(x):   # nearest hand-built ancestor
        return next((y for y in up(x) if N[y]["taxonomy"]), None)
    toc_of = {k: {s["id"] for s in N[k]["sources"]} or {k.split("#")[0]} for k in steps}
    path_s = lambda x: " < ".join(label[y][:30] for y in up(x)[:3])   # noqa: E731

    cp = os.path.join(ROOT, "data", "cache", f"audit-{a.set}.sqlite")
    db = sqlite3.connect(cp, check_same_thread=False); db.execute("create table if not exists c (k text primary key, v text)")
    lock = threading.Lock(); spent = collections.Counter()
    def c(inst, user, schema, name, model=None):
        model = model or a.judge
        key = hashlib.sha1(f"{model}\0{inst}\0{user}".encode()).hexdigest()
        with lock:
            row = db.execute("select v from c where k = ?", (key,)).fetchone()
        if row:
            return json.loads(row[0])
        r, u = call(client, model, inst, user, schema, name)
        with lock:
            db.execute("insert or replace into c values (?, ?)", (key, json.dumps(r))); db.commit()
            spent["calls"] += 1; spent["in"] += u[0]; spent["out"] += u[1]
        return r
    def pm(f, xs):
        with ThreadPoolExecutor(a.workers) as ex:
            return list(ex.map(f, xs))
    def quote(s):
        return next((z["quote"] for z in N[s]["sources"] if z.get("quote")), "")[:240]

    V = dict(zip(steps, np.asarray(embed([label[s] for s in steps]), dtype=np.float32)))
    X = np.stack([V[s] for s in steps])
    secs, counts = [], {}
    def sec(key, title, total, rows, note=""):
        counts[key] = total
        secs.append(f"## {title}\n\n{note + chr(10) + chr(10) if note else ''}Count: {total}\n\n" + "\n".join(f"- {r}" for r in rows) + "\n")
        print(f"{key}: {total}", flush=True)

    # 1 harm
    smp = rnd.sample(steps, min(a.judge_n, len(steps)))
    res = pm(lambda s: c(HARM, f"STEP: {label[s]}\nAuthor's words: {quote(s)}", HARM_S, "harm"), smp)
    hits = [(s, r) for s, r in zip(smp, res) if r["kind"] != "aim"]
    sec("harm", "1. Harms or neutral facts placed as aims", f"{len(hits)} of {len(smp)} sampled ({100 * len(hits) / max(1, len(smp)):.0f}%)",
        [f"[{r['kind']}] {label[s]}  — under: {label[parent[s]][:60]}  ({r['why'][:120]})" for s, r in hits[:a.n]])
    # 2 reverse
    pairs = [s for s in steps if is_step.get(parent.get(s))]
    smp = rnd.sample(pairs, min(a.judge_n, len(pairs)))
    def rev(s):
        sw = int(hashlib.sha1(s.encode()).hexdigest(), 16) % 2   # order set by the id, so neither side always comes first
        A, B = (s, parent[s]) if sw else (parent[s], s)
        r = c(REV, f"A: {label[A]}\nB: {label[B]}", REV_S, "rev")
        right = "a_to_b" if A == s else "b_to_a"
        return r, right
    res = pm(rev, smp)
    hits = [(s, r) for s, (r, right) in zip(smp, res) if r["direction"] not in (right, "both")]
    sec("reverse", "2. Step under step: the link may run the wrong way", f"{len(hits)} of {len(smp)} sampled", [
        f"[{r['direction']}] {label[s]}  —under→  {label[parent[s]]}  ({r['why'][:110]})" for s, r in hits[:a.n]],
        "Each line is CHILD —under→ PARENT; the judge did not agree that the child leads to the parent.")
    if a.v2:
        # LINK4 (quality loop cycle 1): the author's link judged against the ToC passage by gpt-6.2-sol. Only links
        # within one ToC can be judged so; a link between two authors' steps (re-connection) counts as kept.
        from quality_prompts import LINK4, LINK4_S, link4_user, load_passages
        P_ = load_passages(os.path.join(ROOT, a.tocs), {s.split("#")[0] for s in smp})
        def l4(s):
            p_ = parent[s]
            if s.split("#")[0] != p_.split("#")[0] or s.split("#")[0] not in P_:
                return {"verdict": "stated", "why": "(link between two ToCs: not judged)"}
            t_ = P_[s.split("#")[0]]
            return c(LINK4, link4_user(N[s], N[p_], t_[1], t_[0]), LINK4_S, "faith", model=a.link_judge)
        res2 = pm(l4, smp)
        hits = [(s, r) for s, r in zip(smp, res2) if r["verdict"] != "stated"]
        n_j = sum(1 for r in res2 if not r["why"].startswith("(link between"))
        sec("reverse2", "2b. Step under step: the author's link not faithful to the passage (LINK4, gpt-6.2-sol)",
            f"{len(hits)} of {len(smp)} sampled", [
            f"[{r['verdict']}] {label[s]}  —under→  {label[parent[s]]}  ({r['why'][:110]})" for s, r in hits[:a.n]],
            f"{n_j} of the sampled links are within one ToC and were judged; links between two ToCs count as kept.")
    # 3 vague
    withk = [s for s in steps if any(is_step.get(k) or N[k]["grouping"] for k in kids[s])]
    smp = rnd.sample(withk, min(a.judge_n, len(withk)))
    res = pm(lambda s: c(VAG, f"STEP: {label[s]}\nHand-written node above it: {label[hb(s)] if hb(s) else '(none)'}\nSteps under it: " +
                         "; ".join(label[k] for k in kids[s][:4]), VAG_S, "vag"), smp)
    if a.v2:
        from quality_prompts import VAG2, VAG2_S, vague_user
        res2 = pm(lambda s: c(VAG2, vague_user(N[s], N[hb(s)] if hb(s) else None, [N[k] for k in kids[s][:4]]), VAG2_S, "vague"), smp)
        h2 = [(s, r) for s, r in zip(smp, res2) if r["verdict"] != "useful"]
        sec("vague2", "3b. Steps with children that are vague or restate their hand-written node (VAG2)",
            f"{len(h2)} of {len(smp)} sampled", [f"[{r['verdict']}] {label[s]} ({len(kids[s])} under it)  — above: "
                                                 f"{label[hb(s)][:50] if hb(s) else ''}" for s, r in h2[:a.n]])
    hits = [(s, r) for s, r in zip(smp, res) if r["verdict"] != "useful"]
    sec("vague", "3. Steps with children that are vague or restate their hand-written node",
        f"{len(hits)} of {len(smp)} sampled (of {len(withk)} steps with children)",
        [f"[{r['verdict']}] {label[s]} ({len(kids[s])} under it)  — above: {label[hb(s)][:50] if hb(s) else ''}" for s, r in hits[:a.n]])
    # 4 unmerged duplicates among siblings
    dup = []
    for p_, ks in kids.items():
        ks = [k for k in ks if is_step.get(k)]
        for i in range(len(ks)):
            for j in range(i + 1, len(ks)):
                if not (toc_of[ks[i]] & toc_of[ks[j]]) and float(V[ks[i]] @ V[ks[j]]) >= 0.90:
                    dup.append((ks[i], ks[j], p_))
    sec("unmerged", "4. Siblings from different ToCs worded almost the same (not merged)", len(dup),
        [f"{label[x]}  ==  {label[y]}  (under {label[p_][:45]})" for x, y, p_ in rnd.sample(dup, min(a.n, len(dup)))])
    # 5 over-merges
    mp = os.path.join(ROOT, "data", "graphs", a.set, "placed3", "merges.csv")
    mg = [r for r in csv.DictReader(open(mp)) if r["why"].startswith("same step")] if os.path.exists(mp) else []
    if mg:
        ev = embed([r["label"] for r in mg]); ei = embed([r["into"] for r in mg])
        sim = (ev * ei).sum(1)
        low = [mg[i] for i in np.argsort(sim)[: a.n]]
        sec("overmerge", "5. Cross-author merges, least alike first", len(mg),
            [f"{r['label']}  ==  {r['into']}  (cosine {sim[mg.index(r)]:.2f})" for r in low])
    # 6 topic split across branches
    br = {s: branch(s) for s in steps}
    split = []
    for i in range(0, len(steps), 512):
        S_ = X[i:i + 512] @ X.T
        for r_, row in enumerate(S_):
            s = steps[i + r_]
            for j in np.where(row >= 0.88)[0]:
                t = steps[j]
                if s < t and br[s] != br[t] and not (toc_of[s] & toc_of[t]):
                    split.append((s, t))
    sec("split", "6. Near-identical steps in different top branches", len(split),
        [f"{label[s]} [{label[br[s]][:30]}]  ~  {label[t]} [{label[br[t]][:30]}]" for s, t in rnd.sample(split, min(a.n, len(split)))])
    # 7 wide nodes, small and restating groups
    wide = sorted(((len([k for k in kids[x] if not N[k]["taxonomy"]]), x) for x in N), reverse=True)[:10]
    grp = [k for k in N if N[k]["grouping"]]
    small = [g for g in grp if len(kids[g]) <= 2]
    gv = dict(zip(grp, embed([label[g] for g in grp]))) if grp else {}
    pv = dict(zip(grp, embed([label[parent[g]] for g in grp]))) if grp else {}
    rest = [g for g in grp if float(gv[g] @ pv[g]) >= 0.85]
    sec("wide", "7. Widest nodes; groups with 1-2 members; groups restating their parent",
        f"{len(small)} small groups, {len(rest)} restating groups, of {len(grp)}",
        [f"widest: {n_} under {label[x][:60]}" for n_, x in wide] + [f"small group: {label[g]} ({len(kids[g])})" for g in small[:5]] +
        [f"restating group: {label[g]}  ~  {label[parent[g]][:50]}" for g in rest[:5]])
    # 8 deep chains, big step subtrees
    def chain(x):
        n_ = 0
        while x and is_step.get(x):
            n_ += 1; x = parent.get(x)
        return n_
    deep = [s for s in steps if chain(s) >= 4]
    def size(x, seen=None):
        seen = seen if seen is not None else set()
        n_ = 0
        for k in kids[x]:
            if k not in seen:
                seen.add(k); n_ += 1 + size(k, seen)
        return n_
    big = sorted(((size(s), s) for s in steps if kids[s]), reverse=True)[:5]
    sec("deep", "8. Runs of 4 or more steps under steps; largest step subtrees", len(deep),
        [f"chain {chain(s)}: {label[s][:60]}  < {path_s(s)}" for s in rnd.sample(deep, min(5, len(deep)))] +
        [f"subtree {n_}: {label[s][:70]}" for n_, s in big])
    # 9 scattered ToCs
    by_toc = collections.defaultdict(set)
    for s in steps:
        for t in toc_of[s]:
            by_toc[t].add(br[s])
    sc = [t for t, b in by_toc.items() if len(b) >= 3]
    sec("scattered", "9. ToCs whose steps sit in 3 or more top branches", f"{len(sc)} of {len(by_toc)} ToCs",
        [f"{t}: " + "; ".join(label[b][:35] for b in sorted(by_toc[t])) for t in rnd.sample(sc, min(a.n, len(sc)))])
    # 10 unfaithful steps
    gdir = os.path.join(ROOT, "data", "graphs", a.set, a.graphs)
    unf = []
    for s in steps:
        if "#" not in s:
            continue
        t, sid = s.split("#", 1)
        p_ = os.path.join(gdir, t + ".json")
        if os.path.exists(p_):
            nd = next((x for x in json.load(open(p_)).get("nodes", []) if x["id"] == sid), None)
            if nd and (not nd.get("quote_found", True) or nd.get("inferred")):
                unf.append((s, "inferred" if nd.get("inferred") else "quote not found"))
    sec("unfaithful", "10. Placed steps with no quote found, or inferred", f"{len(unf)} of {len(steps)}",
        [f"[{k}] {label[s]}" for s, k in rnd.sample(unf, min(a.n, len(unf)))])
    # 11 label rules
    bad = [(s, "name") for s in steps if re.search(ORGS, label[s])] + [(s, "long") for s in steps if len(label[s]) > 110] + \
          [(s, "non-English") for s in steps if sum(ch.isascii() for ch in label[s]) < 0.9 * len(label[s])]
    sec("labels", "11. Labels naming an organisation or person, over 110 characters, or not in English", len(bad),
        [f"[{k}] {label[s]}" for s, k in rnd.sample(bad, min(a.n, len(bad)))])
    # 12 scope
    sco = [s for s in steps if re.search(SCOPE, label[s], re.I)]
    sec("scope", "12. Steps mentioning extinction, takeover or replacement (check none welcomes them)", len(sco),
        [f"{label[s]}  — under: {label[parent[s]][:50]}" for s in rnd.sample(sco, min(a.n, len(sco)))])
    # 13 pool clusters
    pp = os.path.join(ROOT, "data", "graphs", a.set, "placed3", "none_fits.csv")
    pool = [r for r in csv.DictReader(open(pp))] if os.path.exists(pp) else []
    if pool:
        PV = embed([r["label"] for r in pool]); left = set(range(len(pool))); cl = []
        for i in range(len(pool)):
            if i in left:
                mem = [j for j in left if float(PV[i] @ PV[j]) >= 0.80]
                left -= set(mem); cl.append(mem)
        cl.sort(key=len, reverse=True)
        sec("pool", "13. The held pool in clusters (largest first)", f"{len(pool)} held steps, {sum(1 for x in cl if len(x) >= 3)} clusters of 3 or more",
            [f"{len(x)}: " + " | ".join(pool[j]["label"][:60] for j in x[:3]) for x in cl[:a.n] if len(x) >= 2])

    od = os.path.join(ROOT, "data", "graphs", a.set, "audit"); os.makedirs(od, exist_ok=True)
    open(os.path.join(od, "review.md"), "w").write(f"# Audit sample: {tag}\n\n{len(steps)} steps in the map. Seed {a.seed}; {a.n} examples per check, "
                                                   f"judge samples of {a.judge_n}.\n\n" + "\n".join(secs))
    json.dump(counts, open(os.path.join(od, "counts.json"), "w"), indent=1)
    print(f"judge calls {spent['calls']}; about ${spent['in'] / 1e6 + spent['out'] / 1e6 * 5:.2f} at standard prices")


if __name__ == "__main__":
    main()
