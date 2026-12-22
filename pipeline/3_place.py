"""Build the map in stages, without greedy insertion (the scalable placer, Jason's design of 2026-12-11).

Usage: python3 pipeline/3_place.py --set p3a [--graphs gpt-6.1-terra-ctx] [--workers 32] [--cache FILE]

The authors' links are the data; placement hangs them on the hand-built taxonomy and refines them
(docs/decisions.md, 2026-12-11). Every stage judges each step (or each node) on its own, so the stages run in
parallel and can go through the Batch API; nothing depends on the order steps arrive in.

1. Pool: every extracted step; identical wording joined; the vague screen and the catch-all screen (generic goals
   fold into the top node they restate) as in place2.
2. Route: each step goes to the most specific hand-built node it leads to or restates (retrieve-then-rank: the
   nearest hand-built nodes by wording and by what the step is for, then one judge call), then walks down the
   hand-built children with the relation test (rel2, scripts/phase3/test_refine_variants.py). No step stays
   directly under the root or X-risk. Direct steps never see Support nodes. "None fits", out of scope and threats
   as in place2.
3. Merge: steps from different authors that say the same change (embedding clusters, one list judge per cluster).
4. Links: every author link STEP -> NEXT, ends resolved. A link to a hand-built node that is broader than the
   step's route node (a skip) is replaced by the route node; a step that ends its author's route hangs under its
   route node. Every link is kept; one per step is the primary parent that draws the tree (an author's next step
   first, if it does not make a cycle).
5. Groups: a node with more than --cap steps directly beneath it is split into method-family groups (SPLIT, then
   the strict group check), within that node only, so no step moves across branches.
Outputs: data/graphs/<set>/placed3/*.csv and site/<set>-tax/data/toc-graph.json (the explorer format of place2).
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "lib"))
import argparse, collections, csv, gc, hashlib, json, os, re, resource, sqlite3, sys, threading, time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.dirname(__file__))
from embed import embed  # noqa: E402
from merge import call, load_env  # noqa: E402
TERMQ = """A map of AI safety work gives some groups a short name before a colon. The short name must be a term that AI safety, machine learning or AI policy researchers already use for exactly this kind of work or idea (for example Red-teaming, Sandboxing, Iterated amplification, Impact regularization, Licensing, Interpretability). A summary in the map's own words, a generic word, or a name made up for the group is not allowed ("Safety governance", "Shutdown", "Foresight", "Behavioral robustness"). Is TERM an established term used this way?"""
TERMQ_S = {"type": "object", "additionalProperties": False, "required": ["why", "established"], "properties": {
    "why": {"type": "string"}, "established": {"type": "boolean"}}}
FAMILIES = """A node of a map of what AI safety work aims at has a very large number of steps directly beneath it (from many authors' theories of change). Below is a representative sample of them, drawn from across all of them. Choose the families the node should be divided into.
1. First choose ONE dimension to split on, the one that best separates these steps: for example the method used, the threat addressed, the stage (research, evaluation, deployment), or the actor. State it in "axis". Every family must be a value along that one dimension, so families do not overlap; never mix dimensions.
2. Give up to 10 families that together cover most of the steps. Each is a recognised method family, research area or sub-goal of the field, narrower than the node and never a restatement of it or of an EXISTING NODE. No "other" or catch-all family: steps that fit none stay directly under the node.
3. Label: the outcome stated as happening, naming its actor or mechanism, in at most 8 words. Put a short name and a colon in front ONLY when the field already uses that exact name for this method family or area ("Trusted monitoring: trusted models flag suspicious actions"). Never invent a short name.
4. In "scope", say in one sentence which steps belong in the family and which do not, so that steps can be assigned to it.
5. The EXISTING NODES are already children of this node (hand-built nodes, and families made in an earlier round). Steps that fit one of them will be assigned to it, so never propose a family that repeats one. Propose new families for the steps that fit none of them, along whatever dimension best groups those steps (it may differ from the existing children's: under a node split by who funds, the rest may group by what is funded); each new family should cover at least 5 of the steps. Propose none only if the steps left over share nothing. If an EXISTING NODE is itself one of the families you would choose, give its number in "existing"; otherwise 0."""
FAMILIES_S = {"type": "object", "additionalProperties": False, "required": ["axis", "families"], "properties": {"axis": {"type": "string"}, "families": {"type": "array", "items": {
    "type": "object", "additionalProperties": False, "required": ["label", "scope", "existing"],
    "properties": {"label": {"type": "string"}, "scope": {"type": "string"}, "existing": {"type": "integer"}}}}}}
ASSIGN = """A node of a map of AI safety work is divided into numbered families, each with its scope. For each numbered step below, give the number of the family it belongs in, or 0 if it fits none (it then stays directly under the node). A step belongs in a family only if it is a case of that family as scoped; do not force it."""
ASSIGN_S = {"type": "object", "additionalProperties": False, "required": ["assign"], "properties": {"assign": {"type": "array", "items": {
    "type": "object", "additionalProperties": False, "required": ["step", "family"], "properties": {"step": {"type": "integer"}, "family": {"type": "integer"}}}}}}
SWEEP = """A node of a map of AI safety work has been divided into numbered child nodes, but some steps were left directly under the node. For each numbered step, give the number of the child it belongs under: the child it is most clearly a case of, or most directly serves. Give 0 only if it fits none of the children at all. A step that is just the node itself in other words, or general to the whole node, gets 0."""
SWEEP_S = {"type": "object", "additionalProperties": False, "required": ["assign"], "properties": {"assign": {"type": "array", "items": {
    "type": "object", "additionalProperties": False, "required": ["step", "family"], "properties": {"step": {"type": "integer"}, "family": {"type": "integer"}}}}}}
GENQ = """A map of AI safety work places each step from an author's theory of change under the specific aim, risk, method or result it serves. Some steps are too general to place: they name no specific aim, risk, method, target or result, and could serve almost any part of AI safety ("Researchers develop better AI evaluations", "Researchers assess AI risk", "Developers implement AI safety techniques", "AI safety research advances", "Risks from AI are reduced", "AI is secure"), or they are AI capability progress rather than safety work ("Developers improve AI", "The lab builds AGI first"). A step that names its aim, method or target is not too general, even if it is short ("Researchers evaluate multi-agent risks", "Users report AI vulnerabilities", "Developers test models for deception"). Is STEP too general to place?"""
GENQ_S = {"type": "object", "additionalProperties": False, "required": ["why", "too_general"], "properties": {
    "why": {"type": "string"}, "too_general": {"type": "boolean"}}}
from place2 import (VAGUE, VAGUE_S, CATCH, CATCH_S, RESTATE, RESTATE_S, SUPGUARD, SUPGUARD_S, SPLIT, SPLIT_S,  # noqa: E402
                    GSTRICT, GSTRICT_S, RISK_RULE, EXAMPLES)
from test_refine_variants import REL2, REL_S, VER, VER_S  # noqa: E402
from place2 import SAME2, SAME2_S  # noqa: E402
from reconnect import RECON, RECON_S  # noqa: E402
from audit_sample import REV, REV_S, VAG, VAG_S  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
csv.field_size_limit(10**9)

ROUTE = """You help build a map of what AI safety work aims at. In the map, an arrow A -> B means A leads to B: A brings B about, or is one specific way of achieving it. Place one step from an author's theory of change under the map's hand-built nodes. You see the step, its author's neighbouring steps, and numbered candidate nodes, each with its route to the top ("-> ...").
1. best: the number of the MOST SPECIFIC candidate the step belongs to: one it leads to directly or is a specific way of achieving, or one it says the same as. Prefer a narrow candidate the step really serves over a broad one its author jumped to (authors often skip steps: "monitors read chain of thought -> AI takeover is avoided" belongs under CoT monitoring, not under Loss of control). 0 if no candidate fits.
2. relation: "same" if the step only restates best (wording, degree or progress words, named companies or models aside: "Existential risk from AI takeover is reduced" is the same as Loss of control), otherwise "under".
3. closeness of the step to best: 1.0 = it directly brings best about or is a specific way of achieving it; 0.6 = one step is missing in between; 0.3 = best is far broader than anything the step does.
4. home: "fits" if best (or a node that could sit beneath it) is where the step belongs; "missing" if the step belongs to an area the map does not have (even the best candidate is far broader and none covers its kind of work or outcome); "out_of_scope" only if the step welcomes human extinction, AI takeover or a permanent dictatorship as good; "threat" if the step only describes a harm or threat happening rather than a change that helps ("Models evade monitors", "A dictator entrenches power"); then give in threatens the number of the candidate whose aim it works against (else 0).
""" + RISK_RULE + """
Supportive nodes (route "-> Support: ...") are inputs many routes need: people, money, compute, model access, time, AI labour, strategy, shared knowledge, evidence, public and decision-maker support. A step that supplies one of these (a fellowship, a grant, a careers programme, a pause, advocacy) belongs there even when its author says what the people or money will work on. A step that is itself specific safety work (researchers build an interpretability tool, a lab adopts a safety framework) belongs with that work."""
ROUTE_X = ROUTE + "\n\n" + EXAMPLES   # with Jason's worked examples (about 3,800 tokens more per call)
ROUTE_S = {"type": "object", "additionalProperties": False, "required": ["best", "relation", "closeness", "home", "threatens"], "properties": {
    "best": {"type": "integer"}, "relation": {"type": "string", "enum": ["same", "under"]}, "closeness": {"type": "number"},
    "home": {"type": "string", "enum": ["fits", "missing", "out_of_scope", "threat"]}, "threatens": {"type": "integer"}}}
PLACE = ROUTE.replace("under the map's hand-built nodes. You see the step, its author's neighbouring steps, and numbered candidate nodes",
                      "in the map. You see the step, its author's neighbouring steps, and numbered candidate nodes (hand-built nodes and other authors' steps)")
DUPS = """Below are steps from different authors' AI safety theories of change that are worded alike. Which of them say the SAME change, so that a map should show them as one node? Ignore wording, degree and progress words ("improves", "more"), word order, and named companies or models when the role is the same. Not the same: a narrower case of the other, a different method for the same end, a different actor when the actor matters, or the opposite. Give each set of duplicates as a list of numbers (two or more); leave out steps that duplicate none."""
DUPS_S = {"type": "object", "additionalProperties": False, "required": ["sets"], "properties": {"sets": {"type": "array", "items": {"type": "array", "items": {"type": "integer"}}}}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", required=True); ap.add_argument("--graphs", default="gpt-6.1-terra-ctx")
    ap.add_argument("--taxonomy", default=os.path.join("data", "tree.json"))
    ap.add_argument("--judge", default="gpt-6.1-terra"); ap.add_argument("--sweep-at", type=int, default=20, help="nodes with more children than this get the leftover sweep"); ap.add_argument("--small-split", action="store_true", help="old SPLIT for nodes of 60 or fewer items (p3w: its 2-4 new groups a round piled up to 20 small groups under one node)"); ap.add_argument("--fam-judge", default="gpt-6.2-sol", help="model that chooses the families of a node with more than 60 items"); ap.add_argument("--term-judge", default="gpt-6.2-sol", help="model for the short-name check (terra kept 7 summaries of 27 on p3q and dropped Instrumental convergence; sol agreed with Claude on 23 of 27)"); ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--cache", default=None); ap.add_argument("--cap", type=int, default=10)
    ap.add_argument("--k", type=int, default=14, help="hand-built candidates by wording"); ap.add_argument("--dup-at", type=float, default=0.80)
    ap.add_argument("--limit-tocs", type=int)
    ap.add_argument("--budget", type=float, default=900, help="stop before the run's API spend passes this many dollars "
                    "(Batch API at half price with --batch; standard calls otherwise, checked before every call)")
    ap.add_argument("--max-batches", type=int, default=3, help="--batch: batch files in flight at once")
    ap.add_argument("--batch", action="store_true", help="send judge calls through the Batch API, stage by stage (half price; for the full run)")
    ap.add_argument("--stop-after", choices=["route"], help="write routes.csv, none_fits.csv and threats.csv after routing and stop "
                    "(to look at the held pool before the rest of the run)")
    ap.add_argument("--no-fixups", action="store_true", help="skip the fix-up stages (merge re-check, link check, vague parents, "
                    "re-connection); runs before 2026-12-13 had none")
    ap.add_argument("--examples", action="store_true", help="give the route judge Jason's worked examples (p3a-p3c did; about 3,800 tokens per call)")
    a = ap.parse_args()
    load_env()
    from openai import OpenAI
    client = OpenAI()
    base = os.path.join(ROOT, "data", "graphs", a.set)
    out = os.path.join(base, "placed3"); os.makedirs(out, exist_ok=True)
    # judge cache: SQLite (a JSON file would run to gigabytes at full scale); a JSON cache from p3a-p3h is imported once
    cp = os.path.join(ROOT, a.cache or os.path.join("data", "cache", f"place3-{a.set}.sqlite"))
    db = sqlite3.connect(cp, check_same_thread=False)
    db.execute("create table if not exists c (k text primary key, v text)")
    if cp.endswith(".sqlite") and os.path.exists(cp[:-7] + ".json") and not db.execute("select 1 from c limit 1").fetchone():
        db.executemany("insert or ignore into c values (?, ?)", ((k, json.dumps(v)) for k, v in json.load(open(cp[:-7] + ".json")).items()))
        db.commit()
    lock = threading.Lock()
    memo = {}
    calls = collections.Counter(); toks = collections.Counter()
    pending = {}                       # --batch: requests waiting for the next batch, by cache key
    class Pending(Exception):
        pass
    def get(key):
        if key in memo:
            return memo[key]
        with lock:
            row = db.execute("select v from c where k = ?", (key,)).fetchone()
        if row:
            memo[key] = json.loads(row[0])
            return memo[key]
        return None
    def put(key, r):
        with lock:
            memo[key] = r
            db.execute("insert or replace into c values (?, ?)", (key, json.dumps(r)))
    def c(inst, user, schema, name, model=None):
        mdl = model or a.judge   # one stage (the short-name check) uses a stronger model; the key keeps the default's form
        key = hashlib.sha1(f"{mdl}\0{inst}\0{user}".encode()).hexdigest()
        r = get(key)
        if r is not None:
            return r
        if a.batch:
            with lock:
                pending[key] = (inst, user, schema, name, mdl)
            raise Pending()
        # standard calls (no --batch): the same spending guard, checked before every call, at standard prices
        # (terra $1 / $5 per million tokens; the few sol calls are counted at terra prices, as the batch guard does)
        if spent() >= a.budget:
            with lock:
                if not stopping[0]:
                    stopping[0] = True
                    db.commit()
                    print(f"stopping: standard calls have spent ${spent():.2f}, past --budget ${a.budget}; the cache keeps "
                          "everything so far, rerun with a higher budget to continue", flush=True)
                    os._exit(0)
            time.sleep(3600)
        for attempt in range(6):                             # patient with rate limits: call() itself tries 5 times
            try:
                r, u_ = call(client, mdl, inst, user, schema, name)
                break
            except RuntimeError:
                if attempt == 5:
                    raise
                time.sleep(60)
        put(key, r)
        with lock:
            calls[name] += 1; toks[name] += u_[0]; toks[name + ":out"] += u_[1]
            toks["std"] += u_[0]; toks["std:out"] += u_[1]; calls["std"] += 1
            if calls["std"] % 2000 == 0:
                print(f"  standard calls {calls['std']}; spent ${spent():.2f}", flush=True)
        return r
    stopping = [False]
    def spent():
        """Dollars this run has spent: Batch API at half price, standard calls at full price."""
        return (toks["batch"] / 1e6 * 0.5 + toks["batch:out"] / 1e6 * 2.5
                + toks["std"] / 1e6 * 1.0 + toks["std:out"] / 1e6 * 5.0)
    def save():
        with lock:
            db.commit()
    def flush():
        """--batch: send the pending requests through the Batch API, wait, and fill the cache."""
        items = list(pending.items()); pending.clear()
        if not items:
            return
        # spending guard: Batch API prices are half of standard (terra $1 / $5 per million tokens); input ~ characters / 4
        est = sum(len(i_) + len(u_) for _, (i_, u_, _, _, _) in items) / 4 / 1e6 * 0.5 + len(items) * 120 / 1e6 * 2.5
        spent_ = toks["batch"] / 1e6 * 0.5 + toks["batch:out"] / 1e6 * 2.5
        if spent_ + est > a.budget:
            save()
            sys.exit(f"stopping: this batch (about ${est:.2f}) would take the run past --budget ${a.budget} (spent ${spent_:.2f}); "
                     "the cache keeps everything so far, rerun with a higher budget to continue")
        print(f"  batch estimate ${est:.2f}; spent so far ${spent_:.2f}", flush=True)
        bdir = os.path.join(ROOT, "data", "cache", "place3-batches"); os.makedirs(bdir, exist_ok=True)
        # chunks under the 200 MB input-file limit (and 40,000 requests); sent in waves of --max-batches, so the
        # queue of enqueued tokens stays small; a whole-batch failure stops the run rather than replaying in silence
        chunks, cur, size = [], [], 0
        for key, (inst, user, schema, name, mdl) in items:
            line = json.dumps({"custom_id": key, "method": "POST", "url": "/v1/responses", "body": {
                "model": mdl, "instructions": inst, "input": user, "reasoning": {"effort": "low"}, "max_output_tokens": 6000,
                "text": {"format": {"type": "json_schema", "name": name, "schema": schema, "strict": True}}}}) + "\n"
            if cur and (size + len(line.encode()) > 150e6 or len(cur) >= 40000):
                chunks.append(cur); cur, size = [], 0
            cur.append(line); size += len(line.encode())
        if cur:
            chunks.append(cur)
        print(f"  batch: {len(items)} requests in {len(chunks)} files, up to {a.max_batches} in flight", flush=True)
        todo, left, retries = list(range(len(chunks))), {}, collections.Counter()
        def submit(k):
            path = os.path.join(bdir, f"{a.set}-{int(time.time())}-{k}.jsonl")
            with open(path, "w") as f:
                f.writelines(chunks[k])
            up = client.files.create(file=open(path, "rb"), purpose="batch"); os.remove(path)
            left[client.batches.create(input_file_id=up.id, endpoint="/v1/responses", completion_window="24h").id] = k
        while todo or left:
            while todo and len(left) < a.max_batches:
                submit(todo.pop(0))
            time.sleep(60)
            for bid in list(left):
                b = client.batches.retrieve(bid)
                if b.status not in ("completed", "expired", "cancelled", "failed"):
                    continue
                k = left.pop(bid)
                if b.status == "failed":
                    msg = "; ".join(f"{e.code}: {e.message}" for e in (b.errors.data if b.errors else []))[:300]
                    retries[k] += 1
                    if "limit" in msg.lower() and "larger than" not in msg and retries[k] <= 30:
                        print(f"  batch file {k} refused ({msg}); waiting to resend", flush=True)
                        todo.append(k); time.sleep(240); continue
                    save(); sys.exit(f"stopping: batch {bid} failed as a whole: {msg}")
                for fid in (b.output_file_id, b.error_file_id):
                    if not fid:
                        continue
                    for line in client.files.content(fid).text.splitlines():
                        r = json.loads(line); body = ((r.get("response") or {}).get("body") or {})
                        try:
                            txt = next(cc["text"] for o in body["output"] if o["type"] == "message" for cc in o["content"] if cc["type"] == "output_text")
                            put(r["custom_id"], json.loads(txt))
                            u_ = body.get("usage") or {}
                            with lock:
                                calls["batch"] += 1; toks["batch"] += u_.get("input_tokens", 0); toks["batch:out"] += u_.get("output_tokens", 0)
                        except Exception:  # noqa: BLE001  (left out of the cache: the replay asks again)
                            pass
                print(f"  batch file {k} done ({b.request_counts.completed} ok, {b.request_counts.failed} failed); "
                      f"spent ${toks['batch'] / 1e6 * 0.5 + toks['batch:out'] / 1e6 * 2.5:.2f}", flush=True)
                save()
        save()
    def pmap(f, xs):
        """Run f over xs in threads. With --batch, a call missing from the cache stops that item; the missing calls go out
        as one batch, and the stage is replayed until no item is missing anything (stages are pure given the cache)."""
        def safe(x):
            try:
                return f(x)
            except Pending:
                return Pending
        for rnd in range(30):
            with ThreadPoolExecutor(a.workers) as ex:
                res = list(ex.map(safe, xs))
            if not any(r is Pending for r in res):
                save()
                memo.clear(); gc.collect()   # the cache is on disk; holding every answer in memory killed the full run (16 GB)
                print(f"  memory: peak {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6:.1f} GB; "
                      f"spent ${spent():.2f} so far", flush=True)
                return res
            n_wait = sum(1 for r in res if r is Pending)
            print(f"  replay {rnd + 1}: {n_wait} items wait for {len(pending)} judge calls", flush=True)
            before = calls["batch"]
            flush()
            if calls["batch"] == before:
                save(); sys.exit("stopping: a batch round filled none of the missing judge calls")
        raise RuntimeError("stage did not settle after 30 batch rounds")

    # --- taxonomy (frozen) ----------------------------------------------------------------------------------
    t = json.load(open(os.path.join(ROOT, a.taxonomy)))["tree"]
    TX, refs = {}, []
    def walk(n, p, d):
        if "ref" in n:
            refs.append((n["ref"], p)); return
        TX[n["id"]] = {"label": n["label"], "note": n.get("note", ""), "parent": p, "depth": d, "direct_ok": bool(n.get("direct_ok"))}
        for ch in n.get("children", []):
            walk(ch, n["id"], d + 1)
    walk(t, None, 0)
    root = t["id"]
    xr = next(k for k, v in TX.items() if v["label"].startswith("X-risk:"))
    sup = next(k for k, v in TX.items() if v["label"].startswith("Support:"))
    NOTOP = {root, xr}
    txkids = collections.defaultdict(list)
    for k, v in TX.items():
        if v["parent"]:
            txkids[v["parent"]].append(k)
    def txpath(x):
        o = []
        while x:
            o.append(x); x = TX[x]["parent"]
        return o
    def in_sup(x):
        return x in TX and sup in txpath(x)
    def guarded(x):   # Support nodes closed to direct steps; nodes marked direct_ok (Governance, Agent foundations; v1.20) and
        # their children are open: they hold specific work (regulation, theory), and the held pool of the full set had
        # about 1,000 direct regulation steps with no home because the guard kept them out of Governance
        return in_sup(x) and not any(TX[y]["direct_ok"] for y in txpath(x))
    def branch(x):   # the hand-built ancestor two below the root (Loss of control, Misuse, a Support area...)
        p = txpath(x)
        return p[-3] if len(p) >= 3 else p[0]
    ALIAS, _st = {}, [json.load(open(os.path.join(ROOT, a.taxonomy)))["tree"]]
    while _st:                                  # other names, from tree.json
        _n = _st.pop(); _st += _n.get("children", [])
        if _n.get("also_called"):
            ALIAS[_n["id"]] = _n["also_called"]

    # --- pool ---------------------------------------------------------------------------------------------
    gdir = os.path.join(base, a.graphs)
    files = sorted(f for f in os.listdir(gdir) if f.endswith(".json"))[: a.limit_tocs]
    tocs = {r["toc_id"]: r for r in csv.DictReader(open(os.path.join(ROOT, "data", "release", "tocs.csv")))}
    S, nxt, against = {}, collections.defaultdict(set), []
    for f in files:
        g = json.load(open(os.path.join(gdir, f)))
        for n in g.get("nodes", []):
            S[f"{g['toc_id']}#{n['id']}"] = {"label": n["label"].strip(), "type": n["type"], "quote": n.get("quote", ""),
                                             "toc": g["toc_id"], "role": n.get("role")}
        for e in g.get("edges", []):
            x, y = f"{g['toc_id']}#{e['from']}", f"{g['toc_id']}#{e['to']}"
            if x in S and y in S and x != y:
                (nxt[x].add(y) if e["relation"] == "leads_to" else against.append((x, y)))
    canon, first = {}, {}
    for s in sorted(S):
        canon[s] = first.setdefault(re.sub(r"\W+", " ", S[s]["label"].lower()).strip(), s)
    members = collections.defaultdict(list)
    for s, k in canon.items():
        members[k].append(s)
    N = collections.defaultdict(set); P = collections.defaultdict(set)
    for x, ys in nxt.items():
        for y in ys:
            if canon[x] != canon[y]:
                N[canon[x]].add(canon[y]); P[canon[y]].add(canon[x])
    against_only = {canon[x] for x, _ in against} - set(N) - set(P)
    pool = sorted(set(members) - against_only)
    label = {k: v["label"] for k, v in TX.items()}
    label.update({s: S[s]["label"] for s in members})
    role = {s: next((S[m]["role"] for m in members[s] if S[m]["role"]), None) for s in members}
    print(f"{len(files)} ToCs, {len(S)} steps, {len(members)} after joining identical wording", flush=True)
    def batches(xs, n=25):
        return [xs[i:i + n] for i in range(0, len(xs), n)]
    vague = set()
    for b, idx in zip(batches(pool), pmap(lambda b: c(VAGUE, "\n".join(f"{i + 1}. {label[s]}" for i, s in enumerate(b)), VAGUE_S, "vague")["vague"], batches(pool))):
        vague |= {b[i - 1] for i in idx if 1 <= i <= len(b)}
    pool = [s for s in pool if s not in vague]
    merged = {}          # step -> node it is the same as
    why_merge = {}
    tops = {"root": root, "xrisk": xr}
    for key, pre in (("loss_of_control", "Loss of control:"), ("misuse", "Misuse:"), ("power", "Concentration of power:"), ("flourishing", "Flourishing:"),
                     ("control", "Control:"), ("alignment", "Alignment:"), ("research", "Time and labour:")):
        hit = next((k for k, v in TX.items() if v["label"].startswith(pre)), None)
        if hit:
            tops[key] = hit
    for b, items in zip(batches(pool), pmap(lambda b: c(CATCH, "\n".join(f"{i + 1}. {label[s]}" for i, s in enumerate(b)), CATCH_S, "catch")["items"], batches(pool))):
        for it in items:
            if 1 <= it["n"] <= len(b) and it["goal"] in tops:
                merged[b[it["n"] - 1]] = tops[it["goal"]]; why_merge[b[it["n"] - 1]] = "catch-all goal"
    pool = [s for s in pool if s not in merged]
    save()
    print(f"vague {len(vague)}; catch-all goals {len(merged)}; {len(pool)} to route", flush=True)

    # --- embeddings --------------------------------------------------------------------------------------------
    txids = [k for k in TX if k not in NOTOP]
    TXV = np.array(embed([label[k] + ". " + TX[k]["note"][:200] + (" Also called: " + "; ".join(ALIAS[k]) if k in ALIAS else "") for k in txids]))
    SVM = np.asarray(embed([label[s] for s in pool]), dtype=np.float32)   # float32: 400,000 steps fit in memory
    SV = dict(zip(pool, SVM))                                # rows of SVM (views, not copies)
    SVROW = {s_: i_ for i_, s_ in enumerate(pool)}
    nexts_lab = sorted({label[y] for s in pool for y in N[s]})
    NV = dict(zip(nexts_lab, embed(nexts_lab))) if nexts_lab else {}

    # --- 2. route ---------------------------------------------------------------------------------------------
    def ctx(s):
        q = next((S[m]["quote"] for m in members[s] if S[m]["quote"]), "")
        ins = "; ".join(label[x] for x in sorted(P[s])[:3]); outs = "; ".join(label[y] for y in sorted(N[s])[:3])   # sorted: set order varies by run
        return (f"STEP: {label[s]}\nAuthor's words: {q[:240]}" + (f"\nAuthor's steps leading to it: {ins}" if ins else "") +
                (f"\nAuthor's steps it leads to: {outs}" if outs else "\nIt is the end of its author's route."))
    def show(x):
        return f"{label[x]}  [-> {' -> '.join(label[p][:40] for p in txpath(x)[1:4]) or '(top)'}]"
    def candidates(s):
        sims = TXV @ SV[s]
        cand = [txids[i] for i in np.argsort(-sims)[: a.k]]
        for y in sorted(N[s])[:3]:
            v = NV.get(label[y])
            if v is not None:
                cand += [txids[i] for i in np.argsort(-(TXV @ v))[:5]]
        cand += [p for x in list(cand) for p in txpath(x)[1:3]]
        cand += [k for k in txkids[xr]]                       # the risk branches are always offered
        cand = [x for x in dict.fromkeys(cand) if x not in NOTOP]
        if role[s] == "enabling":   # enabling steps see the Support areas too
            cand += [k for k in txkids[sup]]
            cand = list(dict.fromkeys(cand))
        return cand[:30]
    def rel_walk(s, y, allowed):
        """Walk down from y through the allowed children with the relation test; returns the deepest fit."""
        for _ in range(6):
            ch = [k for k in allowed(y) if k != s]
            if not ch:
                return y
            u = (ctx(s) + f"\n\nTARGET: {show(y) if y in TX else label[y]}\nCHILDREN:\n" + "\n".join(f"{i + 1}. {label[k]}" for i, k in enumerate(ch)))
            r = c(REL2, u, REL_S, "rel")
            if r["relation"] not in ("leads_to", "way_of") or not 1 <= r["child"] <= len(ch):
                return y
            y = ch[r["child"] - 1]
        return y
    route, held, threat_of, routelog = {}, {}, {}, []
    def do_route(s):
        cand = candidates(s)
        u = ctx(s) + "\n\nCANDIDATES:\n" + "\n".join(f"{i + 1}. {show(x)}" for i, x in enumerate(cand))
        r = c(ROUTE_X if a.examples else ROUTE, u, ROUTE_S, "route")
        best_ = cand[r["best"] - 1] if 1 <= r["best"] <= len(cand) else None
        # a step that is not tagged enabling joins Support only if the Support guard calls it an input (p3h asked the guard
        # for every step with a Support candidate: 2,213 calls for 4,237 steps); otherwise it is routed again without Support
        if best_ and guarded(best_) and role[s] != "enabling" and not c(SUPGUARD, f"STEP: {label[s]}", SUPGUARD_S, "supguard")["support"]:
            cand = [x for x in cand if not guarded(x)]
            u = ctx(s) + "\n\nCANDIDATES:\n" + "\n".join(f"{i + 1}. {show(x)}" for i, x in enumerate(cand))
            r = c(ROUTE_X if a.examples else ROUTE, u, ROUTE_S, "route")
            best_ = cand[r["best"] - 1] if 1 <= r["best"] <= len(cand) else None
        if r["home"] == "threat":
            k = r["threatens"]
            return s, "threat", cand[k - 1] if 1 <= k <= len(cand) else best_, r
        if r["home"] in ("missing", "out_of_scope") and (best_ is None or r["closeness"] < 0.6):
            return s, r["home"], best_, r
        if best_ is None:
            return s, "missing", None, r
        if r["relation"] == "same":
            return s, "same", best_, r
        sup_side = in_sup(best_)
        y = rel_walk(s, best_, lambda z: [k for k in txkids[z] if in_sup(k) == sup_side])
        if y in NOTOP:
            return s, "general", y, r
        if not N[s]:   # route ends: do they only restate their node? (rule A, one vote; p3a also checked route starts: 3,094 calls, few hits)
            for z in [y] + [p for p in txpath(y)[1:3] if p not in NOTOP]:
                if c(RESTATE, f"STEP: {label[s]}\n\nNODE: {label[z]}" + (f"  (also called: {'; '.join(ALIAS[z])})" if z in ALIAS else ""), RESTATE_S, "restate")["restates"]:
                    return s, "same", z, r
        return s, "under", y, r
    for s, kind, y, r in pmap(do_route, pool):
        routelog.append({"step": s, "label": label[s], "kind": kind, "node": label.get(y, "") if y else "", "closeness": r["closeness"],
                         "judge_best": r["best"], "role": role[s] or ""})
        if kind == "under":
            route[s] = y
        elif kind == "same":
            merged[s] = y; why_merge[s] = "restates a hand-built node"
        elif kind == "threat":
            threat_of[s] = y
        else:
            held[s] = (kind, y)
    save()
    print(f"routed {len(route)}; restating a hand-built node {sum(1 for v in why_merge.values() if v.startswith('restates'))}; "
          f"threats {len(threat_of)}; held {collections.Counter(k for k, _ in held.values())}", flush=True)
    if a.stop_after == "route":
        def w0(name, rows, cols):
            with open(os.path.join(out, name), "w", newline="") as f:
                ww = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore"); ww.writeheader(); ww.writerows(rows)
        w0("routes.csv", routelog, ["step", "label", "kind", "node", "closeness", "judge_best", "role"])
        w0("none_fits.csv", [{"step": s, "label": label[s], "home": k, "best_candidate": label.get(y, "") if y else "",
                              "leads_to": "; ".join(label[z] for z in N[s]), "toc": S[members[s][0]]["toc"]} for s, (k, y) in held.items()],
           ["step", "label", "home", "best_candidate", "leads_to", "toc"])
        w0("threats.csv", [{"step": s, "label": label[s], "threatens": label.get(y, "") if y else ""} for s, y in threat_of.items()], ["step", "label", "threatens"])
        print("stopped after routing (--stop-after route)", flush=True)
        return

    # --- 3. merge duplicates across authors ----------------------------------------------------------------------
    ids = sorted(route)
    pos = {s_: i for i, s_ in enumerate(ids)}
    clusters = []
    # duplicates are searched within each top branch, in chunks (a full similarity matrix of 400,000 steps will not fit)
    blocks = collections.defaultdict(list)
    for s_ in ids:
        blocks[branch(route[s_])].append(s_)
    for bids in blocks.values():
        E = np.stack([SV[s_] for s_ in bids]).astype(np.float32)
        uf = list(range(len(bids)))
        def find(i):
            while uf[i] != i:
                uf[i] = uf[uf[i]]; i = uf[i]
            return i
        print(f"  merge search: branch block of {len(bids)} steps; memory peak {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6:.1f} GB", flush=True)
        for lo in range(0, len(bids), 1000):
            sim = E[lo:lo + 1000] @ E.T
            for i, j in zip(*np.where(sim >= a.dup_at)):
                if lo + i < j:
                    uf[find(lo + i)] = find(j)
        comps = collections.defaultdict(list)
        for i in range(len(bids)):
            comps[find(i)].append(i)
        for cl in comps.values():
            if len(cl) < 2:
                continue
            if len(cl) > 15:   # too wide: each member with its closest 14
                # in row chunks (the full set has components of 9,000+ steps at 0.80; one product per member was slow)
                Ec = E[cl]
                for lo2 in range(0, len(cl), 512):
                    sims2 = Ec[lo2:lo2 + 512] @ Ec.T
                    for r2, row2 in enumerate(sims2):
                        top2 = np.argpartition(-row2, 15)[:15]
                        near = [cl[j] for j in top2[np.argsort(-row2[top2], kind="stable")]]
                        clusters.append([pos[bids[j]] for j in near])
            else:
                clusters.append([pos[bids[j]] for j in cl])
    if clusters:
        def dups(cl):
            u = "\n".join(f"{n + 1}. {label[ids[i]]}" for n, i in enumerate(cl))
            return cl, c(DUPS, u, DUPS_S, "dups")["sets"]
        for cl, sets in pmap(dups, clusters):
            for st in sets:
                grp = [ids[cl[n - 1]] for n in st if 1 <= n <= len(cl)]
                grp = [x for x in dict.fromkeys(grp) if x not in merged]
                if len(grp) < 2:
                    continue
                keep = max(grp, key=lambda x: (len(members[x]) + len(N[x]) + len(P[x]), -len(label[x])))
                for x in grp:
                    if x != keep:
                        merged[x] = keep; why_merge[x] = "same step, another author"
    fixlog = []   # every fix-up decision, written to fixups.csv
    reconnected = set()   # steps re-connection moved
    if not a.no_fixups:
        # --- 3b. fix-up: re-check weak merges (audit on p3h: about 5 of the 15 least alike of 45 merges were wrong) --------
        weak = sorted(x for x, y in merged.items() if why_merge.get(x, "").startswith("same step") and y in SV and float(SV[x] @ SV[y]) < 0.65)
        def two_way(x):
            y = merged[x]
            return x, [c(SAME2, f"STEP: {label[u]}\n\nNODE: {label[v]}", SAME2_S, "same2")["relation"] for u, v in ((x, y), (y, x))]
        for x, rels in pmap(two_way, weak):
            if rels != ["same", "same"]:
                fixlog.append({"stage": "merge re-check", "step": x, "label": label[x], "from": label[merged[x]], "to": "(own node)", "note": "/".join(rels)})
                del merged[x]; why_merge.pop(x, None)
        print(f"fix-up, merge re-check: {sum(1 for f in fixlog if f['stage'] == 'merge re-check')} of {len(weak)} weak merges undone", flush=True)
    def resolve(x):
        seen = set()
        while x in merged and x not in seen:
            seen.add(x); x = merged[x]
        return x
    placed = [s for s in route if resolve(s) == s]
    save()
    print(f"merged across authors {sum(1 for v in why_merge.values() if v.startswith('same step'))}; {len(placed)} steps in the map", flush=True)

    # --- 4. links ----------------------------------------------------------------------------------------------
    inmap = set(TX) | set(placed)
    merged_into_ = collections.defaultdict(list)   # node -> steps merged into it (a reverse index; a scan per step is too slow at full scale)
    for x_ in merged:
        merged_into_[resolve(x_)].append(x_)
    links = collections.defaultdict(set)    # step -> refined targets
    for s in placed:
        for m in [s] + [x for x in merged_into_[s] if x in N]:
            for y in sorted(N[m]):
                ty = resolve(y)
                if ty == s or ty not in inmap:
                    continue
                if ty in TX and ty in txpath(route[s]):      # a skip to a broader hand-built node: the route node is more specific
                    ty = route[s]
                links[s].add(ty)
        if not links[s]:
            links[s].add(route[s])
    parent = {k: v["parent"] for k, v in TX.items()}
    def anc(x):
        o, seen = [], {x}
        while parent.get(x) and parent[x] not in seen:
            x = parent[x]; o.append(x); seen.add(x)
        return o
    def loops(x):   # does following primary parents from x come back to x?
        y, seen = x, set()
        while parent.get(y) and y not in seen:
            seen.add(y); y = parent[y]
            if y == x:
                return True
        return False
    def hb(x):   # the hand-built node a node hangs from: itself, or a step's route node
        return x if x in TX else route.get(x)
    for s in sorted(placed):   # primary parent: an author's next step in the same branch (most voiced first), else the route node.
        # p3b: next steps in another branch (a grant leading to the research it pays for) pulled 237 steps across branches;
        # those links stay as links (support links out of Support)
        cands = sorted((y for y in links[s] if y not in TX and hb(y) and branch(hb(y)) == branch(route[s])),
                       key=lambda y: (-len(members.get(y, [])), label[y])) + [route[s]]
        parent[s] = next(y for y in cands if y in TX or (s not in anc(y) and y != s))
    # cycles through primary parents (A under B under A) fall back to the route node
    for s in sorted(placed):
        if loops(s):
            parent[s] = route[s]
    print(f"links {sum(len(v) for v in links.values())}; steps under another step {sum(1 for s in placed if parent[s] not in TX)}", flush=True)

    # --- fix-ups shared by several points of the run ---------------------------------------------------------------
    def tx_of(x):   # the hand-built node a node hangs from
        return x if x in TX else (route.get(x) or next((p for p in anc(x) if p in TX), None))
    def is_st(x):   # a placed step (grouping can give a group node a route, so groups are excluded by name)
        return x in route and x not in TX and not str(x).startswith("grp") and resolve(x) == x
    def show_m(x):
        return f"{label[x]}  [-> {' -> '.join(label[p][:40] for p in anc(x)[:3]) or '(top)'}]"
    def kids_now():
        k_ = collections.defaultdict(list)
        for c_, p_ in parent.items():
            if p_ and resolve(c_) == c_:
                k_[p_].append(c_)
        return k_
    def link_check(stage):
        """A step under another step must lead to it (audit on p3h: about half of the doubtful ones were alternatives or ran
        the wrong way, all from the authors' own links). Otherwise the step hangs under its route node; the author's link
        stays a link."""
        # steps re-connection placed are left alone: that judge already chose the link, and this one rejects way-of links
        # (p3k: it undid 30 re-connection moves, about 8 of 10 of them wrongly, "Protesters march for a global AI treaty"
        # under "Advocates campaign for an international AI training pause treaty")
        todo_ = sorted(s_ for s_ in placed if is_st(s_) and is_st(parent.get(s_)) and s_ not in reconnected)
        def chk(s_):
            p_ = parent[s_]; ab = int(hashlib.sha1(s_.encode()).hexdigest(), 16) % 2
            A, B = (s_, p_) if ab else (p_, s_)
            r_ = c(REV, f"A: {label[A]}\nB: {label[B]}", REV_S, "rev")
            return s_, r_["direction"] in ("both", "a_to_b" if A == s_ else "b_to_a"), r_["direction"]
        n_ = 0
        for s_, ok, d_ in pmap(chk, todo_):
            if not ok and parent[s_] != route[s_]:
                fixlog.append({"stage": stage, "step": s_, "label": label[s_], "from": label[parent[s_]], "to": label[route[s_]], "note": d_})
                parent[s_] = route[s_]; n_ += 1
        print(f"fix-up, {stage}: {n_} of {len(todo_)} steps under steps moved to their route node", flush=True)
    def vague_parents(stage):
        """A step with steps under it that is vague, or only restates its hand-built node (audit on p3h: 7 of 120)."""
        kk = kids_now()
        todo_ = sorted(s_ for s_ in placed if is_st(s_) and any(is_st(k) for k in kk[s_]))
        def chk(s_):
            return s_, c(VAG, f"STEP: {label[s_]}\nHand-written node above it: {label[route[s_]]}\nSteps under it: " +
                         "; ".join(label[k] for k in sorted(kk[s_])[:4]), VAG_S, "vag")["verdict"]
        n_ = 0
        for s_, v_ in pmap(chk, todo_):
            if v_ == "useful":
                continue
            for k in kk[s_]:
                if is_st(k):
                    parent[k] = route[k]
            if v_ == "restates_ancestor":
                merged[s_] = route[s_]; why_merge[s_] = "restates a hand-built node (fix-up)"
            fixlog.append({"stage": stage, "step": s_, "label": label[s_], "from": label[parent[s_]], "to": label[route[s_]], "note": v_}); n_ += 1
        placed[:] = [x for x in placed if resolve(x) == x]
        print(f"fix-up, {stage}: {n_} of {len(todo_)} steps with children were vague or restated their node", flush=True)
    def reconnect(stage, rounds=2):
        """Move a step that hangs under a hand-built or group node beneath a more specific step or group (reconnect.py,
        trial-lessons "Re-connection"): flag crowded, look-alike-sibling, neighbour-disagreeing and misplaced-Support steps,
        one rel2 judge call, guards against loops, long chains, moves across top branches and direct work into Support."""
        ps = sorted(x for x in placed if is_st(x))
        if not ps:
            return
        toc_ = {x: {S[m_]["toc"] for m_ in members[x]} for x in ps}
        # nearest neighbours, kept compact (2026-12-18: the full run was killed for memory here, after grouping, when this
        # table was millions of Python tuples): per step a small int32 array of neighbour positions and a float16 array of
        # similarities; the stacked matrix is freed as soon as the table is built
        gc.collect()
        # no stacked copy of the step vectors (1.3 GB at full scale): 256 rows at a time against the shared matrix
        ps_rows = np.array([SVROW[x] for x in ps], dtype=np.int64)
        near_ix, near_sm = {}, {}
        for lo in range(0, len(ps), 256):
            sims = (SVM[ps_rows[lo:lo + 256]] @ SVM.T)[:, ps_rows]
            for r_, row in enumerate(sims):
                x = ps[lo + r_]; top = np.argpartition(-row, min(40, len(row) - 1))[:40]
                keep = [j for j in sorted(top, key=lambda j: -row[j]) if ps[j] != x and not (toc_[ps[j]] & toc_[x]) and row[j] >= 0.55][:20]
                near_ix[x] = np.asarray(keep, dtype=np.int32); near_sm[x] = row[keep].astype(np.float16)
            del sims
        gc.collect()
        class _Near(dict):
            def __missing__(self, x):
                return [(ps[j], float(v)) for j, v in zip(near_ix[x], near_sm[x])]
        near_ = _Near()
        def chain(x):
            n_ = 0
            while x and is_st(x):
                n_ += 1; x = parent.get(x)
            return n_
        def below(x, kk):
            return max([1 + below(y, kk) for y in kk[x] if is_st(y)] or [0])
        def sub(x, kk):
            o, st_ = set(), [x]
            while st_:
                y = st_.pop()
                if y not in o:
                    o.add(y); st_ += kk[y]
            return o
        def ctx_m(x):
            q = next((S[m_]["quote"] for m_ in members[x] if S[m_]["quote"]), "")
            outs = "; ".join(label[y] for y in sorted(links[x])[:3] if y in label and y != parent.get(x))
            return f"STEP: {label[x]}\nAuthor's words: {q[:240]}" + (f"\nAuthor's steps it leads to: {outs}" if outs else "")
        moved_ = set()
        for rnd_ in range(rounds):
            kk = kids_now(); flags = {}
            for x in ps:
                p_ = parent.get(x)
                if x in moved_ or not p_ or is_st(p_):
                    continue
                f_ = []
                if len(kk[p_]) > a.cap:
                    f_.append("crowd")
                if any(y != x and y in toc_ and not (toc_[y] & toc_[x]) and float(SV[y] @ SV[x]) >= 0.70 for y in kk[p_]):
                    f_.append("sibling")
                cnt = collections.Counter(parent.get(y) for y, sm in near_[x][:5] if sm >= 0.6 and parent.get(y) not in (None, p_) and parent.get(y) not in anc(p_))
                if cnt and cnt.most_common(1)[0][1] >= 3:
                    f_.append("neighbours")
                if role.get(x) == "direct" and tx_of(p_) and guarded(tx_of(p_)):
                    f_.append("support")
                if f_:
                    flags[x] = f_
            def cands(x):
                p_ = parent[x]; bad = sub(x, kk) | {p_} | set(anc(p_))
                o = []
                for y, _ in near_[x]:
                    for z in (y, parent.get(y)):
                        if z and z not in bad and z not in o and z not in NOTOP and (is_st(z) or z in groups or z in TX):
                            o.append(z)
                for y in kk[p_]:
                    if y != x and y in toc_ and y not in o and y not in bad and float(SV[y] @ SV[x]) >= 0.70:
                        o.append(y)
                return o[:10]
            todo_ = [(x, cands(x)) for x in sorted(flags)]
            todo_ = [(x, cs) for x, cs in todo_ if cs]
            def judge(item):
                x, cs = item
                u = ctx_m(x) + f"\n\nPARENT: {show_m(parent[x])}\nCANDIDATES:\n" + "\n".join(f"{i + 1}. {show_m(z)}" for i, z in enumerate(cs))
                r_ = c(RECON, u, RECON_S, "recon")
                if r_["relation"] not in ("leads_to", "way_of") or not r_["more_specific"] or not 1 <= r_["candidate"] <= len(cs):
                    return x, None, ""
                t_ = cs[r_["candidate"] - 1]; tt = tx_of(t_)
                if tt is None or (role.get(x) == "direct" and guarded(tt) and not guarded(tx_of(parent[x]))):
                    return x, None, "direct step into Support"
                if branch(tt) != branch(tx_of(parent[x])):
                    if not c(VER, f"STEP: {label[x]}\nTARGET: {label[parent[x]]}\nCHILD: {label[t_]}", VER_S, "ver")["accept"]:
                        return x, None, "cross-branch move rejected"
                return x, t_, r_["relation"]
            n_ = 0
            for x, t_, note in pmap(judge, todo_):
                if not t_:
                    continue
                if t_ in sub(x, kk) or chain(t_) + 1 + below(x, kk) > 3:   # kk is kept up to date move by move (a rebuild per
                    continue                                                  # move is too slow at 300,000 steps)
                fixlog.append({"stage": stage, "step": x, "label": label[x], "from": label[parent[x]], "to": label[t_], "note": f"{' '.join(flags[x])}; {note}"})
                if x in kk[parent[x]]:
                    kk[parent[x]].remove(x)
                kk[t_].append(x)
                parent[x] = t_; moved_.add(x); reconnected.add(x); n_ += 1
                if t_ in TX:
                    route[x] = t_
            print(f"fix-up, {stage} round {rnd_ + 1}: flagged {len(flags)}, judged {len(todo_)}, moved {n_}", flush=True)
            if not n_:
                break
    if not a.no_fixups:
        link_check("link check")
        vague_parents("vague parents")

    # --- 4b. place held steps again, against the whole map (hand-built nodes, steps) ---------------------------------
    again = [s for s, (k, _) in held.items() if k in ("missing", "general")]
    # too-general screen (Jason, 2026-12-15): a held step that names no specific aim, method or target, or is capability
    # progress, stays out of the map ("too_general" in none_fits.csv) instead of being placed again
    def gen_(s):
        return s, c(GENQ, ctx(s), GENQ_S, "general")
    tg = {s for s, r in pmap(gen_, again) if r["too_general"]}
    for s in tg:
        held[s] = ("too_general", held[s][1])
    print(f"too-general screen: {len(tg)} of {len(again)} held steps stay out of the map", flush=True)
    again = [s for s in again if s not in tg]
    mids = sorted(set(placed) | set(txids))
    txpos = {k: i for i, k in enumerate(txids)}
    MV = np.stack([SV[x] if x in SV else TXV[txpos[x]] for x in mids]).astype(np.float32)
    near16 = {}
    for lo in range(0, len(again), 200):   # nearest map nodes for every held step, in chunks
        part = again[lo:lo + 200]
        sims = np.stack([SV[s_] for s_ in part]).astype(np.float32) @ MV.T
        for s_, row in zip(part, sims):
            near16[s_] = [mids[i] for i in np.argpartition(-row, 16)[:16][np.argsort(-row[np.argpartition(-row, 16)[:16]])]]
    def replace_(s):
        cand = near16[s]
        cand = [x for x in dict.fromkeys(cand + [parent[x] for x in cand if parent.get(x)]) if x not in NOTOP and x != s][:24]
        def where(x):
            up = anc(x)[:3]
            return f"{label[x]}  [-> {' -> '.join(label[p][:40] for p in up) or '(top)'}]"
        u = ctx(s) + "\n\nCANDIDATES:\n" + "\n".join(f"{i + 1}. {where(x)}" for i, x in enumerate(cand))
        r = c(PLACE, u, ROUTE_S, "place")
        y = cand[r["best"] - 1] if 1 <= r["best"] <= len(cand) else None
        return s, r, y
    back = 0
    for s, r, y in pmap(replace_, again):
        if y is None or r["home"] != "fits" or r["closeness"] < 0.6:
            continue
        hb = y if y in TX else next((p for p in anc(y) if p in TX), None)
        if hb is None or (guarded(hb) and role[s] == "direct"):
            continue
        del held[s]; back += 1
        if r["relation"] == "same" and y not in TX:
            merged[s] = y; why_merge[s] = "same step, another author (placed again)"
        elif r["relation"] == "same":
            merged[s] = y; why_merge[s] = "restates a hand-built node (placed again)"
        else:
            route[s] = hb; placed.append(s); parent[s] = y; links[s].add(y)
    save()
    print(f"held steps placed again against the whole map: {back} of {len(again)}", flush=True)
    if not a.no_fixups:
        # merges made by placing again are often weak (audit on p3h: the least alike of them were wrong about a third of
        # the time); re-check them both ways, and an undone one hangs beside the step it was merged into
        weak = sorted(x for x, y in merged.items() if why_merge.get(x, "").startswith("same step, another author (placed")
                      and x in SV and y in SV and float(SV[x] @ SV[y]) < 0.65)
        def two_way2(x):
            y = merged[x]
            return x, [c(SAME2, f"STEP: {label[u]}\n\nNODE: {label[v]}", SAME2_S, "same2")["relation"] for u, v in ((x, y), (y, x))]
        n_un = 0
        for x, rels in pmap(two_way2, weak):
            if rels != ["same", "same"]:
                y = merged.pop(x); why_merge.pop(x, None); t_ = tx_of(y)
                route[x] = t_; parent[x] = parent.get(y) if parent.get(y) and not is_st(parent.get(y)) else t_
                placed.append(x); links[x].add(y); n_un += 1
                fixlog.append({"stage": "merge re-check after placing again", "step": x, "label": label[x], "from": label[y], "to": label[parent[x]], "note": "/".join(rels)})
        print(f"fix-up, merge re-check after placing again: {n_un} of {len(weak)} weak merges undone", flush=True)
        groups = {}
        reconnect("re-connection before groups")

    # --- 5. groups ---------------------------------------------------------------------------------------------
    kids = collections.defaultdict(list)
    for x, p in parent.items():
        if p:
            kids[p].append(x)
    groups, glog = {}, []
    GV = {}
    def vec_of(k):
        if k in SV:
            return SV[k]
        if k not in GV:
            GV[k] = np.array(embed([label[k]]))[0]
        return GV[k]
    def kmeans(X, k, seed=1):
        rs = np.random.RandomState(seed); C = X[rs.choice(len(X), k, replace=False)]
        for _ in range(12):
            lab_ = np.argmax(X @ C.T, axis=1)
            C = np.stack([X[lab_ == j].mean(0) if (lab_ == j).any() else C[j] for j in range(k)])
            C /= np.maximum(np.linalg.norm(C, axis=1, keepdims=True), 1e-9)
        return np.argmax(X @ C.T, axis=1)
    def try_split(x):
        st = [k for k in kids[x] if k not in TX and k not in groups]
        if len(st) > a.cap:
            ex = [k for k in kids[x] if k in TX or k in groups]   # p3d: later rounds made new groups beside old ones (12 under Monitoring)
        elif len([k for k in kids[x] if k not in TX]) > a.cap:   # p3f: 17 groups under Black-box monitoring: group the groups
            st = [k for k in kids[x] if k not in TX]; ex = [k for k in kids[x] if k in TX]
        else:
            return x, []
        if len(st) > 60 or not a.small_split:
            # whole-node families (pre-launch test, 2026-12-15): splitting a wide node in chunks of 45 gave each chunk its own
            # axis and families (Evaluations at full scale: 400 groups, 391 after joining). Instead one call by --fam-judge
            # chooses one axis and 3-10 families from a sample across all items, and every item is assigned in chunks of 40.
            X_ = np.stack([vec_of(k) for k in st]); kk_ = min(40, max(2, len(st) // 15))
            lab_ = kmeans(X_, kk_)
            cents = {j: X_[lab_ == j].mean(0) for j in set(lab_)}
            sample = []
            for j in sorted(cents):
                mem_ = sorted((i for i in range(len(st)) if lab_[i] == j), key=lambda i: -float(X_[i] @ cents[j]))
                sample += mem_[:max(1, round(120 * len(mem_) / len(st)))][:6]
            if len(st) <= 120:   # a small node: show every item
                sample = list(range(len(st)))
            u = (f"NODE: {label[x]}\n\nSAMPLE of the {len(st)} steps beneath it:\n" + "\n".join(f"- {label[st[i]]}" for i in sample[:120]) +
                 "\n\nEXISTING NODES:\n" + ("\n".join(f"{i + 1}. {label[k]}" for i, k in enumerate(ex)) or "(none)"))
            fr = c(FAMILIES, u, FAMILIES_S, "families", a.fam_judge)
            fams = [f for f in fr["families"] if not 1 <= f["existing"] <= len(ex)]
            # p3w (5,000 ToCs): each later round made 3-10 new families for the leftovers beside the earlier ones (20 small
            # groups under "States coordinate on AI"); now the existing children are offered first in the assignment
            opts = [{"label": label[k], "scope": f"already a child of the node: {label[k]}", "ex": i + 1} for i, k in enumerate(ex)] + \
                   [{"label": f["label"], "scope": f["scope"], "ex": 0} for f in fams]
            if not opts:
                return x, []
            fams = opts
            fl = "\n".join(f"{i + 1}. {f['label']} (scope: {f['scope']})" for i, f in enumerate(fams))
            mem = collections.defaultdict(list); answers = []; waiting = False
            for lo_ in range(0, len(st), 40):   # every chunk is asked before waiting, so --batch sends them in one round
                ch = st[lo_:lo_ + 40]
                try:
                    answers.append((lo_, ch, c(ASSIGN, f"NODE: {label[x]}\n\nFAMILIES:\n{fl}\n\nSTEPS:\n" + "\n".join(f"{i + 1}. {label[k]}" for i, k in enumerate(ch)), ASSIGN_S, "assign")))
                except Pending:
                    waiting = True
            if waiting:
                raise Pending()
            for lo_, ch, r_ in answers:
                for z in r_["assign"]:
                    if 1 <= z["step"] <= len(ch) and 1 <= z["family"] <= len(fams):
                        mem[z["family"]].append(lo_ + z["step"])   # 1-based positions in st, as SPLIT's members are
            groups_ = [{"label": f["label"], "existing": f["ex"], "members": mem[i + 1]}
                       for i, f in enumerate(fams) if len(mem[i + 1]) >= (1 if f["ex"] else (5 if ex else 3))]
            return x, [(st, ex, {"axis": fr["axis"], "groups": groups_})]
        chunks = [st]
        outs = []
        for ch in chunks:
            if len(ch) < 3:
                continue
            u = (f"NODE: {label[x]}\n\nSTEPS directly beneath it:\n" + "\n".join(f"{i + 1}. {label[k]}" for i, k in enumerate(ch)) +
                 "\n\nEXISTING NODES:\n" + ("\n".join(f"{i + 1}. {label[k]}" for i, k in enumerate(ex)) or "(none)"))
            outs.append((ch, ex, c(SPLIT, u, SPLIT_S, "split")))
        return x, outs
    def group_rounds():
        """Split nodes with more than --cap items into method families, up to 8 rounds."""
        for rnd in range(8):
            todo = [x for x in list(kids) if len([k for k in kids[x] if k not in TX]) > a.cap]
            if not todo:
                break
            props = pmap(try_split, todo)
            def gcheck(xg):   # the strict group check for every proposed new group, ahead of the sequential pass (for --batch)
                x, g = xg; gp = parent.get(x)
                return c(GSTRICT, f"GROUP: {g['label']}\n\nPARENT: {label[x]}" + (f"\n\nABOVE: {label[gp]}" if gp and gp != root else ""), GSTRICT_S, "gstrict")
            pmap(gcheck, [(x, g) for x, outs in props for (_, ex_, r_) in outs for g in r_["groups"] if not 1 <= g["existing"] <= len(ex_)])
            glabs = sorted({g["label"] for x, outs in props for (_, ex_, r_) in outs for g in r_["groups"]})
            GL = dict(zip(glabs, np.array(embed(glabs)))) if glabs else {}   # one embedding call for all proposed labels (p3h: one each was slow)
            for x, st, ex, r in [(x, *o) for x, outs in props for o in outs]:
                for gi, g in enumerate(r["groups"]):
                    mem = [st[n - 1] for n in g["members"] if 1 <= n <= len(st) and parent.get(st[n - 1]) == x]
                    if len(mem) < (1 if 1 <= g["existing"] <= len(ex) else 3):   # steps may join an existing child one at a time
                        continue
                    if 1 <= g["existing"] <= len(ex):     # members belong under an existing hand-built child
                        tgt = ex[g["existing"] - 1]
                    else:
                        gv = GL[g["label"]]
                        sib = [k for k in kids[x] if k in groups]
                        if sib:   # the same family proposed again (another chunk or round): join the group already there
                            sv = np.stack([vec_of(k) for k in sib]) @ gv; h = int(np.argmax(sv))
                            if sv[h] >= 0.88:
                                tgt = sib[h]
                                glog.append({"node": label[x], "group": g["label"], "members": len(mem), "kept": False, "check": "joins group: " + label[tgt][:40]})
                                for k in mem:
                                    if k != tgt:
                                        kids[x].remove(k); kids[tgt].append(k); parent[k] = tgt
                                continue
                        sims_ = TXV @ gv; j = int(np.argmax(sims_))
                        if sims_[j] >= 0.82 and branch(txids[j]) == branch(x if x in TX else next(p_ for p_ in anc(x) if p_ in TX)) and txids[j] not in anc(x) and txids[j] != x:
                            tgt = txids[j]   # p3a made "Monitoring: suspicious AI behavior is detected" beside the Monitoring node
                            glog.append({"node": label[x], "group": g["label"], "members": len(mem), "kept": False, "check": "is hand-built: " + label[tgt][:40]})
                            for k in mem:
                                kids[x].remove(k); kids[tgt].append(k); parent[k] = tgt; route[k] = tgt
                            continue
                        mg = [k for k in mem if k in groups]   # p3g: a super-group named like one of its member groups ("Attack
                        if mg:                                 # elicitation" in "Attack elicitation"): that member group is the head
                            MGV = np.stack([vec_of(k) for k in mg]); hs = MGV @ gv; h = int(np.argmax(hs))
                            if hs[h] >= 0.85:
                                head = mg[h]
                                glog.append({"node": label[x], "group": g["label"], "members": len(mem), "kept": False, "check": "member group is the head: " + label[head][:40]})
                                for k in mem:
                                    if k != head:
                                        kids[x].remove(k); kids[head].append(k); parent[k] = head
                                continue
                        gp = parent.get(x)
                        try:
                            chk = gcheck((x, g))
                        except Pending:   # the node moved since the check was asked: try again next round
                            pending.clear(); continue
                        # reject restatements and upside-down groups only (p3e: "different" also threw out method families such as
                        # "Factored cognition" under Control, leaving 40 steps flat; the members are already under the node)
                        if chk["parent"] in ("same", "broader") or chk["above"] in ("same", "broader"):
                            glog.append({"node": label[x], "group": g["label"], "members": len(mem), "kept": False, "check": f"{chk['parent']}/{chk['above']}"})
                            continue
                        tgt = f"grp{len(groups) + 1:04d}"
                        groups[tgt] = g["label"]; label[tgt] = g["label"]; parent[tgt] = x; kids[x].append(tgt); GV[tgt] = gv
                        glog.append({"node": label[x], "group": g["label"], "members": len(mem), "kept": True, "check": "part"})
                    for k in mem:
                        kids[x].remove(k); kids[tgt].append(k); parent[k] = tgt
                        if tgt in TX:
                            route[k] = tgt
            save()
    group_rounds()
    print(f"groups {len(groups)} ({sum(1 for g in glog if not g['kept'])} proposed groups failed the check)", flush=True)
    if not a.no_fixups:   # the groups are new homes: re-connect again, then check the step-under-step links once more
        reconnect("re-connection after groups")
        link_check("link check after groups")
        # those fix-ups send steps back to grouped nodes (p3k: the widest node went from 18 to 27): group once more
        kids.clear()
        for x_, p_ in parent.items():
            if p_ and resolve(x_) == x_:
                kids[p_].append(x_)
        group_rounds()
        print(f"groups after the fix-ups: {len(groups)}", flush=True)

    # leftover sweep (Jason, 2026-12-16): the families' assignment is cautious, so wide nodes kept many loose steps beside
    # good families (p3w v3: 42 loose under "AI agents operate within human-authorized limits", 6 nodes over 40 children).
    # Every node still wider than --sweep-at offers its loose steps once more to its children, with a less cautious rule.
    def sweep_(x):
        loose = [k for k in kids[x] if k not in TX and k not in groups]
        opts = [k for k in kids[x] if k in TX or k in groups]
        if not loose or not opts:
            return x, []
        ol = "\n".join(f"{i + 1}. {label[k]}" for i, k in enumerate(opts))
        answers, waiting = [], False
        for lo_ in range(0, len(loose), 40):   # every chunk is asked before waiting (one --batch round)
            ch = loose[lo_:lo_ + 40]
            try:
                answers.append((ch, c(SWEEP, f"NODE: {label[x]}\n\nCHILDREN:\n{ol}\n\nSTEPS:\n" + "\n".join(f"{i + 1}. {label[k]}" for i, k in enumerate(ch)), SWEEP_S, "sweep")))
            except Pending:
                waiting = True
        if waiting:
            raise Pending()
        moves = []
        for ch, r_ in answers:
            for z in r_["assign"]:
                if 1 <= z["step"] <= len(ch) and 1 <= z["family"] <= len(opts):
                    moves.append((ch[z["step"] - 1], opts[z["family"] - 1]))
        return x, moves
    wide_ = [x for x in list(kids) if len(kids[x]) > a.sweep_at and any(k in groups for k in kids[x])]
    n_sw = 0
    for x, moves in pmap(sweep_, wide_):
        for k, tgt in moves:
            if parent.get(k) != x or k == tgt or tgt in anc(k):
                continue
            kids[x].remove(k); kids[tgt].append(k); parent[k] = tgt
            if tgt in TX:
                route[k] = tgt
            fixlog.append({"stage": "leftover sweep", "step": k, "label": label[k], "from": label[x], "to": label[tgt], "note": ""}); n_sw += 1
    print(f"leftover sweep: {n_sw} loose steps moved under a child, in {len(wide_)} nodes wider than {a.sweep_at}", flush=True)

    # short-name check (Gate 1, 2026-12-15): after the SPLIT rule, 13 of the 27 short names on p3q's 282 groups were
    # summaries ("Safety governance", "Shutdown", "Foresight"). A group keeps its short name only if the field uses it.
    def term_check(gk):
        return gk, c(TERMQ, f"TERM: {groups[gk].split(':')[0]}\nFULL LABEL: {groups[gk]}\nIT SITS UNDER: {label[parent[gk]]}", TERMQ_S, "term", a.term_judge)
    n_strip = 0
    for gk, r in pmap(term_check, sorted(k for k in groups if ":" in groups[k])):
        if not r["established"]:
            rest_ = groups[gk].split(":", 1)[1].strip(); new_ = rest_[:1].upper() + rest_[1:]
            fixlog.append({"stage": "short name check", "step": gk, "label": groups[gk], "from": groups[gk], "to": new_, "note": r["why"]})
            groups[gk] = new_; label[gk] = new_; n_strip += 1
    print(f"short-name check: {n_strip} of {sum(1 for k in groups if ':' in groups[k]) + n_strip} short names dropped", flush=True)

    # --- outputs -----------------------------------------------------------------------------------------------
    def w(name, rows, cols):
        with open(os.path.join(out, name), "w", newline="") as f:
            ww = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore"); ww.writeheader(); ww.writerows(rows)
    w("routes.csv", routelog, ["step", "label", "kind", "node", "closeness", "judge_best", "role"])
    w("merges.csv", [{"step": s, "label": label[s], "into": label[resolve(s)], "why": why_merge.get(s, "")} for s in merged], ["step", "label", "into", "why"])
    w("none_fits.csv", [{"step": s, "label": label[s], "home": k, "best_candidate": label.get(y, "") if y else "",
                         "leads_to": "; ".join(label[z] for z in N[s]), "toc": S[members[s][0]]["toc"]} for s, (k, y) in held.items()],
      ["step", "label", "home", "best_candidate", "leads_to", "toc"])
    w("threats.csv", [{"step": s, "label": label[s], "threatens": label.get(y, "") if y else ""} for s, y in threat_of.items()], ["step", "label", "threatens"])
    w("groups.csv", glog, ["node", "group", "members", "kept", "check"])
    w("fixups.csv", fixlog, ["stage", "step", "label", "from", "to", "note"])
    shown = set(TX) | set(placed) | set(groups)
    audit = []
    for s in placed:
        if parent[s] in NOTOP:
            audit.append({"kind": "directly under the top", "label": label[s], "detail": label[parent[s]]})
        if parent[s] not in TX:
            hb = [p for p in anc(s) if p in TX]
            if hb and route[s] in TX and branch(hb[0]) != branch(route[s]):
                audit.append({"kind": "under a step in another branch", "label": label[s], "detail": f"{label[route[s]][:50]} -> {label[hb[0]][:50]}"})
        if guarded(route[s]) and role[s] == "direct":
            audit.append({"kind": "direct step in Support", "label": label[s], "detail": label[route[s]]})
    w("audit.csv", audit, ["kind", "label", "detail"])
    srcs, voices = collections.defaultdict(list), collections.defaultdict(set)
    for k, ms in members.items():
        tg = resolve(k)
        for m in ms:
            tc = tocs.get(S[m]["toc"], {})
            srcs[tg].append({"id": S[m]["toc"], "title": tc.get("title", ""), "url": tc.get("url", ""), "by": tc.get("author", ""),
                             "date": (tc.get("date") or "")[:4], "quote": S[m]["quote"]})
            voices[tg].add((tc.get("whose") or tc.get("author") or S[m]["toc"]).lower())
    threats = collections.defaultdict(list)
    for s, y in threat_of.items():
        if y and resolve(y) in shown:
            threats[resolve(y)].append(label[s])
    merged_out = collections.defaultdict(list)
    for m_ in merged:
        merged_out[resolve(m_)].append(m_)
    nodes = []
    for x in shown:
        d = TX[x]["note"] if x in TX else ("Grouping step added by the model." if x in groups else "")
        if threats.get(x):
            d += "\n\nThreats authors name: " + "; ".join(threats[x][:12]) + "."
        nodes.append({"id": x, "label": label[x], "type": "goal" if x in TX and TX[x]["depth"] <= 1 else (S[x]["type"] if x in S else "outcome"),
                      "area": "strategy", "taxonomy": x in TX, "grouping": x in groups, "description": d,
                      "n_tocs": len({z["id"] for z in srcs[x]}), "n_voices": len(voices[x]), "sources": srcs[x][:12],
                      "merged_steps": sorted({label[m] for m in merged_out[x]})[:40], **({"role": role[x]} if role.get(x) else {})})
    edges = []
    for x in shown:
        if parent.get(x):
            edges.append({"id": f"{x}__{parent[x]}", "source": x, "target": parent[x], "added": x not in TX, "n_tocs": len({z['id'] for z in srcs[x]}) or 1,
                          "n_voices": len(voices[x]), **({"taxonomy": True} if x in TX else {})})
    for k, p in refs:
        edges.append({"id": f"{k}__{p}", "source": k, "target": p, "added": False, "n_tocs": 1, "n_voices": 0, "taxonomy": True})
    links_out = [{"source": s, "target": y, "n_tocs": 1} for s in placed for y in links[s] if y in shown and y != parent[s]]
    for s in placed:   # support links: a supportive step leading to work outside Support
        for y in links[s]:
            if in_sup(route[s]) and y in shown and not (in_sup(y) or (y in route and in_sup(route[y]))) and not (y in TX and TX[y]["depth"] <= 1):
                edges.append({"id": f"{s}__{y}__support", "source": s, "target": y, "added": True, "n_tocs": 1, "n_voices": 0, "support": True})
    ren = {root: "goal-good-future", xr: "goal-xrisk"}
    for n_ in nodes:
        n_["id"] = ren.get(n_["id"], n_["id"])
    for e in edges + links_out:
        e["source"] = ren.get(e["source"], e["source"]); e["target"] = ren.get(e["target"], e["target"])
    site = os.path.join(ROOT, "site", f"{a.set}-tax", "data"); os.makedirs(site, exist_ok=True)
    json.dump({"mock": False, "set": f"{a.set}-tax", "nodes": nodes, "edges": edges, "original_edges": links_out, "works_against": []},
              open(os.path.join(site, "toc-graph.json"), "w"), ensure_ascii=False)
    wide = sorted(((len([k for k in kids[x] if k not in TX]), label[x]) for x in shown), reverse=True)[:6]
    print(f"\nplaced {len(placed)} steps, merged {len(merged)}, groups {len(groups)}, held {len(held)}, threats {len(threat_of)}, vague {len(vague)}")
    print("audit:", dict(collections.Counter(r["kind"] for r in audit)))
    print("widest:", "; ".join(f"{n} {l[:45]}" for n, l in wide))
    print("judge calls:", dict(calls), "total", sum(calls.values()))
    tin = sum(v for k, v in toks.items() if not k.endswith(":out")); tout = sum(v for k, v in toks.items() if k.endswith(":out"))
    print(f"new calls' tokens: in {tin}, out {tout}; about ${tin / 1e6 * 1.0 + tout / 1e6 * 5.0:.2f} at standard prices (before any prompt caching)")


if __name__ == "__main__":
    main()
