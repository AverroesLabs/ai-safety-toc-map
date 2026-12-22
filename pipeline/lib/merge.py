"""Phase 3, loop step 1: merge steps that name the same change, against a registry of canonical steps.

Usage: .venv/bin/python scripts/phase3/merge.py --set pilot [--graph-model gpt-6.2-sol] [--judge gpt-6.1-terra]

DRAFT. Follows the merge procedure in docs/plan.md, with provisional cutoffs (MERGE_AT, REVIEW_FROM
below) until Jason's labelled pairs exist. Pairs in the middle band go to a second, stronger judge
with the roles swapped; if it does not agree they are the same, they stay apart (review_against).

1. Every step is embedded (label and the author's wording). Its candidates are the canonical steps
   with the most similar definitions.
2. A judge sees the new step with its whole source ToC, and each candidate's definition with the ToC
   it was first named in, and answers two one-way questions per candidate: "if the new step happens,
   has the canonical step happened?" and the reverse. It may also flag the step as compound.
3. The step joins the candidate whose lower probability is highest if that is at least MERGE_AT;
   otherwise it becomes a new canonical step. Definitions are frozen within the pass. Steps are
   processed in waves; canonical steps created in the same wave are then compared with each other.
4. The registry is seeded with the two end goals the explorer opens on.

Writes data/graphs/<set>/merged/: canonical_steps.csv, members.csv, links.csv, works_against.csv,
judgments.jsonl, narrower.csv (a step judged a narrower case of another leads to it, a link we add).
scripts/phase3/fill.py and export.py take it from there.
"""
import argparse, csv, glob, json, os, sys, time, collections
from concurrent.futures import ThreadPoolExecutor

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from embed import embed  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
csv.field_size_limit(10**9)
MERGE_AT = 0.8       # provisional; to be set from the labelled pairs
REVIEW_FROM = 0.5    # lower probability in [0.5, 0.8): kept apart, listed for review
CAND_FLOOR, CAND_K, WAVE = 0.45, 8, 48
AREAS = ["technical", "governance", "advocacy", "fieldbuilding", "strategy"]
SEEDS = [
    ("goal-good-future", "The transition to advanced AI goes well", "goal", "strategy",
     "Humanity gets through the development of advanced AI with its future intact and the benefits broadly shared."),
    ("goal-xrisk", "Avoid existential catastrophe from AI", "goal", "strategy",
     "Advanced AI does not cause human extinction or the permanent, drastic loss of humanity's future (including takeover by misaligned AI)."),
    # Seed categories under the top goal (Jason, 2026-12-04): the main threat models in the field's
    # agenda lists, so the first ring of the map is stable and readable. End goals and broad outcomes
    # are placed under them as narrower cases.
    ("cat-misalignment", "Misaligned AI does not cause catastrophe", "goal", "strategy",
     "AI systems that pursue goals their developers did not intend, including deceptive or scheming ones, do not take over, sabotage critical work or otherwise cause catastrophe."),
    ("cat-misuse", "AI is not misused to cause mass harm", "goal", "strategy",
     "People do not use AI to cause catastrophic harm, such as biological, chemical, nuclear or cyber attacks at scale."),
    ("cat-race", "AI development avoids a catastrophic race", "goal", "strategy",
     "Developers and states do not race to build dangerous AI faster than it can be made safe; development is coordinated, slowed or governed when needed."),
    ("cat-power", "Power is not dangerously concentrated through AI", "goal", "strategy",
     "No small group, company, state or AI system uses advanced AI to seize illegitimate or unchecked power."),
    ("cat-society", "Society can understand and steer advanced AI", "goal", "strategy",
     "Institutions, the public and decision-makers understand advanced AI well enough, and keep enough capacity and resilience, to make good decisions about it."),
]
CATEGORIES = [x[0] for x in SEEDS if x[0].startswith("cat-")]
NARROW_AT = 0.8  # one-way probability above which a step counts as a narrower case of another

JUDGE = """You decide whether steps from different AI safety theories of change name the SAME change in the world.

You get one NEW step, with the theory of change it comes from, and a few CANONICAL steps, each with its definition and the theory of change it was first named in. For each canonical step answer two one-way questions, each as a probability from 0 to 1:
- p_new_implies_canonical: if the new step happens, as its author means it, has the canonical step happened?
- p_canonical_implies_new: if the canonical step happens, as defined, has the new step happened?
Judge at the level of a step on a map of routes, as two authors would recognise their own step: ignore details of method, speed, wording or emphasis that do not change which change in the world happens or who brings it about ("operators quickly shut down caught AIs" and "misbehaving AI is safely shut down" are the same step; so are "multiple independently trained monitors run in parallel" and "diverse untrusted monitors are ensembled"). A probability should be high when the author would accept the other wording as their step.
Words of degree or emphasis ("substantially", "considerably", "greatly") and unstated scope ("existential risk from deployed AI" against "existential risk") do not make two steps different unless the author clearly means a narrower case.
Both high means the same step. One high means one is a narrower case of the other: that is NOT the same step when the narrower one names a different actor, a different risk or a distinctly different method. A cause and its effect are never the same step ("monitors flag an action" and "the action is blocked"). "The same" means the same change, with the same actors, in the same direction: "labs adopt evals" and "governments require evals" are different steps; "detect deceptive alignment" and "tell when a model is scheming" are the same. Judge the change in the world, not the wording. Read each step in the context of its own theory of change.

Also:
- compound: true if the NEW step bundles two or more changes that could happen separately ("labs detect and shut down scheming models").
- area of the NEW step: technical (research or engineering on AI systems), governance (laws, standards, lab and government policy, compute governance), advocacy (public and political persuasion, media, campaigns), fieldbuilding (people, funding, organisations, training for AI safety work), strategy (end goals and broad conditions that cut across areas).
- definition: one sentence stating, in general terms another author could share, the change in the world the NEW step stands for; leave out this author's mechanism and incidental detail. Used only if it becomes a new canonical step."""

JUDGE_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["candidates", "compound", "area", "definition"], "properties": {
    "candidates": {"type": "array", "items": {"type": "object", "additionalProperties": False,
                                              "required": ["id", "p_new_implies_canonical", "p_canonical_implies_new", "reason"],
                                              "properties": {"id": {"type": "string"}, "p_new_implies_canonical": {"type": "number"},
                                                             "p_canonical_implies_new": {"type": "number"}, "reason": {"type": "string"}}}},
    "compound": {"type": "boolean"}, "area": {"type": "string", "enum": AREAS}, "definition": {"type": "string"}}}

PAIR = """You decide whether two steps from a map of AI safety theories of change name the SAME change in the world. Answer the two one-way questions as probabilities: if A happens as defined, has B happened? If B happens, has A happened? "The same" means the same change, with the same actors, in the same direction. Judge at the level of a step on the map: ignore details of method, speed or wording that do not change which change happens or who brings it about. A narrower case naming a different actor, risk or method is not the same; a cause and its effect are never the same."""
PAIR_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["p_a_implies_b", "p_b_implies_a", "reason"], "properties": {
    "p_a_implies_b": {"type": "number"}, "p_b_implies_a": {"type": "number"}, "reason": {"type": "string"}}}


def load_env():
    p = os.path.join(ROOT, ".env")
    if os.path.exists(p):
        for line in open(p):
            if "=" in line and not line.startswith("#"):
                k, v = line.strip().split("=", 1)
                os.environ.setdefault(k, v)


def call(client, model, instructions, user, schema, name):
    for i in range(5):
        try:
            r = client.responses.create(model=model, instructions=instructions, input=user, reasoning={"effort": "low"},
                                        max_output_tokens=6000,
                                        text={"format": {"type": "json_schema", "name": name, "schema": schema, "strict": True}})
            return json.loads(r.output_text), (r.usage.input_tokens, r.usage.output_tokens)
        except Exception as e:  # noqa: BLE001
            print("retry", i, str(e)[:160], file=sys.stderr)
            time.sleep(5 * (i + 1))
    raise RuntimeError("gave up")


def toc_context(toc, n=1500):
    t = toc["text"] if len(toc["text"]) <= n else toc["text"][:n] + " [...]"
    return f"From \"{toc['title']}\" by {toc['author'] or 'unknown'} ({toc['date'] or 'n.d.'}); ToC of {toc['whose'] or toc['author']}:\n<<<\n{t}\n>>>"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="pilot"); ap.add_argument("--graph-model", default="gpt-6.2-sol")
    ap.add_argument("--judge", default="gpt-6.1-terra"); ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--second-judge", default="gpt-6.2-sol", help="stronger model for the middle band; empty to skip")
    ap.add_argument("--wave", type=int, default=WAVE, help="steps judged in parallel against a frozen registry")
    ap.add_argument("--sample", help="file of toc_ids to include (default: every graph in the folder)")
    a = ap.parse_args()
    load_env()
    from openai import OpenAI
    client = OpenAI()
    gdir = os.path.join(ROOT, "data", "graphs", a.set, a.graph_model)
    out = os.path.join(ROOT, "data", "graphs", a.set, "merged")
    os.makedirs(out, exist_ok=True)
    only = {l.strip() for l in open(a.sample)} if a.sample else None
    graphs = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(gdir, "*.json")))
              if not f.endswith("endpoint_levels.json") and (only is None or os.path.basename(f)[:-5] in only)]
    want = {g["toc_id"] for g in graphs}
    tocs = {r["toc_id"]: r for r in csv.DictReader(open(os.path.join(ROOT, "data", "release", "tocs.csv"))) if r["toc_id"] in want}

    steps = []  # every source step
    for g in graphs:
        for s in g["nodes"]:
            steps.append({**s, "key": f"{g['toc_id']}#{s['id']}", "toc_id": g["toc_id"]})
    order = {"goal": 0, "outcome": 1, "output": 2, "activity": 3}
    steps.sort(key=lambda s: (order.get(s["type"], 4), s["key"]))
    svec = dict(zip([s["key"] for s in steps], embed([f"{s['label']} | {s['label_source']}" for s in steps])))

    canon = {}  # id -> dict(label, definition, type, area, first member key)
    cvec = {}
    for cid, label, typ, area, definition in SEEDS:
        canon[cid] = dict(id=cid, label=label, definition=definition, type=typ, area=area, first=None, seed=True)
    for cid, v in zip(canon, embed([f"{c['label']} | {c['definition']}" for c in canon.values()])):
        cvec[cid] = v
    member, judg, created_in, narrower = {}, [], {}, {}
    by_key = {s["key"]: s for s in steps}

    def judge(s, cands):
        toc = tocs[s["toc_id"]]
        lines = [f"NEW step: {s['label']}\nAuthor's words: {s['label_source']}\nType: {s['type']}\nIts theory of change:\n{toc_context(toc)}\n\nCANONICAL steps:"]
        for c in cands:
            cc = canon[c]
            ctx = ""
            if cc["first"]:
                fs = by_key[cc["first"]]
                ctx = f"\n  First named as \"{fs['label_source']}\" in:\n  " + toc_context(tocs[fs["toc_id"]], 700).replace("\n", "\n  ")
            lines.append(f"- id {c}: {cc['label']}\n  Definition: {cc['definition']}{ctx}")
        res, usage = call(client, a.judge, JUDGE, "\n".join(lines), JUDGE_SCHEMA, "judge")
        return res, usage

    tin = tout = 0
    for w in range(0, len(steps), a.wave):
        wave = steps[w:w + a.wave]
        ids = list(canon)
        M = np.stack([cvec[c] for c in ids])
        jobs = []
        for s in wave:
            sims = M @ svec[s["key"]]
            top = [ids[i] for i in np.argsort(-sims)[:CAND_K] if sims[i] >= CAND_FLOOR]
            if s["type"] in ("goal", "outcome"):  # end goals and broad outcomes are always checked against the top goal and categories
                top += [c for c in ["goal-xrisk"] + CATEGORIES if c not in top]
            jobs.append((s, top))
        with ThreadPoolExecutor(a.workers) as ex:
            results = list(ex.map(lambda j: judge(*j) if j[1] else judge(j[0], []), jobs))
        new_here = []
        # pairs in the middle band go to a second, stronger judge, with the two steps' roles swapped
        mids = []
        for (s, top), (res, usage) in zip(jobs, results):
            sc = [(min(c["p_new_implies_canonical"], c["p_canonical_implies_new"]), c["id"]) for c in res["candidates"] if c["id"] in canon]
            b = max(sc, default=(0, None))
            if a.second_judge and REVIEW_FROM <= b[0] < MERGE_AT:
                mids.append((s, b[1]))

        def second(job):
            s, cid = job
            cc = canon[cid]
            ctx = ""
            if cc["first"]:
                fs = by_key[cc["first"]]
                ctx = f"\nFirst named as \"{fs['label_source']}\" in:\n" + toc_context(tocs[fs["toc_id"]], 700)
            user = (f"A: {cc['label']}\nDefinition: {cc['definition']}{ctx}\n\n"
                    f"B: {s['label']}\nAuthor's words: {s['label_source']}\n" + toc_context(tocs[s["toc_id"]], 1200))
            r, u = call(client, a.second_judge, PAIR, user, PAIR_SCHEMA, "pair")
            return s["key"], cid, min(r["p_a_implies_b"], r["p_b_implies_a"]), r["reason"], u
        second_ok = {}
        with ThreadPoolExecutor(a.workers) as ex:
            for key, cid, sc2, why, u in ex.map(second, mids):
                tin += u[0]; tout += u[1]
                judg.append({"step": key, "canonical": cid, "second_judge": a.second_judge, "score": sc2, "reason": why, "wave": w // a.wave})
                if sc2 >= MERGE_AT:
                    second_ok[key] = (cid, sc2)

        for (s, top), (res, usage) in zip(jobs, results):
            tin += usage[0]; tout += usage[1]
            best, bscore = None, -1
            for c in res["candidates"]:
                if c["id"] not in canon:
                    continue
                sc = min(c["p_new_implies_canonical"], c["p_canonical_implies_new"])
                judg.append({"step": s["key"], "canonical": c["id"], "p_new_implies_canonical": c["p_new_implies_canonical"],
                             "p_canonical_implies_new": c["p_canonical_implies_new"], "reason": c["reason"], "wave": w // a.wave})
                if sc > bscore:
                    best, bscore = c["id"], sc
            if best and bscore >= MERGE_AT:
                member[s["key"]] = dict(canonical=best, relation="same", score=bscore, compound=res["compound"], area=res["area"], decided_by="judge")
            elif s["key"] in second_ok and second_ok[s["key"]][0] == best:
                member[s["key"]] = dict(canonical=best, relation="same", score=bscore, compound=res["compound"], area=res["area"], decided_by="second_judge")
            else:
                cid = f"c{len(canon):05d}"
                canon[cid] = dict(id=cid, label=s["label"], definition=res["definition"], type=s["type"], area=res["area"], first=s["key"], seed=False)
                member[s["key"]] = dict(canonical=cid, relation="new", score=bscore, compound=res["compound"], area=res["area"],
                                        review=best if best and bscore >= REVIEW_FROM else "")
                # a narrower case of an existing step leads to it: keep the closest broader step
                broader = [c for c in res["candidates"] if c["id"] in canon and c["p_new_implies_canonical"] >= NARROW_AT
                           and c["p_canonical_implies_new"] < MERGE_AT]
                if broader:
                    b = max(broader, key=lambda c: (c["p_canonical_implies_new"], not canon[c["id"]]["seed"]))
                    narrower[cid] = (b["id"], b["p_new_implies_canonical"], b["reason"])
                new_here.append(cid); created_in[cid] = w // a.wave
        if new_here:
            for cid, v in zip(new_here, embed([f"{canon[c]['label']} | {canon[c]['definition']}" for c in new_here])):
                cvec[cid] = v
        print(f"wave {w // a.wave}: {len(canon)} canonical steps after {min(w + a.wave, len(steps))}/{len(steps)} steps", file=sys.stderr)

    # canonical steps created in the same wave never saw each other: compare similar pairs
    redirect = {}
    pairs = []
    by_wave = collections.defaultdict(list)
    for cid, wv in created_in.items():
        by_wave[wv].append(cid)
    for wv, cids in by_wave.items():
        for i in range(len(cids)):
            for j in range(i + 1, len(cids)):
                if float(cvec[cids[i]] @ cvec[cids[j]]) >= 0.6:
                    pairs.append((cids[i], cids[j]))

    def judge_pair(p):
        x, y = canon[p[0]], canon[p[1]]
        res, usage = call(client, a.judge, PAIR, f"A: {x['label']}\nDefinition: {x['definition']}\n\nB: {y['label']}\nDefinition: {y['definition']}", PAIR_SCHEMA, "pair")
        return p, res, usage
    with ThreadPoolExecutor(a.workers) as ex:
        for (x, y), res, usage in ex.map(judge_pair, pairs):
            tin += usage[0]; tout += usage[1]
            if min(res["p_a_implies_b"], res["p_b_implies_a"]) >= MERGE_AT:
                redirect[y] = x
            elif res["p_a_implies_b"] >= NARROW_AT and res["p_b_implies_a"] < MERGE_AT and x not in narrower:
                narrower[x] = (y, res["p_a_implies_b"], res["reason"])
            elif res["p_b_implies_a"] >= NARROW_AT and res["p_a_implies_b"] < MERGE_AT and y not in narrower:
                narrower[y] = (x, res["p_b_implies_a"], res["reason"])
    def final(c):
        while c in redirect:
            c = redirect[c]
        return c
    for k, m in member.items():
        m["canonical"] = final(m["canonical"])
    print(f"same-wave pairs judged {len(pairs)}, merged {len(redirect)}", file=sys.stderr)

    # tables
    live = collections.defaultdict(list)
    for k, m in member.items():
        live[m["canonical"]].append(k)
    with open(os.path.join(out, "judgments.jsonl"), "w") as f:
        for j in judg:
            f.write(json.dumps(j) + "\n")
    with open(os.path.join(out, "members.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(["toc_id", "node_id", "canonical_id", "relation", "score", "decided_by", "compound", "area", "review_against"])
        for k, m in member.items():
            t, n = k.split("#")
            w.writerow([t, n, m["canonical"], m["relation"], round(m["score"], 3), m.get("decided_by", "judge"), m["compound"], m["area"], m.get("review", "")])
    toc_of = lambda k: k.split("#")[0]
    with open(os.path.join(out, "canonical_steps.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(["canonical_id", "label", "definition", "type", "area", "level", "n_members", "n_tocs"])
        for cid, c in canon.items():
            if cid in redirect:
                continue
            ks = live.get(cid, [])
            if not ks and not c["seed"]:
                continue
            w.writerow([cid, c["label"], c["definition"], c["type"], c["area"], "seed" if c["seed"] else "emergent", len(ks), len({toc_of(k) for k in ks})])
    links, against = collections.defaultdict(set), collections.defaultdict(list)
    for g in graphs:
        for e in g["edges"]:
            if not e.get("valid_ids"):
                continue
            a_, b_ = member.get(f"{g['toc_id']}#{e['from']}"), member.get(f"{g['toc_id']}#{e['to']}")
            if not a_ or not b_ or a_["canonical"] == b_["canonical"]:
                continue
            key = (a_["canonical"], b_["canonical"])
            if e["relation"] == "leads_to":
                links[key].add(g["toc_id"])
            else:
                against[key].append((g["toc_id"], e["quote"]))
    # narrower -> broader: an ordinary "leads to" link that we add (a narrower case contributes to the broader step)
    with open(os.path.join(out, "narrower.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(["from", "to", "p_from_implies_to", "reason"])
        for x, (y, p_, why) in narrower.items():
            fx, fy = final(x), final(y)
            if fx != fy:
                w.writerow([fx, fy, round(p_, 3), why])
    with open(os.path.join(out, "links.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(["from", "to", "n_tocs", "tocs"])
        for (x, y), ts in sorted(links.items(), key=lambda kv: -len(kv[1])):
            w.writerow([x, y, len(ts), ";".join(sorted(ts))])
    with open(os.path.join(out, "works_against.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(["from", "to", "n_tocs", "tocs"])
        for (x, y), v in against.items():
            w.writerow([x, y, len({t for t, _ in v}), ";".join(sorted({t for t, _ in v}))])
    print(f"{len(steps)} steps -> {sum(1 for c in canon if c not in redirect and (live.get(c) or canon[c]['seed']))} canonical steps; "
          f"{len(links)} links; judge tokens in {tin} out {tout}", file=sys.stderr)


def export_explorer(canon, redirect, live, links, against, by_key, tocs, member):
    """A draft file in the explorer's format. Steps with no onward link are attached to the root so
    they show; those attachments are marked added and say so."""
    ids = [c for c in canon if c not in redirect and (live.get(c) or canon[c]["seed"])]
    tmap = {"activity": "intervention", "output": "intervention", "outcome": "outcome", "goal": "goal"}
    nodes = []
    for cid in ids:
        c = canon[cid]
        ks = live.get(cid, [])
        areas = collections.Counter(member[k]["area"] for k in ks) or collections.Counter([c["area"]])
        srcs = []
        for k in ks[:8]:
            s = by_key[k]; t = tocs[s["toc_id"]]
            srcs.append({"id": t["toc_id"], "title": t["title"], "url": t["url"], "by": t["author"], "date": (t["date"] or "")[:4], "quote": s["quote"]})
        nodes.append({"id": cid, "label": c["label"], "type": tmap.get(c["type"], "outcome"), "area": areas.most_common(1)[0][0],
                      "description": c["definition"], "n_tocs": max(1, len({k.split('#')[0] for k in ks})), "sources": srcs})
    edges = [{"id": f"{x}__{y}", "source": x, "target": y, "added": False, "note": "", "n_tocs": len(ts)} for (x, y), ts in links.items()]
    has_out = {x for x, _ in links}
    edges.append({"id": "goal-xrisk__goal-good-future", "source": "goal-xrisk", "target": "goal-good-future", "added": True,
                  "note": "Seed link between the two end goals.", "n_tocs": 1})
    for cid in ids:
        if cid not in has_out and cid not in ("goal-good-future", "goal-xrisk"):
            edges.append({"id": f"{cid}__goal-good-future", "source": cid, "target": "goal-good-future", "added": True,
                          "note": "Draft only: no source links this step onward, so it is attached to the root to be visible.", "n_tocs": 1})
    wa = [{"source": x, "target": y, "sources": [{"id": t, "title": tocs[t]["title"], "url": tocs[t]["url"], "by": tocs[t]["author"],
                                                  "date": (tocs[t]["date"] or "")[:4], "quote": q} for t, q in v[:5]]}
          for (x, y), v in against.items()]
    json.dump({"mock": False, "draft": True, "nodes": nodes, "edges": edges, "works_against": wa},
              open(os.path.join(ROOT, "site", "data", "toc-graph.draft.json"), "w"), indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
