"""Phase 2: turn each theory of change into its own small graph of steps and links (docs/plan.md).

Usage:
  python3 pipeline/2_extract_graph.py sample --n 300 [--seed 1]        # pick a pilot sample
  python3 pipeline/2_extract_graph.py run --set pilot [--model M] [--workers 16]
  python3 pipeline/2_extract_graph.py report --set pilot [--model M]   # counts, quote checks, cost
  python3 pipeline/2_extract_graph.py batch --set S --model gpt-6.1-terra --context [--wait] [--cap 1500]

Two passes per ToC, as decided (docs/decisions.md, 2026-12-03): pass 1 lists the steps, pass 2 the
links between them. Every step and link carries a quote from the ToC text, located in the text by
scripts/r2/verbatim.py; quotes that cannot be found are flagged, not dropped. Steps the source relies
on but never states are marked inferred. Links mean "leads to"; claims that one step works against
another are kept as `works_against` (shown only in step details, never on the map).

Scope rule (Jason, 2026-12-11): pass 1 first asks whether the ToC's good outcome assumes human
extinction, AI takeover or humanity giving up control. Such a ToC is written with an `out_of_scope`
record (quote and reason), no steps and no links, and is not passed on to the links pass.

Batch mode (`batch`) sends the same three passes through the OpenAI Batch API at half price. Each call
does one round: collect finished batches, then build and submit the next pass for every ToC that is
ready for it, so a ToC moves steps -> links -> check over three rounds. `--wait` repeats rounds until
every ToC is written. It is safe to stop and rerun: state, request files and per-pass partial results
live in data/graphs/batches/<set>-<outdir>/ (not in git). Each batch is costed from its token count
before it is submitted, and not submitted if the ledger (data/graphs/spend.jsonl; estimates replaced
by measured cost once collected, as in data/r2/spend.jsonl) would pass --cap dollars. The graph files
it writes are built by the same code as `run` and have the same format.

Reads data/release/tocs.csv. Writes data/graphs/<set>/<model>/<toc_id>.json.
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "lib"))
import argparse, csv, json, os, random, sys, time, collections
from concurrent.futures import ThreadPoolExecutor, as_completed

sys.path.insert(0, os.path.dirname(__file__))
from verbatim import locate  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
TOCS = os.path.join(ROOT, "data", "release", "tocs.csv")
GRAPHS = os.path.join(ROOT, "data", "graphs")
PRICES = {"gpt-6.2-sol": (2.0, 10.0), "gpt-6.2-astra": (8.0, 40.0), "gpt-6.1-terra": (1.0, 5.0), "gpt-6-luna": (0.10, 0.50)}
csv.field_size_limit(10**9)

STEPS_INSTRUCTIONS = """You turn one AI safety theory of change (ToC) into a small causal graph. This first pass lists the STEPS only.

A step is one thing that happens on the route from the work to the goal:
- activity: work someone does (research, advocacy, grantmaking, building a tool);
- output: a direct product of that work (a tool, a paper, a policy proposal, a trained team);
- outcome: a change in the world (labs adopt evals, a law passes, models are monitored);
- goal: an end state the ToC aims at (avoid existential catastrophe from AI, the transition to advanced AI goes well).

Rules:
1. One change per step. Split a sequence: "labs detect and shut down scheming models" is two steps, "labs detect scheming models" and "labs shut down scheming models". Split parallel items: "governments and labs adopt standards" is two steps, and so is "providers improve alignment and monitoring". Split alternatives joined by "or" into one step each, each linked on to what the pair leads to: "auditors report or escalate bad actions" is "auditors report bad actions" and "auditors escalate bad actions"; "catastrophic harm or loss of control is reduced" is two goals. Keep one change whose object simply has two parts ("the system resists direct and indirect prompt injection", "monitors inspect reasoning and actions"). Do not split one change into near-synonyms ("researchers write the paper" and "researchers endorse the paper" are one step).
2. Take steps from the text. Include a step the text clearly relies on but never states only when the route makes no sense without it, and mark it inferred. Keep inferred steps rare. Do not improve the author's ToC or add steps from your own knowledge.
3. label: a short plain statement of the change, at most 12 words, phrased as it happening ("Labs detect scheming models"), in the direction the text describes. Write it at the level of the route, as another author describing the same route would: a research finding becomes what it shows or makes possible for safety ("held-out monitors degrade during training" becomes "Developers learn which monitors stay reliable"), and method details are left in the quote, not the label. Phrase what the route wants as a positive step: "prevent the attacker from repeating the attack" becomes "The attacker cannot repeat the attack"; "avoid selecting against visible failures" becomes "Failures stay visible to designers". Do not list the bad thing being prevented as its own step. Name the actor by role ("developers", "the lab", "a government", "the monitor", "the AI agent"), never by the name of a company, person, product or model ("GDM", "OpenAI", "Gemini 4", "Argon"): names stay in label_source and quote. Keep it general enough that another author describing the same change could match it, but do not drop what makes it specific (who, what kind of model, which risk).
4. label_source: the author's own words for this step, copied exactly from the text.
5. quote: the words from the text that support this step, copied exactly (a phrase or a sentence, no ellipses). For an inferred step, quote the sentence that relies on it.
6. Include the goal the ToC aims at, even if the text states it loosely ("make AI safe"); then label it as stated.
7. If the text says something works AGAINST a step of the route (a backfire, a cost, a threat that would undo it, e.g. "this would be pointless if chain-of-thought is replaced by neuralese"), include that thing as a step too; the next pass records the link.
8. Leave out background claims, risk descriptions with no role in the route, and steps of other people's ToCs that the text only mentions in passing.
9. Document context: you may also get the opening of the source document. Use it only to find where the author says this route leads: the purpose or end point they state for this work (for example "...so that we avoid an AI takeover"), when the ToC text stops short of it. Add such steps with from_context true and quote the context exactly. Do not take other steps from the context, and do not add an end point the author does not state; a route that stops short stays short. Every other step has from_context false.
10. Every step names a concrete change a reader could recognise without the source in hand (Jason, 2026-12-07):
   - No references defined only elsewhere in the source ("Intervention 5", "this protocol", "the method above"): name the thing itself ("Trusted editing is applied to more tasks") or leave the step out.
   - No unspecified conditions ("when appropriate", "certain inputs", "particular facts"): state the condition the text gives ("when a monitor flags the run"), or leave the step out.
   - No catch-all steps that say nothing about how ("practitioners address problems in high-risk settings", "safety improves", "risk is reduced") unless it is the ToC's stated goal (rule 6).
11. No hollow steps: leave out a step that only prepares for, plans or considers the next step ("we prepare to pause" before "we pause"); keep the step itself.
12. role: is the step DIRECT or ENABLING work (Jason, 2026-12-11)?
   - direct: the step acts on AI systems or the harm itself: how AI is designed, trained, tested, monitored, controlled, secured, built or not built, deployed or not deployed; defences against the harm (screening DNA orders, hardening systems); rules, standards or agreements that are in force and bind those who build or use AI; and every goal or end state.
   - enabling: the step builds the capacity or will for direct work without acting on AI itself: funding and grants, training people, field-building and careers, advocacy and public awareness, informing or persuading decision-makers, writing or proposing policy, research about the field or strategy, sharing knowledge and coordinating researchers.
   - A step that states the harm, its avoidance or the state of the world the route aims at is direct, even when the route got there through enabling work: "an invasion of Taiwan becomes less likely", "the values that shape the future are good", "developers spend their security budget on the worst threats". A step that only says more safety work gets done or gets help ("more high-quality safety research is produced", "AI assists alignment researchers") is enabling.
   Judge the step, not the route: in "funders pay for interpretability research -> researchers build interpretability tools -> developers find deception", the first step is enabling and the other two are direct. Research that develops or tests a safety method is direct; research that maps the field, forecasts or prioritises is enabling.
Order the steps from the work toward the goal.

Scope check, before the steps (Jason, 2026-12-11). The map covers routes to a future in which humanity survives and keeps control. A ToC is OUT OF SCOPE when the good outcome it aims at assumes human extinction, AI takeover, or humanity giving up control to AI: for example an unaligned AI flourishing on its own terms as the goal, humanity deliberately handing control to a superintelligence, or humanity being absorbed into or replaced by AI as the end state. For such a ToC set out_of_scope true, copy into scope_quote the words of the ToC text that show it, exactly, give a one-sentence scope_reason, and return an empty steps list.
These are IN scope: ToCs that aim to prevent extinction, takeover or loss of control; ToCs that only describe them as risks or threats; ToCs in which AI systems do work for humans who keep control. When in doubt, the ToC is in scope. For an in-scope ToC set out_of_scope false and leave scope_quote and scope_reason empty."""

LINKS_INSTRUCTIONS = """You turn one AI safety theory of change (ToC) into a small causal graph. The steps are already listed; this pass lists the LINKS between them.

A link goes FROM a step TO a step it brings about:
- leads_to: the text says or relies on the "from" step making the "to" step happen or more likely;
- works_against: the text argues the "from" step makes the "to" step LESS likely (a backfire, a cost, a trade-off, a threat that would undo it). Only for such claims: work that prevents a harm is a leads_to link to the positive step it secures, never works_against.

Rules:
1. Direction is the most common error. For every link ask: does the text say that FROM brings about TO? If the text says TO enables or causes FROM, reverse it. Work leads to outputs, outputs to outcomes, outcomes to the goal.
2. Take links from the text. Include a link the text relies on but never states only when the route makes no sense without it, and mark it inferred.
3. Link each step to the next step the text names, not to a step further along that skips it. If the text itself jumps from work straight to the goal, record that jump as stated.
4. quote: the words from the text that state the link, copied exactly (often the sentence with "so", "because", "which lets", "in order to"). For an inferred link, quote the sentence that relies on it.
5. Every step except the end point should lead somewhere: check each step and link it to the step the text says it serves (a step marked from_context usually comes last, after the step the ToC text ends on). Mark such a link inferred when the text implies rather than states it. Leave a step unlinked only when the text gives no hint of what it serves.
6. Direction example: "adversarially training monitors makes them robust, so monitoring catches more" is training -> robust monitors -> monitoring catches harmful actions, never the reverse.
Use the step ids given."""
CHECK_INSTRUCTIONS = """You check the links of one AI safety theory of change (ToC) graph against its text. For each numbered link, decide whether its direction is right: does the text say that FROM brings about TO? Work leads to outputs, outputs to outcomes, outcomes to the goal; a method leads to what it makes possible, never the reverse. List the numbers of links whose direction is reversed (empty if none)."""
CHECK_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["reversed", "reason"], "properties": {
    "reversed": {"type": "array", "items": {"type": "integer"}}, "reason": {"type": "string"}}}

STEP_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["out_of_scope", "scope_quote", "scope_reason", "steps"], "properties": {
    "out_of_scope": {"type": "boolean"}, "scope_quote": {"type": "string"}, "scope_reason": {"type": "string"}, "steps": {"type": "array", "items": {
    "type": "object", "additionalProperties": False, "required": ["id", "label", "label_source", "type", "role", "quote", "inferred", "from_context"],
    "properties": {"id": {"type": "string", "description": "s1, s2, ..."}, "label": {"type": "string"}, "label_source": {"type": "string"},
                   "type": {"type": "string", "enum": ["activity", "output", "outcome", "goal"]},
                   "role": {"type": "string", "enum": ["direct", "enabling"]}, "quote": {"type": "string"},
                   "inferred": {"type": "boolean"}, "from_context": {"type": "boolean"}}}}}}
LINK_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["links"], "properties": {"links": {"type": "array", "items": {
    "type": "object", "additionalProperties": False, "required": ["from", "to", "relation", "quote", "inferred"],
    "properties": {"from": {"type": "string"}, "to": {"type": "string"}, "relation": {"type": "string", "enum": ["leads_to", "works_against"]},
                   "quote": {"type": "string"}, "inferred": {"type": "boolean"}}}}}}


def load_env():
    p = os.path.join(ROOT, ".env")
    if os.path.exists(p):
        for line in open(p):
            if "=" in line and not line.startswith("#"):
                k, v = line.strip().split("=", 1)
                os.environ.setdefault(k, v)


def context_of(t, n=5000):
    """The opening of the source document, for the author's stated end point (round 2 only)."""
    if not t.get("doc_id") or t["doc_id"].startswith("r1:"):
        return ""
    site, did = t["doc_id"].split(":", 1)
    p = os.path.join(ROOT, "data", "corpus", site, did.replace("/", "_") + ".json")
    if not os.path.exists(p):
        return ""
    md = json.load(open(p)).get("markdown") or ""
    return md[:n]


def header(t, ctx=""):
    c = f"\n\nDocument context (opening of the source document; use only per rule 9):\n<<<\n{ctx}\n>>>" if ctx else ""
    return (f"Source: {t['title']} ({t['url']})\nAuthor: {t['author'] or 'unknown'}; date {t['date'] or 'unknown'}\n"
            f"Whose ToC: {t['whose'] or t['author'] or 'unknown'} ({t['voice'] or 'own'})\n"
            f"Summary from the collection step (for orientation only; quote the text, not this): {t['intervention']} -> {t['outcome']}\n\n"
            f"ToC text:\n<<<\n{t['text']}\n>>>" + c)


def body(model, instructions, user, schema, name):
    """One request, as sent by `run` (synchronously) and by `batch` (as a line of a batch file)."""
    return {"model": model, "instructions": instructions, "input": user, "reasoning": {"effort": "low"}, "max_output_tokens": 12000,
            "text": {"format": {"type": "json_schema", "name": name, "schema": schema, "strict": True}}}


def call(client, b):
    for i in range(5):
        try:
            r = client.responses.create(**b)
            return json.loads(r.output_text), (r.usage.input_tokens, r.usage.output_tokens)
        except Exception as e:  # noqa: BLE001
            print("retry", i, str(e)[:160], file=sys.stderr)
            time.sleep(5 * (i + 1))
    raise RuntimeError("gave up")


def quote_check(q, text):
    if not q.strip():
        return False
    return bool(locate(q, text, min_score=0.85))


# The three passes, shared by `run` and `batch`. `parts` holds each pass's parsed answer ("steps",
# "links", "check") and its token usage ("usage": {pass: [in, out]}).
def next_pass(parts):
    """The pass a ToC needs next, or None when its graph can be written."""
    if "steps" not in parts:
        return "steps"
    if parts["steps"].get("out_of_scope"):
        return None
    if "links" not in parts:
        return "links"
    if parts["links"]["links"] and "check" not in parts:
        return "check"  # third pass (2026-12-07): a direction check on the links
    return None


def pass_body(stage, model, t, ctx, parts):
    if stage == "steps":
        return body(model, STEPS_INSTRUCTIONS, header(t, ctx), STEP_SCHEMA, "steps")
    steps = parts["steps"]["steps"]
    if stage == "links":
        step_list = "\n".join(f"{s['id']} [{s['type']}{', inferred' if s['inferred'] else ''}]: {s['label']}" for s in steps)
        return body(model, LINKS_INSTRUCTIONS, header(t, ctx) + "\n\nSteps:\n" + step_list, LINK_SCHEMA, "links")
    lab = {s["id"]: s["label"] for s in steps}
    listing = "\n".join(f"{n + 1}. {lab.get(l['from'], l['from'])} -> {lab.get(l['to'], l['to'])} ({l['relation']})"
                        for n, l in enumerate(parts["links"]["links"]))
    return body(model, CHECK_INSTRUCTIONS, header(t, ctx) + "\n\nLinks:\n" + listing, CHECK_SCHEMA, "check")


def assemble(model, t, ctx, parts):
    """The per-ToC graph file, from the passes' answers."""
    usage = {"input": sum(u[0] for u in parts["usage"].values()), "output": sum(u[1] for u in parts["usage"].values())}
    sp = parts["steps"]
    if sp.get("out_of_scope"):  # scope rule (Jason, 2026-12-11): recorded, not turned into a graph
        q = sp["scope_quote"]
        return {"toc_id": t["toc_id"], "model": model,
                "out_of_scope": {"quote": q, "quote_found": quote_check(q, t["text"]) or (bool(ctx) and quote_check(q, ctx)),
                                 "reason": sp["scope_reason"]},
                "nodes": [], "edges": [], "usage": usage}
    steps, lk = sp["steps"], parts["links"]["links"]
    for n in (parts.get("check") or {}).get("reversed", []):  # reversed links are flipped and marked
        if 1 <= n <= len(lk) and lk[n - 1]["relation"] == "leads_to":
            l = lk[n - 1]; l["from"], l["to"] = l["to"], l["from"]; l["flipped_by_check"] = True
    ids = {s["id"] for s in steps}
    for s in steps:
        s["quote_found"] = quote_check(s["quote"], t["text"]) or (bool(ctx) and quote_check(s["quote"], ctx))
    for l in lk:
        l["quote_found"] = quote_check(l["quote"], t["text"]) or (bool(ctx) and quote_check(l["quote"], ctx))
        l["valid_ids"] = l["from"] in ids and l["to"] in ids and l["from"] != l["to"]
    return {"toc_id": t["toc_id"], "model": model, "nodes": steps, "edges": lk, "usage": usage}


def extract_one(client, model, t, use_context=False):
    ctx = context_of(t) if use_context else ""
    parts = {"usage": {}}
    while (stage := next_pass(parts)):
        parts[stage], parts["usage"][stage] = call(client, pass_body(stage, model, t, ctx, parts))
    return assemble(model, t, ctx, parts)


def cmd_sample(a):
    rows = list(csv.DictReader(open(TOCS)))
    rnd = random.Random(a.seed)
    quotas = {"lesswrong": 0.28, "eaforum": 0.17, "org-site": 0.2, "blog": 0.13, "grant": 0.08, "r1": 0.14}
    pools = collections.defaultdict(list)
    for r in rows:
        if len(r["text"].split()) > 3000:
            continue
        pools["r1" if r["round"] == "1" else r["platform"]].append(r)
    pick = []
    for k, share in quotas.items():
        pick += rnd.sample(pools[k], min(len(pools[k]), round(a.n * share)))
    os.makedirs(os.path.join(GRAPHS, a.set), exist_ok=True)
    with open(os.path.join(GRAPHS, a.set, "sample.txt"), "w") as f:
        f.write("\n".join(r["toc_id"] for r in pick) + "\n")
    print(len(pick), "ToCs sampled:", dict(collections.Counter("r1" if r["round"] == "1" else r["platform"] for r in pick)))


def run_inputs(a):
    """The ToCs of a set still to extract, and the folder their graphs go in."""
    want = [l.strip() for l in open(os.path.join(GRAPHS, a.set, "sample.txt")) if l.strip()]
    rows = {r["toc_id"]: r for r in csv.DictReader(open(TOCS)) if r["toc_id"] in set(want)}
    out = os.path.join(GRAPHS, a.set, a.model + ("-ctx" if a.context else ""))
    os.makedirs(out, exist_ok=True)
    todo = [rows[i] for i in want if i in rows and not os.path.exists(os.path.join(out, i + ".json"))]
    return todo, out


def cmd_run(a):
    load_env()
    from openai import OpenAI
    client = OpenAI()
    todo, out = run_inputs(a)
    print(len(todo), "to extract with", a.model, file=sys.stderr)

    def job(t):
        g = extract_one(client, a.model, t, a.context)
        json.dump(g, open(os.path.join(out, t["toc_id"] + ".json"), "w"), indent=1)
        return t["toc_id"]

    done = 0
    with ThreadPoolExecutor(a.workers) as ex:
        for f in as_completed([ex.submit(job, t) for t in todo]):
            try:
                f.result(); done += 1
            except Exception as e:  # noqa: BLE001
                print("failed", str(e)[:200], file=sys.stderr)
            if done % 25 == 0:
                print("done", done, file=sys.stderr)
    print("done", done, file=sys.stderr)


# ---- batch mode ----
LEDGER = os.path.join(GRAPHS, "spend.jsonl")
OUT_EST = {"steps": 900, "links": 700, "check": 300}  # output tokens per request, with reasoning (gen1: ~1,200 per ToC in all)
MAX_TRIES = 3          # a pass that fails this often leaves its ToC unextracted (listed in state.json "failed")
FILE_LIMITS = (40_000, 180_000_000)  # requests, bytes per batch file (API limits 50,000 and 200 MB)


def spent():
    """Dollars committed in the ledger: the last entry per batch counts (an estimate, then the measured cost)."""
    last = {}
    if os.path.exists(LEDGER):
        for line in open(LEDGER):
            r = json.loads(line); last[r["batch"]] = r["usd"]
    return sum(last.values())


def ledger(**row):
    with open(LEDGER, "a") as f:
        f.write(json.dumps(row) + "\n")


def batch_price(model):
    pi, po = PRICES[model]
    return pi / 2, po / 2


def output_text(b):
    if b.get("status") != "completed":
        raise ValueError(f"response {b.get('status')}: {b.get('incomplete_details') or b.get('error')}")
    return next(c["text"] for o in b["output"] if o["type"] == "message" for c in o["content"] if c["type"] == "output_text")


def collect(client, st, bdir, model):
    """Save the answers of finished batches into partial/<toc_id>.json and record their measured cost."""
    pi, po = batch_price(model)
    for bid, info in list(st["inflight"].items()):
        b = client.batches.retrieve(bid)
        if b.status not in ("completed", "expired", "cancelled", "failed"):
            print(f"batch {bid} {info['stage']}: {b.status} {b.request_counts}", file=sys.stderr)
            continue
        if b.status == "failed" and not (b.output_file_id or b.error_file_id):
            print(f"batch {bid} {info['stage']} failed as a whole, resubmitting later: {b.errors}", file=sys.stderr)
            st.setdefault("whole_failed", []).append(bid); del st["inflight"][bid]
            continue
        lines = []
        for fid in (b.output_file_id, b.error_file_id):
            if fid:
                lines += client.files.content(fid).text.splitlines()
        seen, ok, tin, tout = set(), 0, 0, 0
        for line in lines:
            r = json.loads(line)
            stage, tid = r["custom_id"].split("|", 1)
            seen.add(tid)
            pp = os.path.join(bdir, "partial", tid + ".json")
            parts = json.load(open(pp)) if os.path.exists(pp) else {"usage": {}}
            rb = (r.get("response") or {}).get("body") or {}
            u = rb.get("usage") or {}
            tin += u.get("input_tokens") or 0; tout += u.get("output_tokens") or 0
            try:
                if r.get("error") or (r.get("response") or {}).get("status_code") != 200:
                    raise ValueError(str(r.get("error") or rb.get("error"))[:200])
                parts[stage] = json.loads(output_text(rb))
                parts["usage"][stage] = [u["input_tokens"], u["output_tokens"]]
                ok += 1
            except Exception as e:  # noqa: BLE001
                parts.setdefault("tries", {})[stage] = parts.get("tries", {}).get(stage, 0) + 1
                print("failed", r["custom_id"], str(e)[:160], file=sys.stderr)
            json.dump(parts, open(pp, "w"))
        for tid in set(info["tocs"]) - seen:  # requests the batch never answered count as a failed try
            pp = os.path.join(bdir, "partial", tid + ".json")
            parts = json.load(open(pp)) if os.path.exists(pp) else {"usage": {}}
            parts.setdefault("tries", {})[info["stage"]] = parts.get("tries", {}).get(info["stage"], 0) + 1
            json.dump(parts, open(pp, "w"))
        usd = tin / 1e6 * pi + tout / 1e6 * po
        ledger(batch=bid, set=st["name"], stage=info["stage"], requests=len(info["tocs"]), usd=round(usd, 4), kind="actual",
               tokens=[tin, tout])
        print(f"collected {bid} {info['stage']} ({b.status}): {ok}/{len(info['tocs'])} answered, ${usd:.2f}", file=sys.stderr)
        st["collected"].append(bid); del st["inflight"][bid]


def submit_file(client, st, path, stage, tocs, est, model, cap):
    if spent() + est > cap:
        print(f"NOT submitting {os.path.basename(path)}: estimate ${est:.2f} would pass cap ${cap} (committed ${spent():.2f})", file=sys.stderr)
        return False
    up = client.files.create(file=open(path, "rb"), purpose="batch")
    b = client.batches.create(input_file_id=up.id, endpoint="/v1/responses", completion_window="24h")
    os.remove(path)   # 2026-12-11: the pod's disk is small; the uploaded copy is all the batch needs
    st["inflight"][b.id] = {"stage": stage, "file": os.path.basename(path), "tocs": tocs}
    ledger(batch=b.id, set=st["name"], stage=stage, file=os.path.basename(path), requests=len(tocs), usd=round(est, 4), kind="estimate", model=model)
    print(f"submitted {b.id} {stage}: {len(tocs)} requests, est ${est:.2f}", file=sys.stderr)
    return True


def batch_round(client, a, st, bdir, todo, out, save):
    """Collect finished batches, write finished graphs, submit the next pass for every ToC ready for one."""
    collect(client, st, bdir, a.model)
    save()
    inflight = {tid for info in st["inflight"].values() for tid in info["tocs"]}
    inflight |= {tid for r in st.get("ready", []) for tid in r[2]}  # built earlier, not yet submitted
    pi, po = batch_price(a.model)
    files = {}  # stage -> [file, path, tocs, bytes, est]
    left = 0
    room = a.max_inflight - len(inflight)   # waves, so request files and the API queue stay small
    for t in todo:
        tid = t["toc_id"]
        if tid in inflight or tid in st["failed"] or os.path.exists(os.path.join(out, tid + ".json")):
            left += tid in inflight
            continue
        pp = os.path.join(bdir, "partial", tid + ".json")
        parts = json.load(open(pp)) if os.path.exists(pp) else {"usage": {}}
        stage = next_pass(parts)
        ctx = context_of(t) if a.context and (stage is None or room > 0) else ""   # read only when used
        if stage is None:
            g = assemble(a.model, t, ctx, parts)
            json.dump(g, open(os.path.join(out, tid + ".json"), "w"), indent=1)
            os.remove(pp)
            continue
        if parts.get("tries", {}).get(stage, 0) >= MAX_TRIES:
            st["failed"].append(tid); print("giving up on", tid, stage, file=sys.stderr)
            continue
        left += 1
        if room <= 0:
            continue
        room -= 1
        line = json.dumps({"custom_id": f"{stage}|{tid}", "method": "POST", "url": "/v1/responses",
                           "body": pass_body(stage, a.model, t, ctx, parts)}) + "\n"
        cur = files.get(stage)
        if cur is None or len(cur[2]) >= FILE_LIMITS[0] or cur[3] + len(line) > FILE_LIMITS[1]:
            if cur:
                cur[0].close(); st.setdefault("ready", []).append([cur[1], stage, cur[2], cur[4]])
            st["fileno"] += 1
            path = os.path.join(bdir, "requests", f"{stage}-{st['fileno']:04d}.jsonl")
            cur = files[stage] = [open(path, "w"), path, [], 0, 0.0]
        cur[0].write(line); cur[2].append(tid); cur[3] += len(line)
        cur[4] += len(line) / 4 / 1e6 * pi + OUT_EST[stage] / 1e6 * po  # input tokens ~ characters / 4
    for stage, cur in files.items():
        cur[0].close(); st.setdefault("ready", []).append([cur[1], stage, cur[2], cur[4]])
    # submit built files (also any left from an earlier round that hit the cap or was interrupted)
    keep = []
    for path, stage, tocs, est in st.get("ready", []):
        if a.dry_run:
            print(f"built {os.path.basename(path)}: {len(tocs)} {stage} requests, est ${est:.2f} (not submitted)", file=sys.stderr)
        if a.dry_run or not submit_file(client, st, path, stage, tocs, est, a.model, a.cap):
            keep.append([path, stage, tocs, est])
        save()
    st["ready"] = keep
    save()
    return left


def cmd_batch(a):
    load_env()
    from openai import OpenAI
    client = OpenAI()
    todo, out = run_inputs(a)
    name = f"{a.set}-{os.path.basename(out)}"
    bdir = os.path.join(GRAPHS, "batches", name)
    for d in ("partial", "requests"):
        os.makedirs(os.path.join(bdir, d), exist_ok=True)
    sp = os.path.join(bdir, "state.json")
    st = json.load(open(sp)) if os.path.exists(sp) else {"name": name, "model": a.model, "inflight": {}, "collected": [], "failed": [], "fileno": 0}
    if st["model"] != a.model:
        sys.exit(f"{sp} is for {st['model']}, not {a.model}")
    print(len(todo), "ToCs without a graph in", out, file=sys.stderr)

    def save():
        json.dump(st, open(sp + ".tmp", "w"), indent=1); os.replace(sp + ".tmp", sp)
    while True:
        try:
            left = batch_round(client, a, st, bdir, todo, out, save)
        except Exception as e:  # noqa: BLE001  (a dropped connection must not end an unattended run)
            if not a.wait:
                raise
            print("round failed, retrying next poll:", repr(e)[:200], file=sys.stderr)
            left = 1
        finally:
            save()
        done = sum(os.path.exists(os.path.join(out, t["toc_id"] + ".json")) for t in todo)
        print(time.strftime("%H:%M"), f"written {done}/{len(todo)}, in progress {left}, failed {len(st['failed'])}, "
              f"ledger ${spent():.2f}", file=sys.stderr, flush=True)
        if not left or not a.wait or a.dry_run:
            break
        time.sleep(a.poll)


def cmd_report(a):
    out = os.path.join(GRAPHS, a.set, a.model)
    gs = [json.load(open(os.path.join(out, f))) for f in sorted(os.listdir(out)) if f.endswith(".json") and f != "endpoint_levels.json"]
    oos = [g for g in gs if g.get("out_of_scope")]
    usd_all = sum(g["usage"]["input"] for g in gs) / 1e6 * PRICES.get(a.model.replace("-ctx", ""), (0, 0))[0] + \
        sum(g["usage"]["output"] for g in gs) / 1e6 * PRICES.get(a.model.replace("-ctx", ""), (0, 0))[1]
    print(f"{len(oos)} of {len(gs)} ToCs out of scope (good outcome assumes extinction, takeover or giving up control), "
          f"{sum(g['out_of_scope']['quote_found'] for g in oos)} with the quote found")
    for g in oos:
        print(f"  {g['toc_id']}: {g['out_of_scope']['reason'][:150]}")
    gs = [g for g in gs if not g.get("out_of_scope")]
    n = len(gs)
    nodes = [s for g in gs for s in g["nodes"]]
    edges = [e for g in gs for e in g["edges"]]
    tin = sum(g["usage"]["input"] for g in gs); tout = sum(g["usage"]["output"] for g in gs)
    pi, po = PRICES.get(a.model.replace("-ctx", ""), (0, 0))
    usd = tin / 1e6 * pi + tout / 1e6 * po
    unlinked = sum(1 for g in gs for s in g["nodes"] if not any(s["id"] in (e["from"], e["to"]) for e in g["edges"]))
    print(f"{n} graphs, {len(nodes)} steps ({len(nodes)/max(n,1):.1f} per ToC), {len(edges)} links ({len(edges)/max(n,1):.1f} per ToC)")
    print("step types", dict(collections.Counter(s["type"] for s in nodes)))
    print("step roles", dict(collections.Counter(s.get("role", "untagged") for s in nodes)))
    print(f"steps from document context {sum(s.get('from_context', False) for s in nodes)}")
    print(f"steps inferred {sum(s['inferred'] for s in nodes)}, step quotes found {sum(s['quote_found'] for s in nodes)}/{len(nodes)}")
    print("link relations", dict(collections.Counter(e["relation"] for e in edges)))
    print(f"links inferred {sum(e['inferred'] for e in edges)}, link quotes found {sum(e['quote_found'] for e in edges)}/{len(edges)}, bad ids {sum(not e['valid_ids'] for e in edges)}")
    print(f"steps in no link {unlinked}; graphs with no goal {sum(1 for g in gs if not any(s['type']=='goal' for s in g['nodes']))}")
    print(f"tokens in {tin}, out {tout} (graphs only); ${usd_all:.2f} standard for all {n + len(oos)} ToCs "
          f"(${usd_all/max(n + len(oos),1)*1000:.2f} per 1,000 ToCs; batch is half)")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sample"); s.add_argument("--n", type=int, default=300); s.add_argument("--seed", type=int, default=1); s.add_argument("--set", default="pilot")
    r = sub.add_parser("run"); r.add_argument("--set", default="pilot"); r.add_argument("--model", default="gpt-6.2-sol"); r.add_argument("--workers", type=int, default=16)
    r.add_argument("--context", action="store_true", help="give the extractor the opening of the source document, for the author's stated end point")
    b = sub.add_parser("batch"); b.add_argument("--set", default="pilot"); b.add_argument("--model", default="gpt-6.1-terra")
    b.add_argument("--max-inflight", type=int, default=8000, help="ToCs in flight at once (waves keep the request files and the API queue small)")
    b.add_argument("--context", action="store_true", help="as for run")
    b.add_argument("--wait", action="store_true", help="keep polling and submitting until every ToC is written")
    b.add_argument("--poll", type=int, default=300, help="seconds between rounds with --wait")
    b.add_argument("--cap", type=float, default=1500, help="do not submit a batch that would take the ledger past this many dollars")
    b.add_argument("--dry-run", action="store_true", help="build request files and estimate, submit nothing")
    p = sub.add_parser("report"); p.add_argument("--set", default="pilot"); p.add_argument("--model", default="gpt-6.2-sol")
    a = ap.parse_args()
    {"sample": cmd_sample, "run": cmd_run, "batch": cmd_batch, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    main()
