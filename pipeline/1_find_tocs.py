"""Round 2: have a model read every document and pull out every AI safety theory-of-change claim word for word.

Usage:
  python3 pipeline/1_find_tocs.py pilot SITE ID [ID ...] [--model M]   # synchronous, prints results
  python3 pipeline/1_find_tocs.py build SITE [--model M] [--limit N]   # write batch JSONL file(s)
  python3 pipeline/1_find_tocs.py submit FILE                           # upload + start an OpenAI batch
  python3 pipeline/1_find_tocs.py collect BATCH_ID SITE                 # download results -> data/r2/results/
  python3 pipeline/1_find_tocs.py estimate SITE [--model M]             # cost estimate before spending

Documents come from data/corpus/<site>/<id>.json (fields: url, title, author, postedAt, markdown).
Every passage the model returns is located in the source text by scripts/r2/verbatim.py; the stored
text is the source's own span, never the model's copy, and passages that cannot be found are dropped.
Reads OPENAI_API_KEY from .env.
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "lib"))
import argparse, glob, json, os, sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
CORPUS = os.path.join(ROOT, "data", "corpus")
RESULTS = os.path.join(ROOT, "data", "r2", "results")
BATCHES = os.path.join(ROOT, "data", "r2", "batches")
DEFAULT_MODEL = "gpt-6.2-sol"
MAX_CHARS = 120_000          # longer documents are split into overlapping chunks
PRICES = {"gpt-6.2-sol": (2.0, 10.0), "gpt-6.2-astra": (8.0, 40.0), "gpt-6.1-terra": (1.0, 5.0), "gpt-6-luna": (0.10, 0.50)}  # $/1M in, out (standard)

INSTRUCTIONS = """You are helping build a complete collection of theories of change (ToCs) for AI safety.

Read the document and find EVERY passage where the author states or argues how some work, intervention, research direction, project, organisation, policy, institution or action would reduce risk from advanced AI (or make the transition to advanced AI go well) through at least one intermediate step or mechanism.

Count both kinds:
- explicit: a section or sentence framed as a theory of change, theory of impact, path to impact, plan, strategy, "how this helps", "why this matters", "the case for X", victory condition.
- implicit: an argument, anywhere in the text, that doing X would lead to Y which reduces risk. Examples: "if labs had to show replicated evidence before deploying, unsafe models would be caught earlier"; "control techniques let us use untrusted models to do safety research before we can align them"; "funding replications prevents the field from building on false results, so safety techniques that look good actually work". These are often in introductions, motivation sections, conclusions, or in passing, with no ToC vocabulary at all.

Do NOT count: risk arguments that name no intervention; technical results with no claim about how they reduce risk; a bare "this is important for safety" with no mechanism; lists of other people's work with no route to impact; fiction unless it states a plan; routes whose end point is not reduced risk from advanced AI (e.g. ordinary product quality, deepfake law, general science) unless the author ties them to AI risk.

Granularity: one item per distinct route to reduced AI risk that the author argues for. Do not split one approach into its implementation details: the components of a single approach (individual techniques, sub-steps, design choices) belong inside that approach's item, unless the author separately argues that a component reduces risk by its own route. A post that argues for one agenda usually has one to five items, not dozens.

For each distinct ToC, copy the passage(s) that state it EXACTLY as they appear in the document: same words, same order, same punctuation, no paraphrase, no ellipses inside a passage. Copy whole sentences. If a ToC is stated across separate places, give each place as its own passage. Prefer the full statement of the route (all its steps) over one sentence of it, but do not copy surrounding material that is not part of the route. Several ToCs in one document (e.g. one per agenda or per project) are separate items.

If the document has no ToC, return an empty list. Do not invent ToCs that the text does not state."""

SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["tocs"],
    "properties": {
        "tocs": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["passages", "intervention", "outcome", "route_summary", "whose", "voice", "scope", "explicitness", "confidence"],
                "properties": {
                    "passages": {"type": "array", "items": {"type": "string"}, "description": "Exact verbatim copies from the document"},
                    "intervention": {"type": "string", "description": "The work or action, in a few words"},
                    "outcome": {"type": "string", "description": "The risk reduction or good outcome it leads to, in a few words"},
                    "route_summary": {"type": "string", "description": "One sentence: intervention -> steps -> outcome (for search and deduplication; not stored as the ToC)"},
                    "whose": {"type": "string", "description": "Whose ToC this is: the author, their organisation, or another named person or organisation"},
                    "voice": {"type": "string", "enum": ["own", "describing_other", "critiquing_other"], "description": "own = the author's/org's own ToC; describing_other = summarising someone else's; critiquing_other = stating someone else's ToC in order to criticise it"},
                    "scope": {"type": "string", "enum": ["field", "org", "agenda", "project", "plan"]},
                    "explicitness": {"type": "string", "enum": ["explicit", "implicit"]},
                    "confidence": {"type": "number", "description": "0-1: how clearly this passage states a route from intervention to reduced AI risk"},
                },
            },
        }
    },
}


SCREEN_MODEL = "gpt-6-luna"
SCREEN = os.path.join(ROOT, "data", "r2", "screen")
SCREEN_INSTRUCTIONS = """Does this document contain any passage where someone states or argues how some work, intervention, research, project, organisation, policy or action would reduce risk from advanced AI (or help the transition to advanced AI go well) through some mechanism? Count implicit arguments too ("doing X lets us Y, which prevents Z"). Answer yes when in doubt; a later reader will check. Answer no only for documents with no such passage (e.g. team pages, event listings, unrelated topics, pure technical results with no safety motivation)."""
SCREEN_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["has_toc"], "properties": {"has_toc": {"type": "boolean"}}}


def screen_body(doc, model):
    text = (doc.get("markdown") or "")[:60_000]
    return {"model": model, "instructions": SCREEN_INSTRUCTIONS, "input": user_message(doc, text, 0, 1),
            "reasoning": {"effort": "low"}, "max_output_tokens": 2000,
            "text": {"format": {"type": "json_schema", "name": "screen", "schema": SCREEN_SCHEMA, "strict": True}}}


def screened_ids(site):
    p = os.path.join(SCREEN, site + ".jsonl")
    if not os.path.exists(p):
        return None
    return {json.loads(l)["id"] for l in open(p) if json.loads(l)["has_toc"]}


def load_env():
    p = os.path.join(ROOT, ".env")
    if os.path.exists(p):
        for line in open(p):
            if "=" in line and not line.startswith("#"):
                k, v = line.strip().split("=", 1)
                os.environ.setdefault(k, v)


def doc_chunks(doc):
    text = doc.get("markdown") or ""
    if len(text) <= MAX_CHARS:
        return [text]
    step = MAX_CHARS - 10_000
    return [text[i:i + MAX_CHARS] for i in range(0, len(text), step)]


def user_message(doc, chunk, part, nparts):
    head = f"Title: {doc.get('title','')}\nAuthor: {doc.get('author','')}\nDate: {doc.get('postedAt','')}\nURL: {doc.get('url','')}\n"
    if nparts > 1:
        head += f"(Part {part + 1} of {nparts} of a long document; passages that start in this part count.)\n"
    return head + "\n---\n\n" + chunk


def request_body(doc, chunk, part, nparts, model):
    return {
        "model": model,
        "instructions": INSTRUCTIONS,
        "input": user_message(doc, chunk, part, nparts),
        "reasoning": {"effort": "low"},
        "text": {"format": {"type": "json_schema", "name": "tocs", "schema": SCHEMA, "strict": True}},
        "max_output_tokens": 16000,
    }


def load_doc(site, did):
    return json.load(open(os.path.join(CORPUS, site, did + ".json")))


def all_docs(site):
    for p in sorted(glob.glob(os.path.join(CORPUS, site, "*.json"))):
        if p.endswith("ai_tags.json"):
            continue
        yield json.load(open(p))


def save_result(site, doc_id, part, parsed, usage, model):
    from verbatim import locate  # noqa: E402
    doc = load_doc(site, doc_id)
    for toc in parsed.get("tocs", []):
        located = [locate(p, doc.get("markdown") or "") for p in toc["passages"]]
        toc["source_spans"] = [l for l in located if l]
        toc["unmatched_passages"] = [p for p, l in zip(toc["passages"], located) if not l]
    os.makedirs(os.path.join(RESULTS, site), exist_ok=True)
    out = {"id": doc_id, "part": part, "model": model, "usage": usage, **parsed}
    json.dump(out, open(os.path.join(RESULTS, site, f"{doc_id}.{part}.json"), "w"), indent=1)
    return out


def cmd_pilot(a):
    from openai import OpenAI
    client = OpenAI()
    for did in a.ids:
        doc = load_doc(a.site, did)
        chunks = doc_chunks(doc)
        for i, ch in enumerate(chunks):
            r = client.responses.create(**request_body(doc, ch, i, len(chunks), a.model))
            parsed = json.loads(r.output_text)
            usage = {"input": r.usage.input_tokens, "output": r.usage.output_tokens}
            out = save_result(a.site, did, i, parsed, usage, a.model)
            print(f"== {did} part {i}: {doc['title'][:70]}  tokens in/out {usage['input']}/{usage['output']}")
            for t in out["tocs"]:
                ok = len(t["source_spans"]); bad = len(t["unmatched_passages"])
                print(f"  [{t['explicitness']}/{t['voice']}/{t['scope']} conf {t['confidence']}] {t['route_summary'][:150]}  (passages matched {ok}, unmatched {bad})")


def cmd_build(a):
    os.makedirs(BATCHES, exist_ok=True)
    done = {os.path.basename(p).rsplit(".", 2)[0] for p in glob.glob(os.path.join(RESULTS, a.site, "*.json"))}
    if a.stage == "screen":
        sp = os.path.join(SCREEN, a.site + ".jsonl")
        done = {json.loads(l)["id"] for l in open(sp)} if os.path.exists(sp) else set()
    keep = screened_ids(a.site) if a.screened else None
    model = SCREEN_MODEL if a.stage == "screen" else a.model
    n, fileno, size = 0, 0, 0
    path = lambda k: os.path.join(BATCHES, f"{a.site}-{a.stage}-{model}-{k:03d}.jsonl")
    f = open(path(fileno), "w")
    for doc in all_docs(a.site):
        if doc["_id"] in done or not (doc.get("markdown") or "").strip() or (keep is not None and doc["_id"] not in keep):
            continue
        if a.stage == "screen":
            line = json.dumps({"custom_id": f"S|{a.site}|{doc['_id']}|0", "method": "POST", "url": "/v1/responses", "body": screen_body(doc, model)})
            f.write(line + "\n"); size += len(line); n += 1
            if size > 180_000_000 or n % 40_000 == 0:
                f.close(); fileno += 1; size = 0; f = open(path(fileno), "w")
            continue
        chunks = doc_chunks(doc)
        for i, ch in enumerate(chunks):
            line = json.dumps({"custom_id": f"{a.site}|{doc['_id']}|{i}", "method": "POST", "url": "/v1/responses",
                               "body": request_body(doc, ch, i, len(chunks), model)})
            if size + len(line) > 180_000_000 or n and n % 40_000 == 0:  # stay under batch file limits
                f.close(); fileno += 1; size = 0; f = open(path(fileno), "w")
            f.write(line + "\n"); size += len(line); n += 1
        if a.limit and n >= a.limit:
            break
    f.close()
    print(n, "requests in", fileno + 1, "file(s):", path(0), "...")


def cmd_estimate(a):
    chars = sum(len(c) for d in all_docs(a.site) for c in doc_chunks(d))
    docs = sum(1 for _ in all_docs(a.site))
    tin = chars / 4 + docs * 700
    tout = docs * 900  # reasoning at low effort + JSON; measured in the pilot
    pi, po = PRICES[a.model]
    print(f"{docs} docs, ~{tin/1e6:.1f}M input tokens, ~{tout/1e6:.1f}M output tokens; "
          f"{a.model} standard ${tin/1e6*pi + tout/1e6*po:.0f}, batch ${(tin/1e6*pi + tout/1e6*po)/2:.0f}")


def cmd_submit(a):
    from openai import OpenAI
    client = OpenAI()
    up = client.files.create(file=open(a.file, "rb"), purpose="batch")
    b = client.batches.create(input_file_id=up.id, endpoint="/v1/responses", completion_window="24h")
    print(b.id, b.status)
    with open(os.path.join(BATCHES, "submitted.jsonl"), "a") as log:
        log.write(json.dumps({"batch": b.id, "file": a.file}) + "\n")


def cmd_collect(a):
    from openai import OpenAI
    client = OpenAI()
    b = client.batches.retrieve(a.batch_id)
    print(b.status, b.request_counts)
    if b.status != "completed":
        return
    ok = err = 0
    for line in client.files.content(b.output_file_id).text.splitlines():
        r = json.loads(line)
        cid = r["custom_id"]
        body = (r.get("response") or {}).get("body") or {}
        try:
            text = next(c["text"] for o in body["output"] if o["type"] == "message" for c in o["content"] if c["type"] == "output_text")
            if cid.startswith("S|"):
                _, site, did, _ = cid.split("|")
                os.makedirs(SCREEN, exist_ok=True)
                with open(os.path.join(SCREEN, site + ".jsonl"), "a") as sf:
                    sf.write(json.dumps({"id": did, "has_toc": json.loads(text)["has_toc"]}) + "\n")
                ok += 1
                continue
            site, did, part = cid.split("|")
            u = body.get("usage", {})
            save_result(site, did, int(part), json.loads(text), {"input": u.get("input_tokens"), "output": u.get("output_tokens")}, body.get("model"))
            ok += 1
        except Exception as e:  # noqa: BLE001
            err += 1
            print("failed", r["custom_id"], str(e)[:120], file=sys.stderr)
    print(ok, "saved,", err, "failed (rerun build to retry them)")


def main():
    load_env()
    sys.path.insert(0, os.path.dirname(__file__))
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("pilot"); p.add_argument("site"); p.add_argument("ids", nargs="+"); p.add_argument("--model", default=DEFAULT_MODEL)
    p = sub.add_parser("build"); p.add_argument("site"); p.add_argument("--model", default=DEFAULT_MODEL); p.add_argument("--limit", type=int, default=0)
    p.add_argument("--stage", choices=["extract", "screen"], default="extract"); p.add_argument("--screened", action="store_true", help="only documents the screen passed")
    p = sub.add_parser("estimate"); p.add_argument("site"); p.add_argument("--model", default=DEFAULT_MODEL)
    p = sub.add_parser("submit"); p.add_argument("file")
    p = sub.add_parser("collect"); p.add_argument("batch_id"); p.add_argument("site", nargs="?")
    a = ap.parse_args()
    {"pilot": cmd_pilot, "build": cmd_build, "estimate": cmd_estimate, "submit": cmd_submit, "collect": cmd_collect}[a.cmd](a)


if __name__ == "__main__":
    main()
