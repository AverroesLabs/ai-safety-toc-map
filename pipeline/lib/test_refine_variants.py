"""Which judge design moves skip links down correctly? Variants scored on 60 hand-labelled link decisions.

Items: data/graphs/trial8d/link_items.json (one level of the walk: STEP, the author's TARGET, TARGET's children),
built from refine_links.csv; 36 links the first trial moved, 24 it left. Gold: GOLD below, labelled by Claude by
hand on 2026-12-11 (the set of acceptable answers: a child number, or 0 to keep the link at TARGET).

Variants:
  base      the first trial's prompt: pick one child or 0
  rel       pick one child and name its relation; move only for leads_to or way_of
  perchild  name the relation of every child; move to the best child that STEP leads to or is a way of
  verify    rel, then a second call checks the pick ("is STEP -> CHILD -> TARGET a fair reading?")
  rel-sol   rel on gpt-6.2-sol
  rel-vote  rel three times; move only if 2 of 3 agree on the child

Usage: .venv/bin/python scripts/phase3/test_refine_variants.py [--variants base,rel,...]
"""
import argparse, collections, json, os, sys
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
GOLD = {1: {2, 0}, 2: {5}, 3: {2, 0}, 4: {7}, 5: {0, 1}, 6: {5, 0}, 7: {6}, 8: {1}, 9: {1, 0}, 10: {6, 0}, 11: {0}, 12: {1},
        13: {0}, 14: {0}, 15: {1}, 16: {3}, 17: {7, 0}, 18: {4}, 19: {1, 6}, 20: {1, 3}, 21: {0}, 22: {5}, 23: {3},
        24: {1, 13}, 25: {1, 2, 0}, 26: {1, 0}, 27: {8}, 28: {2}, 29: {2, 3}, 30: {1, 6}, 31: {2}, 32: {3}, 33: {2, 0},
        34: {3}, 35: {3}, 36: {3}, 37: {1, 0}, 38: {0}, 39: {0}, 40: {0, 1}, 41: {1, 0}, 42: {0}, 43: {0}, 44: {0},
        45: {0, 2}, 46: {3, 4, 0}, 47: {5}, 48: {0, 3}, 49: {0}, 50: {0}, 51: {1, 6}, 52: {0}, 53: {0, 4}, 54: {1, 0},
        55: {0}, 56: {4, 0}, 57: {0, 4}, 58: {0}, 59: {15}, 60: {0}}

BASE = """A map of AI safety work has nodes linked by "leads to": each child of a node leads to it or is one specific way of achieving it. An author's theory of change says STEP leads to TARGET, but authors often skip steps in between. Below are TARGET's children in the map. Pick the ONE child that STEP leads to (brings it about, makes it possible, or is a specific way of achieving it), so that the link can be made more specific. Pick 0 if STEP leads to none of them directly and only to TARGET as a whole, if the child is broader than STEP's real effect, or if the child is a different method for the same end. Pick a child only when the step plainly leads to it; do not pick a child that STEP merely resembles."""
REL_DEF = """Relations of STEP to a child:
- leads_to: STEP brings the child about or makes it more likely; STEP comes before the child on the route ("Monitors flag harmful actions" leads_to "Harmful actions are blocked").
- way_of: STEP is one specific way of doing or achieving the child; the child is the broader category STEP belongs to ("Classifiers score agent behaviour" is a way_of "Black-box monitoring: AI actions are checked").
- same: the child says the same as STEP.
- alternative: the child is another method, actor or case aiming at the same end, not something STEP produces ("Red teams choose coup instructions" vs "Red teams restrict training in some skills").
- narrower: the child is a more specific case than anything STEP implies (it adds a place, actor, setting or mechanism STEP does not imply: "evaluations of AI speeding up research" vs "A US-China speed limit is verified").
- upstream: the child comes before STEP on the route or is needed for it.
- unrelated."""
REL = """A map of AI safety work has nodes linked by "leads to": each child of a node leads to it or is one specific way of achieving it. An author's theory of change says STEP leads to TARGET, but authors often skip steps in between, so we want the most specific node STEP really leads to. Below are TARGET's children in the map.

""" + REL_DEF + """

Give the ONE child that fits STEP best and its relation. The link moves to that child only if the relation is leads_to or way_of, so name the relation honestly. Give child 0 and relation none if no child is a leads_to or way_of."""
REL_S = {"type": "object", "additionalProperties": False, "required": ["why", "child", "relation"], "properties": {
    "why": {"type": "string"}, "child": {"type": "integer"},
    "relation": {"type": "string", "enum": ["leads_to", "way_of", "same", "alternative", "narrower", "upstream", "unrelated", "none"]}}}
REL2 = REL.replace("- same: the child says the same as STEP.", "- same: the child says the same as STEP, or describes the same activity or state from another angle, even if slightly narrower or broader (\"Organizers convene other experts\" and \"Organizers convene AI control researchers\"). A same child is a duplicate, never a place to move the link.").replace("- alternative: the child is another method, actor or case aiming at the same end, not something STEP produces", "- alternative: the child is another method, actor or case aiming at the same end, or another part or property of the same goal (\"reasoning stays monitorable\" vs \"monitors resist evasion\"), not something STEP produces") + """

Test before answering leads_to: would the author, reading STEP -> CHILD, agree that STEP produces CHILD? If CHILD could just as well be listed beside STEP as another item, it is an alternative. Prefer the most specific child that passes."""
PER = """A map of AI safety work has nodes linked by "leads to": each child of a node leads to it or is one specific way of achieving it. An author's theory of change says STEP leads to TARGET, but authors often skip steps in between, so we want the most specific node STEP really leads to. Below are TARGET's children in the map. For EVERY child, give its relation to STEP.

""" + REL_DEF + """

Then give best: the number of the child STEP most directly leads to or is a way of (0 if none is leads_to or way_of)."""
PER_S = {"type": "object", "additionalProperties": False, "required": ["relations", "best"], "properties": {
    "relations": {"type": "array", "items": {"type": "object", "additionalProperties": False, "required": ["n", "relation"], "properties": {
        "n": {"type": "integer"}, "relation": {"type": "string", "enum": ["leads_to", "way_of", "same", "alternative", "narrower", "upstream", "unrelated"]}}}},
    "best": {"type": "integer"}}}
VER = """An author's theory of change says STEP leads to TARGET. We propose to make the link more specific: STEP -> CHILD -> TARGET. Accept only if STEP really brings CHILD about or is one specific way of achieving CHILD, by the author's own meaning. Reject if CHILD is another method for the same end, a narrower case than STEP implies, the same as STEP, or something that comes before STEP."""
VER_S = {"type": "object", "additionalProperties": False, "required": ["why", "accept"], "properties": {"why": {"type": "string"}, "accept": {"type": "boolean"}}}
PI = {"gpt-6.1-terra": (1.0, 5.0), "gpt-6.2-sol": (2.0, 10.0)}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--variants", default="base,rel,perchild,verify,rel-sol,rel-vote")
    a = ap.parse_args()
    items = json.load(open(os.path.join(ROOT, "data", "graphs", "trial8d", "link_items.json")))
    from openai import OpenAI
    for line in open(os.path.join(ROOT, ".env")):
        if line.startswith("OPENAI_API_KEY="):
            os.environ.setdefault("OPENAI_API_KEY", line.strip().split("=", 1)[1].strip('"'))
    client = OpenAI()
    cost = collections.Counter()

    def call(model, inst, u, schema, tag):
        for _ in range(4):
            try:
                r = client.responses.create(model=model, instructions=inst, input=u, reasoning={"effort": "low"},
                                            text={"format": {"type": "json_schema", "name": "x", "schema": schema, "strict": True}})
                pi, po = PI[model]
                cost[tag] += r.usage.input_tokens / 1e6 * pi + r.usage.output_tokens / 1e6 * po
                return json.loads(r.output_text)
            except Exception:  # noqa: BLE001
                pass
        return None

    def text(it):
        return (f"STEP: {it['step']}\nAuthor's words: {it['quote']}\n"
                f"Author's steps leading to it: {'; '.join(it['before']) or '(none)'}\nAuthor's steps it leads to: {'; '.join(it['after'])}\n\n"
                f"TARGET: {it['target']}  [-> {' -> '.join(p[:40] for p in it['target_path']) or '(top)'}]\nCHILDREN:\n" +
                "\n".join(f"{i + 1}. {l}" for i, (_, l) in enumerate(it["children"])))

    def rel_pick(it, model="gpt-6.1-terra", tag="rel", inst=None):
        r = call(model, inst or REL, text(it), REL_S, tag)
        if not r or r["relation"] not in ("leads_to", "way_of") or not 1 <= r["child"] <= len(it["children"]):
            return 0
        return r["child"]

    def run(v, it):
        if v == "base":
            r = call("gpt-6.1-terra", BASE, text(it), {"type": "object", "additionalProperties": False, "required": ["child", "why"],
                     "properties": {"child": {"type": "integer"}, "why": {"type": "string"}}}, v)
            return r["child"] if r and 1 <= r["child"] <= len(it["children"]) else 0
        if v == "rel":
            return rel_pick(it)
        if v == "rel2":
            return rel_pick(it, tag=v, inst=REL2)
        if v == "rel2-vote":
            picks = [rel_pick(it, tag=v, inst=REL2) for _ in range(3)]
            k, n = collections.Counter(picks).most_common(1)[0]
            return k if n >= 2 else 0
        if v == "rel-sol":
            return rel_pick(it, "gpt-6.2-sol", v)
        if v == "rel-vote":
            picks = [rel_pick(it, tag=v) for _ in range(3)]
            k, n = collections.Counter(picks).most_common(1)[0]
            return k if n >= 2 else 0
        if v == "perchild":
            r = call("gpt-6.1-terra", PER, text(it), PER_S, v)
            if not r:
                return 0
            ok = {x["n"] for x in r["relations"] if x["relation"] in ("leads_to", "way_of")}
            return r["best"] if r["best"] in ok and 1 <= r["best"] <= len(it["children"]) else 0
        if v == "verify":
            k = rel_pick(it, tag=v)
            if not k:
                return 0
            u = (f"STEP: {it['step']}\nAuthor's words: {it['quote']}\nAuthor's steps it leads to: {'; '.join(it['after'])}\n\n"
                 f"CHILD: {it['children'][k - 1][1]}\nTARGET: {it['target']}")
            r = call("gpt-6.1-terra", VER, u, VER_S, v)
            return k if r and r["accept"] else 0

    res = {}
    for v in a.variants.split(","):
        with ThreadPoolExecutor(16) as ex:
            res[v] = list(ex.map(lambda it: run(v, it), items))
    print(f"{'variant':10s} correct  wrong-move  missed-move  moved  cost")
    for v, picks in res.items():
        ok = wrong = missed = moved = 0
        for it, p in zip(items, picks):
            g = GOLD[it["id"]]
            ok += p in g; moved += p != 0
            wrong += p != 0 and p not in g
            missed += p == 0 and 0 not in g
        print(f"{v:10s} {ok:3d}/60   {wrong:5d}      {missed:5d}      {moved:4d}  ${cost[v]:.2f}")
    json.dump({v: p for v, p in res.items()}, open(os.path.join(ROOT, "data", "graphs", "trial8d", "link_variants.json"), "w"))
    base = res.get("base") or [0] * 60
    print(f"\ngold: {sum(0 not in GOLD[i['id']] for i in items)} items must move, {sum(GOLD[i['id']] == {0} for i in items)} must stay")
    print("first-trial picks (baseline_first) scored:",
          sum((([k + 1 for k, (_, l) in enumerate(i['children']) if l[:50] == i['baseline_first'][:50]] or [0])[0]) in GOLD[i['id']] for i in items), "/60")


if __name__ == "__main__":
    main()
