"""Judge prompts from the quality loop (research_notes/quality-loop.md, 2026-12-19).

The first-generation checks (audit_sample.REV, VAG; cleanup_pass HOME; wide_nodes NEST) saw labels only and read
"leads to" as "guarantees". Read by hand on the full map, their changes were right 14-32 times in 40. These versions show
the authors' own words, say what a link in an author's chain means, and default to leaving the author's structure alone.
"""


def _q(n, k=260):
    q = next((s.get("quote", "") for s in n.get("sources", []) if s.get("quote")), "")
    return q[:k].replace("\n", " ")


def _src(n):
    s = next(iter(n.get("sources", [])), None)
    return f'"{s.get("title", "")[:90]}" ({s.get("by", "")[:40]})' if s else "(model-made node)"


LINK2 = """You check one link in a map of AI safety theories of change. The author of a theory of change linked step A to
step B, meaning: A helps bring B about. In these maps that covers A causing B, enabling it, making it more likely, being one
part or stage of it, a precondition for it, or one specific way or case of achieving it. A does not have to guarantee B.
You see each step's label and the author's own words.
- "keep": A helps bring B about in this sense, as the author presents it (this is the usual case).
- "reverse": the link plainly runs the other way: B is a part, stage or specific case of A, or B brings A about, and A
  does nothing toward B.
- "unrelated": A does nothing toward B: they are alternatives, opposites, or separate pieces of work with no route from A
  to B even in the author's reasoning.
When in doubt, answer "keep"."""
LINK2_S = {"type": "object", "additionalProperties": False, "required": ["why", "verdict"], "properties": {
    "why": {"type": "string"}, "verdict": {"type": "string", "enum": ["keep", "reverse", "unrelated"]}}}


def link_user(a, b):
    return (f"Source: {_src(a)}\n\nA: {a['label']}\n   author's words: {_q(a)}\n\n"
            f"B: {b['label']}\n   author's words: {_q(b)}")


VAG2 = """A map of AI safety work has hand-written nodes and, beneath them, steps from authors' theories of change. Other
steps hang under the STEP below because they lead to it. Should the STEP stay a parent?
- "vague": the STEP names no concrete change at all: no identifiable actor doing something identifiable and no identifiable
  state of the world ("AI governance is effective", "Things go better", "Developers improve AI systems", "Progress is
  made"). A broad but concrete aim is NOT vague ("Attackers cannot steal AI systems", "Countries implement an AI safety
  treaty", "Practitioners improve biosecurity"), even when the steps beneath it are more specific: that is what a parent
  is for.
- "restates": the STEP says the same thing as the hand-written node above it, in other words. A narrower part of that
  node is not a restatement.
- "useful": otherwise."""
VAG2_S = {"type": "object", "additionalProperties": False, "required": ["why", "verdict"], "properties": {
    "why": {"type": "string"}, "verdict": {"type": "string", "enum": ["useful", "vague", "restates"]}}}


def vague_user(step, hb, kids, kid_hint=""):
    ks = [k["label"] for k in kids] or ([kid_hint] if kid_hint else [])
    return (f"STEP: {step['label']}\n   author's words: {_q(step)}\nHand-written node above it: "
            f"{hb['label'] if hb else '(none)'}\nSteps under it: " + "; ".join(ks))


HOME2 = """A map of AI safety work places each step under the node whose area of work it is part of, or which it leads to,
as specifically as possible. Which of the two homes below is better for the STEP? Answer "first" or "second", or "same"
if neither is clearly better (both fit about equally, or both fit badly)."""
HOME2_S = {"type": "object", "additionalProperties": False, "required": ["why", "better"], "properties": {
    "why": {"type": "string"}, "better": {"type": "string", "enum": ["first", "second", "same"]}}}


def home2_user(step, h1, h2, p1="", p2=""):
    return (f"STEP: {step['label']}\n   author's words: {_q(step)}\n\nFIRST HOME: {h1['label']}\n   (path: {p1})\n"
            f"SECOND HOME: {h2['label']}\n   (path: {p2})")


NEST2 = """A map of AI safety work places steps under the node they serve. Steps A and B sit side by side under the same
NODE, from different authors. Should A sit under B? Answer "a_under_b" only if A clearly helps bring B about (causes,
enables or makes it more likely) or A is one specific case or way of achieving B, so a reader looking for B would expect A
beneath it. Answer "b_under_a" if that holds the other way. Answer "neither" if they are parallel or alternative pieces of
work, merely related or on the same topic, if the link is a stretch, or if the would-be parent is vague or only restates
the NODE."""
NEST2_S = {"type": "object", "additionalProperties": False, "required": ["why", "answer"], "properties": {
    "why": {"type": "string"}, "answer": {"type": "string", "enum": ["a_under_b", "b_under_a", "neither"]}}}


def nest_user(node_label, a, b):
    return (f"NODE: {node_label}\n\nA: {a['label']}\n   author's words: {_q(a, 200)}\n"
            f"B: {b['label']}\n   author's words: {_q(b, 200)}")


LINK3 = """You check one link in a map of AI safety theories of change. An extractor read an author's theory of change and
linked step A to step B. In the map, A -> B means A helps bring B about: it causes or enables B, makes it more likely, is
one stage or part of achieving B, or is one specific case or way of achieving B. You see each step's label and the
author's own words. Which describes the relation between A and B best?
- "a_to_b": A helps bring B about in that sense (A may be narrower, earlier, or one ingredient of B).
- "b_to_a": the other way round: B is the narrower case, the earlier stage or the ingredient, and helps bring A about.
- "parallel": A and B are separate items side by side: alternatives, items of one list, or two things that each serve some
  third aim, with neither leading to the other.
- "unrelated": no meaningful relation."""
LINK3_S = {"type": "object", "additionalProperties": False, "required": ["why", "relation"], "properties": {
    "why": {"type": "string"}, "relation": {"type": "string", "enum": ["a_to_b", "b_to_a", "parallel", "unrelated"]}}}


LINK4 = """An extractor read an author's theory of change (the PASSAGE) and turned it into steps, linking step A to step B,
which in the map means: A helps bring B about (causes, enables or makes it more likely, is one stage or part of achieving
B, or is one specific way of achieving it). Is that link faithful to the passage?
- "stated": the passage presents A as leading to B in that sense, explicitly or by clear implication of its reasoning.
- "reversed": the passage presents it the other way round: B leads to A, or B is a part, stage or specific way of A.
- "listed": the passage only puts A and B side by side (items of a list, alternatives, separate parts of one plan, or two
  things that each serve some other aim); the chain from A to B is the extractor's, not the author's.
Judge by the passage, not by whether the link is plausible in general."""
LINK4_S = {"type": "object", "additionalProperties": False, "required": ["why", "verdict"], "properties": {
    "why": {"type": "string"}, "verdict": {"type": "string", "enum": ["stated", "reversed", "listed"]}}}


def link4_user(a, b, passage, title=""):
    p = passage if len(passage) <= 4000 else passage[:4000] + " [...]"
    return (f"PASSAGE (from \"{title[:100]}\"):\n<<<\n{p}\n>>>\n\nA: {a['label']}\n   quote: {_q(a, 200)}\n"
            f"B: {b['label']}\n   quote: {_q(b, 200)}")


def load_passages(path, toc_ids):
    """{toc_id: (title, text)} for these ToCs from the release file (it has NUL bytes in places)."""
    import csv
    csv.field_size_limit(10 ** 9)
    need, out = set(toc_ids), {}
    for r in csv.DictReader(l.replace("\0", "") for l in open(path, errors="replace")):
        if r["toc_id"] in need:
            out[r["toc_id"]] = (r["title"], r["text"])
    return out


LINK5 = """An extractor read an author's theory of change (the PASSAGE) and turned it into steps, linking step A to step B,
which in the map means: A helps bring B about. Is that link faithful to the passage?
- "stated": the passage gives a reason to think A helps bring B about: A causes, enables or makes B more likely; A is a
  precondition, input or resource for B; A is an earlier stage of a process or procedure that produces B; A is one part,
  case or way of achieving B. The link may be implicit in the author's reasoning.
- "reversed": the passage presents it the other way round: B helps bring A about, or B is a part, case or way of A.
- "listed": the passage gives no reason to think A helps B: they are alternatives, separate items of one list or plan
  that do not depend on each other, a finding and its consequence with no help from A, or unrelated.
Judge by the passage, not by plausibility in general. When A plausibly feeds B within the author's own plan, answer
"stated"."""
LINK5_S = LINK4_S


RESTATE2 = """A map of AI safety work has hand-written nodes. An author's step was merged into the hand-written NODE because a
judge thought it only restated the node. Was that right?
- "same": the STEP says what the NODE says, in other words; a reader of the node loses nothing without the step.
- "narrower": the STEP names something the node does not: a specific actor, mechanism, method, domain, kind of system or
  case ("Robots are easier for humans to control" under "AI systems do not escape human control"), so it should be a
  step of its own beneath the node.
- "different": the STEP is about something else."""
RESTATE2_S = {"type": "object", "additionalProperties": False, "required": ["why", "verdict"], "properties": {
    "why": {"type": "string"}, "verdict": {"type": "string", "enum": ["same", "narrower", "different"]}}}


def restate2_user(step_label, step_quote, node):
    return (f"STEP: {step_label}\n   author's words: {step_quote[:260]}\n\nNODE: {node['label']}\n"
            f"   note: {str(node.get('description', ''))[:300]}")
