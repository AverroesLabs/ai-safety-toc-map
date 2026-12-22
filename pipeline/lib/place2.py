"""Build the map by greedy, confidence-ordered insertion under the taxonomy (Jason's design, 2026-12-07).

Usage: .venv/bin/python scripts/phase3/place2.py --set trial2 [--graph-model gpt-6.1-terra-ctx] [--limit-tocs N]
                                                  [--per-round 30] [--judge gpt-6.1-terra]

Replaces merge -> fill -> organize -> place. Starts from the per-ToC graphs (data/graphs/<set>/<graph-model>/),
with the hand-built taxonomy as the fixed top (data/taxonomy/taxonomy-v1.json).

1. Pool: every extracted step. Steps with identical wording are joined first. Steps that only work against
   others are kept out (their claims go in the notes of the step they work against). A screen keeps steps too
   vague to place out of the pool (listed in vague.csv).
2. Scoring: for each step in the pool, the candidate parents are the tree nodes nearest by embedding, the top
   taxonomy nodes, and wherever the author's own next steps already sit. A judge, given the step with its
   author's neighbouring steps, says which candidate (if any) it is the SAME as, with a confidence, and gives up
   to three candidate parents with a closeness score: 1 = the step leads directly to it or is a direct narrower
   case of it, lower = steps are missing in between or the parent is much broader. Author links are evidence
   for the judge, not edges.
3. Rounds: the most confident actions across the pool are applied first (up to --per-round per round, one per
   step). SAME merges the step into the node (generous: from --same-at). Otherwise the step is attached under
   its best parent, and an insertion check moves any of that parent's existing children that belong under the
   new step instead. Steps whose candidates are affected are re-scored, so they can attach to the newest node.
   Small gaps score highest, so specific steps go in first and broad goals last.
4. Splits: when a node has 8 or more steps directly beneath it, a split into recognised method families is
   proposed (names from data/taxonomy/research-areas.csv first) and applied at once as model-made group nodes.
   Taxonomy nodes themselves are never changed.
Since 2026-12-08 (trial4): catch-all goals join the top node they restate, by rule; before a step attaches under a
   hand-built node, a restatement check (majority of --votes, with the node's other names from aliases.json) can merge
   it instead; written bridge steps attach only at --gap-at or closer, and gaps straight to the top go to "needs a
   home"; splits choose one dimension, short labels and no "core" group, then leftovers are re-filed (all judges agree)
   and groups that restate their parent or hold under 2 members are dissolved.
Since 2026-12-09 (trial5): catch-all goals can also join Control, Alignment, or Support's "Time and labour" (general "more
   safety research"); the restatement check also tries the 2 hand-built nodes nearest in wording; vague-risk steps are
   screened out; within Support the most specific node is preferred; support links never point at the top two levels;
   groups are checked against their parent and the node above (GSTRICT); worked examples span the map; --cache per run.
Since 2026-12-10 (trial7): a step joins the Support branch only if a judge calls it an input rather than specific
   safety work (SUPGUARD); trial6 let two control-research subtrees in. Risk statements merge into the node covering
   their risk (RISK_RULE, rule A).
Since 2026-12-10 (gen1f, Jason): --none-fits lets the judge say a step's home is missing from the map or out of scope;
   such steps are held aside (never forced under something broad), scored once more at the end, and written to
   none_fits.csv for review. --dim-check: when a step is narrower than a node, a judge compares it with the node's
   children and their dimension (data/taxonomy/axis-audit.json for hand-built nodes; otherwise the judge names it): it walks
   down into a child it falls within, becomes a new child if it is a new value along that dimension, or, if it is the
   node's own aim narrowed along a different dimension (one threat, sector, actor), merges into the node as a tagged
   variant (dim_variants.csv). Means that cut across the children attach and are flagged (dim_breaks.csv).
   The same question can answer "threat": a step that only describes harm happening is not placed but kept in the details
   of the node it threatens ("Threats authors name"; threats.csv). Jason: we care little about threats, others may.
Since 2026-12-11 (after trial8, Jason): variants are tagged children, not merges (--dim-variants tag, the default);
   --walk-down checks every attachment against the parent's children first; splits never move members across the
   Support boundary; a post-run audit flags specific work inside Support, moves across top branches and steps directly
   under the top levels (audit.csv).
5. Stops when no action scores above --min-score. Writes data/graphs/<set>/placed2/ (actions.csv, merges.csv,
   splits.csv, unplaced.csv, vague.csv) and site/<set>-tax/data/toc-graph.json for the explorer.
"""
import argparse, collections, csv, hashlib, json, os, random, re, sys, threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.dirname(__file__))
from embed import embed  # noqa: E402
from merge import call, load_env  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
csv.field_size_limit(10**9)
# Jason, 2026-12-09: a statement that a risk falls is the risk goal itself; a concrete change leads to it
RISK_RULE = 'Risk statements: a step that only says a risk or harm falls ("the risk of X is reduced", "X becomes less likely", "harm from X is limited", "X does not happen") states the aim of the node that covers X; it is not a way of reaching that aim. It is the same as that node, even when X is a narrower kind of the node\'s risk: "The chance of an AI-enabled coup falls" is the same as "Concentration of power: no person, company or state uses AI to seize unchecked power"; "The risk of AI-enabled attacks on hospital systems is reduced" is the same as "Cyber attacks are prevented or contained". A step that names a concrete change which makes X less likely leads to the node and goes beneath it: "AI-enabled coups become harder to carry out", "Hospital systems resist AI-enabled intrusions".'
EXAMPLES = open(os.path.join(ROOT, "prompts", "3-placement-examples.md")).read()

VAGUE = """You screen steps from AI safety theories of change before they are placed in a map of what AI safety work aims at. For each numbered step answer vague=true only if it names no concrete change that could be placed: it refers to something undefined outside its source ("Approach 3 is applied more widely"), hinges on an unspecified condition ("Labs act when appropriate", "Models get certain inputs"), or is so broad it says nothing about how ("Practitioners handle problems in important settings"). A step that names a risk only loosely, with no mechanism, actor or kind of harm, is vague too ("Risks from unpredictable AI systems decrease", "Dangers from widely available AI tools are reduced"). A broad goal that restates a known aim ("risk from AI falls", "collective decision-making improves") is not vague: it restates a goal in the map and is handled elsewhere. Steps about people or organisations working together, learning or making progress are not vague when they say who. Steps naming a specific method, actor, artefact or condition are not vague."""
VAGUE_S = {"type": "object", "additionalProperties": False, "required": ["vague"], "properties": {"vague": {"type": "array", "items": {"type": "integer"}}}}

SCORE = """You help build a map of what AI safety work aims at. In the map, an arrow A -> B means A leads to B: A brings B about, or is one specific way of achieving it. A step from one author's theory of change must be attached to the map. You see the step, its author's neighbouring steps, and numbered candidate nodes already in the map, each with the route it leads along to the top ("-> ...").
1. same: the number of the candidate the step says the same thing as, or 0. Be generous: they are the same if a reader would accept either label for both, ignoring degree and progress words ("improves", "is reduced", "decreases", "works"), named companies or models, word order and qualifiers that only restate the node's own scope. A step that joins two aims with "or"/"and" ("catastrophic harm or loss of control from AI decreases") is the same as the node that covers both (here X-risk). Never the same: a narrower case, a part or a precondition of the node (that goes beneath it), or its opposite ("monitoring becomes less effective" is not Monitoring), except a risk statement, which is the same as the node that covers its risk. """ + RISK_RULE + """ Broad goals about safety or catastrophe in general ("AI safety improves", "Catastrophic outcomes from misaligned AI are prevented") are the same as the top node they restate (Loss of control when about AI systems acting against us, otherwise X-risk). same_conf: your confidence, 0 to 1.
2. parents: up to three candidates the step leads to, best first, each with closeness from 0 to 1:
   1.0 = the step directly brings the candidate about, or is one specific way of achieving it, with no step missing;
   0.6 = it leads to the candidate but one step is clearly missing in between;
   0.3 = it leads there only through several missing steps, or the candidate is far broader;
   leave out candidates it does not lead to. Never list a candidate the step says the same as here: that is answer 1.
Use the step's own words first; its author's neighbouring steps only to see what it means. An author's next step is good evidence for where the step leads, but a closer, more specific candidate beats a broader one the author jumped to.
Supportive nodes (route "-> Support: ...") are inputs many routes need: people, money, compute, model access, time, AI labour, strategy, shared knowledge, evidence, public and decision-maker support. A step that supplies one of these (a fellowship, a grant, a careers programme, a pause, advocacy) belongs there, the same as or beneath the supportive node, even when its author says what the people or money will work on: that is recorded separately. A step that is itself the specific work (researchers build an interpretability tool, a lab adopts a safety framework) belongs with that work, not under Support. Within Support choose the most specific node that fits ("AI safety work gets more funding"), not its group ("Resources: ...") or the branch itself.""" + "\n\n" + EXAMPLES
SCORE_S = {"type": "object", "additionalProperties": False, "required": ["same", "same_conf", "parents"], "properties": {
    "same": {"type": "integer"}, "same_conf": {"type": "number"},
    "parents": {"type": "array", "items": {"type": "object", "additionalProperties": False, "required": ["n", "closeness"],
                                          "properties": {"n": {"type": "integer"}, "closeness": {"type": "number"}}}}}}
# gen1f (2026-12-10): "none fits" (Jason: hold steps with no home in a pool for review instead of forcing them somewhere)
HOME = """
3. home: "fits" if one of the candidates, or a node that could sit beneath one, is where the step belongs. "missing" if the step belongs to an area the map does not have yet: even the best candidate is far broader (closeness 0.3 at most) and none of its branches covers the step's kind of work or outcome, so a new node is needed, not just steps in between (for example a court ruling when the map has no branch for law or courts; a step about humanity's problems that have nothing to do with AI when the map covers only AI). "out_of_scope" only if the step works towards an outcome the map treats as a catastrophe, as if it were good: it accepts or welcomes human extinction, AI takeover or a permanent dictatorship (the map does cover war, power and non-AI problems such as pandemics). "threat" if the step only describes a harm or threat happening, something going wrong, rather than a change that helps the future go well ("A dictator develops means to retain power longer", "Human autonomy is erased", "AI becomes more capable than humans"); then give in "threatens" the number of the candidate whose aim it works against (0 if none). Otherwise threatens is 0. Still give the parents you would choose."""
# gen1f (2026-12-10): narrower than a node whose children split along another dimension (Jason)
DIM = """In a map of what AI safety work aims at (an arrow A -> B means A leads to B, or is one specific way of achieving B), a STEP has been judged narrower than a NODE. The node's numbered children ideally differ along one dimension. Decide how the step relates to them:
- child: it falls within one of the children (it says the same, is a case of it, or is a way of achieving it): give the child's number;
- along: it is a new value along the children's dimension that none of them covers: it becomes a new child of the node;
- across_kind: it is the node's own aim restricted along a different dimension (one kind of threat, sector, region, actor or system), not a method or means of achieving it; it cuts across the children, so it is folded into the node as a variant. Give that dimension and the step's value along it (for example "threat: biological");
- across_means: it is a specific means or method that does not fit the children's dimension and cuts across them: it becomes a child of the node, flagged for review.
State the children's dimension in a few words in "dimension"."""
DIM_S = {"type": "object", "additionalProperties": False, "required": ["dimension", "relation", "child", "variant"], "properties": {
    "dimension": {"type": "string"}, "relation": {"type": "string", "enum": ["child", "along", "across_kind", "across_means"]},
    "child": {"type": "integer"}, "variant": {"type": "string"}}}
INSERT = """A new step was just attached in a map of what AI safety work aims at, where an arrow A -> B means A leads to B. Other steps already lead to the same node. For each numbered existing step: does it say the SAME as the new step (a reader would accept either label for both, ignoring degree words and wording)? Or does it LEAD TO the new step (it brings the new step about, or is one specific way of achieving it), so it belongs beneath the new step? A step that is broader than the new step, or about as broad but different, is neither. Give the numbers for each list."""
INSERT_S = {"type": "object", "additionalProperties": False, "required": ["same", "leads_to"], "properties": {
    "same": {"type": "array", "items": {"type": "integer"}}, "leads_to": {"type": "array", "items": {"type": "integer"}}}}
SAMEQ = """Two steps in a map of what AI safety work aims at may be duplicates. Does the STEP say the same as one of the numbered nodes? They are the same if a reader would accept either label for both, ignoring degree and progress words ("decreases", "is reduced", "improves"), word order, named companies or models, and qualifiers that only restate the node's own scope; a step joining two aims with "or" is the same as the node covering both. Give the node's number, or 0."""
SAMEQ_S = {"type": "object", "additionalProperties": False, "required": ["match"], "properties": {"match": {"type": "integer"}}}
# bucketing rules tested on trial3's 49 real splits (scripts/phase3/trial_split_rules.py, 2026-12-08)
SPLIT = """A node of a map of what AI safety work aims at has too many steps directly beneath it. Group them into 2 to 4 new child nodes.
1. First choose ONE dimension to split on, the one that best separates these steps: for example the method used, the threat addressed, the stage (research, evaluation, deployment), or the actor. State it in "axis". Every group must be a value along that one dimension, so groups do not overlap; never mix dimensions (not "malicious-action monitoring" beside "coding-agent monitoring", not "bioweapon uplift" beside "open-weight releases").
2. Each group is a recognised method family, research area or sub-goal of the field (use a name from the vocabulary list when one fits), narrower than the node and never a restatement of it or of an EXISTING NODE. Do not make a "core" group that is just the node under another name (under "CoT monitoring", not "Chain-of-thought inspection: monitors examine reasoning"; under "Export controls", not "Chip restrictions: advanced chips are kept from rivals"): steps that simply are the node stay directly under it.
3. Label: the outcome stated as happening, naming its actor or mechanism, in at most 8 words. Put a short name and a colon in front ONLY when the field already uses that exact name for this method family or area ("Trusted monitoring: trusted models flag suspicious actions", "DNA synthesis screening: dangerous orders are refused", "Liability: developers pay for harms they cause"). Never invent a short name or use one as a summary: if no recognised name fits, write the outcome alone ("Developers test monitors against red-team attacks").
4. Put every step that fits a group into one; leave a step under the node only if it fits none. Each group needs at least 3 members.
5. The EXISTING NODES include the node's children and the nearest nodes elsewhere in the map. If members belong under one of them, give its number in "existing" (and any label); otherwise existing is 0.
Give the axis, then each group's label, existing, and its members' numbers."""
SPLIT_S = {"type": "object", "additionalProperties": False, "required": ["axis", "groups"], "properties": {"axis": {"type": "string"}, "groups": {"type": "array", "items": {
    "type": "object", "additionalProperties": False, "required": ["label", "existing", "members"],
    "properties": {"label": {"type": "string"}, "existing": {"type": "integer"}, "members": {"type": "array", "items": {"type": "integer"}}}}}}}
CAP = """A node of a map of what AI safety work aims at (an arrow A -> B means A leads to B) has more than 10 steps directly beneath it, and the map allows at most 10. Put the listed steps into buckets beneath the node so that at most {room} of them stay directly beneath it. Choose ONE dimension to bucket on and state it in "axis". Each bucket is either one of the EXISTING NODES (give its number in "existing") or a new step naming what its members lead to: a recognised method family or sub-goal, labelled as a short recognised name, a colon, and the outcome in at most 8 words; never a restatement of the node or of an existing node, and never a "core" bucket that is just the node under another name. A bucket needs at least 2 members. Give the axis, then each bucket's label, existing (0 for new) and members' numbers."""
PICK = """A step must move one level down in a map of what AI safety work aims at, where an arrow A -> B means A leads to B. Which of the numbered nodes does it most directly lead to, or is one specific way of achieving? Give its number."""
PICK_S = {"type": "object", "additionalProperties": False, "required": ["n"], "properties": {"n": {"type": "integer"}}}
ABSORB = """A step sits in a map of what AI safety work aims at, with other steps beneath it. Does it only restate one of the numbered nodes (the node it sits under, or one above it): the same outcome at about the same breadth, ignoring degree and progress words, named companies or models, and broad wording such as "AI safety improves" or "catastrophic outcomes are prevented"? Give the node's number, or 0 if the step says something more specific."""
DESCEND = """You help place a step from an AI safety theory of change in a map of what AI safety work aims at, where an arrow A -> B means A leads to B. Starting from the top of the map, pick which of the numbered nodes the step leads to or is one specific way of achieving, directly or through steps that would sit beneath that node. Give up to two numbers, best first, or none if the step fits under none of them (then it belongs directly at the level above)."""
DESCEND_S = {"type": "object", "additionalProperties": False, "required": ["picks"], "properties": {"picks": {"type": "array", "items": {"type": "integer"}}}}
PURPOSE = """A step from an AI safety theory of change ends its author's route. In one short sentence, say what it is for: the next change it would bring about on the way to AI going well, stated as happening (for example "Labs are held to their safety claims"). Use only what the author's words imply."""
PURPOSE_S = {"type": "object", "additionalProperties": False, "required": ["next"], "properties": {"next": {"type": "string"}}}
BRIDGE = """A step from an AI safety theory of change leads to a node of a map of what AI safety work aims at (an arrow A -> B means A leads to B), but steps are missing in between. Write the missing steps, in order from the one right after the STEP to the one right before the NODE: 1 to 3 steps, each a general change another author could also name (actor by role, stated as happening, at most 12 words), so that each leads directly to the next. Each step must stand on its own: never refer back with "these", "those", "this", "it", "such" or "the above" ("Developers use these insights" is not allowed; say which insights). Each must be concrete: no catch-alls ("safety improves")."""
BRIDGE_S = {"type": "object", "additionalProperties": False, "required": ["steps"], "properties": {"steps": {"type": "array", "items": {"type": "string"}}}}
SAME2 = """Compare a STEP from an AI safety theory of change with a NODE of a map of what AI safety work aims at. Answer one relation:
- same: either label would do for both; they differ only in wording, degree or progress words ("improves", "is reduced"), named companies or models, or qualifiers that restate the node's scope. A risk statement about a narrower kind of the node's risk is the same, not narrower (see the rule below);
- narrower: the step is a specific case, part, method or precondition of the node (it belongs beneath the node);
- broader: the node is a specific case of the step;
- opposite: one is the failure or negation of the other ("monitoring becomes less effective" vs "monitoring catches harmful actions"; "export controls become easier to evade" vs "restricted actors cannot access advanced AI chips");
- different: none of these.
""" + RISK_RULE
SAME2_S = {"type": "object", "additionalProperties": False, "required": ["relation"], "properties": {"relation": {"type": "string", "enum": ["same", "narrower", "broader", "opposite", "different"]}}}
RESTATE = """In a map of AI safety theories of change, does the STEP only restate the NODE? Answer restates=true when the STEP is the NODE (or one of its other names) stated as a goal, a risk reduction or an achievement, with nothing narrower added: "X is reduced", "risk of X decreases", "X is avoided", "X improves", "we achieve X". """ + RISK_RULE + """ Examples that restate: "Existential risk from AI takeover is reduced" restates "Loss of control: AI systems do not escape or overpower human control"; "Humanity avoids dying" restates "X-risk: AI does not cause an existential catastrophe"; "Terrorists cannot use AI to cause mass casualties" restates "Misuse: people do not use AI to cause mass harm"; "No AI-enabled coup succeeds" restates "Concentration of power: no person, company or state uses AI to seize unchecked power"; "The US-China AI race does not end in war" restates "Racing: the race for AI does not lead to war". Examples that do not: "Monitors detect agents pursuing covert side tasks" under "Monitoring: harmful AI actions are caught" (a specific kind of catching); "DNA synthesis providers screen orders for dangerous sequences" under "Misuse attempts are detected and stopped" (one specific way); "Researchers study how AI changes employment" under "The economy keeps serving people as AI does more of the work" (work towards it, not the same); "Export controls become easier to evade" under "Export controls: restricted actors cannot access advanced AI chips" (the opposite)."""
# trial7 (2026-12-10): before a step joins the Support branch, is it an input or specific safety work? (trial6 let two
# control-research subtrees in through Knowledge and Evidence, dragging their chains with them)
SUPGUARD = """In a map of AI safety theories of change, the Support branch holds inputs that many routes need: people (recruiting, training and mentoring researchers, building organisations), money, compute, model access, time (a pause or slowdown, and the steps that bring one about or enforce it), AI labour for safety, strategy and prioritisation, shared knowledge and tools in general, evidence that AI is dangerous, and support from the public and decision-makers (advocacy, campaigns, briefing policymakers). Specific safety work does not belong there, even when it produces knowledge: research or engineering that builds, tests, evaluates or deploys a particular technique, protocol, control measure, evaluation, monitor or policy belongs with that work. Examples of specific work: "Researchers identify promising control techniques", "Researchers evaluate risk using control evaluations", "Developers test monitors against expected attacks". Examples of inputs: "More researchers join AI safety", "Mentors guide new researchers' projects", "Funders support new safety organisations", "Campaigners call for a pause on frontier training", "Governments enforce a slowdown", "Policymakers learn about the dangers of frontier AI", "Researchers share safety tools openly". Is the STEP an input (support=true) or specific work (support=false)?"""
SUPGUARD_S = {"type": "object", "additionalProperties": False, "required": ["support"], "properties": {"support": {"type": "boolean"}}}
RESTATE_S = {"type": "object", "additionalProperties": False, "required": ["restates"], "properties": {"restates": {"type": "boolean"}}}
CATCH = """Some steps from AI safety theories of change are catch-all goals: they say only that AI goes well, that risk or catastrophe is avoided, or that humanity survives or flourishes, with no specific mechanism, actor, method or kind of risk beyond that. For each numbered step answer one of: none (it names something specific: keep it), root ("AI goes well", "AI is safe and beneficial"), xrisk ("catastrophe from AI is avoided", "humanity avoids dying", "AI risk is reduced"), loss_of_control ("AI takeover is avoided", "risk from misaligned AI is reduced", "AI does not overpower us"), misuse ("AI is not misused catastrophically"), power ("no one uses AI to seize power"), flourishing ("the long-term future goes well", "AI benefits humanity"), control ("catastrophe is prevented even if AI is misaligned", "AI systems are controlled", "unsafe AI actions are prevented"), alignment ("AI systems are aligned", "misalignment is solved"), research ("more high-quality AI safety research is produced", "AI safety research advances": general safety work with no field or method named). Be strict: a step naming a method, system or a narrower kind of harm is none. A generic actor alone (developers, labs, companies, industry, governments, researchers, the field) does not make a step specific: "Labs achieve acceptable AI safety" and "Developers make AI systems safe" are xrisk; "Developers make AI systems safe through interpretability" is none."""
CATCH_S = {"type": "object", "additionalProperties": False, "required": ["items"], "properties": {"items": {"type": "array", "items": {"type": "object", "additionalProperties": False,
           "required": ["n", "goal"], "properties": {"n": {"type": "integer"}, "goal": {"type": "string", "enum": ["none", "root", "xrisk", "loss_of_control", "misuse", "power", "flourishing", "control", "alignment", "research"]}}}}}}
FIT = """You check how steps of a map of AI safety theories of change were grouped. Under a PARENT step, a model made GROUPS (sub-areas of the parent); each step was put in one group or left directly under the parent. For every numbered STEP, say:
- best: the number of the group it fits best, or 0 if it fits none of them (it belongs directly under the parent, or under a group that does not exist yet);
- also: numbers of any OTHER groups it fits about as well (overlap), or an empty list.
Judge by meaning, not wording."""
FIT_S = {"type": "object", "additionalProperties": False, "required": ["steps"], "properties": {"steps": {"type": "array", "items": {"type": "object", "additionalProperties": False,
         "required": ["n", "best", "also"], "properties": {"n": {"type": "integer"}, "best": {"type": "integer"}, "also": {"type": "array", "items": {"type": "integer"}}}}}}}
# stricter group check for trial5 (Jason, 2026-12-08): group against parent AND the node above; examples kept outside AI control
GSTRICT = """In a map of AI safety theories of change (an arrow A -> B means A leads to B), a model made a GROUP of steps under a PARENT node. Compare the GROUP with the PARENT, and with the node ABOVE the parent when one is given. For each, answer:
- same: the group is the node's whole area under another name, a vaguer wording of it, or the same idea with a different emphasis. Examples: "Export restrictions: chip sales to rivals are limited" under "Export controls keep advanced chips from rival states"; "Policy action: governments address AI risks" under "Governments regulate frontier AI"; "Screening coverage: synthesis orders are checked for hazards" under "DNA synthesis screening: orders for dangerous sequences are refused".
- part: the group is one distinct part, method, case or stage of the node, clearly narrower. Example: "DNA synthesis screening: orders for dangerous sequences are refused" under "Biological attacks are prevented".
- broader: the node is itself a specific case or part of the group, so the hierarchy is upside down. Example: "Compute governance: frontier training compute is tracked" under the step "Cloud providers report large training runs".
- different: none of these.
Answer for the parent, and for the node above (or none if no node above is given)."""
GSTRICT_S = {"type": "object", "additionalProperties": False, "required": ["parent", "above"], "properties": {
    "parent": {"type": "string", "enum": ["same", "part", "broader", "different"]}, "above": {"type": "string", "enum": ["same", "part", "broader", "different", "none"]}}}
SAMEP = """In a map of AI safety theories of change, a model made a GROUP under a PARENT step. Does the group say about the same as the parent (the parent's whole area under another name), rather than one distinct part of it? Answer same=true or false."""
SAMEP_S = {"type": "object", "additionalProperties": False, "required": ["same"], "properties": {"same": {"type": "boolean"}}}
ABSORB_S = {"type": "object", "additionalProperties": False, "required": ["match"], "properties": {"match": {"type": "integer"}}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="trial2"); ap.add_argument("--graph-model", default="gpt-6.1-terra-ctx")
    ap.add_argument("--taxonomy", default=os.path.join("data", "taxonomy", "taxonomy-v1.json"))
    ap.add_argument("--judge", default="gpt-6.1-terra"); ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--per-round", type=int, default=30); ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--same-at", type=float, default=0.6, help="merge when the judge's same-confidence reaches this")
    ap.add_argument("--min-score", type=float, default=0.3); ap.add_argument("--gap-at", type=float, default=0.6, help="closeness below this means steps are missing: write them (bridge) instead of attaching")
    ap.add_argument("--beam", type=int, default=2, help="branches kept at each level of the walk down the tree");
    ap.add_argument("--votes", type=int, default=3, help="judges asked for restatements, re-filing and dissolving groups (majority, or all for re-filing)"); ap.add_argument("--split-at", type=int, default=8)
    ap.add_argument("--max-kids", type=int, default=10, help="hard cap on nodes directly beneath any node (Jason, 2026-12-07)")
    ap.add_argument("--limit-tocs", type=int, help="use only the first N ToCs (for a test)")
    ap.add_argument("--cache", default=os.path.join("data", "cache", "place2.json"), help="judge cache (give each concurrent run its own copy)")
    ap.add_argument("--none-fits", action="store_true", help="the judge may say a step's home is missing or out of scope (held for review)")
    ap.add_argument("--dim-check", action="store_true", help="compare narrower steps with the node's children and their dimension")
    ap.add_argument("--dim-variants", choices=["tag", "merge"], default="tag", help="a step narrowing a node along another dimension: "
                    "a tagged child (Jason, 2026-12-11, after trial8 merged 77 concrete control steps) or a merge as before")
    ap.add_argument("--no-top", action="store_true", help="no step attaches directly under the root or X-risk: it walks down to a child or is held in the pool (2026-12-11)")
    ap.add_argument("--walk-down", action="store_true", help="before any step attaches under a node with children, check whether it "
                    "belongs under one of them (the dimension check's walk-down, no merging)")
    a = ap.parse_args()
    load_env()
    from openai import OpenAI
    client = OpenAI()
    base = os.path.join(ROOT, "data", "graphs", a.set)
    out_dir = os.path.join(base, "placed2"); os.makedirs(out_dir, exist_ok=True)
    cp = os.path.join(ROOT, a.cache)
    cache = json.load(open(cp)) if os.path.exists(cp) else {}
    lock = threading.Lock()
    def c(inst, user, schema, name):
        key = hashlib.sha1(f"{a.judge}\0{inst}\0{user}".encode()).hexdigest()
        if key not in cache:
            r = call(client, a.judge, inst, user, schema, name)[0]
            with lock:
                cache[key] = r
        return cache[key]
    def save():
        with lock:
            snap = dict(cache)
        json.dump(snap, open(cp + ".tmp", "w")); os.replace(cp + ".tmp", cp)

    # --- taxonomy -------------------------------------------------------------------------------------------
    t = json.load(open(os.path.join(ROOT, a.taxonomy)))["tree"]
    TX, refs = {}, []
    def walk(n, parent, d):
        if "ref" in n:
            refs.append((n["ref"], parent)); return
        TX[n["id"]] = {"label": n["label"], "note": n.get("note", ""), "parent": parent, "depth": d}
        for ch in n.get("children", []):
            walk(ch, n["id"], d + 1)
    walk(t, None, 0)
    root = t["id"]
    # other names for the top hand-built nodes, seen only by the restatement check (data/taxonomy/aliases.json)
    ap_ = os.path.join(ROOT, "data", "taxonomy", "aliases.json")
    ALIAS = {k: v for k, v in json.load(open(ap_)).items() if not k.startswith("_")} if os.path.exists(ap_) else {}
    tx_extra = collections.defaultdict(list)
    for k, p in refs:
        tx_extra[k].append(p)

    # --- pool: every extracted step --------------------------------------------------------------------------
    gdir = os.path.join(base, a.graph_model)
    gfiles = sorted(f for f in os.listdir(gdir) if f.endswith(".json"))
    if a.limit_tocs:
        gfiles = gfiles[: a.limit_tocs]
    tocs = {r["toc_id"]: r for r in csv.DictReader(open(os.path.join(ROOT, "data", "release", "tocs.csv")))}
    S = {}            # raw step id -> {label, type, quote, toc}
    nxt, prv = collections.defaultdict(set), collections.defaultdict(set)
    against = []
    for f in gfiles:
        g = json.load(open(os.path.join(gdir, f)))
        tid = g["toc_id"]
        for n in g["nodes"]:
            S[f"{tid}#{n['id']}"] = {"label": n["label"].strip(), "type": n["type"], "quote": n.get("quote", ""), "toc": tid}
        for e in g["edges"]:
            x, y = f"{tid}#{e['from']}", f"{tid}#{e['to']}"
            if x not in S or y not in S or x == y:
                continue
            if e["relation"] == "leads_to":
                nxt[x].add(y); prv[y].add(x)
            else:
                against.append((x, y))
    # identical wording is the same step
    canon = {}
    first = {}
    for s in sorted(S):
        key = re.sub(r"\W+", " ", S[s]["label"].lower()).strip()
        canon[s] = first.setdefault(key, s)
    members = collections.defaultdict(list)
    for s, cs in canon.items():
        members[cs].append(s)
    def cn(s):
        return canon.get(s, s)
    N = collections.defaultdict(set); P = collections.defaultdict(set)   # author links between canonical steps
    for x, ys in nxt.items():
        for y in ys:
            if cn(x) != cn(y):
                N[cn(x)].add(cn(y)); P[cn(y)].add(cn(x))
    against_only = {cn(x) for x, _ in against} - set(N)
    pool = sorted(set(members) - against_only)
    print(f"{len(gfiles)} ToCs, {len(S)} extracted steps, {len(members)} after joining identical wording; "
          f"{len(against_only)} works-against-only steps kept in notes", flush=True)

    # vagueness screen
    def screen(batch):
        u = "\n".join(f"{i + 1}. {S[s]['label']}" for i, s in enumerate(batch))
        return batch, c(VAGUE, u, VAGUE_S, "vague")["vague"]
    vague = set()
    with ThreadPoolExecutor(a.workers) as ex:
        for batch, idx in ex.map(screen, [pool[i:i + 25] for i in range(0, len(pool), 25)]):
            vague |= {batch[i - 1] for i in idx if 1 <= i <= len(batch)}
    pool = [s for s in pool if s not in vague]
    save()
    print(f"vague screen: {len(vague)} steps kept out; {len(pool)} to place", flush=True)

    # --- the tree --------------------------------------------------------------------------------------------
    label = {k: v["label"] for k, v in TX.items()}
    label.update({s: S[s]["label"] for s in members})
    parent = {k: v["parent"] for k, v in TX.items()}          # primary parent of every node in the tree
    in_tree = set(TX)
    merged_into = {}                                            # canonical step -> tree node it merged into
    kids = collections.defaultdict(list)
    for k, v in TX.items():
        if v["parent"]:
            kids[v["parent"]].append(k)
    groups = {}
    def resolve(x):
        seen = set()
        while x in merged_into and x not in seen:
            seen.add(x); x = merged_into[x]
        return x
    def path(x):
        out = []
        while x and len(out) < 8:
            out.append(x); x = parent.get(x)
        return out
    def step_kids(x):
        return [k for k in kids[x] if k not in TX]
    vec = {}
    def V(ids):
        need = [i for i in ids if i not in vec]
        if need:
            M = embed([label[i] + (". " + TX[i]["note"][:200] if i in TX else "") for i in need])
            for i, v in zip(need, M):
                vec[i] = v
        return np.stack([vec[i] for i in ids])
    V(list(TX) + pool)
    top = [k for k, v in TX.items() if 1 <= v["depth"] <= 2]
    tx_ids = list(TX)   # for the nearest-node restatement check (trial5): label, note and other names
    TXV = np.array(embed([label[k] + ". " + TX[k]["note"][:200] + ("" if k not in ALIAS else " Also called: " + "; ".join(ALIAS[k])) for k in tx_ids]))
    # the supportive branch (taxonomy v1.6): its nodes are always candidates, and links out of it are support links
    sup_root = next((k for k, v in TX.items() if v["label"].startswith("Support:")), None)
    NOTOP = {root} | {k for k, v in TX.items() if v["label"].startswith("X-risk:")}   # --no-top: no direct attachments here
    def in_support(x):
        return sup_root is not None and sup_root in path(x)
    if sup_root:
        top += [k for k in TX if k not in top and k != sup_root and sup_root in [TX[k]["parent"], TX.get(TX[k]["parent"] or "", {}).get("parent")]]

    # --- scoring ---------------------------------------------------------------------------------------------
    best = {}          # step -> (score, kind, target, candidates)
    purpose_vec = {}
    bridged = set()    # steps whose gap has been bridged, and the bridge steps themselves (never bridged again)
    same_cache = {}
    def rel(x, y):
        """Two-way check before any merge: same, narrower, broader, opposite or different."""
        k = (x, y)
        if k not in same_cache:
            u = f"STEP: {label[x]}\n\nNODE: {label[y]}  [-> {' -> '.join(label[p][:40] for p in path(y)[1:4]) or '(top)'}]"
            same_cache[k] = c(SAME2, u, SAME2_S, "same2")["relation"]
        return same_cache[k]
    def node_text(y):
        return label[y] + (f"  (also called: {'; '.join(ALIAS[y])})" if y in ALIAS else "")
    def restates(x, y):
        """Does step x only restate node y? Majority of --votes judges; y's other names are shown."""
        votes = [c(RESTATE, f"STEP: {label[x]}\n\nNODE: {node_text(y)}" + ("" if k == 0 else f"\n\n(check {k + 1})"), RESTATE_S, "restate")["restates"]
                 for k in range(a.votes)]
        return sum(votes) * 2 > len(votes)
    def tx_near(y):
        """y and its hand-built ancestors within two levels, or [] if y is not in the hand-built region."""
        if y in groups and parent.get(y) in TX:
            y = parent[y]
        if y not in TX:
            return []
        return [z for z in path(y)[:3] if z in TX and z != root]
    why_unplaced = {}
    held_best = {}
    held = {}          # --none-fits: step -> "missing" or "out_of_scope" (kept out of the map, written to none_fits.csv)
    SCORE_I = SCORE + HOME if a.none_fits else SCORE
    SCORE_SS = SCORE_S if not a.none_fits else {**SCORE_S, "required": SCORE_S["required"] + ["home"], "properties": {
        **SCORE_S["properties"], "home": {"type": "string", "enum": ["fits", "missing", "out_of_scope", "threat"]},
        "threatens": {"type": "integer"}}}
    SCORE_SS["required"] = SCORE_SS["required"] + (["threatens"] if a.none_fits else [])
    # Jason, 2026-12-10: threats are not placed; others may care, so they are kept in the details of the node they threaten
    threat_of = {}
    # --dim-check: the dimension each hand-built node's children differ along (axis_audit.py), and the split axis of groups
    AXIS = {}
    axp = os.path.join(ROOT, "data", "taxonomy", "axis-audit.json")
    if a.dim_check and os.path.exists(axp):
        AXIS = {r["node"]: r["dimension"] for r in json.load(open(axp))}
    variant, dimlog = {}, []
    tagged = {}        # --dim-variants tag: step -> "dimension = value", the step stays a child of the node
    def dimcheck(s, y, depth=0):
        """s is narrower than y: walk down, attach, or merge as a variant. Returns ("under"|"same", node)."""
        ch = [k for k in kids[y] if k in in_tree]
        if len(ch) < 2:
            return "under", y
        st = [k for k in ch if k not in TX and k not in groups]
        if len(ch) > 12 and st and s in vec:   # keep every hand-built child and group, and the steps most like s
            sims = V(st) @ vec[s]
            keep = {st[i] for i in np.argsort(-sims)[:max(0, 12 - (len(ch) - len(st)))]}
            ch = [k for k in ch if k in TX or k in groups or k in keep]
        dim = AXIS.get(label[y], "")
        u = (f"STEP: {label[s]}\n\nNODE: {label[y]}  [-> {' -> '.join(label[p][:40] for p in path(y)[1:4]) or '(top)'}]\n" +
             (f"Known dimension of its children: {dim}\n" if dim else "") + "CHILDREN:\n" +
             "\n".join(f"{i + 1}. {label[k]}" for i, k in enumerate(ch)))
        r = c(DIM, u, DIM_S, "dim")
        dimlog.append({"step": s, "label": label[s], "node": label[y], "dimension": r["dimension"], "relation": r["relation"],
                       "child": label[ch[r["child"] - 1]] if r["relation"] == "child" and 1 <= r["child"] <= len(ch) else "", "variant": r["variant"]})
        if r["relation"] == "child" and 1 <= r["child"] <= len(ch):
            k = ch[r["child"] - 1]
            if depth < 3 and k not in path(y):
                rr = rel(s, k)
                if rr == "same":
                    return "same", k
                if rr != "narrower" and k not in TX and k not in groups:
                    return "under", k
                return dimcheck(s, k, depth + 1)
            return "under", k
        if r["relation"] == "across_kind":
            variant[s] = (y, r["dimension"], r["variant"])
            return ("same", y) if a.dim_variants == "merge" else ("under", y)
        return "under", y
    def nearest(v, k):
        tree_ids = sorted(in_tree)
        sims = V(tree_ids) @ v
        return [tree_ids[i] for i in np.argsort(-sims)[:k]]
    def descend(s):
        """Walk down the structure of the map (taxonomy and group nodes) from the top, keeping the best --beam
        branches at each level; returns every node picked on the way, deepest last."""
        picked, frontier = [], [root]
        for _ in range(8):
            nxt_ = []
            for x in frontier:
                ch = [k for k in kids[x] if k in TX or k in groups]
                if not ch:
                    continue
                u = (ctx(s) + f"\n\nABOVE: {' -> '.join(label[p][:50] for p in path(x)) or '(top)'}\nNODES:\n" +
                     "\n".join(f"{i + 1}. {label[k]}" for i, k in enumerate(ch)))
                r = c(DESCEND, u, DESCEND_S, "descend")["picks"]
                nxt_ += [ch[i - 1] for i in r[: a.beam] if 1 <= i <= len(ch)]
            nxt_ = list(dict.fromkeys(nxt_))[: a.beam]
            if not nxt_:
                break
            picked += nxt_; frontier = nxt_
        return picked
    def purpose(s):
        """What the step is for: its author's next steps, or a one-line purpose when it ends the route."""
        if N[s]:
            return [label[y] for y in list(N[s])[:3]]
        u = f"STEP: {label[s]}\nAuthor's words: {S[s]['quote'][:300]}" if s in S else f"STEP: {label[s]}"
        return [c(PURPOSE, u, PURPOSE_S, "purpose")["next"]]
    def candidates(s):
        near = nearest(vec[s], a.k)
        # parents, not peers: where the nearest nodes sit, and nodes near what the step is for
        lineage = [p for x in near for p in path(x)[1:3] if p != root]
        aim = [x for v in purpose_vec.get(s, []) for x in nearest(v, 4)]
        walk_ = descend(s)
        auth = [resolve(y) for y in N[s] if resolve(y) in in_tree]
        cand = list(dict.fromkeys(auth + walk_[::-1] + lineage + aim + near + top))
        return [x for x in cand if x != s][:32]
    def ctx(s):
        ins = [label[resolve(x)] for x in list(P[s])[:3]]
        outs = [label[resolve(y)] for y in list(N[s])[:3]]
        return (f"STEP: {label[s]}\nAuthor's words: {S[s]['quote'][:240]}" +
                (f"\nAuthor's steps leading to it: {'; '.join(ins)}" if ins else "") +
                (f"\nAuthor's steps it leads to: {'; '.join(outs)}" if outs else "\nIt is the end of its author's route."))
    def sup_ok(s):   # trial7: may this step join the Support branch? (one judge, cached)
        return c(SUPGUARD, f"STEP: {label[s]}", SUPGUARD_S, "supguard")["support"]
    def score(s, drop=(), plain=False):
        cand = [x for x in candidates(s) if x not in drop]
        if any(in_support(x) for x in cand) and not sup_ok(s):   # specific work never joins Support
            cand = [x for x in cand if not in_support(x)]
        u = ctx(s) + "\n\nCANDIDATES:\n" + "\n".join(
            f"{i + 1}. {label[x]}  [-> {' -> '.join(label[p][:40] for p in path(x)[1:4]) or '(top)'}]" for i, x in enumerate(cand))
        held.pop(s, None); variant.pop(s, None); threat_of.pop(s, None)
        r = c(SCORE, u, SCORE_S, "score") if plain else c(SCORE_I, u, SCORE_SS, "score")
        acts = []
        if 1 <= r["same"] <= len(cand):
            # every "same" is checked both ways: same merges, narrower goes beneath, anything else is not a match
            y = cand[r["same"] - 1]
            rr = rel(s, y)
            if rr == "same" and (r["same_conf"] >= a.same_at or not r["parents"]):
                return s, (1.0 + r["same_conf"], "same", y), cand
            if rr == "narrower":
                if a.dim_check:
                    kd, z = dimcheck(s, y)
                    if kd == "same":
                        return s, (1.5, "same", z), cand
                    acts.append((1.0, "under", z))
                else:
                    acts.append((1.0, "under", y))
            elif not r["parents"] and len(drop) < 3:   # the judge gave no parents because it thought "same": ask again without it
                return score(s, drop=drop + (y,), plain=plain)
        for p in r["parents"]:
            if 1 <= p["n"] <= len(cand):
                acts.append((p["closeness"], "under", cand[p["n"] - 1]))
        acts.sort(key=lambda z: -z[0])
        home = r.get("home", "fits")
        def hold():
            held[s] = home
            why_unplaced[s] = "none fits: " + {"missing": "its area is missing from the map", "general": "too general to attach under the top: needs a specific home"}.get(home, "out of scope")
            held_best[s] = f"{label[acts[0][2]]} ({acts[0][0]:.1f})" if acts else ""
            return s, (0.0, "none", None), cand
        if home == "out_of_scope":
            return hold()
        if home == "threat":
            k = r.get("threatens", 0)
            threat_of[s] = cand[k - 1] if 1 <= k <= len(cand) else (acts[0][2] if acts else None)
            why_unplaced[s] = "a threat: kept in the details of " + (label[threat_of[s]][:60] if threat_of[s] else "(no node)")
            return s, (0.0, "none", None), cand
        if acts:   # before attaching under a hand-built node (or one of its first groups): does the step just restate it?
            near_ = tx_near(acts[0][2])
            for z in near_:
                if restates(s, z):
                    return s, (1.9, "same", z), cand
            # trial5: also the hand-built nodes nearest in wording (gen1 labels: 7 of 31 steps restated a middle-level node
            # the step was not headed for). One vote first; the full majority only if it says yes.
            if s in vec and not (s in S and S[s].get("bridge_for")):
                sims = TXV @ vec[s]
                for i in np.argsort(-sims)[:2]:
                    z = tx_ids[i]
                    if z in near_ or TX[z]["depth"] <= 1 or (in_support(z) and not sup_ok(s)):
                        continue
                    first = c(RESTATE, f"STEP: {label[s]}\n\nNODE: {node_text(z)}", RESTATE_S, "restate")["restates"]
                    if first and restates(s, z):
                        return s, (1.9, "same", z), cand
        if a.no_top and acts:   # 2026-12-11 (trial8c hub): nothing attaches directly under the root or X-risk; walk down or hold
            fixed = []
            for sc_, kd_, y_ in acts:
                if kd_ == "under" and y_ in NOTOP:
                    k2, z2 = dimcheck(s, y_) if a.dim_check else ("under", y_)
                    if z2 in NOTOP:
                        if variant.get(s, (None,))[0] in NOTOP:
                            variant.pop(s, None)
                        continue
                    if k2 == "same":
                        return s, (1.5, "same", z2), cand
                    y_ = z2
                fixed.append((sc_, kd_, y_))
            if not fixed:
                home = "general"
                return hold()
            acts = fixed
        if home == "missing" and (not acts or acts[0][0] < a.gap_at):   # no close parent and no restatement: hold it
            return hold()
        is_bridge = s in S and S[s].get("bridge_for")
        if acts and acts[0][0] < a.gap_at:
            t_ = acts[0][2]
            if is_bridge:   # a written step attaches only where it fits closely
                why_unplaced[s] = "model-written step with no close parent"
                return s, (0.0, "none", None), cand
            if t_ in TX and TX[t_]["depth"] <= 1:   # no generic chains into the very top
                why_unplaced[s] = f"gap straight to the top ({label[t_][:40]}): needs a home"
                return s, (0.0, "none", None), cand
            if s not in bridged:   # steps are missing: write them before attaching
                return s, (acts[0][0], "bridge", acts[0][2]), cand
        return s, (acts[0] if acts else (0.0, "none", None)), cand
    def prep_purpose(ids):
        with ThreadPoolExecutor(a.workers) as ex:
            texts = list(ex.map(purpose, ids))
        flat = [t_ for ts in texts for t_ in ts]
        M = embed(flat) if flat else []
        i = 0
        for x, ts in zip(ids, texts):
            purpose_vec[x] = M[i:i + len(ts)]; i += len(ts)
    prep_purpose(pool)
    save()
    print(f"purposes ready for {len(pool)} steps", flush=True)
    waiting = {}       # step -> the first bridge step written above it; the step waits until that is in the map
    dirty = set(pool)
    actions, merges, splits = [], [], []
    tried_split = {}
    # catch-all goals ("humanity avoids dying", "AI risk is reduced") join the top node they restate, by rule
    xr = next(k for k, v in TX.items() if v["label"].startswith("X-risk:"))
    tops = {"root": root, "xrisk": xr}
    for key, pre in (("loss_of_control", "Loss of control:"), ("misuse", "Misuse:"), ("power", "Concentration of power:"), ("flourishing", "Flourishing:"),
                     ("control", "Control:"), ("alignment", "Alignment:"), ("research", "Time and labour:")):   # control, alignment, research: trial5
        hit = next((k for k, v in TX.items() if v["label"].startswith(pre)), None)
        if hit:
            tops[key] = hit
    def catch(batch):
        u = "\n".join(f"{i + 1}. {label[s]}" for i, s in enumerate(batch))
        return batch, c(CATCH, u, CATCH_S, "catch")["items"]
    caught = 0
    with ThreadPoolExecutor(a.workers) as ex:
        for batch, items in ex.map(catch, [pool[i:i + 25] for i in range(0, len(pool), 25)]):
            for it in items:
                if 1 <= it["n"] <= len(batch) and it["goal"] in tops:
                    s_ = batch[it["n"] - 1]
                    merged_into[s_] = tops[it["goal"]]; caught += 1
                    merges.append({"round": 0, "step": s_, "label": label[s_], "into": label[tops[it["goal"]]], "confidence": "catch-all goal"})
    print(f"catch-all goals joined to the top node they restate: {caught}", flush=True)

    def merge_node(x, into, rnd, why):
        """Fold tree node x into node `into`: x's children move to `into`; x leaves the tree."""
        if x == into or x not in in_tree or x in TX:
            return False
        if x in path(into):          # never fold a node into its own descendant
            return False
        for k in list(kids[x]):
            kids[x].remove(k); kids[into].append(k); parent[k] = into
        p = parent.get(x)
        if p is not None and x in kids[p]:
            kids[p].remove(x)
        in_tree.discard(x); parent.pop(x, None); merged_into[x] = into
        merges.append({"round": rnd, "step": x, "label": label[x], "into": label[into], "confidence": why})
        return True
    def apply_under(s, p, sc, rnd):
        in_tree.add(s); parent[s] = p; kids[p].append(s)
        actions.append({"round": rnd, "step": s, "label": label[s], "action": "under", "target": label[p], "score": round(sc, 2)})
        # insertion: existing step children of p that belong under s
        sib = [k for k in step_kids(p) if k != s]
        if len(sib) >= 1:
            sims = V(sib) @ vec[s]
            sib = [sib[i] for i in np.argsort(-sims)[:10]]
            u = (f"NODE: {label[p]}\nNEW STEP under it: {label[s]}\n\nEXISTING STEPS under the node:\n" +
                 "\n".join(f"{i + 1}. {label[k]}" for i, k in enumerate(sib)))
            r = c(INSERT, u, INSERT_S, "insert")
            for i in r["same"]:
                if 1 <= i <= len(sib) and sib[i - 1] not in TX and sib[i - 1] not in groups and rel(sib[i - 1], s) == "same":
                    merge_node(sib[i - 1], s, rnd, "insertion: same")
            for i in r["leads_to"]:
                if 1 <= i <= len(sib) and sib[i - 1] in in_tree and parent.get(sib[i - 1]) == p:
                    k = sib[i - 1]
                    kids[p].remove(k); kids[s].append(k); parent[k] = s
                    actions.append({"round": rnd, "step": k, "label": label[k], "action": "moved under new step", "target": label[s], "score": ""})
    xmoves = []
    def branch(x):
        """The top branch x sits in: its ancestor two levels below the root (Loss of control, Misuse, a Support area...)."""
        p_ = []
        y = x
        while y is not None and len(p_) < 40:
            p_.append(y); y = parent.get(y)
        return p_[-3] if len(p_) >= 3 else p_[0]
    def split(x, rnd, cap=False):
        sk = step_kids(x)
        if cap:
            if len(kids[x]) <= a.max_kids or len(sk) < 2:
                return
        elif len(sk) < a.split_at or tried_split.get(x) == frozenset(sk):
            return
        tried_split[x] = frozenset(sk)
        ex_kids = [k for k in kids[x] if k in TX or k in groups]
        cen = V(sk).mean(0)
        # trial8 (2026-12-11): never offer a node across the Support boundary; a cap split in Control moved a 150-step
        # monitoring subtree under a Strategy group in Support, a path the Support guard never sees
        others = [k for k in list(TX) + list(groups) if k in in_tree and k != x and k not in ex_kids and k not in path(x)
                  and in_support(k) == in_support(x)]
        if others:
            sims = V(others) @ cen
            ex_kids += [others[i] for i in np.argsort(-sims)[:8]]
        above = [label[p] for p in path(x)[1:5]]
        u = (f"NODE: {label[x]}\nABOVE IT: {'; '.join(above) or '(top)'}\nEXISTING NODES:\n" +
             ("\n".join(f"{i + 1}. {label[k]}" for i, k in enumerate(ex_kids)) or "(none)") +
             "\n\nVOCABULARY (recognised research areas):\n" + "\n".join(f"- {v}" for v in vocab_near(x)) +
             "\n\nSTEPS beneath it:\n" + "\n".join(f"{i + 1}. {label[k]}" for i, k in enumerate(sk)))
        room = max(0, a.max_kids - (len(kids[x]) - len(sk)) - 3)
        r = c(CAP.replace("{room}", str(room)), u, SPLIT_S, "cap") if cap else c(SPLIT, u, SPLIT_S, "split")
        axis = r.get("axis", "")
        for gr in r["groups"]:
            mem = [sk[i - 1] for i in gr["members"] if 1 <= i <= len(sk)]
            mem = [m for m in mem if parent.get(m) == x]
            if 1 <= gr["existing"] <= len(ex_kids) and mem:   # members go under an existing child
                tgt = ex_kids[gr["existing"] - 1]
                for m in mem:
                    if m in path(tgt):   # never move a step under its own descendant
                        continue
                    if branch(x) != branch(tgt):
                        xmoves.append({"kind": "moved across top branches", "step": m, "label": label[m],
                                       "detail": f"{label[branch(x)][:50]} -> {label[branch(tgt)][:50]} (split of {label[x][:50]})"})
                    kids[x].remove(m); kids[tgt].append(m); parent[m] = tgt
                splits.append({"round": rnd, "parent": label[x], "axis": axis, "group": "(existing) " + label[tgt], "members": "; ".join(label[m] for m in mem)})
                continue
            if len(mem) < (2 if cap else 3) or not gr["label"].strip():
                continue
            gid = f"grp{len(groups):03d}"
            groups[gid] = gr["label"].strip(); label[gid] = groups[gid]
            V([gid])   # embed now, on the main thread
            in_tree.add(gid); parent[gid] = x; kids[x].append(gid)
            for m in mem:
                kids[x].remove(m); kids[gid].append(m); parent[m] = gid
            splits.append({"round": rnd, "parent": label[x], "axis": axis, "group": groups[gid], "members": "; ".join(label[m] for m in mem)})
        tidy(x, rnd)
    def tidy(x, rnd):
        """After a split: re-file steps left beside the groups (all judges must agree on the group), then dissolve
        groups that say about the same as x or hold fewer than 2 members (their children move back up to x)."""
        gs = [k for k in kids[x] if k in groups]
        left = [k for k in step_kids(x) if k not in groups]
        if gs and left:
            votes = []
            for k in range(a.votes):
                rng = random.Random(f"{x}{k}")
                order, st = gs[:], left[:]
                if k:
                    rng.shuffle(order); rng.shuffle(st)
                u = (f"PARENT: {label[x]}\n\nGROUPS:\n" + "\n".join(f"{i + 1}. {label[g_]}" for i, g_ in enumerate(order)) +
                     "\n\nSTEPS:\n" + "\n".join(f"{j + 1}. {label[m]}" for j, m in enumerate(st)))
                pick = {}
                for f in c(FIT, u, FIT_S, "fit")["steps"]:
                    if 1 <= f["n"] <= len(st):
                        pick[st[f["n"] - 1]] = order[f["best"] - 1] if 1 <= f["best"] <= len(order) else None
                votes.append(pick)
            for m in left:
                ch = [v.get(m) for v in votes]
                if ch[0] and all(c_ == ch[0] for c_ in ch) and parent.get(m) == x:
                    kids[x].remove(m); kids[ch[0]].append(m); parent[m] = ch[0]
                    actions.append({"round": rnd, "step": m, "label": label[m], "action": "re-filed into group", "target": label[ch[0]], "score": ""})
        for g_ in [k for k in kids[x] if k in groups]:
            # stricter check (trial5): a majority calling the group the same as its parent or the node above dissolves it;
            # a majority calling it broader than the step it sits under moves it above that step
            gp = parent.get(x)
            u = f"GROUP: {label[g_]}\n\nPARENT: {label[x]}" + (f"\n\nABOVE: {label[gp]}" if gp and gp != root else "")
            rs = [c(GSTRICT, u + ("" if k == 0 else f"\n\n(check {k + 1})"), GSTRICT_S, "gstrict") for k in range(a.votes)]
            same = sum(r_["parent"] == "same" or r_["above"] == "same" for r_ in rs) * 2 > len(rs)
            up = sum(r_["parent"] == "broader" for r_ in rs) * 2 > len(rs) and x not in TX and x not in groups and gp
            if up and not same:
                kids[x].remove(g_); kids[gp].remove(x); kids[gp].append(g_); parent[g_] = gp
                kids[g_].append(x); parent[x] = g_
                actions.append({"round": rnd, "step": g_, "label": label[g_], "action": "group moved above the step it sat under",
                                "target": label[gp], "score": ""})
                continue
            if same or len(kids[g_]) < 2:
                for m in list(kids[g_]):
                    kids[g_].remove(m); kids[x].append(m); parent[m] = x
                kids[x].remove(g_); in_tree.discard(g_); parent.pop(g_, None)
                actions.append({"round": rnd, "step": g_, "label": label[g_], "action": "group dissolved", "target": label[x],
                                "score": "same as parent" if same else "too small"})
    vocab = [r["area"] for r in csv.DictReader(open(os.path.join(ROOT, "data", "taxonomy", "research-areas.csv")))]
    VV = embed(vocab)
    def vocab_near(x):
        v = V([x])[0]
        return [vocab[i] for i in np.argsort(-(VV @ v))[:15]]

    rnd = 0
    while True:
        rnd += 1
        todo = [s for s in pool if s in dirty and s not in in_tree and s not in merged_into]
        print(f"round {rnd + 0}: scoring {len(todo)} steps", flush=True)
        with ThreadPoolExecutor(a.workers) as ex:
            for s, act, cand in ex.map(score, todo):
                best[s] = (act[0], act[1], act[2], cand)
        dirty = set()
        open_ = [(best[s][0], s) for s in pool if s in best and s not in in_tree and s not in merged_into and best[s][2] in in_tree]
        open_ = [z for z in open_ if z[0] >= a.min_score and not (z[1] in waiting and resolve(waiting[z[1]]) not in in_tree)]
        if not open_:
            break
        open_.sort(reverse=True)
        took = []
        chosen = open_[: a.per_round]
        if a.walk_down:   # 2026-12-11: every attachment first checks the parent's children (in parallel, before any change)
            ups = [(s, best[s][2]) for _, s in chosen if best[s][1] == "under" and best[s][2] in in_tree]
            with ThreadPoolExecutor(a.workers) as ex:
                for s, (kd, z) in zip([u[0] for u in ups], ex.map(lambda u: dimcheck(u[0], u[1]), ups)):
                    if z != best[s][2]:
                        actions.append({"round": rnd, "step": s, "label": label[s], "action": "walked down", "target": label[z], "score": ""})
                    best[s] = (best[s][0], kd, z, best[s][3])
        for sc, s in chosen:
            _, kind, tgt, _ = best[s]
            if kind == "bridge":
                u = f"STEP: {label[s]}\nAuthor's words: {S[s]['quote'][:240] if s in S else ''}\n\nNODE: {label[tgt]}  [-> {' -> '.join(label[p][:40] for p in path(tgt)[1:4]) or '(top)'}]"
                steps_ = [z.strip() for z in c(BRIDGE, u, BRIDGE_S, "bridge")["steps"] if z.strip()][:3]
                bridged.add(s)
                prev = s
                for j, z in enumerate(steps_):
                    b = f"bridge:{s}:{j}"
                    S[b] = {"label": z, "type": "outcome", "quote": "", "toc": S[s]["toc"] if s in S else "", "bridge_for": label[s]}
                    label[b] = z; members[b] = []; bridged.add(b); pool.append(b)
                    N[prev].add(b); P[b].add(prev); prev = b
                if steps_:
                    N[prev].add(tgt)
                    bs = [f"bridge:{s}:{j}" for j in range(len(steps_))]
                    V(bs); prep_purpose(bs); waiting[s] = bs[0]
                    dirty.update([s] + [f"bridge:{s}:{j}" for j in range(len(steps_))])
                    actions.append({"round": rnd, "step": s, "label": label[s], "action": "bridge", "target": label[tgt] + "  <=  " + " -> ".join(steps_), "score": round(sc, 2)})
                    took.append((s, None))
                continue
            if kind == "same":
                merged_into[s] = tgt
                vr = variant.get(s)
                merges.append({"round": rnd, "step": s, "label": label[s], "into": label[tgt], "confidence": round(sc, 2),
                               "variant": f"{vr[1]} = {vr[2]}" if vr and vr[0] == tgt else ""})
                actions.append({"round": rnd, "step": s, "label": label[s], "action": "same", "target": label[tgt], "score": round(sc, 2)})
            else:
                apply_under(s, tgt, sc, rnd)
                vr = variant.get(s)
                if vr and vr[0] == tgt:
                    tagged[s] = f"{vr[1]} = {vr[2]}"
            took.append((s, tgt))
        # merge sweep: a new node whose label is very close to another node's gets a direct "same step?" question
        new_nodes = [s for s, _ in took if s in in_tree]
        if new_nodes:
            tree_ids = [t for t in in_tree if t not in groups]
            TM = V(tree_ids)
            def sweep(s):
                sims = TM @ vec[s]
                near = [tree_ids[i] for i in np.argsort(-sims)[:6] if tree_ids[i] != s and sims[i] >= 0.8
                        and tree_ids[i] not in path(s) and s not in path(tree_ids[i])]
                if not near:
                    return s, None
                u = f"STEP: {label[s]}\n\nNODES:\n" + "\n".join(f"{i + 1}. {label[t]}" for i, t in enumerate(near))
                m = c(SAMEQ, u, SAMEQ_S, "sameq")["match"]
                t_ = near[m - 1] if 1 <= m <= len(near) else None
                return s, (t_ if t_ and rel(s, t_) == "same" else None)
            with ThreadPoolExecutor(a.workers) as ex:
                hits = list(ex.map(sweep, new_nodes))
            for s, t in hits:
                if t and s in in_tree and t in in_tree:
                    merge_node(s, t, rnd, "merge sweep")
        # re-score steps whose candidates change: near a newly added node, or author-linked to a placed step
        new_nodes = [s for s, _ in took if s in in_tree]
        rest = [s for s in pool if s not in in_tree and s not in merged_into]
        if new_nodes and rest:
            sims = V(rest) @ V(new_nodes).T
            for i, s in enumerate(rest):
                if sims[i].max() > 0.55 or any(y in {x for x, _ in took} for y in N[s]):
                    dirty.add(s)
        for s in rest:
            if s in best and best[s][2] in merged_into:
                dirty.add(s)
        for x in {parent[s] for s in new_nodes} | {s for s in new_nodes}:
            split(x, rnd)
        save()
        print(f"round {rnd}: {len(took)} added ({sum(1 for s, _ in took if s in merged_into)} merges); "
              f"{len(rest)} left, {len(dirty)} to re-score; groups {len(groups)}", flush=True)
    # --none-fits: held steps get one more look now that the map is built, asked WITHOUT the "home" question (gen1f held
    # about a third of its pool even though the plain judge found a close parent, often an author's step); close fits go in
    again = [s for s in held if s not in in_tree and s not in merged_into]
    keep = {s: (held[s], why_unplaced.get(s), held_best.get(s)) for s in again}   # score() clears these; restore for steps left out
    if again:
        with ThreadPoolExecutor(a.workers) as ex:
            res = list(ex.map(lambda s: score(s, plain=True), again))   # gen1g: the plain prompt, without the "home" question
        back = 0
        for s, (sc, kind, tgt), _ in res:
            if tgt is None or tgt not in in_tree or kind not in ("same", "under") or sc < max(a.gap_at, a.min_score):
                continue
            if kind == "same":
                merged_into[s] = tgt
                merges.append({"round": "none-fits", "step": s, "label": label[s], "into": label[tgt], "confidence": round(sc, 2), "variant": ""})
            else:
                apply_under(s, tgt, sc, "none-fits")
            keep.pop(s, None); back += 1
        for s, (h, why, hb) in keep.items():
            held[s] = h; why_unplaced[s] = why; held_best[s] = hb
        for s in list(held):
            if s in in_tree or s in merged_into:
                held.pop(s)
        print(f"none fits: {len(again)} held steps scored again, {back} now placed; {len(held)} left for review", flush=True)
    # final: steps that sit as hubs but only restate a node above them are absorbed into it
    for _ in range(3):
        # every step within two levels of the hand-built map, checked against each hand-built ancestor
        hubs = [x for x in in_tree if x not in TX and x not in groups and any(p in TX for p in path(x)[1:3])]
        def ab(x):
            for p in [p for p in path(x)[1:5] if p in TX and p != root]:
                if restates(x, p):
                    return x, p
            return x, None
        hits = 0
        with ThreadPoolExecutor(a.workers) as ex:
            for x, tgt in ex.map(ab, hubs):
                if not tgt or x not in in_tree:
                    continue
                if merge_node(x, tgt, "absorb", "absorb"):
                    hits += 1
        print(f"absorb: {hits} steps merged into the hand-built node they restate", flush=True)
        if not hits:
            break
    # final: any node still wide gets one more split try, then every node with groups is tidied once more
    for x in list(in_tree):
        split(x, rnd)
    for x in [x for x in list(in_tree) if any(k in groups for k in kids[x])]:
        tidy(x, "final")
    # hard cap (Jason, 2026-12-07): at most --max-kids nodes directly beneath any node
    for attempt in range(3):
        over = [x for x in list(in_tree) if len(kids[x]) > a.max_kids]
        if not over:
            break
        for x in over:
            split(x, "cap", cap=True)
    for x in [x for x in list(in_tree) if len(kids[x]) > a.max_kids]:   # last resort: move steps one level down
        sk = step_kids(x)
        while len(kids[x]) > a.max_kids and sk:
            targets = [k for k in kids[x] if k not in sk or len(kids[k]) > 0]
            if not targets:
                targets = [k for k in kids[x]]
            m = min(sk, key=lambda k: float(V([k])[0] @ V([x])[0]))   # the step least like the node itself
            opts = [t for t in targets if t != m and m not in path(t)][:12]
            if not opts:
                break
            u = f"STEP: {label[m]}\n\nNODES:\n" + "\n".join(f"{i + 1}. {label[t]}" for i, t in enumerate(opts))
            n_ = c(PICK, u, PICK_S, "pick")["n"]
            t = opts[n_ - 1] if 1 <= n_ <= len(opts) else opts[0]
            kids[x].remove(m); kids[t].append(m); parent[m] = t
            actions.append({"round": "cap", "step": m, "label": label[m], "action": "moved down (cap)", "target": label[t], "score": ""})
            sk.remove(m)
    still = [(len(kids[x]), label[x]) for x in in_tree if len(kids[x]) > a.max_kids]
    print(f"cap: {len(still)} nodes still have more than {a.max_kids} beneath them" + (f": {still[:5]}" if still else ""), flush=True)
    save()

    # --- audit (Jason, 2026-12-11): flag, never fail -----------------------------------------------------------
    audit = list(xmoves)
    sup_steps = [x for x in in_tree if x not in TX and x not in groups and in_support(x)]
    with ThreadPoolExecutor(a.workers) as ex:
        for x, ok in zip(sup_steps, ex.map(sup_ok, sup_steps)):
            if not ok:
                audit.append({"kind": "specific work inside Support", "step": x, "label": label[x], "detail": " <- ".join(label[p][:35] for p in path(x)[1:5])})
    for x in in_tree:
        if x not in TX and parent.get(x) in TX and TX[parent[x]]["depth"] <= 1:
            audit.append({"kind": "directly under the top levels", "step": x, "label": label[x], "detail": label[parent[x]][:60]})
    save()
    print("audit:", dict(collections.Counter(r["kind"] for r in audit)) or "nothing flagged", "-> audit.csv", flush=True)

    # --- outputs ---------------------------------------------------------------------------------------------
    def w(name, rows, cols):
        with open(os.path.join(out_dir, name), "w", newline="") as f:
            wr = csv.DictWriter(f, cols); wr.writeheader(); wr.writerows(rows)
    w("audit.csv", audit, ["kind", "step", "label", "detail"])
    w("actions.csv", actions, ["round", "step", "label", "action", "target", "score"])
    for m in merges:
        m.setdefault("variant", "")
    w("merges.csv", merges, ["round", "step", "label", "into", "confidence", "variant"])
    if a.none_fits:   # the review pool: steps with no home yet, with their author's context
        rows = []
        for s, h in held.items():
            if s in in_tree or s in merged_into:
                continue
            tc = tocs.get(S[s]["toc"], {}) if s in S else {}
            rows.append({"step": s, "label": label[s], "home": h, "best_candidate": held_best.get(s, ""),
                         "leads_to": "; ".join(label[resolve(y)] for y in list(N[s])[:3]), "led_from": "; ".join(label[resolve(x)] for x in list(P[s])[:3]),
                         "toc": S[s]["toc"] if s in S else "", "title": tc.get("title", "")})
        w("none_fits.csv", rows, ["step", "label", "home", "best_candidate", "leads_to", "led_from", "toc", "title"])
        print(f"none fits: {len(rows)} steps in the review pool -> none_fits.csv")
    if a.dim_check:
        dimlog = list({(d["step"], d["node"]): d for d in dimlog}.values())   # re-scores repeat the same (cached) check
        w("dim_checks.csv", dimlog, ["step", "label", "node", "dimension", "relation", "child", "variant"])
        pile = collections.defaultdict(list)
        for m in merges:
            if m.get("variant"):
                pile[(m["into"], m["variant"].split(" = ")[0])].append(m)
        for st, tg in tagged.items():   # tagged children count too
            if st in in_tree and parent.get(st):
                pile[(label[parent[st]], tg.split(" = ")[0])].append({"variant": tg, "label": label[st]})
        w("dim_variants.csv", [{"node": k[0], "dimension": k[1], "n_steps": len(v), "values": "; ".join(sorted({x["variant"].split(" = ", 1)[-1] for x in v})),
                                "steps": "; ".join(x["label"] for x in v)} for k, v in sorted(pile.items(), key=lambda z: -len(z[1]))],
          ["node", "dimension", "n_steps", "values", "steps"])
        w("dim_breaks.csv", [d for d in dimlog if d["relation"] == "across_means"], ["step", "label", "node", "dimension", "relation", "child", "variant"])
    w("splits.csv", splits, ["round", "parent", "axis", "group", "members"])
    unplaced = [s for s in pool if s not in in_tree and s not in merged_into]
    w("unplaced.csv", [{"step": s, "label": label[s], "best": label.get(best.get(s, (0, 0, None))[2], ""), "score": round(best.get(s, (0,))[0], 2),
                        "why": why_unplaced.get(s, "no candidate scored high enough")} for s in unplaced],
      ["step", "label", "best", "score", "why"])
    w("vague.csv", [{"step": s, "label": label[s]} for s in sorted(vague)], ["step", "label"])
    # duplicate audit: near-identical labels left in the finished map, and groups that resemble taxonomy nodes
    ids = sorted(in_tree)
    M = V(ids); SIM = M @ M.T
    dups = []
    for i in range(len(ids)):
        for j in range(i + 1, len(ids)):
            if SIM[i, j] >= 0.88 and not (ids[i] in TX and ids[j] in TX):
                dups.append({"a": label[ids[i]], "b": label[ids[j]], "similarity": round(float(SIM[i, j]), 3),
                             "kinds": "/".join("taxonomy" if x in TX else "group" if x in groups else "step" for x in (ids[i], ids[j]))})
    dups.sort(key=lambda r: -r["similarity"])
    w("duplicates.csv", dups, ["a", "b", "similarity", "kinds"])
    print(f"duplicate audit: {len(dups)} near-identical pairs left (similarity >= 0.88) -> duplicates.csv")
    # explorer JSON
    srcs = collections.defaultdict(list)
    voices = collections.defaultdict(set)
    for s, ms in members.items():
        tgt = resolve(s)
        for m in ms:
            tc = tocs.get(S[m]["toc"], {})
            srcs[tgt].append({"id": S[m]["toc"], "title": tc.get("title", ""), "url": tc.get("url", ""), "by": tc.get("author", ""),
                              "date": (tc.get("date") or "")[:4], "quote": S[m]["quote"]})
            voices[tgt].add((tc.get("whose") or tc.get("author") or S[m]["toc"]).lower())
    against_note = collections.defaultdict(list)
    for x, y in against:
        ty = resolve(cn(y))
        if label.get(cn(x)) and label[cn(x)] not in against_note[ty]:
            against_note[ty].append(label[cn(x)])
    threats = collections.defaultdict(list)   # node -> threat steps authors name against it (never placed)
    trows = []
    for st, tg in threat_of.items():
        if st in in_tree or st in merged_into:
            continue
        t_ = resolve(tg) if tg else None
        if t_ in in_tree and label[st] not in threats[t_]:
            threats[t_].append(label[st])
        trows.append({"step": st, "label": label[st], "threatens": label.get(t_, "") if t_ else "", "toc": S[st]["toc"] if st in S else ""})
    w("threats.csv", trows, ["step", "label", "threatens", "toc"])
    print(f"threats: {len(trows)} steps kept in node details, on {len(threats)} nodes -> threats.csv", flush=True)
    def desc(x):
        d = TX[x]["note"] if x in TX else ("Grouping step added by the model." if x in groups else "")
        if against_note.get(x):
            d += "\n\nWorks against this, as authors argue: " + "; ".join(against_note[x]) + "."
        if threats.get(x):
            d += "\n\nThreats authors name: " + "; ".join(threats[x]) + "."
        return d
    nodes, edges = [], []
    shown = in_tree
    for x in shown:
        nodes.append({"id": x, "label": label[x], "type": "goal" if x in TX and TX[x]["depth"] <= 1 else (S[x]["type"] if x in S else "outcome"),
                      "area": "strategy", "taxonomy": x in TX, "grouping": x in groups, "description": desc(x),
                      "n_tocs": len({z["id"] for z in srcs[x]}), "n_voices": len(voices[x]), "sources": srcs[x][:12],
                      "merged_steps": sorted({label[m] for m, t2 in merged_into.items() if resolve(m) == x})[:20],
                      **({"threats": threats[x]} if threats.get(x) else {}),
                      **({"variant": tagged[x]} if x in tagged else {}),
                      **({"inferred": True, "description": f"Step written by the model to fill a gap above: {S[x]['bridge_for']}"} if x in S and S[x].get("bridge_for") else {})})
    for x in shown:
        if parent.get(x):
            edges.append({"id": f"{x}__{parent[x]}", "source": x, "target": parent[x], "added": x not in TX, "n_tocs": len({z['id'] for z in srcs[x]}) or 1,
                          "n_voices": len(voices[x]), **({"taxonomy": True} if x in TX else {})})
    for k, ps in tx_extra.items():
        for p in ps:
            edges.append({"id": f"{k}__{p}", "source": k, "target": p, "added": False, "n_tocs": 1, "n_voices": 0, "taxonomy": True})
    orig = []
    for x, ys in N.items():
        for y in ys:
            rx, ry = resolve(x), resolve(y)
            if rx in shown and ry in shown and rx != ry:
                orig.append({"source": rx, "target": ry, "n_tocs": 1})
    # support links: an author's step that sits in the supportive branch, leading to a step placed outside it
    sup_links = collections.defaultdict(set)
    for x, ys in N.items():
        rx = resolve(x)
        if rx not in shown or not in_support(rx):
            continue
        for y in ys:
            ry = resolve(y)
            if ry in shown and ry != rx and not in_support(ry) and not (ry in TX and TX[ry]["depth"] <= 1):   # links to the very top say nothing (trial5)
                sup_links[(rx, ry)] |= {S[m]["toc"] for m in members.get(x, [x]) if m in S}
    for (rx, ry), ts in sup_links.items():
        edges.append({"id": f"{rx}__{ry}__support", "source": rx, "target": ry, "added": True, "n_tocs": len(ts) or 1, "n_voices": 0, "support": True})
    with open(os.path.join(out_dir, "supports.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(["support_node", "supports", "target_depth_in_taxonomy", "n_tocs", "tocs"])
        for (rx, ry), ts in sorted(sup_links.items(), key=lambda z: -len(z[1])):
            w.writerow([label[rx], label[ry], TX[ry]["depth"] if ry in TX else "", len(ts), "; ".join(sorted(ts))[:500]])
    print(f"support links: {len(sup_links)} (from {len({r for r, _ in sup_links})} supportive nodes)", flush=True)
    # the explorer opens on these two ids (as place.py exports them)
    xr = next(k for k, v in TX.items() if v["label"].startswith("X-risk:"))
    ren = {root: "goal-good-future", xr: "goal-xrisk"}
    for n_ in nodes:
        n_["id"] = ren.get(n_["id"], n_["id"])
    for e in edges:
        e["source"] = ren.get(e["source"], e["source"]); e["target"] = ren.get(e["target"], e["target"])
        e["id"] = f"{e['source']}__{e['target']}"
    for e in orig:
        e["source"] = ren.get(e["source"], e["source"]); e["target"] = ren.get(e["target"], e["target"])
    site = os.path.join(ROOT, "site", f"{a.set}-tax", "data"); os.makedirs(site, exist_ok=True)
    json.dump({"mock": False, "set": f"{a.set}-tax", "nodes": nodes, "edges": edges, "original_edges": orig, "works_against": []},
              open(os.path.join(site, "toc-graph.json"), "w"), ensure_ascii=False)
    wide = sorted(((len(step_kids(x)), label[x]) for x in shown), reverse=True)[:8]
    print(f"\nplaced {sum(1 for x in in_tree if x not in TX and x not in groups)} steps, merged {len(merged_into)}, "
          f"groups {len(groups)}, unplaced {len(unplaced)}, vague {len(vague)}")
    print("widest:", "; ".join(f"{n} {l[:50]}" for n, l in wide))


if __name__ == "__main__":
    main()
