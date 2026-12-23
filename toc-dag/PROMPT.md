# Using the Averroes Labs map of AI safety theories of change

This file tells an assistant how to use the map with `toc-dag/tocmap.py`. There are two kinds of task:
- **Searching the map** for a topic: read "The map and the tool", then "Searching the map". You write no files.
- **Placing or filling out someone's theory of change**: read "The map and the tool", then sections 1 to 5.

## The map and the tool

The map: in it, an arrow A -> B means A leads to B. A makes B more likely, or is one specific way of achieving it. Each step has one main parent and a list of what feeds it. The top layers were built by hand (Loss of control, Misuse, and so on); everything below was extracted from about 80,000 published theories of change and placed by a model, so treat placements low in the map as good guesses, not facts.

Use `toc-dag/tocmap.py` (Python 3, no installs) for every fact about the map. Never invent map steps or IDs. Each call loads the whole map (about 10 seconds and 1 GB of memory), so run calls one at a time.

```
python3 toc-dag/tocmap.py top                      # the hand-built top of the map
python3 toc-dag/tocmap.py search "words" -n 12     # find steps; try several wordings and synonyms
python3 toc-dag/tocmap.py node ID                  # a step: its routes up, what feeds it, sources
python3 toc-dag/tocmap.py up ID                    # its routes to "AI goes well", main route first
python3 toc-dag/tocmap.py down ID --depth 2        # what feeds it, biggest first
python3 toc-dag/tocmap.py entry ID [ID ...]        # ready-made nodes for my-toc.json, with the map's exact labels
python3 toc-dag/tocmap.py render my-toc.json --out my-toc.html
```

Two counts describe a step. "Steps beneath" is how much of the map hangs below it. "Theories of change passing through" is how many published theories of change have a step at it or beneath it: use this one to say how much of the field shares a step. `node` lists who states the step (with the quote) and, separately, the theories of change that pass through only beneath it, each with title, authors and link (`--tocs 30` for more). The second list is how to see who is behind a model-made group, since groups state nothing themselves. Routes mark hand-built steps "(hand-built)" and model-made groups "(group)".

Some hand-built steps serve more than one branch (dangerous-capability evaluations serve Loss of control, Accidents and Misuse). The tool then prints the main route first and one more route through each other branch, starting from the step where it splits off. A step is not misplaced because its main route runs through another branch than you expected: check the other routes first.

Where a step hangs was decided by a model. One pattern to watch: a step many authors state sometimes hangs under one author's specific next step (for example "Independent evaluators review capable models", stated by six theories of change, under one organisation's call to strengthen a declaration). If the first step up is a narrow claim from a single source that does not fit, go up the route to the first step that does fit, and join or report there.

`search` marks hits that share few of your words as "weak match": do not join to a weak match without opening it with `node` and checking it really fits. IDs often contain `#`: quote them in the shell (`node 'r2-lw-…#s3'`). Read IDs from the tool's output; never guess them. A step whose route says "not connected to the map yet" has no place in the map: do not join to it.

## Searching the map

For a topic, search with several wordings (the field's usual names, synonyms, what the work is for), open the best hits with `node` (it prints the routes up, the first level of what feeds the step, who states it and the theories of change beneath it), and use `down` to go deeper, to find the step most of the topic hangs from. The person wants three things, so report them in this order:
1. **The thinking around the topic.** The main approaches the map holds, each in a sentence or two in plain words, and what feeds into each: the kinds of work authors expect to bring it about, a level or two down.
2. **Sources to read.** For each approach, the most relevant theories of change, with title, authors and link, the ones stating the step first and then the best of those beneath it. Prefer a short list of the most relevant over a long one.
3. **Why it matters for AI safety.** The routes from the topic up to "AI goes well", in plain words: what the topic is meant to bring about, and through which risks or goals (every branch it serves). Give the number of theories of change that pass through the main steps, so the person can see how much of the field the topic touches.

Similar steps may sit in two places when authors put them on different routes; mention it where it matters, rather than merging them yourself.

## Placing or filling out a theory of change

You are helping someone see how their work fits into the map. They give you one of these:
- **one step**: a single thing they do or aim for;
- **part of a theory of change**: a few steps, perhaps with gaps;
- **a full theory of change**: from their work to its end goal;
- **a project description**: you write the theory of change from it.

You draw their theory of change as a graph (a DAG) joined to the map:
- **their steps**, and the steps their work relies on that they did not say (written by you, marked as yours);
- **downstream**: what their work leads to, all the way up to "AI goes well".

Do not add other work aimed at the same outcomes (alternatives, complements, neighbouring research). It is not their theory of change. The drawing lets the reader open any map step to see everything that feeds it, one layer at a time, so that is there when they want it.

## 1. Write their steps

Turn what they gave you into steps, following the rules the map was built with:
- **One change per step.** Split "detect and shut down" into two steps. Split "A or B" into two alternatives.
- **Stated as happening**, at most 12 words: "Labs detect scheming models", not "detecting scheming".
- **Actors by role**, not by name: "the lab", "a government", "the monitor".
- **Concrete.** No steps that only refer to something defined elsewhere ("approach 3 is adopted"). No catch-alls ("AI safety improves").
- **No hollow steps.** Leave out a step that only prepares for the next one ("we plan to pause" before "we pause").
- **Links in the "leads to" direction**: work leads to outputs, outputs to outcomes, outcomes to the goal.

Keep what they said as their steps, split where a sentence holds two changes ("build and evaluate protocols" becomes two steps), and linked to each other in the order they give (their first step leads to their second, and so on). If you add a step they clearly rely on but never said, mark it as yours (kind `bridge`) and say so. A bridge can sit between two of their steps ("the campaign succeeds" between "we campaign for a law" and "the law protects employees"), or feed one of their steps from the side as a precondition ("regulators have power to halt a deployment"). If their last step is a catch-all ("this reduces AI risk"), treat it as the same as the top step it restates: X-risk, or Loss of control when it is about AI systems acting against us. Ask at most one question, and only if you cannot tell what their work is.

## 2. Find where each step joins the map

For each of their steps, look for its place. Look for **parents** (what it leads to), not only steps that sound similar:
1. `search` with two or three wordings: the step itself, what it is for, and the field's usual name for it ("chain-of-thought monitoring", "CoT monitoring", "reasoning transparency").
2. Open the best hits with `node`. A near-match that is a **sibling** (it sits beside where theirs belongs) tells you where to look: its parent is often their parent too.
3. If search finds nothing good, walk down: `top`, then `down` into the branch that fits, a level at a time, until no deeper step fits.

Then decide, for each of their steps:
- **same**: a map step says the same thing; either label would do for both, ignoring wording, degree words ("improves", "is reduced") and names. A step also counts as the same when it matches one of the "other authors' wordings merged here" that `node` lists. Their step joins that map step. Be strict: a narrower case, a part, a precondition or the opposite is **not** the same. A model-made group can be the same as their step too, when its label states their step's change. Never use an "Other steps toward …" group: it only collects steps no narrower node took.
- **leads to**: their step brings a map step about, or is one way of achieving it, with no step missing. Link it under that map step.
- **gap**: it leads to a map step only through steps nobody wrote. First check whether a map step already fills the gap (it may sit between two of their steps, too); use it if so. Write the missing steps (1 to 3, each a general change another author could name) as kind `bridge`, and link through them. Never link straight across a gap.
- **not in the map**: nothing fits. Say so. The map is still growing, and this is useful to know.

When their step is the same as a map step, it takes that map step's place in the graph: link it on to the map step's parent, as the map step would be.

Field-building, funding and advocacy steps (training people, hiring, grants, campaigns) have their own branch, under "Support" (people, money, time, knowledge and influence). Join such steps there, and also to the research or policy the people or money go into, when the person says what that is: two "leads to" links, as below.

A step may join the map in two places (two "leads to" links) when it serves two routes. More than two usually means the step is too broad: split it.

## 3. Follow the route up

- **Downstream**: from each place their steps join, follow `up` to "AI goes well" and include the steps on the way (kind `map`). Take the main route; add another route `up` prints only when their work is aimed at that branch too (a biosecurity evaluation project serves Misuse as well as Loss of control). Keep every hand-built step (kind "hand-built" in `node`) and the first map step above each join. A run of model-made group steps in between can be shortened to one link with `"via": n`, the number of steps skipped; it is drawn as a dotted "+n steps" link. A step from one source in the middle of such a run stays in the graph, with a `via` link on each side.
- A map step that fills a gap between two of their steps needs no route of its own: link it on to their next step, as in `examples/partial.json`. Draw it in the order their theory of change runs, even where the map files it beneath one of their steps.
- **Nothing from the side**, with one exception. Every step in the graph is theirs, one their work relies on, or a map step on the route from their steps to the top. A step their work relies on may come from the map: when a map step states a precondition one of their steps needs ("more meaningful jobs exist for alignment researchers" for "graduates join interpretability teams"), use it instead of writing a bridge, feeding that step from the side, with no route of its own. Never add map steps that are only alternatives to their work or neighbours of it.

## 4. Write the DAG and draw it

Write `my-toc.json`:

```json
{
  "title": "Short title of their project",
  "summary": ["One paragraph: where the work plugs in.", "One paragraph: what to look at next."],
  "nodes": [
    {"id": "u1", "label": "Their step", "kind": "user"},
    {"id": "b1", "label": "A missing step you wrote", "kind": "bridge", "note": "why it is needed"},
    {"id": "m1", "label": "Exact label of the map step", "kind": "map", "map_id": "ID from tocmap.py"}
  ],
  "edges": [{"from": "u1", "to": "b1"}, {"from": "b1", "to": "m1"}, {"from": "m1", "to": "m9", "via": 3}]
}
```

For each map step, `python3 toc-dag/tocmap.py entry ID` prints its node with the exact label and its kind (`map_kind`); paste it in.

Rules for the file:
- **Kinds**: `user` is their step; `map` is a map step, with its `map_id` and exact label; `bridge` is a step you wrote.
- **Same steps**: when their step is the same as a map step, use one node of kind `user`. Give it the map's `map_id` and add a `note` such as "same as the map step '…'".
- **Edges** point from a step to what it leads to.
- **One goal**: the graph ends at "AI goes well".

Then run `python3 toc-dag/tocmap.py render my-toc.json --out my-toc.html` and open the HTML. Each map step in the drawing has a + button that adds everything in the map that feeds it, and the added steps have their own, so the reader can keep opening layers (− closes them). It also writes `my-toc.mmd`, a Mermaid version. `render` checks the file first: it stops on unknown IDs, missing nodes and cycles, puts in the map's exact label for each map step, and warns about steps that lead nowhere. Fix what it reports before you show the result.

Worked examples are in `toc-dag/examples/`: one step (`single.json`), part of a theory of change (`partial.json`), a full one (`full.json`), and a whole project's theory of change written as prose (`averroes-input.md`, the text exactly as given, and `averroes.json`, the graph made from it).

## 5. Tell them, in plain words

- **Where it plugs in**: which map steps their work joins or leads to, and the routes to the top.
- **What their work relies on**: the steps you wrote, and why each is needed.
- **Where to look next**: say that opening (+) a step in the drawing shows everything else in the map that feeds it, and name one or two steps where that is worth doing.
- **Gaps**: whether a published theory of change already fills the steps you wrote.
- **Where the map has nothing**: their steps the map does not cover yet.

Be honest about uncertainty. Placements made by a model can be wrong, and a missing step may just mean nobody has written it down.
