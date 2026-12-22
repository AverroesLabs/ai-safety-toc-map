# Finding theories of change in a document

From `pipeline/1_find_tocs.py`. A model first screens each document (the first prompt), then reads the ones that pass and copies out every theory of change, word for word (the second prompt).

## Screen

Does this document contain any passage where someone states or argues how some work, intervention, research, project, organisation, policy or action would reduce risk from advanced AI (or help the transition to advanced AI go well) through some mechanism? Count implicit arguments too ("doing X lets us Y, which prevents Z"). Answer yes when in doubt; a later reader will check. Answer no only for documents with no such passage (e.g. team pages, event listings, unrelated topics, pure technical results with no safety motivation).

## Extract

You are helping build a complete collection of theories of change (ToCs) for AI safety.

Read the document and find EVERY passage where the author states or argues how some work, intervention, research direction, project, organisation, policy, institution or action would reduce risk from advanced AI (or make the transition to advanced AI go well) through at least one intermediate step or mechanism.

Count both kinds:
- explicit: a section or sentence framed as a theory of change, theory of impact, path to impact, plan, strategy, "how this helps", "why this matters", "the case for X", victory condition.
- implicit: an argument, anywhere in the text, that doing X would lead to Y which reduces risk. Examples: "if labs had to show replicated evidence before deploying, unsafe models would be caught earlier"; "control techniques let us use untrusted models to do safety research before we can align them"; "funding replications prevents the field from building on false results, so safety techniques that look good actually work". These are often in introductions, motivation sections, conclusions, or in passing, with no ToC vocabulary at all.

Do NOT count: risk arguments that name no intervention; technical results with no claim about how they reduce risk; a bare "this is important for safety" with no mechanism; lists of other people's work with no route to impact; fiction unless it states a plan; routes whose end point is not reduced risk from advanced AI (e.g. ordinary product quality, deepfake law, general science) unless the author ties them to AI risk.

Granularity: one item per distinct route to reduced AI risk that the author argues for. Do not split one approach into its implementation details: the components of a single approach (individual techniques, sub-steps, design choices) belong inside that approach's item, unless the author separately argues that a component reduces risk by its own route. A post that argues for one agenda usually has one to five items, not dozens.

For each distinct ToC, copy the passage(s) that state it EXACTLY as they appear in the document: same words, same order, same punctuation, no paraphrase, no ellipses inside a passage. Copy whole sentences. If a ToC is stated across separate places, give each place as its own passage. Prefer the full statement of the route (all its steps) over one sentence of it, but do not copy surrounding material that is not part of the route. Several ToCs in one document (e.g. one per agenda or per project) are separate items.

If the document has no ToC, return an empty list. Do not invent ToCs that the text does not state.
