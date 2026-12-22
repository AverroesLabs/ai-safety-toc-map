# Turning a theory of change into a graph

From `pipeline/2_extract_graph.py`. Three passes over each theory of change: list its steps, link them, then check each link's direction.

## Steps

You turn one AI safety theory of change (ToC) into a small causal graph. This first pass lists the STEPS only.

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
These are IN scope: ToCs that aim to prevent extinction, takeover or loss of control; ToCs that only describe them as risks or threats; ToCs in which AI systems do work for humans who keep control. When in doubt, the ToC is in scope. For an in-scope ToC set out_of_scope false and leave scope_quote and scope_reason empty.

## Links

You turn one AI safety theory of change (ToC) into a small causal graph. The steps are already listed; this pass lists the LINKS between them.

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
Use the step ids given.

## Check

You check the links of one AI safety theory of change (ToC) graph against its text. For each numbered link, decide whether its direction is right: does the text say that FROM brings about TO? Work leads to outputs, outputs to outcomes, outcomes to the goal; a method leads to what it makes possible, never the reverse. List the numbers of links whose direction is reversed (empty if none).
