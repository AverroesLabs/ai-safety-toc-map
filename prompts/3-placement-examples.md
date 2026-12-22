Worked examples of placing theories of change under the map, done by hand by Jason (examples 1-4 and 9: 2026-12-07, taxonomy v1.2; examples 5-8, outside AI control: drafted 2026-12-08 and checked by Jason, taxonomy v1.8). Each shows the author's steps as extracted, then how they were placed and rewritten, then what changed.

EXAMPLE 1. Redwood Research, "An overview of control measures".
Author's steps:
- AI inputs, outputs, and reproduction information are logged universally and robustly -> Asynchronous and blocking monitoring can easily connect to logging -> AIs are prevented from causing existential problems despite attempting subversion
- Artifacts are linked to the AI trajectories that produced them; AI trajectories show which artifacts were accessed and how -> Reviewers can view the causal tree of AI trajectories and outputs -> Reviewers can trace artifacts potentially containing leaked knowledge -> AIs are prevented from causing existential problems despite attempting subversion
Placed:
- AI inputs, outputs, and reproduction information are logged universally and robustly -> Asynchronous and blocking monitoring can easily connect to logging -> Black-box monitoring -> Monitoring
- Artifacts are linked to the AI trajectories that produced them; AI trajectories show which artifacts were accessed and how -> Reviewers can view the causal tree of AI trajectories and outputs -> Black-box monitoring -> Monitoring
What changed: the author's goal is far broader than the steps (they skip several levels), so the steps connect to the most specific node they serve, Black-box monitoring, not to the goal. The goal itself is absorbed by the map (it restates the X-risk / loss-of-control nodes).

EXAMPLE 2. Google DeepMind's argument in its Gemini 4 safety report.
Author's steps:
- GDM avoids training directly against its monitors; GDM avoids using monitor outputs to filter training data -> The model is not optimized to hide its reasoning -> The model's chain of thought remains faithful -> GDM detects harmful trajectories through monitoring -> GDM intervenes on harmful trajectories -> Gemini 4 models are highly unlikely to cause severe harm
Placed:
- Avoid training directly against monitors; avoid using monitor outputs to filter training data -> The model is not optimized to hide its reasoning -> The model's chain of thought remains faithful -> CoT monitoring -> Black-box monitoring -> Monitoring
What changed: named labs and models are generalised ("GDM avoids ..." becomes "Avoid ..."), so steps merge across authors. "GDM detects harmful trajectories through monitoring" restates Monitoring. "Gemini 4 models are highly unlikely to cause severe harm" is a model-specific version of the loss-of-control node, so it is the same as that node, not a new step. A faithful chain of thought serves CoT monitoring specifically, the most specific node it fits.

EXAMPLE 3. Jan Wehner and IAPS, "Honeypots for AI Agent Insider Threats".
Author's steps:
- Deployers use honeypots against AI agents; Deployers conduct fake agent swarm sting operations; Deployers instill false beliefs about honeypots and consequences -> Agents become uncertain whether opportunities are traps -> Malicious agents attempt fewer attacks; Agents miss real opportunities to collude -> Organizations defend against agent insider threats
- Works against the goal: Agents shift attacks to less detectable vectors; Evidence of agent misbehavior is suppressed
Placed:
- Deployers use honeypots against AI agents; Deployers conduct fake agent swarm sting operations; Train false beliefs about honeypots and consequences into models -> Agents become uncertain whether collusion opportunities are traps -> AI agents stop colluding -> Harmful AI actions are deterred -> Control
What changed: deterrence is its own way of keeping untrusted AI under control, beside monitoring, so the route connects to the deterrence node, not to the author's broad goal. Steps say concretely what happens ("AI agents stop colluding"). Claims that something works against a step are not placed on the map; they go in the notes of the step they work against.

EXAMPLE 4. Ryan Greenblatt and coauthors, "The case for ensuring that powerful AIs are controlled".
Author's steps:
- AI labor legibly evaluates risk; AI labor aids government policy enforcement; AI labor designs mechanisms for more palatable restrictions -> Restrictions become more palatable -> More delay is built prior to exogenous risk
Placed:
- AI agents uplift risk analysts; AI agents uplift policy enforcement; AI agents uplift policy makers -> the policy steps they support, which sit low in the map because policy feeds the technical routes. Today the closest are the nodes under "AI systems are not capable enough to overpower or evade humans", such as "Warning shots: incidents and warning signs are reported and acted on" and "The riskiest AI systems are not built" and "The riskiest AI systems are not deployed".
What changed: the steps are rewritten as what the AI does for whom (uplift). "More delay before exogenous risk" is a means, not a goal of its own; the route connects to the specific policy nodes the uplift supports. When the map lacks such a node, the step is a candidate for a new one.

EXAMPLE 5 (misuse). Ryan Greenblatt, "Managing catastrophic misuse without robust AIs" (LessWrong, 2024).
Author's steps:
- The lab creates a separate biology model endpoint -> The lab requires identity checks for biology endpoint access -> Users find it hard to maintain multiple accounts -> Users cannot try many times to evade monitoring before bans -> Users find it hard to reliably jailbreak the entire monitoring ensemble -> Adversaries are prevented from catastrophically misusing models
- The lab builds an automated bioterror monitoring ensemble -> The ensemble flags suspicious biology endpoint queries -> Domain experts audit suspicious queries -> Auditors find evidence of bioterrorism -> The lab permanently bans those users; The lab refers them for investigation -> Potential bioterrorists can be criminally prosecuted
- The lab trains the biology model to refuse bioterror questions -> Adversaries are prevented from catastrophically misusing models
Placed:
- Developers offer dangerous biology capabilities only through a separate, identity-checked endpoint -> Access to dangerous capabilities is limited to vetted users. Also -> Know-your-customer: providers can trace use of their AI systems to the users responsible.
- Developers build automated monitors for bioterror queries -> Domain experts audit flagged queries -> Misuse attempts are detected and stopped. Developers refer users with evidence of bioterrorism to authorities -> Detected misuse attempts are shared across developers and with authorities.
- Users cannot retry many times before being banned -> Jailbreaks: safeguards hold up against attempts to bypass them.
- Developers train models to refuse bioterror questions -> Models refuse or lack dangerous capabilities.
- "Adversaries are prevented from catastrophically misusing models" is the same as Misuse.
What changed: the monitoring here watches users for misuse, not AI systems for harmful actions, so it goes under misuse detection, not under Control's Monitoring. The same word can belong to different branches, and the step goes where its mechanism acts. The author's one long chain splits into the separate safeguards it combines (access limits, detection, jailbreak resistance, refusal), and each goes under its own node. "The lab" becomes "developers".

EXAMPLE 6 (governance). Felipe, "How should you slow down AI progress if it becomes necessary?" (EA Forum, 2026).
Author's steps:
- A hard cap limits AI companies' total R&D compute; A progressive tax applies to R&D compute; A cap limits compute for individual training runs -> Evasion of R&D compute restrictions is limited -> AI companies use less compute for internal R&D -> Algorithmic progress slows through critical capability windows -> Society has more time to prepare for coming capabilities; Society has more time to adapt -> Catastrophic AI risks are addressed; A software intelligence explosion is addressed
- Restrictions are updated as new evidence emerges -> Algorithmic progress slows
Placed:
- Governments cap AI companies' total R&D compute; Governments tax R&D compute progressively; Governments cap compute for individual training runs -> Compute limits: frontier AI training compute is capped or restricted.
- Evasion of R&D compute restrictions is limited -> Frontier AI workloads comply with compute restrictions.
- Compute restrictions are updated as new evidence emerges -> Compute limits.
- Algorithmic progress slows through critical capability windows -> Pause: capabilities slow, giving safety work more time. "Society has more time to prepare" and "to adapt" are the same as that node.
- "Catastrophic AI risks are addressed" is the same as X-risk. "A software intelligence explosion is addressed" is a catch-all goal, dropped.
What changed: each policy instrument goes under the specific governance node it implements, not under the broad goal. The time a slowdown buys is a supportive input (Support: Pause), not a goal, and the author's two "more time" steps merge into it. Steps say who acts ("governments cap...").

EXAMPLE 7 (concentration of power). Sciarrino, "Lie detection is best when it's cheap to cooperate" (LessWrong, 2026).
Author's steps:
- Developers accelerate low-cooperation-cost lie detection -> Developers make remote lie detectors widely available -> The public tests politicians using remote lie detectors; The public tests frontier lab leaders using remote lie detectors -> The public demands lie detection in debates or interviews -> Politicians face less scope to evade lie detection; Lab leaders face less scope to evade lie detection -> The public selects better political leaders; The public selects better frontier lab leaders -> Concentration-of-power risk is reduced
- The public tests politicians -> Politicians are less likely to mislead the public; Politicians are more likely to follow through on campaign promises
Placed:
- Researchers develop remote lie detection that needs little cooperation -> Remote lie detectors are widely available -> the two routes below.
- The public tests politicians with lie detectors -> Politicians are less likely to mislead the public -> Democratic institutions keep governments accountable as AI spreads.
- The public tests frontier AI developers' leaders with lie detectors -> Leaders of AI developers cannot easily mislead the public -> AI developers stay accountable.
- "Concentration-of-power risk is reduced" is the same as Concentration of power.
What changed: the author links everything straight to the branch top. The steps connect to the specific accountability nodes they serve instead, one route for politicians and one for lab leaders, so a shared early step fans out to two nodes. The catch-all ending restates the branch top and merges into it.

EXAMPLE 8 (war). Paul Scharre on the AI Alignment Podcast, "On Lethal Autonomous Weapons" (2020).
Author's steps:
- Relevant actors negotiate limits on autonomous weapons -> Relevant actors agree on limits on autonomous weapons -> Relevant actors establish networks for future AI cooperation; Relevant actors build experience cooperating on AI governance -> The global community deals with long-term AI safety issues
Placed:
- States negotiate limits on autonomous weapons -> Autonomous weapons are limited by international agreement. "Relevant actors agree on limits on autonomous weapons" is the same as that node.
- States build networks and experience for cooperating on AI -> States coordinate on AI.
- "The global community deals with long-term AI safety issues" is a catch-all goal, the same as the root.
What changed: an agreement step that says what a node says is the same as it, even in different words. The author's second aim, cooperation experience as a by-product, is a separate route to a different node and is not dropped. Vague actors ("relevant actors") become the actor the source means ("states").

EXAMPLE 9 (grouping). Disempowerment, when its children were first placed under it.
Before, flat under "Disempowerment: humanity keeps meaningful control as AI does more of the world's work":
- People keep control of consequential decisions and the understanding to make them
- People keep meaningful work, purpose and lives
- Human augmentation: humans keep up with AI
- Democratic processes become faster and more representative
- The economy keeps serving people as AI does more of the work
- Culture and public discourse stay shaped by and for people
- States stay accountable to their citizens even when they no longer need human labour or taxes
- Competition among AI-run organisations does not select against human interests
After, in three groups taken from the canonical source (Kulveit et al., Gradual Disempowerment):
- Key decisions and roles stay with people: People keep control of consequential decisions and the understanding to make them; People keep meaningful work, purpose and lives
- People's say over society grows stronger: Human augmentation; Democratic processes become faster and more representative
- The economy, culture and states keep serving people: The economy keeps serving people as AI does more of the work; Culture and public discourse stay shaped by and for people; States stay accountable to their citizens...; Competition among AI-run organisations does not select against human interests
What changed: each group is a distinct way the parent comes about (keep roles, strengthen people's voice, keep the systems aligned with people), at the same breadth as its siblings, named for what changes. The groups follow the mitigations the canonical source lists, not a theme invented for the list.

RULES THESE SHOW:
- Connect each step to the most specific node it serves, even when its author linked it to something much broader.
- A step that restates a node, including a version of it for one named model, lab or organisation, is the same as that node.
- Group by recognised method families (CoT monitoring, black-box monitoring, white-box monitoring; compute tracking, compute limits), not by vague outcomes such as "monitors detect harm more reliably".
- Generalise named actors in step labels; keep the name in the source.
- An author's broad goal is often a means, not an end ("more delay"); connect the route to the specific nodes it supports.
- Works-against claims go in the notes of the step they work against, not on the map.
- Group children by the distinct ways the parent comes about, following a canonical source where there is one; groups sit at the same breadth as their siblings.
- The same word can belong to different branches: monitoring users for misuse is not monitoring AI for control. Place a step where its mechanism acts.
- A policy instrument goes under the specific governance node it implements.
- The time a policy buys (a slowdown, a pause) is a supportive input, not a goal.
- When an author links everything to a branch top, connect each route to the specific node it serves, and merge the catch-all ending into the top.
