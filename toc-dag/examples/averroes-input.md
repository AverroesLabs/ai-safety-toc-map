# Input for averroes.json

A project's whole theory of change, given to an assistant exactly as written below, with the "Fill out your theory of change" prompt from the web page. Following `toc-dag/PROMPT.md`, the assistant turned it into `averroes.json`: render it with `python3 toc-dag/tocmap.py render toc-dag/examples/averroes.json --out averroes.html`.

* A. We build public infrastructure for automated safety research: donated compute, a shared project registry, automated paper re-derivation, legibility tests, and a global theory of change graph. Anyone can use them without asking permission, including an autonomous researcher.
* B1. More safety research. Donated compute adds agents outside the labs. The registry and the graph spread them across open problems instead of crowding onto the same few.
* B2. More trust in research. Re-derivation reproduces each claim from scratch, finds its true scope, catches errors, and narrows where sabotage can hide.
* B3. Humans oversee and steer research. Researchers and funders create Theory-of-Change blueprints that inform research directions, and agents pick open nodes beneath them. Legibility tests keep research readable, so humans can follow what they build on. Funders have the most leverage, since philanthropy funds most safety research outside frontier labs, so we work toward funders requiring re-derivation on their grants.
* C. Decentralized safety research keeps pace with the labs. Verified outside results keep up with work inside labs, labs face credible outside scrutiny, and the field closes safety problems sooner. Catastrophic risk falls.
