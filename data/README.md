# The data files

Five files hold the data. The map, the hand-built tree and the document list are in this folder. The theories of change and their graphs are too big for git and come as assets of the [latest release](https://github.com/AverroesLabs/ai-safety-toc-map/releases/latest). Rows join on `toc_id` and `doc_id`.

## The theories of change: `tocs.csv.gz` (release)

One row per theory of change, with repeats and cross-posts folded into one row. It holds 85,874 rows from about 27,400 documents. Each row has:
- `toc_id`, `doc_id`, `url`, `title`, `author`, `org`, `date`, `platform` (`lesswrong`, `eaforum`, `org-site`, `arxiv`, `blog`, `grant` or `program`) and `source_type`.
- `who`, `whose` and `context`: whose theory of change it is, and a line on the document it sits in.
- `voice`: `own`, `describing_other` (the author describes someone else's) or `critiquing_other`.
- `scope`: what it is for (`project`, `agenda`, `org`, `plan` or `field`).
- `scope_class`: `catastrophic_route` (it names a route to AI catastrophe), `safety_unstated` (AI safety without naming the route), `other_ai` or `not_toc`. The map uses the first two.
- `explicitness` (`explicit` or `implicit`) and `confidence`, as the extracting model judged them.
- `intervention` and `outcome`: one-line summaries.
- `repeats_folded_in`: how many repeats of the passage were merged into this row.
- `text`: the passage, word for word. Where `text_status` is `quote_only`, only its first 600 characters are given, because the source's licence allows only a quote. `licence` records what we know of the source's terms. See `LICENSE-DATA.md`.

## The graph of each theory of change: `graphs.zip` (release)

One JSON file per theory of change, `graphs/<toc_id>.json`, as a model extracted it before any merging. `nodes` are its steps:
- `id` (`s1`, `s2`, ...), `label` (the change, at most 12 words), `label_source` (the author's words for it) and `type` (`activity`, `output`, `outcome` or `goal`).
- `role`: `direct` work on the problem, or `enabling` work such as funding or training people.
- `quote`: the passage the step comes from, and `quote_found`, whether it was found word for word in the source.
- `inferred`: true when the author implies the step but never states it. `from_context`: true when it was taken from the surrounding document (only for where the route says it leads).

`edges` are `{from, to, relation, quote, inferred}`, where `relation` is `leads_to` or `works_against`. `model` names the model that extracted it.

## The hand-built tree: `data/tree.json`

The top of the map, written by hand, which placement walks each step down. Each node has `id`, `label`, `note` (what it covers), `also_called` (other names authors use for it, where any) and `children`. A node with only `id` and `ref` is a second place in the tree for the node `ref`, which serves two branches.

## The documents: `data/documents.csv`

Every document we read or screened: `doc_id`, `url`, `title`, `author`, `date`, `platform`, `found_via` (the search that found it), `screened`, `passed_screen`, `read_in_full`, `n_tocs_found` and `n_tocs_kept`.

## The map: `data/toc-graph.json.gz`

One gzipped JSON object with `nodes` and `edges` (written by `pipeline/5_export.py` from the finished map).

Each node has:
- `id`: a hand-built node's own id (such as `goal-good-future`); a step's id is its first theory of change's `toc_id` and step, such as `eaf-...#s3`; groups and families have `grp…` and `fam…` ids.
- `label`, `type` (`activity`, `output`, `outcome` or `goal`), `description`.
- `taxonomy` (true for the hand-built tree) and `grouping` (true for model-made groups and families). A family's `description` starts "Family along: …" and names the dimension that sets it apart from its siblings.
- `sources`: the theories of change the step comes from, each with `id`, `title`, `url`, `by`, `date` and the `quote` behind the step (trimmed to 200 characters here).
- `merged_steps`: other authors' wordings merged into this node.
- `tocs`: the `toc_id` of every theory of change with a step merged into this node (all of them, while `sources` is trimmed to four).
- `tocs_through`: the `toc_id` of every theory of change with a step at this node or anywhere beneath it, most steps there first. Each id is a row of `tocs.csv`. The top node lists nearly all of them.
- `n_tocs` and `n_voices`: how many theories of change and authors the node holds.
- `flag`, where set: a doubt the checks left for a reader ("possible harm", "neutral fact", "author link doubtful", "vague parent", "mixed family").
- `label_original`: the source's wording, where the label was translated into English.

Each edge is `{source, target}` and means "source leads to target". A node's first edge is its place in the tree; any further edges are other steps it also leads to.
