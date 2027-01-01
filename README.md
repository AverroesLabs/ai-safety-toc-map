# A map of AI safety theories of change

Almost everyone working on AI safety has an account of how their work helps: a theory of change, a chain of steps from what they do to the outcome it should bring about. We collected 76,619 of them from blogs, forums, organisation sites, grant pages and papers, turned each into a small graph of steps, and merged the graphs into one map of about 215,000 steps under a hand-built tree of how AI could go well. The web page, with the poster, an explorer for the map and a table of the raw data, is at **[averroeslabs.org/ai-safety-toc-map](https://averroeslabs.org/ai-safety-toc-map/)**.

## What is here

```
data/         the map, the hand-built tree, every document we read (fields in data/README.md)
prompts/      the prompts that read the documents, and the worked examples the placement judges see
pipeline/     the steps that turn documents into the map, numbered in order
poster/       the code that draws the poster
toc-dag/      a tool and a guide for using the map with an AI assistant
```

Two more files are too big for git and come with the [latest release](https://github.com/AverroesLabs/ai-safety-toc-map/releases/latest): `tocs.csv.gz`, every theory of change with its passage and source, and `graphs.zip`, the graph extracted from each one. The A0 poster is there too, as PDF.

## How the map was made

1. **Find theories of change.** A model screens each document, then copies out every passage that states a theory of change ([prompt](prompts/1-find-tocs.md); `pipeline/1_find_tocs.py`).
2. **Turn each into a graph.** A model lists the steps of each theory of change and links them in "leads to" order, keeping the quote behind every step ([prompt](prompts/2-extract-graph.md); `pipeline/2_extract_graph.py`).
3. **Place and merge.** Judges walk each step down the hand-built tree to where it belongs and merge steps that different authors state the same way (`pipeline/3_place.py`).
4. **Clean.** Wide nodes are split into families of similar work, and checks fix reversed links, vague parents and misplaced steps. Then the authors' own links between steps are put back as further edges: a link that a longer path already covers is removed, and the rest are walked down to the most specific step they lead to (`pipeline/4_clean.sh`, `pipeline/lib/refine_links.py`).
5. **Export.** The map is written as the files the web page and the tool read (`pipeline/5_export.py`).

The poster is drawn from the map by `poster/make_poster.sh`, with no model calls. It needs `pip install numpy scipy matplotlib`, about 8 GB of memory and 10 to 20 minutes, and writes the day and night posters (PNG and PDF) to `poster/out/`. With `gcc` installed, the layout step compiles a small C helper and runs about 50 times faster.

The poster's layout was computed on 22 December 2026 from an earlier version of the map, before the authors' own links were put back and the Coefficient Giving entries were included. A poster rebuilt from the current map has the same shape and the same first steps down the sides (`poster/poster_first_steps_final.json`), but its lines fall a little differently, the steps sit in a slightly different order, and one step the current map does not draw is left out.

```
poster/make_poster.sh
```

The steps call OpenAI models (key in `.env` as `OPENAI_API_KEY`) and need `pip install openai numpy matplotlib`. They follow our working file layout, so expect to adjust paths, and model output varies, so a rerun will not match our files exactly.

## Using the map with an AI assistant

`toc-dag/tocmap.py` needs only Python 3 and reads `data/toc-graph.json.gz`:

```
python3 toc-dag/tocmap.py search "chain of thought monitoring"
python3 toc-dag/tocmap.py node ID
```

`toc-dag/PROMPT.md` tells an assistant such as Claude Code how to search the map for a topic, or how to join your own theory of change to the map and draw it.

## Licence

The code is under the MIT licence (`LICENSE`). The map, graphs and other files we made are under CC BY-SA 4.0. The passages we quote belong to their authors and keep their own terms; see `LICENSE-DATA.md`, which also says how to ask for a passage to be removed.
