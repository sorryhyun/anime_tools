# Manga translation

`anime_tools.translate` reads a folder of Japanese manga pages and translates them to Korean. It
is a tool of its own, not a stage: it reads your original pages, changes none of them, and writes
nothing the dataset or Export uses.

Needs an NVIDIA card. The translator is 7.5 GB to download and takes 7 GB of VRAM before its KV
cache; the reading models are the OCR pack.

## Install

It is not part of `anime-tools[all]`:

```bash
uv sync --extra translate                              # a checkout (--all-extras has it too)
python -m anime_tools.downloads translate ocr          # optional: fetched on first use otherwise
```

## Run

```bash
python -m anime_tools.translate path/to/2513832
```

writes `workspace/translate/2513832/`:

| File | What it is |
|---|---|
| `index.html` | the pages with the Korean over the balloons, one at a time, and a table of both texts. Right click or → for the next page |
| `img/` | copies of the page files |
| `terms.tsv` | the work's glossary |
| `crops.json` | every box with its text, confidence and translation |

A folder with a name of one or two letters takes its parent's as well (`2404938/ja` →
`2404938_ja`).

Each balloon is translated with the rest of its page as background, and its line breaks are kept.
An aside at a balloon's edge is read and translated on its own, and shown under the main text.

## Speed

56 pages (817 balloons) on an RTX 5070 Ti, 2026-12-26: 70 s to load the reader and read, 69 s to
translate, 13.7 GB of the card in use at most. With FlashAttention 2 installed the translation takes
17 s; it is used when it is there and never fetched. The two word about one balloon in eight
differently.

## The glossary

The first run over a whole work writes `terms.tsv`. Lines in use are the names of the characters of
the work's series, from Wikidata. The series is read off the full names in the text; name it with
`--series 鬼滅の刃` when that finds none.

Lines that open with `#` are candidates and are not used: names that may be plain words, recurring
words that a dictionary does not have as plain ones, with the translation the model gives them, and
furigana. To use one, take the `#` off and
correct the Korean. Then translate again, without reading again:

```bash
python -m anime_tools.translate path/to/2513832 --again
```

The file is never overwritten. Delete it for a new draft.

## Flags

| Flag | |
|---|---|
| `--out DIR` | another output folder |
| `--again` | translate `crops.json`'s text again, after an edit to `terms.tsv` |
| `--html_only` | write `index.html` again from `crops.json`, without a model |
| `--limit N` | the first N pages, with no new glossary |
| `--no_page` | each balloon without its page |
| `--no_sub` | without the asides |
| `--no_terms` | without `terms.tsv` |
| `--min_score` | the reader's confidence a text needs (0.5) |
| `--slots`, `--kv_share` | texts at once (128) and the share of the free VRAM for their cache (0.6): lower them when memory runs out |

## From Python

```python
from anime_tools.translate import Ask, TranslateRequest, Translator, run_translate

run_translate(TranslateRequest(folder="path/to/2513832"))

translator = Translator.load()
page = ("どうしたの?\n夜遅いのに…", "ちょっと\n眠れなくて")
print(translator.translate([Ask(ja, page) for ja in page]))
```

## Limits

- Japanese to Korean only.
- Names outside the glossary can come out differently from one balloon to the next.
- Sound effects are often spelled by sound rather than translated.
- The training text is mostly from adult works, and the model does not soften such text.
