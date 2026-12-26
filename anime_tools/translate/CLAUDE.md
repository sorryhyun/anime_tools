# anime_tools/translate/

Manga pages, Japanese to Korean: `python -m anime_tools.translate <folder>`. Usage and output:
`docs/translate.md`. The training, the evaluation and the export of the weights are the research
repo's (`anima_research/manga_mt/`); only what a user runs is here.

It is not a stage and is not in `stages/registry.py`:

- it reads a folder of original pages, not `workspace/resized/` (small lettering is lost there);
- it does not read `{stem}.ocr.txt`: that has the resized geometry, nested boxes kept, no furigana
  and no secondary text. This reads with `det_nest="outer"`, `ruby=True` and `sub=True`;
- it writes no caption and nothing Export publishes, so it has no `--apply`. It writes
  `workspace/translate/<work>/` only.

| Module | What it owns | Torch |
|---|---|---|
| `prompt.py` | the two training prompts, the terminology prompt, `Ask` | no |
| `glossary.py` | `terms.tsv`: series, names, candidates; `data/names_ja_ko.jsonl` | no |
| `pages.py` | `Page` / `Crop`, `crops.json`, page order, `aside` | no |
| `html.py` | `index.html` | no |
| `requests.py`, `cli.py` | the flags | no |
| `run.py` | the order of it all | in the bodies |
| `read.py` | detector + reader → `Page`s | in the body |
| `hy_mt3.py` | the int8 loader and the batched generation | yes |

## What bites

- The prompts and `page_order` are what the LoRA was trained on. A change to either is a change to
  the model: retrain, or leave them. `page_order` is deliberately not `ocr.reading_order`.
- `terms.tsv` is written once and is the user's from then on. Only a run with no such file, over
  the whole work (`--limit 0`), drafts one.
- `crops.json` is saved after the reading and again after the translation, so a translator that
  fails costs no reading: `--again` goes on from it.
- The detector and the reader leave the card before the translator loads (7 GB of weights).
- `auto_switch_to_flash=False`: without it transformers' continuous batching answers `sdpa` by
  fetching a compiled FlashAttention kernel from the Hub and running it. An installed
  `flash_attn` is used (`resolve_attn`).
- `load_model` puts one int8 file on comfy-kitchen's kernel, checks each tensor's `comfy_quant`
  tag, and never sees the base weights. A new export has to keep that format.
- `data/names_ja_ko.jsonl` is made by the research repo's `manga_mt/src/names.py` (Wikidata, CC0),
  cut to the characters with a work, a Japanese label and a Korean one, and to the four fields read.

## Tests

`tests/test_translate.py`. The loader and the batching run on the CPU over a tiny random Hy-MT3
written in the shipped format; the real weights are not covered.
