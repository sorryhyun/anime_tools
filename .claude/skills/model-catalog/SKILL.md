---
name: model-catalog
description: The model catalog (anime_tools/downloads/) — every checkpoint's repo, files,
  destination and installed probe; derived rows that build (the English tag CSV); the rule
  that loaders import their paths from here. Load before adding a weight, moving one, changing a
  loader's default path, or touching the GUI Models pane.
---

# The model catalog

The package is four halves: `_catalog.py` (the rows, each with its repo, subfolder, revision and
destination written in it, plus `by_id` / `by_pack` / `expand` / `ensure`), `_locations.py` (only
the names a loader outside the catalog imports: the tagger's repo and dir, the SAM3 and soft-prompt
flag defaults, PE-Spatial, the OCR readers' file names, the detector's weight file, the wiki
parquet), `_assets.py` (`Asset` / `Pack` and the fetch engine) and `_cli.py`
(`python -m anime_tools.downloads`). `__init__.py` exports the catalog API and the `_locations`
names.

`anime_tools/downloads/` (torch-free) is one `Asset` per checkpoint: the tagger + its backbone (public pixai by default; dbv4 is gated), SAM3, PE-Spatial,
the SAM3 subject soft prompt, the OCR trio (AnimeText detector, PaddleOCR-VL-1.6 base, the manga
OCR reader), the Danbooru tag KB and its English build. Each row carries repo, files, destination,
`used_by` / `stages`, a `pack`, and an offline `installed` probe.
`python -m anime_tools.downloads [ID…]` fetches in catalog order (an ID is a row or a pack); the
GUI's Models pane runs exactly that. `tests/test_downloads.py` pins the behaviour below.

## The one rule

It is the single source of truth for weight locations. A loader reaches its weights by row id
(`ensure(row_id)`, below), so the row's `dest` is the one spelling of the path; a name goes in
`_locations.py` only when a loader needs it outside a row (a `--checkpoint` flag default,
`default_pe_spatial_path`, the file names `ocr/reader.py` checks). A path you
could point elsewhere is a Download button that writes where the loader doesn't look;
`test_rows_land_where_the_loaders_look` is the guard. Destinations hang off `models_dir()`
(`_env.py`), which follows the curation home. The tagger's `TAGGER_HF_REPO` /
`TAGGER_HF_SUBFOLDER` / `DEFAULT_TAGGER_DIR` live here too (`tagger.dbv4_meta` re-exports them).

A loader's fetch-on-first-use goes through `ensure(row_id, *, fetch=True, missing=None,
dest=None, **overrides)` (`_catalog.py`): the row's dir, fetched by `Asset.fetch` when a required
file is absent; `fetch=False` raises `missing(dest)`; `dest` / `overrides` re-point the row at a
caller's own path (`load_pe_spatial(model_path=…)`, `ensure_tagger_checkpoint(dir, repo,
subfolder)`). PE-Spatial, the tagger checkpoint, the AnimeText detector and both OCR reader rows
use it — never a hand-rolled `hf_download` + flatten.

## Row kinds

- HF-hub rows (most): `repo` + `files` (+ `subfolder`, `repo_type`), fetched through `_hf.py`
  under the user's token. `gated="<accept-terms url>"` marks a row whose repo needs a click; the
  GUI shows the link.
- Plain-HTTPS rows (`url=`): the soft prompt, the tag KB go through
  `Asset._fetch_http`, with the recovery text on failure.
- Derived rows (`derived=(<input row ids>,)` + `build=callable`): the downloads are inputs
  that stay in the hub cache, and the probe asks for the file `build` writes, so a hub sweep can't
  turn a built row back to "missing". One exists: `danbooru_tags_en` builds its CSV from the 45 MB
  Danbooru wiki mirror. `tagger_onnx` was the other until 2026-09-09, when the tagger's exported
  graph went — see `anime_tools/tagger/CLAUDE.md` for why. A derived row that reads another row's
  product sits after it in catalog order and refuses when the input is absent.

## Packs

`PACKS` (a tuple of `Pack(id, title, description)`, display order) is the vocabulary a Download
button is a button for: `tagger`, `tags`, `masking`, `ocr`, `grouping`,
`translate`. Every
row names exactly one via `Asset.pack` (pinned by
`test_every_row_names_a_pack_and_every_pack_is_known`;
the id list itself is pinned too, because the trainer hides packs by id — its Models panel shows
the Anima half and leaves the curation packs to this GUI). `by_pack()` buckets the catalog in
`PACKS` order, catalog order inside, dropping empty packs; `expand()` turns a mix of row and pack
ids into row ids (catalog order, deduped) and raises `KeyError` naming both vocabularies on a
typo. A name that is both a row and a pack (`tagger`) resolves as the pack. The CLI's `--list`
prints rows under pack headers and accepts pack ids; `/api/models` ships `packs` (only those with
rows) beside `models`, and `/api/models/download` expands a pack before naming the job, so the
job stays row-level. Pack titles and descriptions are server text: the browser renders them as
they arrive.

## Adding a row

1. Add the `Asset(...)` to `catalog()` in dependency order. Pick a stable `id`; the GUI and the
   trainer address rows by it. Give it a `pack=` from `PACKS` — a new kind of weight gets a new
   `Pack` first.
2. Write the repo, subfolder, revision and `dest` in the row itself. The loader reaches it with
   `ensure("<id>")`; only a name the loader needs outside that call (a flag default, a file name
   it checks) goes in `_locations.py`. Never spell the path in the loader.
3. If the row is derived, write the `build(dest, log)` callable here and list its inputs in
   `derived`.
4. Tests: `test_downloads.py` — `test_rows_land_where_the_loaders_look` gets the new loader
   pair; a derived row gets a build test that writes its product and asserts the probe flips.
5. `anime_tools/gui/guidebooks/guidebook.md` lists what the Models pane installs.

**Every model here runs on torch.** onnxruntime, `onnx` and `onnxscript` were dropped 2026-09-09:
the tagger's exported graph existed only to beat timm on an Apple CPU, and `mps` beats them both
(`anime_tools/tagger/CLAUDE.md`), while the AnimeText detector moved to the vendored
`anime_tools/vision/yolo12.py` and now fetches the upstream `model.pt` instead of its
`model.onnx`. A new row that would want an ONNX runtime back should say why torch cannot serve
it — the answer so far has always been that torch can.
