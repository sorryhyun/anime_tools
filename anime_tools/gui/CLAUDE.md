# anime_tools/gui/

The server half of the `anime-tools-gui` web panel, torch-free by test. `frontend/CLAUDE.md`
owns the browser half; this file owns the seam — what the server sends, which routes exist,
what is bound where — and nothing about how the browser is built is repeated here.

## `stages.py`: request dataclass → form schema → argv

`stages.py` turns each stage's request dataclass into a form schema and a form payload back
into the request's argv. The registry is `stages/registry.py` (re-exported); `schema()` walks
`_request.args_of(Request)` — the same field list the CLI parser is generated from, so a flag's
kind, default, help, group and drawer reach the form without argparse in between — and
`build_argv()` coerces the payload into a namespace, reads it with `Request.from_namespace` (so the
request's own validation runs server-side, as a 400) and spells it with `to_argv()`. Both happen
in-process: the request modules are torch-free by test, and building all eleven schemas takes
~0.1 s, so there is no child interpreter and no cache.

It is three files behind one name: `stages.py` builds (`schema`, `resolved_schema`, `build_argv`,
`form_values`, `report_path`, `load_schemas`), `_stage_bindings.py` holds the maps below plus
`Bindings` / `UNBOUND` / `preprocess_for` / the subpath helpers, `_stage_field.py` holds `Field` /
`fields_of`. `stages.py` re-exports both, so every caller and test stays on `S.x`; a monkeypatch
reaches only a lookup made through `S` (`server.py`'s `S.load_schemas()` is one).

A `Field` *carries* its `Arg` rather than restating it: dest, kind, flags, default, help, choices,
required, the `--no-` spelling, the label and the `…`-chooser hints are all properties over the one
object the parser was generated from, `to_json()` is the flat dict the browser gets, and
`fields_of(schema)` re-attaches each `Arg` from the request class the schema names. So `_coerce`
dispatches on the `type` / `nargs` `build_parser` hands argparse — a new `Arg.kind` needs no branch
in this module, which is what used to hand a request a string where its own parser put an int.
Field binding:

| Map | Bound to | Shown? |
|---|---|---|
| `ROOT_FIELDS` (`--src`, `--master`, `--dst`, `--image-dir`, …; every caption stage binds all three caption roots) | dataset roots | hidden |
| `SETTING_FIELDS` (`--path_pattern`, `--tagger_dir`, `--checkpoint`, `--prompt_embed` — the detection stages'; the mask stage names its soft prompts per `--masks` row) | Settings stage defaults | hidden |
| `REPORT_SETTING` / `REPORT_INPUTS` (`--report_dir`, groups' `--out`, Export's `--index`) | `report_root` + the stage's own tail | hidden |
| `MASK_FIELDS` | `mask_root` + tail | hidden |
| `PANEL_FIELDS` (Export's `--out`, `--index`) | as above, but a per-run choice | shown |
| `AUTO_FIELDS` (`--device`) | resolved in the child by `_device.resolve_device` | neither shown nor sent |
| `BASIC_FIELDS` | — | shown; everything else in that stage folds under `advanced (n)` |

Report and mask roots are split per-stage (`report_subpath` / `mask_subpath`) so one stage's
`--from_report` can't read another's report, and so a stage's masks land in its own tree. A
blank root means beside the relevant dataset root (`_root_beside`). Whether the form draws a
field at all is `Field.shown` (sent as `shown`; the browser only filters on it), and a drawer's
gate, a required field and an unshown field are never folded — the server settles both, not the
browser. The bound values themselves travel as one frozen `Bindings` (`roots` / `settings` /
`report_root` / `mask_root`), the third argument of `resolved_schema` and `build_argv`.
`PREPROCESS_STAGE` (`resize`) runs as a preflight in front of every stage bound to `dst`;
`NO_PREFLIGHT` names the exceptions.

## The server's shape

| File | What it owns |
|---|---|
| `server.py` | `create_app()`, the static routes and `/api/info`; `Schemas` (the background schema build) and `ClientWatch` (exit with the window) |
| `routes/` | the API, one router per area — `settings` (settings, models, guidebook, update), `jobs` (stages, runs, proposals, `/api/alive`), `dataset`, `desktop` (`/api/pick`, `/reveal`, `/ls`) |
| `_context.py` | `RunContext` — the settings file read **once** per request — plus `NO_CACHE` and `is_loopback` |
| `dataset.py` | the `D.x` façade (`__all__` re-exports the four below) and what it owns itself: the sidebar rows (`list_items` / `_row` / `item_rows`, `set_excluded`, `mask_path`), the item panel (`item_detail`, `ocr_lines` / `ocr_path`, `drawn_on`) and `thumbnail` |
| `_dataset_roots.py` | `Roots`, `resolve_roots`, `dataset_bases` / `reachable` / `owned` / `lexical` / `rel_to_home`, `ensure_*`, the `_rel_key` gate, `item_pattern` / `rel_for_image`, `excluded_trees` / `excluded_entries` |
| `_dataset_captions.py` | the ladder: `Rung`, `CAPTION_LADDER`, `caption_paths` / `caption_write_path`, `parsed_caption`, `caption_versions`, `write_caption` |
| `_dataset_reports.py` | `GROUPS_SUBPATH` / `POSITION_SUBPATH` / `ANALYSIS_KINDS`, `load_groups`, `load_analysis` |
| `_dataset_temp.py` | the drop area: `SPACES`, `temp_home` / `temp_roots` / `temp_summary`, `save_temp_file`, `delete_temp_image`, `clear_temp` |
| `launch.py` | `main()`, `pick_port`, the Chromium app window: the process, not the API |

A router reaches its state through `request.app.state` (`jobs` / `schemas` / `watch`), which is what
lets it live outside `create_app`. `RunContext.bindings()` is the `S.Bindings` a form is bound
with — one object instead of four values recomputed per handler — `stage_step` is every step of a
job built against it (the stage, its preflight and its follow-up alike), and `ctx.scoped_to(rel)`
is how a per-image Run narrows `--path_pattern`. The free `roots_for` / `report_root` / `mask_root`
stay, because Settings' placeholders are those values computed against *empty* settings.

Errors several routes owe alike are answered once: `D.DatasetError` / `P.ProposalError` → 400 and
`jobs.JobBusy` (the slot is taken, raised by `JobManager.start`) → 409 are app-wide handlers in
`server.py`; `_context.found` is the reachable-and-exists 404, `_context.failing_as(what)` the
`OSError` → 500 `"{what}: {e}"` around a route's deliberate write. `PUT /api/settings` writes only
`WRITABLE_SETTINGS` (stage defaults, preprocess, `auto_update`, the raw dataset roots) and 400s any
other key, so the saved forms (`FORM_VALUES_KEY`) and the update cache stay the server's.

## Other server pieces

- `dataset.py` joins the trees (`src`/`dst`/`masks`/`master`/`out`) into the sidebar's image→caption
  tree by relative path, reads/writes single captions, renders thumbnails. Only `master` and
  `revised` are writable. An image's captions are a ladder (`CAPTION_LADDER`, one `Rung` per
  caption kind), shipped to the browser as per-row dot flags and as `caption_versions`' ordered
  list, where a sidecar rung expands into one entry per caption it holds (`v0`, `v1`,
  `revised@2`…). `master` → `revised` → `variants` is the order a caption becomes those texts;
  `history` comes after all three despite holding the oldest text of any, because it is the
  record of a change rather than a text — the panel draws that rung as a diff, and between the
  two writable rungs it read as a third one. It is also the one rung with `dot=False`: the
  sidebar strip says what an image *says*, one dot per text, so `ladder_schema` and `_row`'s
  `captions` map both skip it (a stat per row saved), and it exists only as a badge in the panel.
  The sidebar draws one listing in two orderings,
  `tree` and `groups`;
  `load_groups` reads `<report_root>/<GROUPS_SUBPATH>` and answers rels only, so filters and
  pending dots mean the same thing in both modes. The sidebar's third mode is the drop area
  (`WS.TEMP`, `temp_roots()`): every dataset route and `POST /api/jobs` take `space=temp`, which
  `RunContext.load` answers with the default roots laid out again under `workspace/_temp/` — a
  curation home of its own. A job over it runs *in* it (cwd and `ANIME_TOOLS_HOME`, with the
  weights pinned back to the real `models_dir`), so unbound home-relative defaults (OCR tree,
  exclusion ledger) land inside it; what is bound is spelled absolute, the Settings pattern is
  dropped, `Job.space` is what its report is read back against, and Export is refused — its
  button becomes **Move to dataset**, `POST /api/temp/promote` (`promote_temp`): every
  non-excluded image moves to the same rel under the dataset roots with the files
  `delete_temp_image` would delete, less the reports; all or nothing on a stem clash, 409
  while any job runs, and the drop area is cleared once no image is left in it.
  `/api/temp` counts it, `PUT /api/temp/file` takes one dropped file as the raw body (with
  `unique`, a taken stem lands as `{stem}_1`, `{stem}_2`, … and the answer says where),
  `DELETE /api/temp/file` deletes one image and every file the drop area made of it, and
  `DELETE /api/temp` removes it whole (both 409 while a temp job runs). `/api/temp` also sends
  `accept` (`_TEMP_SUFFIXES`, so `.avif` / `.jxl` only where their plugin is) and `sidecars`
  (`contract.CAPTION_SIDECAR_SUFFIXES`), which is all the browser filters a drop by. A missing groups manifest is not an error; an
  unparseable one is a 400. `POST /api/dataset/exclude` is the ⊘ button:
  `anime_tools.exclude` seen from the server, an instant move rather than a job (there is
  nothing to run and no report to undo), answering with the ledger row and the sidebar row it
  left behind so the listing folds the result in. The ledger is read once per listing rather
  than stat'd per row — it is one small JSON file and the flag is a set membership — and one
  that will not parse is a 400, never an empty listing.
- `ocr_lines` rides in `/api/dataset/item` beside the ladder rather than in it — the words in
  the picture are not a caption — and each row carries one field the sidecar does not spell,
  `usable`: whether `ocr_sidecar.usable_lines` would let that line reach a published caption. The
  floors behind it are the grammar's, so the answer is computed here and the panel only draws it.
- `load_analysis` (`GET /api/dataset/analysis?rel=`) is the caption panel's analysis badge: per
  kind (`ANALYSIS_KINDS` — the position sweep, and its audit phase under `audit/`), the record and
  the instance label map the stage left under `<report_root>/<POSITION_SUBPATH>/…/analysis/`
  (`stages/_analysis.py`), the map shipped as a PNG `data:` URL the browser colours itself. It is
  per image rather than per run because a GUI Run scoped to one image rewrites `report.json`
  with that image alone. A kind with nothing on file is `None`; an unreadable record is a 400.
- The browser never splits a caption: clause structure and every tag's `[start, end)` come from
  `/api/dataset/item` and `/api/dataset/parse` via `position_clauses.tag_spans`, which is what lets
  the editor stay a real `<textarea>` with boxes painted behind it.
- `proposals.py` is `stages/replay.py` seen from the server: `load_report` / `report_rows` /
  `undo_one` are imported; an Undo is `apply_one` with the two texts swapped, except for a row
  whose before-text is empty — the run created that revised caption out of a master, so taking it
  back deletes the file and leaves the master alone. Export branches to `revert_export` at the
  top. A row that records no before-text *at all* (a report older than its stage's
  `target_before`) is skipped as `no-baseline` rather than read as an empty one, which would
  delete a caption that had a text. `proposals.SHAPES` is `contract.REPLAY_SHAPES`, the same objects
  the stage runners replay through; `tests/test_gui_proposals.py` pins the identity.
- `jobs.py` runs one `python -m` subprocess at a time over SSE. A job is a sequence of `Step`s
  sharing one slot, log and stream, because `preprocess_for()` puts `resize` in front of every stage
  bound to the `dst` root; a failing step stops the chain. `masks_merge` and the `NO_PREFLIGHT`
  names sit outside it. A running stage tells the browser nothing but its stdout, so the panel's
  progress bar and log window are read straight off it — `stages/_progress.py::make_progress`'s
  `  [done/total] detail` and the `── step i/n: label ──` header this module prints in front of
  each step of a sequence are the two formats parsed there, and a stage printing neither simply
  has no bar. `Job.to_dict()` carries `kind` (`JOB_KINDS`: `stage` / `download` / `update`) and
  `ids` (what a download or update asked for) — what the page adopts a job by, never its name — and,
  once finished, `written`: the report's own top-level list of the images it wrote, read once, so
  the page re-stats those rows without fetching `/report`.
- The server exits with the window it opened. `main()`'s `--open` implies `--exit-with-window`
  (`--no-exit-with-window` opts out, and the flag alone turns it on for a run that opens nothing),
  which hands `create_app` a `ClientWatch`. The page holds `/api/alive` open for as long as it is on
  screen and the watch stops uvicorn five seconds after the last stream closes, so closing the app
  window reaps the server and the stages it is running (the lifespan's `mgr.shutdown()`) rather than
  leaving them in the terminal. It is a held connection and not a polled heartbeat because a hidden
  tab's timers are throttled to once a minute; the grace is what a reload gets back inside; and
  nothing is armed until the first client attaches, so a `--open` whose browser never appears keeps
  serving.
- Nothing this server hands out is cached without asking (`NO_CACHE`, on the page, its
  assets and `/api/files`). Every one of those files is rewritten under its own URL — the
  bundle by `make frontend`, an image by the stage that re-cropped it — and Starlette's
  `last-modified`-only answer is exactly the case where a browser invents a freshness window
  and draws the old copy without a request. `no-cache` revalidates instead, so the ETag
  makes an unchanged font a 304. The thumbnail route keeps its explicit hour.
- `tags.py` merges the two Danbooru KB files (base CSV = taxonomy; optional `.en.csv` replaces only
  the description) for `/api/tags/describe`, cached on both mtimes; a missing KB answers
  `installed: false` rather than erroring. The same KB answers `POST /api/tags/groups` — each
  tag's coarse drop group (`tag_drop_groups.tag_drop_group`, the resolution the Tag groups stage
  cuts by), keyed by the tag as the browser sent it — for the caption editor's group view.
- `nativepick.py` is both gestures that reach the host's desktop, each a subprocess and neither
  through a shell: the file chooser (zenity/kdialog/osascript/PowerShell) behind `POST /api/pick`,
  and `reveal()` behind `POST /api/reveal` — the ↗ beside a name in the panel, which opens a folder
  in the host's file manager or selects a file inside its own (`open -R`, `explorer /select,`,
  freedesktop `ShowItems`, else the parent folder via `xdg-open`). A file is never handed to the app
  that claims its type, so the button can only ever show a folder. Both are localhost-only
  (`_is_loopback` — the window opens where the *server* is), and reveal is `D.reachable`-guarded
  like every other read. `/api/info`'s `can_reveal` is the pair of those two conditions answered up
  front, so the panel draws no button it cannot honour; `/api/ls` is the chooser's fallback for
  headless or remote browsers, and reveal simply has none.
- What the panel may read is `dataset.dataset_bases()`: the curation home plus any root the
  saved settings pin outside it (`reachable()`, lexical). What it may create is narrower —
  `owned()`, under the home only — so a typo in an external root is a missing root, not a new empty
  directory.
- ⚙ Settings is four dialogs, not one tabbed one (`SETTINGS_PANES` in `frontend/src/config.ts`):
  roots, stage defaults + preflight, models, update. Only the open pane is mounted, so
  `SettingsOut` carries `null` for the other three. The Models pane runs
  `python -m anime_tools.downloads` (the `model-catalog` skill): `/api/models` answers
  `{packs: [{id, title, description}], models: [Asset.to_dict()…], models_dir}` — `packs` in
  `PACKS` order, only packs that have rows, each model carrying its `pack` — and
  `POST /api/models/download {ids}` takes row or pack ids, expanding a pack before the job is named
  so the job stays `download:<row ids>` (and its `ids` are those rows).
- `guidebook.py` + `guidebooks/*.md` are the manual the panel opens (☰ → 📖). One book per UI
  language, keyed by the same locale ids `frontend/src/i18n/` uses, and a locale with no book of
  its own reads the English one rather than 404ing. They sit in the package because
  `packages.find` ships only `anime_tools*`: an installed copy has no `docs/` tree, so a book
  under it would open an empty window everywhere but a checkout. `GET /api/guidebook?lang=` sends
  the markdown unrendered — the server has no markdown library and the page already owns how the
  panel looks — plus `base`, the book's own directory on GitHub, which is what the browser
  resolves a book's relative `../../../docs/x.md` links against so a click leaves for GitHub
  instead of dying inside a `<dialog>`. The `translator` agent owns keeping the four in step.
- `updates.py` is the Update pane's half of `anime_tools/update.py` (which owns what an update
  *is*): `GET /api/update` answers the version row — installed (`/api/info`'s `version`), the latest
  release, their ordering, the notes, and which of the four install shapes this is (`bundled` is
  the trainer's pinned copy, named by `update.BUNDLED_ENV` in the launch env: its newer release is a
  note rather than the ☰ badge, and it asks GitHub only on "Check now") — and
  `POST /api/update/run {version}` starts it as `update:<tag>`, one `python -m anime_tools.update`
  step in the same single job slot the stages and downloads share. GitHub's answer is cached six
  hours in the settings file (`update_check`), and the network is touched only on `?force=true`
  ("Check now") or when the `auto_update` checkbox is on and the cache has aged out — so an offline
  or opted-out panel still renders what it knows. Only the installer's `uv tool` environment may be
  rewritten; a checkout or a venv install gets the refusal (`refusal()`, the same answer the pane
  greys its button on) as a 409. The route is a plain `def`: FastAPI runs it in the threadpool, so
  the GitHub call cannot stall a streaming job.
- The panel's own chrome is translated (`frontend/src/i18n/`), and so are the two things the
  browser reads *as* prose rather than as data: the dock's navigation (the panel buttons and the
  stage names on them) and what the stage bar's (?) reveals (a stage's doc and its notes), both
  keyed by the registry's own ids and both falling back to what this server sent. So a docstring
  edited here is the English of that (?) and stays the answer in every locale that has no line for
  the stage. Everything else the server owns (argparse labels and help, the model catalog) ships as
  it arrives.

`static/` is the committed bundle built from `frontend/` by `make frontend`; never edit it by
hand, and CI fails on drift.

Tests: `test_gui` (the guidebook route and that every UI language has a book that ships
included), `test_gui_dataset`, `test_gui_proposals`, `test_gui_nativepick`,
`test_gui_updates` (version ordering, the cached check, the refused install shapes — never the
network), `test_boundary` (`create_app()` without torch).
