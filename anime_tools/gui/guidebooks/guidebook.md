# anime_tools Guidebook

This is the start-to-finish guide to curating a dataset with anime_tools: install, put your
images in place, open the web GUI, run the caption / grouping / mask stages in order, and publish
the result as a ready-to-train dataset. It is written for someone who installed from the one-line
installer and has never opened the code. It explains what
each stage reads and writes and how to take a run back; the knobs themselves are on each stage's
form, generated from its own `--help`, and the design docs linked from each section explain them.

---

## Table of Contents

1. [What this is](#1-what-this-is)
2. [Requirements](#2-requirements)
3. [Install](#3-install)
4. [The curation home and its layout](#4-the-curation-home-and-its-layout)
5. [Hugging Face sign-in and models](#5-hugging-face-sign-in-and-models)
6. [The GUI](#6-the-gui)
7. [The workflow, stage by stage](#7-the-workflow-stage-by-stage)
8. [CLI equivalents](#8-cli-equivalents)
9. [Updating](#9-updating)
10. [Troubleshooting](#10-troubleshooting)
11. [Further reading](#11-further-reading)

---

## 1. What this is

`anime_tools` is a dataset-curation toolkit for anime diffusion training. It takes a folder of
images with hand-written captions and produces everything a training run reads — bucket-resized
images, corrected and enriched captions, caption variants, a typed tag index, training masks,
and a grouping manifest for thinning duplicates.

It installs on its own — no DiT, no VAE, nothing from a training stack — and everything it
writes is a plain file on disk, so the dataset it produces can go to any trainer.

---

## 2. Requirements

| Item | Note |
|---|---|
| Python | 3.13. The installer pins it; `uv` fetches one if the machine has none. |
| GPU | Optional but strongly recommended. Every model stage (the tagger, SAM3, PE-Spatial, OCR) runs on CPU, at a fraction of the speed. Each stage picks CUDA when torch sees it and CPU otherwise. |
| OS | Linux, Windows, macOS. On macOS there is no CUDA and no triton; the package shims SAM3 around both, so the SAM3 stages run on CPU there. |
| Disk | The models the stages fetch on first use (the tagger backbone, SAM3, PE-Spatial, OCR, the Danbooru tag KB) plus a resized copy of your dataset under `workspace/`. |

> Windows torch is CPU-only on PyPI. The PowerShell installer defaults to the CUDA 13.0
> torch index for that reason (§3). Linux torch from PyPI already bundles CUDA.

---

## 3. Install

### 3.1 One line, no checkout

Linux / macOS:

```bash
curl -fsSL https://github.com/sorryhyun/anime_tools/releases/latest/download/install.sh | sh
```

Windows (PowerShell):

```powershell
irm https://github.com/sorryhyun/anime_tools/releases/latest/download/install.ps1 | iex
```

Both install [uv](https://astral.sh/uv) if it is missing, then `uv tool install` the latest
release into its own virtual environment, torch and SAM3 included, and put `anime-tools-gui`
on your PATH. No git checkout and no CUDA toolkit are needed: the torch wheel carries its CUDA
runtime.

Two environment variables steer the installer:

| Variable | Effect |
|---|---|
| `ANIME_TOOLS_VERSION=v0.27.0` | Install that tag instead of the latest release. |
| `TORCH_INDEX=https://download.pytorch.org/whl/cu128` | Extra package index for torch. The PowerShell installer already defaults to the cu132 one (the channel a 50-series card needs); set this for an older CUDA runtime, or `…/whl/cpu` for none. On Linux it is only needed for a CPU-only build. |

When it finishes, open a new shell so the PATH change is seen, then:

```bash
cd <your dataset folder>
anime-tools-gui --open
```

### 3.2 As a dependency of your own project

```bash
uv add "anime-tools[all] @ git+https://github.com/sorryhyun/anime_tools"
```

There is no PyPI package; pin a tag or point `[tool.uv.sources]` at a checkout. One thing to
copy into your own `pyproject.toml`: SAM3 pins `numpy<2`, and that pin is stale. This repo
overrides it, but uv honours `[tool.uv]` only in the workspace root, so a project that
depends on anime-tools has to repeat the override or the resolve fails on numpy:

```toml
[tool.uv]
override-dependencies = ["numpy>=2.0"]
```

The installers above pass the same override on the command line.

### 3.3 Running the CLIs from a tool install

`anime-tools-gui` is the only command on your PATH. To run a stage from the terminal, run
Python inside the tool's environment:

```bash
uv tool run --from anime-tools python -m anime_tools.downloads --list
```

---

## 4. The curation home and its layout

Everything is relative to one directory, the curation home. It is, in order of precedence,
`ANIME_TOOLS_HOME`, then `ANIMA_HOME` (also honoured, so a tree already set up under that
variable works unchanged), then the directory you run from. `anime-tools-gui --home <dir>` sets it
for that server.

```
<home>/
  (source_dir)/                   INPUT  — your images + hand-written captions; the tools only read it
  workspace/                      everything the tools produce
    resized/<rel>.png               bucket-resized image — the tree every stage reads
    resized/<rel>.txt               the revised caption (stage output)
    resized/<rel>.history.txt       what that caption used to say, one line per version
    resized/<rel>.variants.txt      shuffle / dropout variants, v0 = pristine
    ocr/<rel>.ocr.txt               words in the picture (OCR); not a caption
    masks_sam/                      the SAM3 mask generator's own tree
    masks/<rel>/{stem}_mask.png     the merge — what Export publishes
    captions/<stage>/report.json    what each run did, and how to undo it
    groups/groups.json              the grouping manifest
    _excluded/excluded.json         images you took out of the pipeline
    _excluded/{resized,masks,ocr}/    and the files that moved out with them
  (export_target_dir)/            OUTPUT — the published dataset; written only by Export
  models/                         model weights (ANIME_TOOLS_MODELS overrides)
```

The two names outside `workspace/` are only defaults: they are the `src` and `out` dataset
roots, and ⚙ Settings (§6.4) points either one at a folder you already have.

Three rules explain most of what you will see:

- `(source_dir)/` is read-only for the stages. Your captions there are the *master*. Every
  stage writes a *revised* caption under `workspace/resized/` instead, falling back to the master
  when no revised caption exists yet. Only two things ever write the master: the caption editor
  in the GUI when you edit that rung by hand, and Export.
- Every stage that opens an image opens it under `workspace/resized/` — masking and grouping
  included, so the whole pipeline shares one geometry. An image that exists only in
  `(source_dir)/` is invisible to them. That is why the GUI runs Resize automatically before
  any stage that needs it (§7.1).
- Nothing writes outside `workspace/` except Export (§7.9). You can delete the workspace and
  regenerate it; you cannot lose a master caption to a stage.
- `workspace/_excluded/` is the exception you make on purpose: the images you took out of the
  dataset (§6.5). Nothing in it is read by a stage, and Export publishes it under
  `(export_target_dir)/_excluded/` — beside the tree the trainer reads rather than inside it.

Image files are matched to captions by stem: `chars/alice/001.png` reads `chars/alice/001.txt`.
Subfolders are kept as-is through the whole pipeline (`<rel>` above).

> Upgrading from a pre-workspace install (one that wrote `(export_target_dir)/resized/`
> directly): `python -m anime_tools.workspace.migrate` prints what it would move and
> `--apply` moves it. It renames directories and never merges: an existing destination is
> reported and skipped. A dataset root you had pinned to the old path in ⚙ Settings is named
> but not rewritten — clear it there yourself.

---

## 5. Hugging Face sign-in and models

SAM 3 is gated on the Hugging Face Hub (the default pixai tagger backbone is Apache-2.0 and
public; only the optional older dbv4 backbone, GPL-3.0 and never vendored, is gated too). A gated
model needs a token with read access, and the account behind it has to have accepted the repo's
terms once.

In the GUI: ☰ → ⚙ Settings… → Hugging Face → paste a token. It is handed to
`huggingface_hub`'s login and stored by it, never shown again. The header shows ⚠ no HF
token until one is set. Gated rows in the Models list carry an accept the terms link; open
it signed in as the same account.

Nothing has to be pre-fetched: every stage fetches what it needs on first use. The
Models & weights dialog (☰ → Models & weights) lists one row per checkpoint — what it is
for, whether it is installed, where it lands — grouped under packs, the sets that install
together: Tagger, Danbooru tag DB, Masking, OCR, Grouping, Translation. Each
pack header has a Download pack button, each row its own Download, and the bar at the
bottom Download all N missing. A download runs as an ordinary job, one at a time, sharing the
slot with the stages. The buttons only move the wait, and any gated-repo refusal, to a moment you
picked.

From the terminal:

```bash
python -m anime_tools.downloads --list        # every row under its pack: installed / MISSING, repo, destination
python -m anime_tools.downloads               # fetch every missing one
python -m anime_tools.downloads sam3 ocr      # fetch by row id or pack id
```

Weights land under `<home>/models/` (`ANIME_TOOLS_MODELS` overrides), except the SAM3 subject
soft prompt, which sits at `networks/calibration/`.

---

## 6. The GUI

```bash
anime-tools-gui --open              # http://127.0.0.1:8790, opens the browser
anime-tools-gui --home ~/datasets/x # a different curation home
anime-tools-gui --host 0.0.0.0      # expose on the LAN (a headless GPU box)
```

If the port is busy the next free one is used and printed. `--host 0.0.0.0` has **no
authentication** — put your own tunnel in front of it. The server itself never loads a model:
every stage runs as a `python -m …` subprocess, one at a time, and its output streams into the
panel.

The ↗ beside the dataset name in the title bar, and beside an image's name above the preview,
hands that folder or file to your own file manager — a folder opened, a file selected inside its
folder (never opened in an image viewer). It is drawn only when the browser is on the same machine
as the server, since that is where the window would appear; over the LAN there is no ↗.

### 6.1 The sidebar is the dataset

Every image under `(source_dir)/`, in its folders, with dots on the row for what exists:
resized, has a mask, has text (`T`), and one dot per caption rung. Under each image its captions form a
ladder, oldest first:

| Rung | File | Editable |
|---|---|---|
| master | `(source_dir)/<rel>.txt` — hand-written; the stages only read it | yes |
| history (`revised@1`, `revised@2`, …) | `<rel>.history.txt` — what the revised caption used to say, before each run that replaced it | no |
| revised | `workspace/resized/<rel>.txt` — the stage output; the next run rewrites it and keeps this text as a version | yes |
| variants (`v0`, `v1`, …) | `<rel>.variants.txt` — generated; `v0` is the pristine revised caption | no |

The filter box narrows the tree; `↑`/`↓` or `j`/`k` walk the images; `#<rel>|<kind>` in
the URL is a link to one caption. The tree / groups toggle draws the same listing in two
orders — the folders, or the near-twin groups the Groups stage found (§7.7). A row struck
through and wearing `⊘` is one you excluded (§6.5).

### 6.2 The caption editor

Selecting an image shows it (source / mask / text boxes) beside its captions, one editor with a
badge per version. The tag bag and each position clause are boxed in the text; the boxes come
from the server's own parser, so the browser never guesses at a caption's structure.
Double-click a tag to look it up in the Danbooru tag KB (once it is downloaded).

The **groups** button in the editor's header tints every tag by the drop group the Tag groups
stage (§7.3) would remove it under — seven hues shared by nineteen groups, and a dashed box for
a tag the KB does not know, which no group ever drops. Under the editor it lists the groups this
caption holds, with a count each; click one to see its tags alone, and again for all of them. It
needs the Danbooru tag KB, and stays on from image to image until you turn it off.

Save (⌘/Ctrl+Enter) writes `master` or `revised`; the other rungs are read-only. Every
write pushes the text it replaced onto the history rung, by hand or by a stage alike. A save
tells you what to do next: a downstream text-embedding re-encode always, and re-run Correct
too when you edited a revised caption that already had a `.variants.txt`, because that
sidecar is now stale.

Below the captions, an image that the OCR stage has read shows the text in the image with
each line's confidence and position (§7.6).

After the version badges, an **analysis** badge appears on an image the position stage
(§7.4) has looked at. It is not a caption: selecting it swaps the editor for what the stage
saw — the instance masks it cut, painted over the resized image one colour per subject, and
beside each colour its position and the tags the clause took (or why the image was skipped).
When the multiview audit phase looked at the image, its verdict, witnesses and masks are
there too. The record is kept per image beside the position report, so a run over another
image leaves it alone, and the next run over this one replaces it.

### 6.3 The dock is the stage runner

The button strip along the bottom is the stage list: Resize sits behind the scenes, and
the buttons are Autotag · Curate · OCR tagging · Grouping · Masks · Export. Curate holds three
stages (Position tagging / Tag correction / Tag groups) and Masks holds two (Setup / Merge),
picked inside
the panel. One click opens a stage's form; a second click on the open one folds the dock away.

The form is generated from the stage's own `--help`. It opens on the knobs a run changes its
mind about; the rest fold under ▸ advanced (n) at the bottom of each group, with a note when
a hidden field is off its default. Dataset roots, the report root and the model paths never
appear on a form — they come from ⚙ Settings.

- Run runs the stage on the selected image alone (just `<rel>`).
- Run batch runs it over every image the Settings `path_pattern` names — `*` is the whole
  dataset.
- Undo puts back what the last run of this stage wrote, by replaying its report backwards.
- Cancel stops the running job.

A Run writes for real. There is no Apply gate in the GUI: what a run replaces becomes a
version badge on the caption (`revised@2`), the run's report is read back as a per-image diff
in the caption panel, and Undo is that report replayed with the two texts swapped. Undo is
guarded: a caption you edited by hand after the run is left alone and counted as skipped.

The newest output line shows in the stage bar; the log button opens the whole thing. A
stage that walks images shows a progress bar; a run with a preflight in front of it shows
step 1/2 · resize first.

### 6.4 ⚙ Settings is four dialogs

| Dialog | What it holds |
|---|---|
| Settings | The curation home and models dir, the five dataset roots (`src`, `master`, `dst`, `masks`, `out`), the Hugging Face token. |
| Advanced settings | Stage defaults filled into every stage that takes them (`path_pattern`, the tagger dir, the SAM3 checkpoint and soft prompt, the report root, the mask root), and the Preprocess block — the Resize stage's own form, since Resize has no dock button. |
| Models & weights | The model rows of §5. |
| Update | The installed version against GitHub's latest release, the startup check, and the Update button. |

Each dialog saves only what it holds. Roots are relative to the curation home; a missing one is
flagged. The panel may read any root the saved settings point at, but it will only create
directories under the home, so a typo in an external root is a missing root rather than a new
empty one.

The ☰ menu's Language row switches the panel between English, Korean, Japanese and
Chinese in place; a first visit follows the browser's own language list. Only the panel's chrome
is translated — a stage's title, its form labels and help come from its `--help` and stay in
English, and captions, tags and paths are data.

---

### 6.5 Taking an image out of the pipeline

The `⊘ exclude` button beside an image's name drops it from the dataset without deleting
anything. Its resized copy, its mask and its OCR sidecar move into `workspace/_excluded/`,
the image goes into the ledger there, and from then on:

- Resize skips it, so it never comes back into `workspace/resized/`;
- every other stage therefore never sees it, since they all walk that tree;
- Export publishes it under `(export_target_dir)/_excluded/` instead of into `resized/`, so
  the trainer never reads it but you still have it.

Your source image under `(source_dir)/` and its hand-written master caption are **not**
touched. `↩ put back` on the same button moves every file back where it came from and takes
the image out of the ledger, and the stages see it again on the next run.

Use it for the picture that is a duplicate, a bad crop, or simply not what this LoRA is
about — anything you would otherwise delete and then wish you had not. There is no Apply
gate and no Undo in the run bar: excluding *is* the gesture, and un-excluding is its inverse.

---

## 7. The workflow, stage by stage

Run them top to bottom. Each stage reads the resized tree, so an image only ever goes through
Resize once, and each caption stage reads the revised caption the previous one wrote.

### 7.1 Resize (automatic)

Reads `(source_dir)/`. Writes `workspace/resized/<rel>.png`.

Every image lands in the bucket tier that resizes it the least, keeping its native aspect
inside that tier's token band. The geometry is deterministic, so a re-run finds every image
already at its bucket and skips it. There is no size floor: a small image is scaled up into its
bucket like any other, so every image in the source tree reaches the stages.

You never click it: the GUI runs it as the first step of every stage that reads the resized
tree, and a run over one image resizes just that image. Already-current images are skipped, so
the preflight is near-free. Always writes; there is no dry run.

> The tiers (`target_res`) must match what your training pipeline expects, or each side keeps
> re-resizing the other's output.

### 7.2 Autotag captions

Reads each resized image and its caption (revised, else master). Writes the revised
caption. Model: the Anima Tagger (tagger checkpoint + the public pixai backbone).

Predicts an Anima-order tag string — `rating, count, characters, copyrights, @artists,
generals` — per image. Three modes:

| Mode | What it does |
|---|---|
| `missing` (default) | Only images no caption speaks for. Nothing existing is touched. |
| `merge` | Appends tags the caption lacks, keeping its position clauses. |
| `overwrite` | Replaces the caption outright. The old text is kept as a history version. |

Only `missing` is non-destructive; the other two are undoable through the history rung and
Undo. Treat the output as a starting point — check names, series and artists before training.
See [`docs/anima_tagger.md`](../../../docs/anima_tagger.md) for the tagger itself.

Two knobs decide what the tagger may say:

- **Exclude tags** (`exclude_tags`) — a comma-separated list the tagger never writes, such as
  `speech bubble, *text`. `*` matches any run, so `*text` takes `english text` and
  `japanese text`. It filters only the tagger's proposals: in `merge` a tag the caption already
  holds stays, so to take one out of finished captions run `overwrite` with the list.
- **Masked** (`masked`) — tags each image with what its mask (§7.8) ignores painted white, the
  part a masked-loss run never trains on. A masked-out speech bubble or background is then not
  tagged, and neither are extras standing in it. The white itself reads as `white background`
  / `simple background`, so the image is also tagged as it is and a background tag only the
  painted copy has is dropped. An image with no mask is tagged as it is. Run Masks before
  Autotag for this; turn it off when you train without the mask.

### 7.3 Correct + mirror captions

Reads the master captions and the Danbooru tag KB. Writes the revised caption and,
optionally, `.variants.txt`.

Mirrors each master into a corrected revised caption: tags typed against the KB and ordered
into Anima's buckets, an optional trigger word slotted in, an optional `@no-artist` sentinel,
and optional drop groups that strip whole tag families from every mirrored caption without
touching the master. With a variant count set it also writes `<rel>.variants.txt`: `v0` is the
corrected caption, `v1…` are smart-shuffled and dropout draws, each encoded verbatim downstream.

Dry-run by default from the CLI, like Autotag and Position; the GUI always applies, and the
`report.json` every run leaves is what Undo replays backwards. The KB is the Danbooru tag KB
row in Models (§5); its optional English row rewrites the descriptions the tag lookup shows.

> Correct mirrors the master. A revised caption's position clauses survive a re-run (they
> are re-attached to the fresh mirror), but tags Autotag `merge` added to the flat bag do not,
> so run Correct before Autotag `merge`, not after.

#### Drop tag groups

The other caption stage under Curate. Reads the revised caption (the master, for an image with
none yet) and the Danbooru tag KB. Writes the revised caption.

Removes the groups you tick — `artist`, `clothing`, `lighting`, `pose`… — from every caption, and
nothing else: the tags left keep their order, and no trigger word, `@no-artist` or bucket order is
added. That is the difference from Correct's drop groups, which reorder around the same cut. It
is for a style or concept LoRA, whose trigger word should learn what the dropped tags would
otherwise explain. `keep_tags` protects a tag no group may take (a trigger word that is itself an
`@artist`), and under Advanced `category_paths` names a KB subgroup no tick covers.

A tag the KB does not know is never dropped, so turn on the editor's **groups** view (§6.2)
first to see what a tick will take. A write removes the image's `.variants.txt`, whose `v0` is
the caption before the cut; Undo puts the caption back. Follow a run with the trainer's
text-embedding re-encode.

### 7.4 Position captions

Reads resized images and their captions. Writes the revised caption. Models: SAM 3
(gated), the subject soft prompt, the Anima Tagger.

For an image with two or more subjects, detects each one, orders them in reading order, tags a
mask-blanked crop of each, and rewrites the caption into the position-clause grammar:
`<flat tag bag>. On the left, …. On the right, ….` A tag that belongs to one subject moves
out of the flat bag into that subject's clause; nothing the curated caption never said is
invented beyond a small allowance. Single-subject images are skipped and say why in the report.

An apply drops any stale `.variants.txt` beside the captions it rewrote. Backing it out is
its own mode, `--flatten`, which merges every clause back into the flat bag with no model
loaded — or Undo. The full grammar, the gates and every knob are in
[`docs/position_captions.md`](../../../docs/position_captions.md).

### 7.5 Multiview audit

Has no button of its own: it runs as the position stage's first phase, set by that form's
`multiview_audit` (`report` audits and tags nothing, `apply` also feeds each admitted finding
into the same run's sweep). Its CLI still runs it alone.

Reads the single-subject images the position stage skipped. Writes the revised
caption — `multiple views` appended to the flat tag bag, and only that. Models: as
Position.

Finds `1girl` images that are really several views of one girl and reports each with a
contact sheet under the report directory. The apply is gated to the strong findings by
default; a weak finding has only the geometry behind it, so review its sheet first.

> The hand-written master is never touched. The text an apply replaces is kept as a history
> version, and Undo replays the report. See
> [`docs/multiview_audit.md`](../../../docs/multiview_audit.md).

### 7.6 OCR text

Reads resized images. Writes `workspace/ocr/<rel>.ocr.txt`. Models: the
AnimeText text-block detector (finds balloon lines and the sound effects drawn onto the
artwork) and the manga VL reader (reads every box — Japanese, Chinese, English; hearts, small
kana and hand-lettered sfx included). Both are the OCR pack in Models & weights.

Records the words in the picture — dialogue, signs, sound effects — one line per text block
with its position. It is not a caption: nothing downstream encodes it, no caption is read or
written, and no re-encode is needed afterwards. The image panel shows the lines. By default
ASCII-only lines are dropped (page numbers, URLs); a balloon is one block, so its columns arrive
as one line.

### 7.7 Build groups

Reads resized images. Writes `workspace/groups/groups.json`. Model: PE-Spatial.

Clusters near-identical images — duplicates, alternate versions, crops of one picture — per
top-level folder, by visual content rather than filename or caption. The sidebar's groups
ordering draws the result: one collapsible header per group, so redundancy sits together and
is easy to thin out. Filters and pending dots mean the same thing in both orderings.

Re-running is cheap: features are cached under `~/.cache/near_twin/` (`NEAR_TWIN_CACHE`
overrides) and stamped with the file's size and mtime, so a re-resize recomputes exactly the
images that changed. Tighten or loosen the clustering with the two match thresholds on the
form. See [`docs/grouping.md`](../../../docs/grouping.md).

### 7.8 Masks: Setup, Merge

Read resized images. Write `workspace/masks_sam/` and its merge under
`workspace/masks/` — 8-bit `{stem}_mask.png` mirroring the source subfolder. Model: SAM 3.

- Setup is a list of masks, one row each: a role — **keep** (only kept regions train) or
  **ignore** (this region leaves the loss) — and a kind — **text**, a SAM3 prompt such as
  `speech bubble`, or **soft**, a learned prompt file (`.safetensors`). + adds a row, × removes
  one. The default is one row keeping the subject through the shipped soft prompt; balloons
  and lettering are ordinary ignore rows.
- Merge takes the pixel-wise minimum of its input trees into `workspace/masks/`, the tree the
  sidebar tints pink and Export publishes. The default input is the generator's
  tree; a missing input is skipped, and a hand-painted tree can be listed beside it.

The two directories are one setting, not two fields, because a second tree merged in beside
the generator's would name a mask identically and overwrite it in a shared tree. Masks always write;
regenerate to
change one. See [`docs/masking.md`](../../../docs/masking.md).

### 7.9 Export workspace

Reads the workspace. Writes `(export_target_dir)/` — and, for a revised master,
`(source_dir)/`.

Export publishes the dataset, never the temp area (images dragged onto the window, kept in
`workspace/_temp/`). While the sidebar is on the temp area, Export's run button is
**Move to dataset** instead: it moves every temp image that is not excluded into the dataset at the
same relative path, with its captions (master and revised, with their history and variants), mask and
OCR sidecar, then opens the dataset on the first one moved; run Export from there. An image whose
name the dataset folder already holds (any extension) stops the whole move until it is renamed or
deleted in the temp area, and excluded images stay behind.

The only stage that writes outside the workspace. It publishes six artifact kinds — image,
revised caption, variants sidecar, mask, revised master, caption index (plus a layout-JSON
caption when **Caption format** asks for one) — each decided on
its own against its destination: identical files are skipped (byte compare for text, size and
mtime for pixels), so re-exporting an unchanged dataset is a walk and a stat apiece. It always
copies, never links, so the export tree survives the workspace being cleared.

The image it publishes is the original from `(source_dir)/`, not the resized copy the stages
read — the trainer buckets it itself. Two options change that. **Resize cap** (`resize_cap`)
opens a token field (`resize_cap_tokens`, 4200 by default: the 1024 tier's ceiling, about
1024×1024 pixels; pixels are tokens × 256) and downscales any original over it to that size,
keeping its aspect; smaller images publish untouched. **WebP** (`webp`) re-encodes every image as
`{stem}.webp`. Masks always follow their image: each one is mapped back from the resized copy it
was drawn on and published at the published image's size. If a previous export left the same
image under another extension, Export does not delete it; it names it as stale in the log, and
you should remove it, since the trainer refuses two images with one name.

**Sidecars only** (`sidecars_only`) publishes no images at all: only captions, variants, masks,
the revised master and the caption index, and no `_excluded/` copy. Use it when the trainer
resizes from `(source_dir)/` itself: the captions land where its resized images will be, each
mask is published at its original's full size, and exclusions reach the trainer through the
workspace ledger. It cannot be combined with Resize cap or WebP.

**Caption format** (`caption_format`) is a dropdown. `anima` (the default) publishes each
caption as `{stem}.txt` and nothing else. `layout_json` also publishes `{stem}.layout.txt`
beside it: the same caption converted into the MOSS-Image layout-JSON prompt (with the OCR text
lines included when Combine OCR is on), which the trainer's MOSS-Image cache reads instead of
converting the caption itself. The `.txt` stays in Anima format either way, so one export serves
both model lines. It needs the Danbooru tag KB (Settings > Models); without it the run stops
before copying anything. Switching back to `anima` removes the `.layout.txt` an earlier export
left beside each caption it publishes, so the trainer cannot read an out-of-date one; Undo puts
them back.

From the CLI it is dry-run by default and lists what it would copy. In the GUI Run copies,
and Undo restores the text it overwrote from the export's own ledger; an overwritten
pixel cannot be restored and is reported as such. Only what Export wrote leaves the workspace.

It is the one stage with no per-image Run and no `path_pattern`: a publish is the whole
workspace. One image published on its own would land beside a tree the trainer still reads as
the whole dataset, which is the opposite of what pressing Export asks for.

---

## 8. CLI equivalents

Every stage is a `python -m` module over the same request object the GUI form fills, with one
flag per form field (`--help` lists them). Paths are relative to the curation home. Caption
stages spell flags with underscores (`--path_pattern`), grouping and masking with hyphens
(`--source-dir`); either spelling is accepted everywhere.

| Stage | Module | Writes without `--apply`? |
|---|---|---|
| Resize | `anime_tools.stages.cli.resize_images` | always writes |
| Autotag | `anime_tools.stages.cli.autotag_captions` | dry run → `report.json` |
| Position | `anime_tools.stages.cli.position_captions` | dry run → `report.json` |
| Correct | `anime_tools.stages.cli.correct_captions` | dry run → `report.json` |
| Tag groups | `anime_tools.stages.cli.drop_group_captions` | dry run → `report.json` |
| Audit | `anime_tools.stages.cli.audit_multiview` | dry run → `report.json` |
| OCR | `anime_tools.stages.cli.ocr_captions` | dry run → `report.json` |
| Groups | `anime_tools.grouping.cli.build_groups` | always writes `groups.json` |
| SAM3 masks | `anime_tools.masking.cli.generate_masks` | always writes |
| Merge masks | `anime_tools.masking.cli.merge_masks` | always writes |
| Export | `anime_tools.stages.cli.export_workspace` | dry run → `report.json` |
| Exclude (§6.5) | `anime_tools.exclude` | dry run → prints what would move |

The dry-run stages write `report.json` under `workspace/captions/<stage>/` and stop.
`--apply` writes for real. Position captions and the multiview audit also take
`--from_report <report.json>`, which replays a dry run's proposals without loading a model,
skipping any caption that changed in between, and writes `apply_report.json` beside the report
it read. Autotag has no such flag: its pass is one forward per image, so re-running it is
cheaper than working out what to skip. The GUI's Undo is the same replay backwards.

```bash
python -m anime_tools.stages.cli.autotag_captions --mode merge            # dry run
python -m anime_tools.stages.cli.autotag_captions --mode merge --apply    # write
python -m anime_tools.stages.cli.export_workspace --apply                 # publish

python -m anime_tools.exclude char_aki/bad.jpg --note "bad crop" --apply  # take one out
python -m anime_tools.exclude --list                                     # what is out
python -m anime_tools.exclude char_aki/bad.jpg --restore --apply         # put it back
```

The Python API is the same object: [`examples/`](../../../examples/README.md) has one runnable
script per feature, API beside CLI.

---

## 9. Updating

```bash
uv tool upgrade anime-tools          # tool install
uv lock --upgrade-package anime-tools   # as a dependency
```

The GUI is a committed bundle, so an update needs no frontend build. A stage's form is
generated from the installed code, so a new flag appears on the form by itself.

---

## 10. Troubleshooting

A stage fails with a gated-repo error (401 / 403 from the Hub). The token is missing, or
the account has not accepted that repo's terms. Set the token in ⚙ Settings, then open the
accept the terms link on the row in Models & weights, signed in as the same account. The
Download button reproduces the failure without a full stage run.

`uv` fails resolving numpy in my own project. SAM3's stale `numpy<2` pin. Add the
override from §3.2 to your `pyproject.toml`.

macOS: `import sam3` complains about triton, or a tensor cannot be put on `cuda`. Both are
handled inside the package's SAM3 loader; if you see them, you are importing sam3 yourself or
running an old release. The SAM3 stages run on CPU there, slowly.

Windows: torch has no CUDA. PyPI's Windows torch is CPU-only. Reinstall with the PowerShell
installer, which defaults to the CUDA index, or set `TORCH_INDEX` explicitly.

A stage sees no images / does nothing for this image. The image is not under
`workspace/resized/`. Most likely the `src` root does not point at your dataset, or the image
was excluded.

"saved — .variants.txt is now stale". You edited a revised caption that had variants. Re-run
Correct with the same variant count, then re-encode the text embeddings downstream.

Undo says it skipped things. The caption no longer holds what the run wrote — you or a later
run changed it — so that row was left alone. The skipped rows are still in the report.

A run reads the wrong report, or two stages share one. Each stage keeps its own directory
under the report root (`captions/autotag`, `captions/position`, …); the root is one Settings
value and moving it moves them all. Leave it blank to keep reports beside the `dst` root.

---

## 11. Further reading

- [`docs/anima_tagger.md`](../../../docs/anima_tagger.md) — the tagger, its vocab and calibration.
- [`docs/position_captions.md`](../../../docs/position_captions.md) — the clause grammar, gates and
  knobs.
- [`docs/multiview_audit.md`](../../../docs/multiview_audit.md) — the audit's verdicts and sheets.
- [`docs/grouping.md`](../../../docs/grouping.md) — near-twin grouping.
- [`docs/masking.md`](../../../docs/masking.md) — subject masks and their merge.
- [`examples/README.md`](../../../examples/README.md) — the Python API, one script per feature.
