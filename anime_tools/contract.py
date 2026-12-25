"""The constants both halves of the seam spell: this package's CLIs and GUI, and
the trainer (``anima_lora``) that shells out to them.

**Stdlib only.** Nothing here imports another ``anime_tools`` module, so the GUI
server, the resident autotag worker's driver and the trainer can all read it
without pulling a stage (and its torch) into their process. Pinned by
``tests/test_boundary.py::test_contract_is_torch_free``.

Everything below is part of the CLI/stdio surface a consumer was written
against. That surface is append-only within one :data:`CONTRACT_VERSION`; a
removed or renamed name bumps it, and the trainer asserts the version it
expects.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass

CONTRACT_VERSION = 2
"""Bumped on any incompatible change to a name in this module or a stage's flags."""

# --- resident autotag worker (``tagger/cli/autotag_server.py``) ---------------
# Only these sentinel lines reach **stdout**; logging goes to stderr. The driver
# reads live, so each is one line, flushed.
AUTOTAG_READY = "ANIMA_AUTOTAG_READY"
"""The worker has loaded its model and is serving requests."""
AUTOTAG_RESULT_PREFIX = "ANIMA_AUTOTAG_RESULT\t"
"""``prefix + caption`` — one per request, also the single-image CLI's output."""
AUTOTAG_ERROR_PREFIX = "ANIMA_AUTOTAG_ERROR\t"
"""``prefix + message`` — the request failed; the worker keeps serving."""

# --- batch autotag (``stages/autotag.py``) ------------------------------------
AUTOTAG_MODES = ("missing", "merge", "overwrite")
"""``--mode``: only ``missing`` is non-destructive (see ``docs/anima_tagger.md``)."""

# --- Export's published caption formats (``stages/export_workspace.py``) ------
EXPORT_CAPTION_FORMATS = ("anima", "layout_json")
"""``--caption_format``: ``anima`` publishes ``{stem}.txt`` only; ``layout_json``
also publishes ``{stem}`` + :data:`LAYOUT_JSON_SUFFIX` beside it. The ``.txt``
is the Anima caption under both."""
LAYOUT_JSON_SUFFIX = ".layout.txt"
"""``{stem}.layout.txt``, beside the published ``{stem}.txt``: the MOSS-Image
layout-JSON prompt of that caption — ``captions.layout_json.layout_json(text,
kb)`` of the ``.txt``'s stripped text, UTF-8, no trailing newline. The trainer's
MOSS cache reads it instead of converting the caption itself. It ends in
``.txt``, so a caption walk must skip it (:data:`CAPTION_SIDECAR_SUFFIXES`)."""

# --- caption sidecars ---------------------------------------------------------
CAPTION_SIDECAR_SUFFIXES = (
    ".variants.txt",
    ".history.txt",
    ".ocr.txt",
    LAYOUT_JSON_SUFFIX,
)
"""The ``{stem}<suffix>`` files that sit beside a ``{stem}.txt`` caption and end
in ``.txt`` without being one: variants, history, OCR lines, the layout-JSON
prompt. A walk that collects captions by suffix skips these
(:func:`is_caption_sidecar`); ``tests/test_contract_sidecars.py`` pins the tuple
to each owner's own constant."""


def is_caption_sidecar(name: str) -> bool:
    """Is the file ``name`` one of :data:`CAPTION_SIDECAR_SUFFIXES` rather than
    a caption?"""
    return name.lower().endswith(CAPTION_SIDECAR_SUFFIXES)


# --- tagger checkpoint layout (``tagger/dbv4_meta.py``) -----------------------
# Our half of the tagger — vocab / rules / groups / thresholds / sidecar — is
# fetched into ``models/captioners/`` when a required file is missing.
TAGGER_REQUIRED_FILES = ("config.json", "model.safetensors", "vocab.json", "rules.yaml")
TAGGER_OPTIONAL_FILES = ("thresholds.safetensors", "groups.yaml")
# A dbv4-backed checkpoint carries no ``model.safetensors`` (the weights come
# from the gated upstream repo); the sidecar pair is optional.
DBV4_REQUIRED_FILES = ("config.json", "vocab.json", "rules.yaml")
DBV4_OPTIONAL_FILES = TAGGER_OPTIONAL_FILES + ("sidecar.safetensors", "sidecar.json")
# The ``DBV4_*`` checkpoint sets above also describe a pixai-backed checkpoint:
# the layout is the backbone-backed one, whichever backbone it names.
DBV4_BACKBONE_FILES = ("model.safetensors", "selected_tags.csv", "meta.json")
"""What the dbv4 backbone loader pulls from the upstream repo."""
PIXAI_BACKBONE_FILES = (
    "model.safetensors",
    "config.json",
    "preprocessor_config.json",
    "tagger_pipeline.py",
)
"""What the pixai backbone loader pulls (``tagger_pipeline.py`` is the model code)."""

# --- library names the trainer imports -------------------------------------
TRAINER_IMPORTS: tuple[tuple[str, str], ...] = (
    # shared helpers out of underscore modules: supported, under these names
    ("anime_tools._hf", "ensure_hf_timeouts"),
    ("anime_tools._hf", "hf_download"),
    ("anime_tools._hf", "hf_file_cached"),
    ("anime_tools._walk", "IMAGE_EXTENSIONS"),
    ("anime_tools._walk", "glob_images_pathlib"),
    ("anime_tools._walk", "filter_paths_by_glob"),
    ("anime_tools._json", "write_json"),
    ("anime_tools._env", "resolve_path"),
    ("anime_tools.stages._models", "load_tagger"),
    ("anime_tools.stages._models", "release_models"),
    ("anime_tools.masking._masks", "mask_path_for"),
    ("anime_tools.captions.layout_json", "VISUAL_META"),
    ("anime_tools.grouping.features", "load_512"),
    # the OCR reader: its crop, the read, teacher forcing
    ("anime_tools.ocr.reader", "MAX_PIXELS"),
    ("anime_tools.ocr.reader", "tight_pad_box"),
    ("anime_tools.ocr.reader", "OcrReader.load"),
    ("anime_tools.ocr.reader", "OcrReader.crop_rect"),
    ("anime_tools.ocr.reader", "OcrReader.crop"),
    ("anime_tools.ocr.reader", "OcrReader.read_scored"),
    ("anime_tools.ocr.reader", "OcrReader.encode"),
    ("anime_tools.ocr.reader", "OcrReader.score"),
    # SAM3 grounding
    ("anime_tools.masking", "Sam3Grounder"),
    ("anime_tools.masking", "Detection"),
    ("anime_tools.masking", "mask_box_fill"),
    # everything else the trainer's own code imports: library/, scripts/, gui/,
    # tests/, bench/, i2i_tasks/ (harvested 2026-11-29). Its project/ tree is
    # research code and is not pinned.
    ("anime_tools", "_walk"),
    ("anime_tools", "workspace"),
    ("anime_tools.buckets", "ALLOWED_TARGET_RES"),
    ("anime_tools.buckets", "DEFAULT_FREEFIT_MAX_RATIO"),
    ("anime_tools.buckets", "DEFAULT_TARGET_RES"),
    ("anime_tools.buckets", "EDGE_TOKEN_BANDS"),
    ("anime_tools.buckets", "FREEFIT_BAND_TOLERANCE"),
    ("anime_tools.buckets", "FREEFIT_FROZEN_EDGES"),
    ("anime_tools.buckets", "band_for_tier"),
    ("anime_tools.buckets", "choose_edge"),
    ("anime_tools.buckets", "freefit_band_for_edge"),
    ("anime_tools.buckets", "freefit_bucket"),
    ("anime_tools.captions", "color_tags"),
    ("anime_tools.captions", "position_clauses"),
    ("anime_tools.captions.color_tags", "filter_to_colors"),
    ("anime_tools.captions.color_tags", "filter_to_colors_and_copyright"),
    ("anime_tools.captions.color_tags", "filter_to_colors_and_protected"),
    ("anime_tools.captions.color_tags", "is_comic_tag"),
    ("anime_tools.captions.color_tags", "is_copyright_tag"),
    ("anime_tools.captions.color_tags", "load_copyright_tags"),
    ("anime_tools.captions.correction", "CaptionCorrectionOptions"),
    ("anime_tools.captions.correction", "TagInfo"),
    ("anime_tools.captions.correction", "TagKnowledgeBase"),
    ("anime_tools.captions.correction", "find_tag_csv"),
    ("anime_tools.captions.correction", "load_tag_knowledge_base"),
    ("anime_tools.captions.correction", "tag_key"),
    ("anime_tools.captions.correction", "tag_kind"),
    ("anime_tools.captions.implied_tags", "drop_implied_tags"),
    ("anime_tools.captions.layout_json", "_VISUAL_META"),
    ("anime_tools.captions.layout_json", "caption_to_layout"),
    ("anime_tools.captions.layout_json", "centered_box"),
    ("anime_tools.captions.layout_json", "layout_json"),
    ("anime_tools.captions.ocr_sidecar", "DEFAULT_MIN_DET"),
    ("anime_tools.captions.ocr_sidecar", "DEFAULT_MIN_GLYPH"),
    ("anime_tools.captions.ocr_sidecar", "OcrLine"),
    ("anime_tools.captions.ocr_sidecar", "ocr_sidecar_path"),
    ("anime_tools.captions.ocr_sidecar", "read_ocr"),
    ("anime_tools.captions.ocr_sidecar", "text_boxes"),
    ("anime_tools.captions.ocr_sidecar", "usable_lines"),
    ("anime_tools.captions.ocr_sidecar", "write_ocr_for"),
    ("anime_tools.captions.position_clauses", "PositionClause"),
    ("anime_tools.captions.position_clauses", "TEXT_PREFIXES"),
    ("anime_tools.captions.position_clauses", "assign_positions"),
    ("anime_tools.captions.position_clauses", "compose_caption"),
    ("anime_tools.captions.position_clauses", "flatten_caption"),
    ("anime_tools.captions.position_clauses", "has_text_clauses"),
    ("anime_tools.captions.position_clauses", "horizontal_names"),
    ("anime_tools.captions.position_clauses", "parse_caption"),
    ("anime_tools.captions.position_clauses", "quote_text"),
    ("anime_tools.captions.position_clauses", "tag_spans"),
    ("anime_tools.captions.shuffle", "NO_ARTIST_SENTINEL"),
    ("anime_tools.captions.shuffle", "anima_smart_shuffle_caption"),
    ("anime_tools.captions.shuffle", "find_anima_prefix_end"),
    ("anime_tools.captions.shuffle", "strip_no_artist_sentinel"),
    ("anime_tools.captions.tag_groups", "load_groups"),
    ("anime_tools.captions.taxonomy", "canonical_rating"),
    ("anime_tools.captions.taxonomy", "normalize_tag"),
    ("anime_tools.captions.variants", "build_erasure_token_pool"),
    ("anime_tools.captions.variants", "generate_caption_variants"),
    ("anime_tools.captions.variants", "read_variants_sidecar"),
    ("anime_tools.captions.variants", "variants_sidecar_path"),
    ("anime_tools.captions.variants", "write_variants_sidecar"),
    ("anime_tools.contract", "AUTOTAG_MODES"),
    ("anime_tools.contract", "CAPTION_SIDECAR_SUFFIXES"),
    ("anime_tools.contract", "LAYOUT_JSON_SUFFIX"),
    ("anime_tools.downloads", "Asset"),
    ("anime_tools.downloads", "DEFAULT_SUBJECT_PROMPT_EMBED"),
    ("anime_tools.downloads", "PACKS"),
    ("anime_tools.downloads", "Pack"),
    ("anime_tools.downloads", "catalog"),
    ("anime_tools.exclude", "Entry"),
    ("anime_tools.exclude", "Result"),
    ("anime_tools.exclude", "Trees"),
    ("anime_tools.exclude", "exclude_one"),
    ("anime_tools.exclude", "excluded_rels"),
    ("anime_tools.exclude", "read_entries"),
    ("anime_tools.exclude", "rel_key"),
    ("anime_tools.exclude", "restore_one"),
    ("anime_tools.exclude", "write_entries"),
    ("anime_tools.grouping.embedder", "pe_spatial_embedder"),
    ("anime_tools.grouping.features", "CACHE_ROOT"),
    ("anime_tools.grouping.features", "Feature"),
    ("anime_tools.grouping.features", "GRID_CACHE"),
    ("anime_tools.grouping.features", "GRID_NATIVE"),
    ("anime_tools.grouping.features", "IMAGE_EXTS"),
    ("anime_tools.grouping.features", "Member"),
    ("anime_tools.grouping.features", "PE_NATIVE"),
    ("anime_tools.grouping.features", "_cache_path"),
    ("anime_tools.grouping.features", "_dir_hash"),
    ("anime_tools.grouping.features", "_image_size"),
    ("anime_tools.grouping.features", "embed_members"),
    ("anime_tools.grouping.features", "gather_members"),
    ("anime_tools.grouping.features", "keep_size_cohabiting"),
    ("anime_tools.grouping.features", "normalize_tag"),
    ("anime_tools.grouping.features", "read_tags"),
    ("anime_tools.grouping.matching", "MatchResult"),
    ("anime_tools.grouping.matching", "_geom_filter"),
    ("anime_tools.grouping.matching", "match_grids"),
    ("anime_tools.grouping.matching", "pool_cells"),
    ("anime_tools.grouping.requests", "GroupRequest"),
    ("anime_tools.gui.settings", "SETTINGS_NAME"),
    ("anime_tools.gui.stages", "BY_ID"),
    ("anime_tools.gui.stages", "build_argv"),
    ("anime_tools.gui.stages", "load_parser"),
    ("anime_tools.gui.stages", "load_schemas"),
    ("anime_tools.gui.stages", "schema"),
    ("anime_tools.masking.requests", "MaskPrompt"),
    ("anime_tools.masking.requests", "MergeMasksRequest"),
    ("anime_tools.masking.requests", "SamMaskRequest"),
    ("anime_tools.ocr.animetext", "AnimeTextDetector"),
    ("anime_tools.ocr.floors", "keep_line"),
    ("anime_tools.ocr.floors", "load_reread_engine"),
    ("anime_tools.ocr.floors", "readable"),
    ("anime_tools.ocr.reader", "OcrReader"),
    ("anime_tools.ocr.reread", "covered"),
    ("anime_tools.stages", "export_workspace"),
    ("anime_tools.stages", "images_left"),
    ("anime_tools.stages", "release_models"),
    ("anime_tools.stages.captions", "write_corrected_preprocess_captions"),
    ("anime_tools.stages.detector", "build_detect_fn"),
    ("anime_tools.stages.instance_detection", "crop_instance"),
    ("anime_tools.stages.position_captions", "detect_subjects"),
    ("anime_tools.stages.position_captions", "run_position"),
    ("anime_tools.stages.registry", "BY_ID"),
    ("anime_tools.stages.registry", "STAGES"),
    ("anime_tools.stages.requests", "AutotagRequest"),
    ("anime_tools.stages.requests", "CorrectRequest"),
    ("anime_tools.stages.requests", "DropGroupRequest"),
    ("anime_tools.stages.requests", "ExportRequest"),
    ("anime_tools.stages.requests", "OcrRequest"),
    ("anime_tools.stages.requests", "PositionRequest"),
    ("anime_tools.stages.requests", "ResizeRequest"),
    ("anime_tools.stages.resize", "ANCHOR_KEY"),
    ("anime_tools.stages.resize", "CROP_ANCHORS"),
    ("anime_tools.stages.resize", "DEFAULT_CROP_ANCHOR"),
    ("anime_tools.stages.resize", "MARGINS_KEY"),
    ("anime_tools.stages.resize", "MARGIN_SIDES"),
    ("anime_tools.stages.resize", "ResizeOptions"),
    ("anime_tools.stages.resize", "ResizeStats"),
    ("anime_tools.stages.resize", "_flatten_alpha"),
    ("anime_tools.stages.resize", "margin_box"),
    ("anime_tools.stages.resize", "normalize_crop_anchor"),
    ("anime_tools.stages.resize", "normalize_crop_margins"),
    ("anime_tools.stages.resize", "normalize_target_res"),
    ("anime_tools.stages.resize", "oriented_size"),
    ("anime_tools.stages.resize", "process_image"),
    ("anime_tools.stages.resize", "rel_key"),
    ("anime_tools.stages.resize", "resize_to_bucket"),
    ("anime_tools.stages.resize", "run_resize_images"),
    ("anime_tools.stages.resize", "select_bucket"),
    ("anime_tools.tagger.tagger", "AnimaTagger"),
    ("anime_tools.tagger.tagger", "DEFAULT_TAGGER_DIR"),
    ("anime_tools.tagger.tagger", "ensure_tagger_checkpoint"),
)
"""Every ``(module, attribute path)`` the trainer imports from this package.

An underscore module listed here is supported for the trainer under the name
listed: renaming or removing one is an incompatible change, like a contract name,
and ``tests/test_trainer_imports.py`` resolves every entry so it fails here first
rather than as an import error in a trainer job. The trainer's own contract test
can walk the same tuple. A new import from the trainer is a new row; an
attribute path naming a submodule (``("anime_tools", "workspace")``) is a
``from anime_tools import workspace``."""

# --- stage reports and their replay (``stages/replay.py``) --------------------
REPLAY_REPORT_NAME = "apply_report.json"
"""What ``--from_report --apply`` writes, beside the dry run's ``report.json``
and never over it."""

GATE_ATTR = "gui_gate"
"""The attribute an argparse group carries when it is a *drawer*: the dest of the
boolean that switches the whole group on. The source is the request field's
``gate`` metadata (``anime_tools._request``); the generated parser stamps the
group with it for anyone introspecting argparse directly."""


@dataclass(frozen=True)
class ReplaySpec:
    """How to read one stage's report and where its proposals get written.

    ``target_root`` is the tree ``caption_path`` is relative to: ``"src"`` for
    a stage that writes the caption master, ``"dst"`` for the revised caption —
    which is every replaying stage today; none of them writes the master.
    """

    stage: str
    # Report container keys — ``rows``/``stats`` (autotag) or ``images``/``summary``
    # (position clauses, multiview audit).
    rows_key: str = "rows"
    stats_key: str = "stats"
    # A row is writable when its status matches, and/or ``row_filter`` says so.
    # The multiview audit gates on verdict/confidence instead of a status field,
    # so it supplies a closure over the CLI's own gate.
    ok_status: str | None = None
    row_filter: Callable[[Mapping[str, object]], bool] | None = None
    before_field: str = "existing"
    """The row key holding the *write target's* own text — the drift baseline,
    which is not the caption that spoke for the image: every caption stage reads
    revised-first with the master as a fallback, so a run that acts on a master
    writes a revised caption that was never there. Empty says exactly that, and
    is what makes the inverse of such a write a delete
    (``replay.undo_one``)."""
    after_field: str = "proposed"
    target_root: str = "src"
    # Passed straight to ``_caption_io.write_caption``; ``history_by`` names who
    # the superseded version is filed under, so a replay pushes the same history
    # entry the stage's own apply would have.
    newline: bool = False
    drop_variants: bool = False
    history_by: str | None = None


# Every proposal lands on the **revised** caption (``--dst``), and every stage
# reads the master as a fallback when there is no revised one, so all three name
# ``target_before`` — what the write target itself held — rather than the text
# that spoke for the image (``existing`` / ``original`` / ``caption``, still in
# the rows for the reader).
REPLAY_SHAPES: dict[str, ReplaySpec] = {
    "autotag": ReplaySpec(
        stage="autotag_captions",
        rows_key="rows",
        stats_key="stats",
        ok_status="ok",
        before_field="target_before",
        after_field="proposed",
        target_root="dst",
        drop_variants=True,
        history_by="autotag",
    ),
    # ``drop_variants`` mirrors the stage's own write: a stale
    # ``{stem}.variants.txt`` outranks ``{stem}.txt`` at encode time.
    "position": ReplaySpec(
        stage="position_captions",
        rows_key="images",
        stats_key="summary",
        ok_status="proposed",
        before_field="target_before",
        after_field="proposed",
        target_root="dst",
        drop_variants=True,
        history_by="position",
    ),
    # Text-only, so it has no ``--from_report`` of its own; the shape exists for
    # the GUI's Undo, which replays these rows backwards. ``drop_variants``
    # mirrors the stage's own write, which rebuilds the sidecar from v0.
    "correct": ReplaySpec(
        stage="correct_captions",
        rows_key="rows",
        stats_key="stats",
        ok_status="ok",
        before_field="target_before",
        after_field="proposed",
        target_root="dst",
        drop_variants=True,
        history_by="correct",
    ),
    # Text-only like ``correct``, and so no ``--from_report`` either. Its write
    # drops the variants sidecar rather than rebuilding it: the sidecar's v0 is
    # the caption before the cut.
    "drop_groups": ReplaySpec(
        stage="drop_group_captions",
        rows_key="rows",
        stats_key="stats",
        ok_status="ok",
        before_field="target_before",
        after_field="proposed",
        target_root="dst",
        drop_variants=True,
        history_by="drop_groups",
    ),
    # The writable set is the verdict/confidence gate, not a row ``status``, so
    # ``row_filter`` is left open here and closed over the gate at replay time.
    # Same target and same bytes as ``apply_findings``: the revised caption, no
    # trailing newline, the stale variants sidecar dropped.
    "audit": ReplaySpec(
        stage="audit_multiview",
        rows_key="images",
        stats_key="summary",
        before_field="target_before",
        after_field="proposed",
        target_root="dst",
        drop_variants=True,
        history_by="audit",
    ),
}
"""GUI stage id → the shape of the report its CLI writes. OCR is absent: it writes
only its own sidecar tree and touches no caption."""
