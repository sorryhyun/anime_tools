"""The catalog: one :class:`~anime_tools.downloads._assets.Asset` row per model
the stages need, and the lookups a caller addresses them by. Torch-free.

:func:`catalog` is rebuilt per call rather than held as a constant, because both
things a row resolves against move at runtime: the curation home
(``ANIME_TOOLS_HOME``) and the dbv4 backbone repo, which follows whichever
checkpoint is installed. Nothing here is auto-run; loaders still fetch on first
use, and this only moves the wait somewhere the user chose.

Row ids and pack ids are interchangeable wherever one is accepted —
:func:`expand` is the one place that turns either into row ids.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable
from pathlib import Path

from anime_tools._env import models_dir, resolve_path
from anime_tools.captions.correction import TAG_CSV_EN_NAME, TAG_CSV_NAME
from anime_tools.contract import DBV4_OPTIONAL_FILES, DBV4_REQUIRED_FILES
from anime_tools.downloads._assets import PACKS, Asset, _say
from anime_tools.downloads._locations import (
    ANIMETEXT_WEIGHTS,
    DANBOORU_WIKI_FILE,
    DANBOORU_WIKI_REPO,
    DEFAULT_SAM3_CHECKPOINT,
    DEFAULT_SUBJECT_PROMPT_EMBED,
    DEFAULT_TAGGER_DIR,
    HY_MT3_FILES,
    OCR_READER_18_FILES,
    OCR_READER_ADAPTER_FILES,
    OCR_READER_LM_FILE,
    OCR_READER_VOCAB_FILE,
    PE_SPATIAL_FILENAME,
    PE_SPATIAL_REPO,
    SAM3_FILENAME,
    TAGGER_HF_REPO,
    TAGGER_HF_SUBFOLDER,
    default_pe_spatial_path,
)

_VL18_READERS = "sorryhyun/paddleocr-vl-1.8-manga-ft"
_VL16_READERS = "sorryhyun/paddleocr-vl-1.6-manga-lora"
_VL16_LEGACY_FILES = (*OCR_READER_ADAPTER_FILES, OCR_READER_LM_FILE)
"""v7 and v6: no added tokens."""
_VL16_FILES = (*_VL16_LEGACY_FILES, OCR_READER_VOCAB_FILE)
_VL16_BASE_FILES = (
    "config.json",
    "generation_config.json",
    "model.safetensors",
    "added_tokens.json",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer.model",
    "tokenizer_config.json",
    "chat_template.jinja",
    "preprocessor_config.json",
    "processor_config.json",
    "configuration_paddleocr_vl.py",
    "image_processing_paddleocr_vl.py",
    "modeling_paddleocr_vl.py",
    "processing_paddleocr_vl.py",
)
_SOFT_PROMPT = Path(DEFAULT_SUBJECT_PROMPT_EMBED)
_DANBOORU_TAGS_GH = "Localsmile/danbooru_KR_wiki_tag_search"

__all__ = ["by_id", "by_pack", "catalog", "ensure", "expand"]


def _build_english_tag_csv(dest: Path, log: Callable[[str], None]) -> None:
    """``danbooru_tags_en``'s post-fetch step: join the cached wiki parquet
    against the base CSV and write the English CSV."""
    from anime_tools.tagger.cli.build_english_tag_csv import build

    build(dest / TAG_CSV_NAME, dest / TAG_CSV_EN_NAME, revision=None, log=log)


def catalog() -> tuple[Asset, ...]:
    """The full catalog, rebuilt per call: the home moves with
    ``ANIME_TOOLS_HOME`` and the backbone repo follows the installed
    checkpoint."""
    # Deferred: ``tagger.dbv4_meta`` re-exports the tagger's locations from
    # this package, so a top-level import would be a cycle.
    from anime_tools.tagger.dbv4_meta import backbone_for

    tagger_dir = resolve_path(DEFAULT_TAGGER_DIR)
    backbone = backbone_for(tagger_dir)
    return (
        Asset(
            id="tagger",
            pack="tagger",
            title="Anima Tagger checkpoint",
            repo=TAGGER_HF_REPO,
            subfolder=TAGGER_HF_SUBFOLDER,
            files=DBV4_REQUIRED_FILES,
            optional=DBV4_OPTIONAL_FILES,
            dest=tagger_dir,
            used_by="Autotag captions · Position captions · Multiview audit",
            stages=("autotag", "position", "audit"),
            notes="Vocab, rules, groups, thresholds, sidecar. Small — the "
            "weights are the backbone below.",
        ),
        Asset(
            id="tagger_backbone",
            pack="tagger",
            title=f"{backbone.kind} tagger backbone",
            repo=backbone.repo,
            files=backbone.spec.files,
            revision=backbone.revision or "",
            used_by="the Anima Tagger checkpoint above",
            stages=("autotag", "position", "audit"),
            gated=f"https://huggingface.co/{backbone.repo}"
            if backbone.spec.gated
            else "",
            notes="GPL-3.0 and never vendored; the terms auto-approve."
            if backbone.spec.gated
            else "Apache-2.0, public; the model code (tagger_pipeline.py) runs "
            "through transformers' remote code at the pinned commit.",
        ),
        Asset(
            id="sam3",
            pack="masking",
            title="SAM 3",
            repo="facebook/sam3",
            files=(SAM3_FILENAME,),
            dest=resolve_path(DEFAULT_SAM3_CHECKPOINT).parent,
            used_by="Position captions · Multiview audit · SAM3 subject masks",
            stages=("position", "audit", "masks_sam"),
            gated="https://huggingface.co/facebook/sam3",
            notes="Lands on the --checkpoint default of every SAM3 stage.",
        ),
        Asset(
            id="pe_spatial",
            pack="grouping",
            title="PE-Spatial-B16-512",
            repo=PE_SPATIAL_REPO,
            files=(PE_SPATIAL_FILENAME,),
            dest=default_pe_spatial_path().parent,
            used_by="Build groups (near-twin / same-concept grouping)",
            stages=("groups",),
        ),
        Asset(
            id="soft_prompt",
            pack="masking",
            title="SAM3 subject soft prompt",
            # not on the Hub: straight from GitHub
            repo="sorryhyun/anima_lora",
            url="https://raw.githubusercontent.com/sorryhyun/anima_lora/main/"
            f"{_SOFT_PROMPT.parent.as_posix()}",
            files=(_SOFT_PROMPT.name,),
            dest=resolve_path(_SOFT_PROMPT.parent),
            used_by="Position captions · Multiview audit (subject detection)",
            stages=("position", "audit"),
            notes="The default --prompt_embed (161 KB); without it both "
            "stages fall back to the prompt `girl` and find fewer subjects.",
        ),
        Asset(
            id="danbooru_tags",
            pack="tags",
            title="Danbooru tag KB",
            repo=_DANBOORU_TAGS_GH,
            url=f"https://raw.githubusercontent.com/{_DANBOORU_TAGS_GH}/main",
            files=(TAG_CSV_NAME,),
            dest=models_dir(),
            used_by="Correct + mirror captions · the caption panel's tag descriptions",
            stages=("correct",),
            notes="~114k tags with category, post count and a wiki blurb. "
            "Blurbs are Korean; the row below rewrites them in English.",
        ),
        Asset(
            id="danbooru_tags_en",
            pack="tags",
            title="Danbooru tag descriptions (English)",
            repo=DANBOORU_WIKI_REPO,
            repo_type="dataset",
            files=(DANBOORU_WIKI_FILE,),
            derived=(TAG_CSV_EN_NAME,),
            build=_build_english_tag_csv,
            dest=models_dir(),
            used_by="the caption panel's tag descriptions",
            stages=(),
            notes="Optional; needs the row above. Rewrites its blurbs in "
            "English, which the caption panel prefers. The 45 MB mirror it "
            "joins stays in the hub cache.",
        ),
        Asset(
            id="ocr_reader_18_v1_3",
            pack="ocr",
            title="Manga OCR reader 1.8-v1.3 (PaddleOCR-VL-1.8, MLP cut 20 %, fine-tuned and merged)",
            # w20ja8all_1229_0921 ep3: 1.8-v1.2's model, task and tokens, labels of 2026-12-29
            repo=_VL18_READERS,
            subfolder="v1.3",
            files=OCR_READER_18_FILES,
            revision="cb8413a9fe242b893c3d59b22ed2779396c3ba33",
            dest=resolve_path("models/paddleocr_vl_1.8_manga_ft_v1_3"),
            used_by="OCR text (the manga VL reader; anime_tools.ocr.reader)",
            stages=("ocr",),
            notes="1.6 GB, Apache-2.0, one model dir: PaddleOCR-VL-1.8 with 20 % of "
            "every layer's MLP units removed (818 M parameters), a tower LoRA and a "
            "decoder LoRA merged in, and 1,053 tokens of its own (<rt> / </rt>, ♡, 💢 and "
            "1,049 characters the base spells in bytes). Reads every box the detector "
            "finds — balloon speech, hearts, small kana and the hand-lettered "
            "onomatopoeia a print recognizer garbles; a crop reader, not a detector. "
            "Reads the main text of a box cut with a 4 px margin, JA, KO and ZH, with a "
            "block's line breaks as \\n and furigana as <rt> markup (stripped unless "
            "asked for), at a 28,224 px floor. Against 1.8-v1.2 on the same crops: "
            "JMangaBench_Hard 95.18 (94.84), JMangaBench_Read 97.65 (97.74), COO SFX "
            "82.1 % (82.1 %), COO speech 95.3 % (95.1 %), doujin SFX 453 / 594 (436), "
            "KO 35 / 48 (34), ZH 36 / 50 (35).",
        ),
        Asset(
            id="ocr_reader_18_v1_2",
            pack="ocr",
            title="Manga OCR reader 1.8-v1.2 (the reader of 0.22.x to 0.26.x)",
            # w20tr_1222_0012 ep3: 1.8-v1.1's model and task, 311 more tokens, labels of 2026-12-22
            repo=_VL18_READERS,
            subfolder="v1.2",
            files=OCR_READER_18_FILES,
            revision="aa02d929340476d1b5487b0b6304fd5756fe7f59",
            dest=resolve_path("models/paddleocr_vl_1.8_manga_ft_v1_2"),
            used_by="OCR text with --vl_reader 1.8-v1.2 (anime_tools.ocr.reader)",
            stages=(),
            notes="Opt-in: 1.6 GB, fetched on first use of --vl_reader 1.8-v1.2. Apache-2.0, "
            "one model dir: PaddleOCR-VL-1.8 with 20 % of "
            "every layer's MLP units removed (818 M parameters), a tower LoRA and a "
            "decoder LoRA merged in, and 1,053 tokens of its own (<rt> / </rt>, ♡, 💢 and "
            "1,049 characters the base spells in bytes). Reads every box the detector "
            "finds — balloon speech, hearts, small kana and the hand-lettered "
            "onomatopoeia a print recognizer garbles; a crop reader, not a detector. "
            "Reads the main text of a box cut with a 4 px margin, JA, KO and ZH, with a "
            "block's line breaks as \\n and furigana as <rt> markup (stripped unless "
            "asked for), at a 28,224 px floor. Against 1.8-v1.1 on the same crops: "
            "JMangaBench_Hard 94.84 (94.16), JMangaBench_Read 97.74 (97.46), COO SFX "
            "82.1 % (82.4 %), COO speech 95.1 % (95.5 %), doujin SFX 437 / 593 (431), "
            "KO 34 / 48 (34), ZH 35 / 50 (36).",
        ),
        Asset(
            id="ocr_reader_18_v1_1",
            pack="ocr",
            title="Manga OCR reader 1.8-v1.1 (the reader of 0.21.x)",
            # w20lr_1212_1829 ep3: the 20 % MLP cut of 1.8, labels of 2026-12-12
            repo=_VL18_READERS,
            subfolder="v1.1",
            files=OCR_READER_18_FILES,
            revision="d04f037e7e819ede900b341b611a8eb20ba66c0b",
            dest=resolve_path("models/paddleocr_vl_1.8_manga_ft_v1_1"),
            used_by="OCR text with --vl_reader 1.8-v1.1 (anime_tools.ocr.reader)",
            stages=(),
            notes="Opt-in: 1.6 GB, fetched on first use of --vl_reader 1.8-v1.1. Apache-2.0, "
            "one model dir: PaddleOCR-VL-1.8 with 20 % of "
            "every layer's MLP units removed (818 M parameters), a tower LoRA and a "
            "decoder LoRA merged in, and 742 tokens of its own (<rt> / </rt>, ♡, 💢 and "
            "738 characters the base spells in bytes). Reads every box the detector "
            "finds — balloon speech, hearts, small kana and the hand-lettered "
            "onomatopoeia a print recognizer garbles; a crop reader, not a detector. "
            "Reads the main text of a box cut with a 4 px margin, JA, KO and ZH, with a "
            "block's line breaks as \\n and furigana as <rt> markup (stripped unless "
            "asked for), at a 28,224 px floor. Against 1.8-v1 on the same crops: COO "
            "SFX 82.4 % (82.3 %), COO speech 95.5 % (95.5 %), doujin SFX 431 / 593 "
            "(405), KO 34 / 48 (32), ZH 36 / 50 (36).",
        ),
        Asset(
            id="ocr_reader_18_v1",
            pack="ocr",
            title="Manga OCR reader 1.8-v1 (the reader of 0.20.x)",
            # ruby_1209_2203 ep3: labels of 2026-12-09, furigana as rt markup
            repo=_VL18_READERS,
            subfolder="v1",
            files=OCR_READER_18_FILES,
            revision="18a95979dee4159aed8a477af54f1339a18862b6",
            dest=resolve_path("models/paddleocr_vl_1.8_manga_ft_v1"),
            used_by="OCR text with --vl_reader 1.8-v1 (anime_tools.ocr.reader)",
            stages=(),
            notes="Opt-in: 1.8 GB, fetched on first use of --vl_reader 1.8-v1. Apache-2.0, one model dir: PaddleOCR-VL-1.8 with its "
            "tower LoRA merged, its decoder layers fine-tuned and 741 tokens of its "
            "own (<rt> / </rt>, ♡, 💢 and 737 characters the base spells in bytes). "
            "Reads every box the detector finds — balloon speech, hearts, small kana "
            "and the hand-lettered onomatopoeia a print recognizer garbles; a crop "
            "reader, not a detector. Trained on detector boxes over Manga109-s plus "
            "KO / ZH SFX and KO speech (fan-translated pages and doujinshi); reads the "
            "main text of a box cut with a 4 px margin, JA, KO and ZH, with a block's "
            "line breaks as \\n and furigana as <rt> markup (stripped unless asked "
            "for), at a 28,224 px floor.",
        ),
        Asset(
            id="ocr_reader_18_v1_preview",
            pack="ocr",
            title="Manga OCR reader 1.8-v1-preview (the reader of 0.19.x)",
            # mainsub_1203_1642 ep3: labels of 2026-12-03, 37,632 px
            repo=_VL18_READERS,
            subfolder="v1-preview",
            files=OCR_READER_18_FILES,
            revision="654429c82a620e21df4f7abbfad00b1b5663eb65",
            dest=resolve_path("models/paddleocr_vl_1.8_manga_ft_v1_preview"),
            used_by="OCR text with --vl_reader 1.8-v1-preview (anime_tools.ocr.reader)",
            stages=(),
            notes="Opt-in: 1.8 GB, fetched on first use of --vl_reader "
            "1.8-v1-preview. The first 1.8 reader: 740 added tokens, no ruby, a "
            "37,632 px floor. Against 1.8-v1 on the same crops: COO SFX 81.0 % "
            "(82.3 %), COO speech 95.6 % (95.5 %), doujin SFX 420 / 593 (405), "
            "KO 31 / 48 (32), ZH 31 / 50 (36).",
        ),
        Asset(
            id="vl16_base",
            pack="ocr",
            title="PaddleOCR-VL-1.6 base",
            # a flat checkpoint dir: the remote modeling files ride along
            repo="PaddlePaddle/PaddleOCR-VL-1.6",
            files=_VL16_BASE_FILES,
            dest=resolve_path("models/paddleocr_vl_1.6"),
            used_by="OCR text with --vl_reader v8 / v8_preview / v7 / v6 "
            "(their base; anime_tools.ocr.reader)",
            stages=(),
            notes="Opt-in: 1.9 GB, Apache-2.0, fetched on first use of a 1.6 reader. "
            "The VLM the opt-in readers below are fine-tunes of; the reader loads "
            "this and merges its row onto it.",
        ),
        Asset(
            id="ocr_reader",
            pack="ocr",
            title="Manga OCR reader v8 (the reader of 0.18.x)",
            # mainsub_1129_0115. The adapter names are shared across versions, so
            # the row stamps this pin under the dest: an install older than it
            # re-fetches. v1 - v5 and the v7 preview stay at their Hub commits.
            repo=_VL16_READERS,
            subfolder="v8",
            files=_VL16_FILES,
            revision="9583e843324714f31aad27d09bc6921ef20cef34",
            dest=resolve_path("models/paddleocr_vl_1.6_manga_lora"),
            used_by="OCR text with --vl_reader v8 (anime_tools.ocr.reader)",
            stages=(),
            notes="Opt-in: 0.65 GB (tower LoRA 143 MB + fine-tuned LM layers 510 MB + the "
            "rows of ♡ and 💢), fetched with the 1.6 base on first use of --vl_reader "
            "v8. The same task and crops as the default, on PaddleOCR-VL-1.6. Against "
            "1.8-v1 on the same crops: COO SFX 81.9 % (82.3 %), COO speech 96.2 % (95.5 %), "
            "doujin SFX 402 / 593 (405), KO 33 / 48 (32), ZH 32 / 50 (36).",
        ),
        Asset(
            id="ocr_reader_v8_preview",
            pack="ocr",
            title="Manga OCR reader v8_preview (the reader of 0.17.x)",
            repo=_VL16_READERS,
            subfolder="v8_preview",
            files=_VL16_FILES,
            revision="e018dac5690e76d2fd4f2563ab42ba5a62d2f5ca",
            dest=resolve_path("models/paddleocr_vl_1.6_manga_lora_v8_preview"),
            used_by="OCR text with --vl_reader v8_preview (anime_tools.ocr.reader)",
            stages=(),
            notes="Opt-in: 0.65 GB, fetched on first use of --vl_reader v8_preview. The "
            "same task, crops and added tokens as the default; keeps a doujin SFX line's "
            "trailing heart more often. Against v8 on the same crops (current folds): "
            "COO SFX 80.9 % (81.9 %), COO speech 96.2 % (96.2 %), doujin SFX 430 / 593 "
            "(402), KO 31 / 48 (33), ZH 33 / 50 (32).",
        ),
        Asset(
            id="ocr_reader_v7",
            pack="ocr",
            title="Manga OCR reader v7 (the reader of 0.14.0 to 0.16.x)",
            repo=_VL16_READERS,
            subfolder="v7",
            files=_VL16_LEGACY_FILES,
            revision="169eacbcd325e2eb93d9ca7c8606ab4248745df8",
            dest=resolve_path("models/paddleocr_vl_1.6_manga_lora_v7"),
            used_by="OCR text with --vl_reader v7 (anime_tools.ocr.reader)",
            stages=(),
            notes="Opt-in: 0.65 GB, fetched on first use of --vl_reader v7. The same "
            "task and crops as the default, no added tokens. Against v8 on the "
            "same crops (current folds): COO SFX 82.0 % (81.9 %), COO speech 95.7 % "
            "(96.2 %), doujin SFX 350 / 593 (402), KO 32 / 48 (33), ZH 36 / 50 (32).",
        ),
        Asset(
            id="ocr_reader_v6",
            pack="ocr",
            title="Manga OCR reader v6 (the reader before 0.14.0)",
            repo=_VL16_READERS,
            subfolder="v6",
            files=_VL16_LEGACY_FILES,
            revision="57e7c65024d753022299340b3b9b6aafc158a79b",
            dest=resolve_path("models/paddleocr_vl_1.6_manga_lora_v6"),
            used_by="OCR text with --vl_reader v6 (anime_tools.ocr.reader)",
            stages=(),
            notes="Opt-in: 0.65 GB, fetched on first use of --vl_reader v6. One prompt "
            "on 12 %-margin crops. Against v8 on the same crops (current folds): "
            "COO SFX 85.3 % (81.9 %), COO speech 95.3 % (96.2 %), doujin SFX 295 / 593 "
            "(402), KO 26 / 48 (33), ZH 32 / 50 (32).",
        ),
        Asset(
            id="animetext_det",
            pack="ocr",
            title="AnimeText text-block detector (YOLO12-l)",
            # runtime download only, never bundled: weights GPL-3.0, data
            # CC-BY-NC-SA-4.0; threshold.json holds the card's F1 threshold
            repo="deepghs/AnimeText_yolo",
            subfolder="yolo12l_animetext",
            files=(ANIMETEXT_WEIGHTS, "threshold.json"),
            dest=resolve_path("models/animetext"),
            used_by="OCR text (the text-block detector; anime_tools.ocr.animetext)",
            stages=("ocr",),
            notes="54 MB. One detector for balloon lines and the SFX drawn "
            "onto the artwork; every box it finds is read by the manga VL reader. "
            "Fetched on first use, never bundled: weights GPL-3.0, training data "
            "CC-BY-NC-SA-4.0 — a shipped build defaulting to it is a licence call.",
        ),
        Asset(
            id="manga_translator",
            pack="translate",
            title="Manga translator (Hy-MT3-7B, Japanese to Korean, int8)",
            # lr7b_1225_1845 ep2, merged before the int8
            repo="sorryhyun/hy-mt3-manga-lora",
            subfolder="preview",
            files=HY_MT3_FILES,
            revision="13c4673158264bcb6a8681cf2942cba7fb838ee0",
            dest=resolve_path("models/hy_mt3_7b_manga_ja_ko"),
            used_by="Manga translation (python -m anime_tools.translate)",
            stages=(),
            notes="7.5 GB, Apache-2.0. Hy-MT3-7B with a LoRA trained on 3,903 balloons of "
            "fan-translated doujinshi merged in, in int8 (W8A8, ConvRot). Translates text, "
            "not images; needs an NVIDIA card and the translate extra.",
        ),
    )


def by_id(rows: tuple[Asset, ...] | None = None) -> dict[str, Asset]:
    """Rows keyed by id. ``rows`` defaults to the catalog."""
    return {a.id: a for a in (catalog() if rows is None else rows)}


def by_pack(rows: tuple[Asset, ...] | None = None) -> dict[str, tuple[Asset, ...]]:
    """Rows bucketed by pack, in :data:`PACKS` order, catalog order inside each;
    a pack with no rows is left out. ``rows`` defaults to the catalog."""
    rows = catalog() if rows is None else rows
    out: dict[str, tuple[Asset, ...]] = {}
    for pack in PACKS:
        picked = tuple(a for a in rows if a.pack == pack.id)
        if picked:
            out[pack.id] = picked
    return out


def expand(
    names: list[str] | tuple[str, ...], rows: tuple[Asset, ...] | None = None
) -> list[str]:
    """Row ids and/or pack ids → row ids, catalog order, deduped.

    Raises ``KeyError`` naming the first token that is neither, so a typo fails
    loudly rather than downloading nothing.

    Every lookup here takes ``rows``, because building the catalog resolves the
    curation home and probes the installed checkpoint for its backbone repo: a
    caller that needs two views of it builds it once and hands it down.
    """
    rows = catalog() if rows is None else rows
    assets = by_id(rows)
    packed = by_pack(rows)
    picked: list[str] = []
    for name in names:
        if name in packed:
            ids = [a.id for a in packed[name]]
        elif name in assets:
            ids = [name]
        else:
            raise KeyError(
                f"unknown model or pack id {name!r} — rows: {', '.join(assets)}; "
                f"packs: {', '.join(packed)}"
            )
        picked.extend(i for i in ids if i not in picked)
    order = list(assets)
    return sorted(picked, key=order.index)


def ensure(
    row_id: str,
    *,
    fetch: bool = True,
    missing: Callable[[Path], BaseException] | None = None,
    dest: str | Path | None = None,
    log: Callable[[str], None] = _say,
    **overrides,
) -> Path:
    """A loader's first-use fetch: row ``row_id``'s directory, fetched when a
    required file is absent.

    The one fetch-on-load path, so a loader flattens files the way the Models
    pane does. ``dest`` (and any other :class:`Asset` field in ``overrides``,
    e.g. a tagger checkpoint's ``repo`` / ``subfolder``) re-points the row for a
    caller holding a path of its own; ``fetch=False`` raises ``missing(dest)``
    instead of downloading (a ``FileNotFoundError`` when no factory is given).
    A dest-less (hub-cache) row has no directory to return and is refused.
    """
    row = by_id()[row_id]
    if dest is not None:
        overrides["dest"] = Path(dest)
    if overrides:
        row = dataclasses.replace(row, **overrides)
    if row.dest is None:
        raise ValueError(
            f"{row_id!r} lands in the hub cache; there is no dir to ensure"
        )
    if row.missing():
        if not fetch:
            if missing is not None:
                raise missing(row.dest)
            raise FileNotFoundError(
                f"{row.title} not found in {row.dest} — run "
                f"`python -m anime_tools.downloads {row_id}`"
            )
        row.fetch(log)
    return row.dest
