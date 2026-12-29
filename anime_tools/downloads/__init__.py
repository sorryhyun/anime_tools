"""Catalog of every model weight the stages need: repo, destination and an
offline installed-probe. Torch-free, and the public surface of the package — the
loaders import their repo / filename / default path from here so a Download
button can't write where a loader won't look.

| Half | What is in it |
|---|---|
| :mod:`._locations` | the names loaders outside the catalog import (tagger repo and dir, defaults, OCR file names) |
| :mod:`._assets` | what a row is (:class:`Asset`, :class:`Pack`) and the fetch engine |
| :mod:`._catalog` | the rows themselves, and :func:`by_id` / :func:`by_pack` / :func:`expand` |
| :mod:`._cli` | ``python -m anime_tools.downloads`` |

The package exports the catalog API and those names; every other repo / subfolder /
revision / destination is written in its row (:mod:`._catalog`).

Nothing here is auto-run; loaders still fetch on first use.
"""

from __future__ import annotations

from anime_tools.downloads._assets import PACK_BY_ID, PACKS, Asset, Pack
from anime_tools.downloads._catalog import by_id, by_pack, catalog, ensure, expand
from anime_tools.downloads._cli import main
from anime_tools.downloads._locations import (
    ANIMETEXT_WEIGHTS,
    DANBOORU_WIKI_FILE,
    DANBOORU_WIKI_REPO,
    DEFAULT_SAM3_CHECKPOINT,
    DEFAULT_SUBJECT_PROMPT_EMBED,
    DEFAULT_TAGGER_DIR,
    HY_MT3_FILES,
    HY_MT3_WEIGHTS,
    OCR_READER_18_FILES,
    OCR_READER_ADAPTER_FILES,
    OCR_READER_LM_FILE,
    OCR_READER_VOCAB_FILE,
    PE_SPATIAL_FILENAME,
    PE_SPATIAL_REPO,
    SAM3_FILENAME,
    default_pe_spatial_path,
)

__all__ = [
    "ANIMETEXT_WEIGHTS",
    "DANBOORU_WIKI_FILE",
    "DANBOORU_WIKI_REPO",
    "DEFAULT_SAM3_CHECKPOINT",
    "DEFAULT_SUBJECT_PROMPT_EMBED",
    "DEFAULT_TAGGER_DIR",
    "HY_MT3_FILES",
    "HY_MT3_WEIGHTS",
    "OCR_READER_18_FILES",
    "OCR_READER_ADAPTER_FILES",
    "OCR_READER_LM_FILE",
    "OCR_READER_VOCAB_FILE",
    "PACKS",
    "PACK_BY_ID",
    "PE_SPATIAL_FILENAME",
    "PE_SPATIAL_REPO",
    "SAM3_FILENAME",
    "Asset",
    "Pack",
    "by_id",
    "by_pack",
    "catalog",
    "default_pe_spatial_path",
    "ensure",
    "expand",
    "main",
]
