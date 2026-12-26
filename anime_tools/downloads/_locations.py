"""The weight names a loader outside the catalog imports: the tagger's repo and
dir, the SAM3 and soft-prompt defaults, PE-Spatial, the OCR readers' file names,
the detector's weight file and the wiki parquet. Torch-free, the leaf of this
package. Every other repo / subfolder / revision / destination is written in its
row (:mod:`._catalog`), the one place that fetches it.
"""

from __future__ import annotations

import os
from pathlib import Path

from anime_tools._env import models_dir

# The Anima Tagger — our half (vocab / rules / thresholds / groups / sidecar)
# from ``sorryhyun/anima-tagger``; the pixai checkpoint sits under ``pixai/``.
TAGGER_HF_REPO = "sorryhyun/anima-tagger"
TAGGER_HF_SUBFOLDER = "pixai"
DEFAULT_TAGGER_DIR = "models/captioners/anima-tagger-pixai"

# SAM 3: the CLIs pass ``--checkpoint`` with ``load_from_HF=False``, so the file
# lands on this path.
SAM3_FILENAME = "sam3.pt"
DEFAULT_SAM3_CHECKPOINT = f"models/sam3/{SAM3_FILENAME}"

# The SAM3 subject soft prompt (textual inversion of ``anime girl``), the default
# ``--prompt_embed`` of the position stage and the multiview audit.
DEFAULT_SUBJECT_PROMPT_EMBED = "networks/calibration/sam3_girl_prompt.safetensors"

# PE-Spatial-B16-512, the grouping embedder's frozen tower.
PE_SPATIAL_REPO = "facebook/PE-Spatial-B16-512"
PE_SPATIAL_FILENAME = "PE-Spatial-B16-512.pt"

# The manga OCR readers' files: a 1.8 reader is one merged model dir; a 1.6 reader
# is a peft tower LoRA, its fine-tuned LM layers and (v8 / v8_preview) the rows of
# the tokens it adds, over the 1.6 base.
OCR_READER_18_FILES = (
    "config.json",
    "generation_config.json",
    "model.safetensors",
    "chat_template.jinja",
    "processor_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
)
OCR_READER_ADAPTER_FILES = ("adapter_config.json", "adapter_model.safetensors")
OCR_READER_LM_FILE = "lm.safetensors"
OCR_READER_VOCAB_FILE = "vocab.safetensors"

# The manga translator: the one int8 file its loader reads, and what stands beside it.
HY_MT3_WEIGHTS = "hy_mt3_7b_manga_ja_ko_int8_convrot.safetensors"
HY_MT3_FILES = (
    HY_MT3_WEIGHTS,
    "config.json",
    "generation_config.json",
    "chat_template.jinja",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "LICENSE.txt",
)

# The AnimeText detector's weight file (the row fetches it with ``threshold.json``).
ANIMETEXT_WEIGHTS = "model.pt"

# The Danbooru wiki parquet the English tag CSV is joined from.
DANBOORU_WIKI_REPO = "isek-ai/danbooru-wiki-2024"
DANBOORU_WIKI_FILE = "data/train-00000-of-00001.parquet"


def default_pe_spatial_path() -> Path:
    """``<models_dir>/pe/PE-Spatial-B16-512.pt``."""
    return models_dir() / "pe" / PE_SPATIAL_FILENAME


def http_timeout() -> float:
    """Socket timeout for the plain-HTTPS rows; shares ``ANIMA_HF_TIMEOUT``."""
    return float(os.environ.get("ANIMA_HF_TIMEOUT", "30"))
