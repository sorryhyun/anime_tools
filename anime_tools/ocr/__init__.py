"""OCR, as a curation-side reader of what an image says.

One image in, its text out::

    from anime_tools.ocr import load_ocr

    engine = load_ocr(reader=True)  # detector + the default reader (1.8-v1.2)
    for line in engine.read(Path("page.png")):
        print(line.box, line.text)

Two models, one seam. :func:`load_ocr` builds the detect-only
:class:`OcrEngine` over the AnimeText text-block detector
(:mod:`anime_tools.ocr.animetext`, ``AnimeTextDetector``; YOLO12 on
torch through :mod:`anime_tools.vision.yolo12`, weights fetched on first use
under a licence this package does not carry): one detector for balloon lines and the SFX drawn onto the artwork,
answering every box as an empty :class:`~anime_tools.captions.ocr_sidecar.OcrLine`
in reading order (``reader=`` puts the VL reader behind it). The manga VL reader — a fine-tuned PaddleOCR-VL-1.6 that reads
hand-lettered onomatopoeia, hearts and small kana natively — is
:mod:`anime_tools.ocr.reader` (``OcrReader``, exported here lazily so this
package still imports without torch); it reads crops another detector boxed,
never pages.
:mod:`anime_tools.ocr.fast_reader` (``FastReader``) is the same reader for bulk reads, about
a thousand crops and up: larger batches and a compiled decode step.
:mod:`anime_tools.ocr.reread` is the seam: :class:`~anime_tools.ocr.reread.RereadEngine`
runs every box (and, with a text mask, the mask's uncovered components) through
the reader, and what the OCR stage writes is what came back.

A run answers only *what does the picture say*, never what language: the reader
returns a bare string, and the content floors — ``min_chars`` / ``skip_en`` —
are read off the string itself in :mod:`anime_tools.ocr._text`.
The looser floors the MOSS i2i captions box lines with (glyph, det and reader
score together) are :mod:`anime_tools.ocr.floors`.
"""

from anime_tools.ocr.animetext import AnimeTextDetector, AnimeTextWeightsMissing
from anime_tools.ocr.engine import Detector, OcrEngine, load_ocr, reading_order

__all__ = [
    "AnimeTextDetector",
    "AnimeTextWeightsMissing",
    "Detector",
    "FastReader",
    "OcrEngine",
    "OcrReader",
    "RereadEngine",
    "load_ocr",
    "reading_order",
]

_LAZY = {
    "FastReader": "fast_reader",
    "OcrReader": "reader",
    "RereadEngine": "reread",
}


def __getattr__(name: str):
    # Lazy (PEP 562): the reader pulls torch and transformers at load time and
    # its module is the heavy half; ``import anime_tools.ocr`` stays torch-free.
    module = _LAZY.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    import importlib

    return getattr(importlib.import_module(f"{__name__}.{module}"), name)
