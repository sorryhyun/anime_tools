"""The manga OCR reader: PaddleOCR-VL-1.8 fine-tuned on manga lettering, SFX and speech.

A line recognizer trained on print reads balloon speech and misses the sound
effects drawn onto the artwork — ``ぱんぱん``, ``びくっ``, ``ばるん`` came back
as ``はんぱん`` / ``でくv`` / nothing from the CTC stack this package retired.
:class:`OcrReader` is the reader for those lines and the speech alike: a crop
in, a string out, no detection.

**1.8-v1.3 (the default)** is 1.8-v1.2's model, task, crops, floor and added tokens trained on
the labels of 2026-12-29: some 24,000 more crops of Korean and Japanese doujinshi lettering, and
2,000 crops set in type that hold the Hangul syllables rare in the labels (``v1.3/``, catalog
row ``ocr_reader_18_v1_3``). On the same crops and folds: COO SFX 82.1 %, speech 95.3 %, doujin
SFX 453 / 594 against v1.2's 436 on the labels of 2026-12-29, KO 35 / 48, ZH 36 / 50;
JMangaBench_Hard 95.18 against v1.2's 94.84. A dakuten on a kana that takes none (``あ゙``, ``お゙``)
is read in 46 of 56 doujin lines, v1.2 21.

**1.8-v1.2 (opt-in, ``version="1.8-v1.2"``)**, the default of 0.22.x to 0.26.x, is 1.8-v1.1's
model, task, crops and floor trained on the labels of 2026-12-22, with 1,053 added tokens (v1.1's and 311 more characters, 132 kanji and 177
Hangul among them) (``v1.2/``, catalog row ``ocr_reader_18_v1_2``). On the same crops and
folds: COO SFX 82.1 %, speech 95.1 %, doujin SFX 437 / 593, KO 34 / 48, ZH 35 / 50;
JMangaBench_Hard 94.84 against v1.1's 94.16.

**1.8-v1.1 (opt-in, ``version="1.8-v1.1"``)**, the default of 0.21.x, is 1.8-v1's task, crops and floor on a smaller model:
PaddleOCR-VL-1.8 with 20 % of every layer's MLP units removed (818 M parameters), a LoRA on
the tower and one on the decoder merged in, 742 added tokens (v1's and one kanji)
(``v1.1/``, catalog row ``ocr_reader_18_v1_1``; its ``config.json`` holds the cut widths).
On the same crops and folds: COO SFX 82.4 %, speech 95.5 %, doujin SFX 431 / 593, KO 34 / 48,
ZH 36 / 50.

**1.8-v1 (opt-in, ``version="1.8-v1"``)**, the default of 0.20.x, is PaddleOCR-VL-1.8 with a LoRA on the vision tower + projector,
**fully fine-tuned ERNIE decoder layers** and 741 tokens of its own (``<rt>`` / ``</rt>``,
``♡``, ``💢`` and the 737 characters the base tokenizer spells in UTF-8 bytes that its
labels hold 20 times or more), shipped merged as one model dir
(``sorryhyun/paddleocr-vl-1.8-manga-ft`` ``v1/``, Manga109-s attribution on the card) whose
processor upscales a crop to the 28,224 px it trained at, a quarter of the base's 112,896.
It was trained as v8 was, on AnimeText detector boxes over the Manga109-s train pages with
the box's main text as target (official COO book split), KO / ZH SFX crops
pseudo-labelled by the stock model and proofread KO speech lines from fan-translated
pages and doujinshi, and writes a printed furigana reading as ``<rt>…</rt>`` right after
its kanji (``本当<rt>ほんとう</rt>に``). A read drops that markup unless the reader is
loaded with ``ruby=True`` (:func:`strip_rt`). On 4 px-margin crops, scored with the
trainer's current folds (markup stripped): COO test SFX exact 82.3 %, speech 95.5 %,
doujin SFX 405 / 593, KO 32 / 48 and ZH 36 / 50, at about twice v8's crops a second.

**1.8-v1-preview (opt-in, ``version="1.8-v1-preview"``)**: the default of 0.19.x, the
first 1.8 reader: 740 added tokens, no ruby (it reads past furigana), a 37,632 px floor.
On the same crops: COO SFX 81.0 %, speech 95.6 %, doujin SFX 420 / 593, KO 31 and ZH 31
(catalog row ``ocr_reader_18_v1_preview``). Its crops are detector
boxes grown by min(0.12 · long, 0.3 · short, 4 px) (:func:`tight_pad_box`). It reads ``♡`` /
``ー`` / small kana natively, vertical or horizontal, so it needs no symbol patching, and
returns a block's line breaks as ``\\n`` (v4 and earlier joined the lines with a space).

What it is not: a page reader. Feed it the crops a detector has already
boxed — the AnimeText text-block detector (:mod:`anime_tools.ocr.animetext`,
the OCR stage's detector: balloon lines and the SFX on the artwork alike);
:meth:`OcrReader.read_boxes_scored` cuts the padded crops for you. A caller that
cuts its own (:meth:`OcrReader.read_scored`) cuts them with :meth:`OcrReader.crop` /
:meth:`OcrReader.crop_rect`, the one spelling of the margin a version was trained on —
a margin written into a consumer stays the one it had when it was written. Batch by
area; a batch closes once :data:`FEW_LEFT` crops or fewer are still writing.

A crop's secondary text (an aside at a balloon's edge, a word beside the main lettering, a
second SFX) is not in its read: the 1.8 readers answer a second prompt for it
(:data:`SUB_PROMPT`), asked with ``sub=True`` on any read. ``None`` is then a crop with
nothing besides its main text. Each prompt is a read of its own, at its own cost.

To score a known text on a crop rather than read one (teacher forcing),
:meth:`OcrReader.encode` builds the same processor batch the read does with the text
and EOS appended and the labels masked, and :meth:`OcrReader.score` gives each label
token's probability under it.

Every read passes :func:`guard`: an empty decode and a read longer than
:func:`length_cap` for the crop's area come back as ``None``. A repeat is not
judged: lettering repeats (``오라`` × 10, ``ぎゃあああ``), and a repetition test
threw away correct reads. :func:`length_cap` is torch-free.

Weights are catalog rows (:mod:`anime_tools.downloads`): ``ocr_reader_18_v1_3`` (the
merged dir, 1.6 GB) for the default; the opt-in readers below are ``vl16_base`` (the
Apache-2.0 PaddleOCR-VL-1.6 base, 1.9 GB) and their own row (tower LoRA 143 MB + LM
layers 510 MB + ``vocab.safetensors`` from v8_preview on, the embedding and
``lm_head`` rows of the added tokens). :meth:`OcrReader.load` fetches what is missing.

**v8 (opt-in, ``version="v8"``)**: the default of 0.18.x, on PaddleOCR-VL-1.6 with two
tokens of its own (``♡``, ``💢``), read at the base's 112,896 px floor
(``sorryhyun/paddleocr-vl-1.6-manga-lora`` ``v8/``). On the same crops: COO SFX 81.9 %,
speech 96.2 %, doujin SFX 402 / 593, KO 33 and ZH 32 (catalog row ``ocr_reader``).

**v8_preview (opt-in, ``version="v8_preview"``)**: the reader of 0.17.x, the same
task, crops and added tokens; it keeps a doujin SFX line's trailing heart more often.
On the same crops: COO SFX 80.9 %, speech 96.2 %, doujin SFX 430 / 593, KO 31 and
ZH 33 (catalog row ``ocr_reader_v8_preview``).

**v7 (opt-in, ``version="v7"``)**: the reader of 0.14.0 to 0.16.x, the same task
and crops without the added tokens. On the same crops: COO SFX 82.0 %, speech
95.7 %, doujin SFX 350 / 593, KO 32 and ZH 36 (catalog row ``ocr_reader_v7``).

**v6 (opt-in, ``version="v6"``)**: the reader before 0.14.0, trained on the COO
onomatopoeia polygons and the ``<text>`` speech boxes and read on :data:`CROP_PAD`
crops. On the same 4 px crops it reads COO SFX at 85.3 %, speech 95.3 %, doujin
SFX 295 / 593, KO 26 and ZH 32 (catalog row ``ocr_reader_v6``).
"""

from __future__ import annotations

import logging
import re
import unicodedata
from collections.abc import Iterable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from functools import cache, cached_property
from pathlib import Path
from typing import Any

from anime_tools.downloads import (
    OCR_READER_18_FILES,
    OCR_READER_ADAPTER_FILES,
    OCR_READER_LM_FILE,
    OCR_READER_VOCAB_FILE,
)

PROMPT = "OCR:"
SUB_PROMPT = "OCR2:"
"""The prompt for a crop's secondary text, one item per line (``sub=True``). The 1.8 readers
are trained on it."""
"""The crop task of the base model's chat template; the fine-tune kept it."""

DEFAULT_VERSION = "1.8-v1.3"
V18_V1_2 = "1.8-v1.2"
V18_V1_1 = "1.8-v1.1"
V18_V1 = "1.8-v1"
V18_PREVIEW = "1.8-v1-preview"
V8 = "v8"
V8_PREVIEW = "v8_preview"
V7 = "v7"
V6 = "v6"
READER_VERSIONS = (
    DEFAULT_VERSION,
    V18_V1_2,
    V18_V1_1,
    V18_V1,
    V18_PREVIEW,
    V8,
    V8_PREVIEW,
    V7,
    V6,
)
"""The readers :meth:`OcrReader.load` knows: 1.8-v1.3 and the opt-in 1.8-v1.2, 1.8-v1.1, 1.8-v1, 1.8-v1-preview, v8,
v8_preview and v7 (:func:`tight_pad_box` crops), and the opt-in v6 (:data:`CROP_PAD` crops)."""
MERGED_VERSIONS = frozenset({DEFAULT_VERSION, V18_V1_2, V18_V1_1, V18_V1, V18_PREVIEW})
"""The readers shipped as one model dir (base, tower LoRA, LM layers and added tokens
merged, the processor at the reader's pixel floor); the rest are a LoRA dir over the
1.6 base."""

_CATALOG_ROW = {
    DEFAULT_VERSION: "ocr_reader_18_v1_3",
    V18_V1_2: "ocr_reader_18_v1_2",
    V18_V1_1: "ocr_reader_18_v1_1",
    V18_V1: "ocr_reader_18_v1",
    V18_PREVIEW: "ocr_reader_18_v1_preview",
    V8: "ocr_reader",
    V8_PREVIEW: "ocr_reader_v8_preview",
    V7: "ocr_reader_v7",
    V6: "ocr_reader_v6",
}

CROP_PAD = 0.12
"""v6's padding around a box, as a fraction of its longer side. The polygons hug
the glyphs and v6 was trained on crops with this margin; a zero-pad crop
clips the strokes of the outer characters."""

TIGHT_PAD_FRAC = 0.12
TIGHT_PAD_SHORT_FRAC = 0.3
TIGHT_PAD_PX = 4
"""The margin of v7: min(0.12 · long side, 0.3 · short side, 4 px). Its training crops were detector boxes cut this way; the 12 % margin pulls a
neighbouring line into a quarter of the COO SFX crops."""

FLASH_ATTN = {"vision_config": "flash_attention_2", "text_config": "sdpa"}
"""The tower on FlashAttention 2, every crop of a batch in one call (``sdpa`` runs it crop
by crop); the LM on ``sdpa``. The LM decodes left-padded batches, which its flash path
unpads at every step: 817 balloons in 28.6 s with both on flash, 23.7 with the tower alone
(bs 32, an RTX 5070 Ti, 2026-12-25)."""


def resolve_attn(device: str) -> str | dict[str, str]:
    """The attention implementation :meth:`OcrReader.load` takes when none is named:
    :data:`FLASH_ATTN` on a CUDA device whose environment has a FlashAttention that
    imports, ``"sdpa"`` everywhere else."""
    if not str(device).startswith("cuda"):
        return "sdpa"
    try:
        import flash_attn  # noqa: F401
        from transformers.utils import is_flash_attn_2_available

        return dict(FLASH_ATTN) if is_flash_attn_2_available() else "sdpa"
    except Exception:  # noqa: BLE001 - a wheel built for another torch fails its own way
        return "sdpa"


IGNORE_INDEX = -100
"""The label of a position that is not scored (the prompt, the image, padding):
what :meth:`OcrReader.encode` writes and a cross-entropy's ``ignore_index``."""

MAX_NEW_TOKENS = 200
"""The tokenizer spends about one token per CJK character; COO's longest
onomatopoeia is 28 characters and a doujin speech balloon runs to ~60, a
page's timetable or profile block to ~160."""

MAX_PIXELS = 1280 * 28 * 28
"""The vision tower's pixel budget per crop (the training and eval setting)."""

FEW_LEFT = 4
"""A generating batch closes once this many crops or fewer are still writing, and those
crops are read again together at the end (:meth:`OcrReader.read_raw_scored`): a batch
otherwise runs to its longest crop. On the 5,117 Manga109 test crops at bs 64 it took a
read from 84.5 to 98.8 crops/s and changed 2 reads."""

MIN_LENGTH_CAP = 12
MIN_GLYPH_PX = 14
"""The smallest glyph a crop is assumed to hold: the length cap is how many of
them fit in the crop's area. At 16 px the cap dropped correct reads of dense
lettering (21 KO balloons at 12–14 px glyphs, a 29-character Manga109 box);
over 483k labelled reads 14 px let through nothing else (2026-11-20)."""
LATIN_GLYPH_AREA = MIN_GLYPH_PX * MIN_GLYPH_PX // 2
"""A Latin letter's share of a line: half a CJK square. Scanlation lettering
at the CJK area overran the cap on plain balloons (``Yesterday's video was
amazing.``, 27 letters on a 15-glyph crop — 37 of the 84 English reads the
guard dropped on 150 hitocrawl ``en`` pages, 2026-10-29)."""

_RT_RE = re.compile(r"<rt>[^<>]*</rt>")
_RT_TAG_RE = re.compile(r"</?rt>")


def strip_rt(text: str) -> str:
    """The read without its ruby: every ``<rt>…</rt>`` (a furigana reading the 1.8
    readers from v1 write after its kanji) removed with its reading, and a tag left unpaired by a
    cut-off decode dropped. A reading holds no tag, so an ``<rt>`` left open keeps the
    text up to the next pair's ``</rt>``."""
    return _RT_TAG_RE.sub("", _RT_RE.sub("", text))


_LATEX_RE = re.compile(r"\\[(),]|\\\s")
_ELLIPSIS_RE = re.compile(r"[.．・…‥]{2,}")
"""A run of two or more dots of any kind — ASCII, fullwidth, the katakana
middle dot the reader uses for ``…``, or ``…`` / ``‥`` themselves. One
ellipsis, however it was drawn or decoded."""
ELLIPSIS = "…"
HEART_FOLD = str.maketrans({"♥": "♡", "❤": "♡"})
"""Every heart → ``♡``: what :func:`normalize_read` applies with ``fold_hearts``. A
reader without a ``♡`` token of its own (v7, v6) writes ``♥`` for an outlined heart
too, so its reads fold; v8 and v8_preview tell a filled heart (``♥``) from an
outlined one (``♡``) and keep them apart (:meth:`OcrReader.load`)."""
_EMOJI_HEART = str.maketrans({"❤": "♥"})
SHAPE_FOLD = str.maketrans({"◯": "○", "〇": "○", **{c: "×" for c in "☓✕✖╳✗✘"}})
"""A drawn shape is one glyph. The circle: the censor mark (``○○바이러스``, ``オ〇ニー``),
the bullet ``◯`` and the kanji zero ``〇`` (``二〇三六年``) are the same shape in
lettering, and the labels spell them all three ways. The cross likewise: ``☓`` /
``✕`` / ``✖`` / ``╳`` / ``✗`` / ``✘`` → ``×`` (one label wrote ``☓☓☓と☓×☓``).
Latin ``O`` / ``x`` / ``X`` stay."""
_HANGUL_RE = re.compile(r"[\uac00-\ud7a3\u3131-\u318e]")
_HYPHENS = frozenset("-–‒‐－")
_LINE_RUN_RE = re.compile(r"[ー―—─\-–‒‐－]+")
_KO_DASH_FOLD = str.maketrans({c: "-" for c in "―—─–‒‐－"})
_KO_LINE_RUN_RE = re.compile(r"[ー-]{2,}")
_WAVE_FOLD = str.maketrans({c: "~" for c in "〜〰～"})
_WAVE_RUN_RE = re.compile(r"~{2,}")


def is_latin(text: str) -> bool:
    """Whether a read is Latin lettering: an ASCII letter, and no letter
    outside ASCII. Hearts, digits and punctuation do not decide it."""
    letters = [ch for ch in text if ch.isalpha()]
    return bool(letters) and all(ch.isascii() for ch in letters)


def length_cap(width: int, height: int, *, latin: bool = False) -> int:
    """How many characters a crop of this size can plausibly hold.

    Area over the smallest glyph (:data:`MIN_GLYPH_PX` squared, or
    :data:`LATIN_GLYPH_AREA` for ``latin``), never under
    :data:`MIN_LENGTH_CAP`. A two-glyph crop caps near the floor, so a
    48-token decode on it is rejected; a multi-column balloon block caps in
    the hundreds — a block's character count is not readable off its shape (an aspect rule measured 2026-09-06
    threw away 60 % of the speech reads).
    """
    area = max(width, 0) * max(height, 0)
    glyph = LATIN_GLYPH_AREA if latin else MIN_GLYPH_PX * MIN_GLYPH_PX
    return max(MIN_LENGTH_CAP, round(area / glyph))


def normalize_read(text: str, *, fold_hearts: bool = False) -> str:
    """The raw decode as a record: NFC-stable glyphs, the emoji heart ``❤`` (and its
    variation selector) as ``♥`` (with ``fold_hearts`` every heart as ``♡``,
    :data:`HEART_FOLD`), every circle (``◯``,
    ``〇``) to ``○`` and every cross (``☓``, ``✕`` …) to ``×``
    (:data:`SHAPE_FOLD`), every dot run
    (``......``, ``・・・・・・``, ``‥``) to one ``…``, VL's LaTeX wrapping of a
    measurement (``\\( 156 \\, cm \\)``) stripped, whitespace runs inside a line
    collapsed to one space, and the line breaks the reader wrote kept as one
    ``\\n`` each (blank lines dropped). A caption clause spells a break as
    :data:`~anime_tools.captions.position_clauses.LINE_BREAK`.

    The folds are what make a line comparable: the speech clause dedupes on
    exact text (:func:`~anime_tools.captions.ocr_sfx.dedupe_speech`), and
    ``あ・・・っ`` beside ``あ…っ`` was two lines of the same word."""
    text = text.replace("\ufe0f", "").translate(
        HEART_FOLD if fold_hearts else _EMOJI_HEART
    )
    text = text.translate(SHAPE_FOLD)
    text = _LATEX_RE.sub("", text)
    text = unicodedata.normalize("NFC", text)
    text = _ELLIPSIS_RE.sub(ELLIPSIS, text)
    lines = (" ".join(line.split()) for line in text.replace("\r", "\n").split("\n"))
    return "\n".join(line for line in lines if line)


def _ascii_alnum(ch: str) -> bool:
    ch = unicodedata.normalize("NFKC", ch)
    return bool(ch) and ch.isascii() and ch.isalnum()


def _line_run(m: re.Match) -> str:
    if _HYPHENS.issuperset(m[0]):
        s = m.string
        before = s[m.start() - 1] if m.start() else ""
        after = s[m.end()] if m.end() < len(s) else ""
        if _ascii_alnum(before) or _ascii_alnum(after):
            return "-"
    return "ー"


def fold_drawn_lines(text: str) -> str:
    """A drawn-out line as one glyph: a run of ``ー`` / ``―`` / hyphens (any mix, any
    count, one included) → one ``ー`` (``ええーーーっ`` → ``ええーっ``, ``でも――`` →
    ``でもー``, ``―――?`` → ``ー?``, ``二年前──…`` → ``二年前ー…``); every wave (``〜``,
    ``〰``, ``～``) → ``~`` and a ``~`` run → one ``~``. In vertical lettering ``ー`` and
    ``―`` are one stroke, and how many the reader writes for it is not a reading.

    The hyphen stays, as one ``-``, in two places: a run of hyphens alone beside an ASCII
    letter or digit (``747-400D``), and a read holding Hangul, for its dashes and its
    ``ー`` / ``-`` runs (``만세-!``; a lone ``ー`` there stays). A Chinese read folds as
    Japanese does (``——全部剪掉吧`` → ``ー全部剪掉吧``): ideographs alone do not say
    which language a line is in.

    The reader's training target folds the same way from ``TARGET_NORM = 13`` on (the
    trainer's ``textnorm`` fold 7), so a reader trained on it writes this form itself."""
    if _HANGUL_RE.search(text):
        text = _KO_LINE_RUN_RE.sub("-", text.translate(_KO_DASH_FOLD))
    else:
        text = _LINE_RUN_RE.sub(_line_run, text)
    return _WAVE_RUN_RE.sub("~", text.translate(_WAVE_FOLD))


def guard(
    text: str,
    width: int,
    height: int,
    *,
    fold_hearts: bool = False,
    ruby: bool = False,
) -> str | None:
    """The read, or ``None`` when it is not one.

    Rejects an empty decode and a read longer than :func:`length_cap` for the
    crop's shape. Everything that passes is :func:`normalize_read`'s form
    (``fold_hearts`` passed on) with its drawn-out lines folded
    (:func:`fold_drawn_lines`); the length test sees the read before that fold.
    The ruby markup (:func:`strip_rt`) is dropped first unless ``ruby``; kept, it is
    left out of the length test.
    """
    read = normalize_read(text if ruby else strip_rt(text), fold_hearts=fold_hearts)
    if not strip_rt(read).strip():
        return None
    n = sum(1 for ch in strip_rt(read) if not ch.isspace())
    if n > length_cap(width, height, latin=is_latin(read)):
        return None
    return fold_drawn_lines(read)


def token_confidence(
    tail: Sequence[int], step_probs: Sequence[float], skip: Iterable[int]
) -> tuple[list[int], float]:
    """The generated ids up to the first end-of-text / pad and the mean of
    their greedy probabilities.

    ``tail`` is one crop's generated ids in step order; ``step_probs[i]`` is the
    probability the decoder put on the token it chose at step ``i`` (the
    softmax maximum under greedy decoding). The mean runs over the kept tokens
    only — the stop token is not part of the read — and an empty decode is
    ``0.0``, since nothing was read to be sure of.
    """
    stop = set(skip)
    ids: list[int] = []
    for t in tail:
        if t in stop:
            break
        ids.append(int(t))
    if not ids:
        return ids, 0.0
    probs = [float(p) for p in step_probs[: len(ids)]]
    if not probs:
        return ids, 0.0
    return ids, sum(probs) / len(probs)


def pad_box(
    box: Sequence[int], width: int, height: int, pad: float = CROP_PAD
) -> tuple[int, int, int, int]:
    """``(x0, y0, x1, y1)`` grown by ``pad`` × its longer side, clipped to the
    image."""
    x0, y0, x1, y1 = (int(v) for v in box)
    grow = round(pad * max(x1 - x0, y1 - y0))
    return (
        max(0, x0 - grow),
        max(0, y0 - grow),
        min(width, x1 + grow),
        min(height, y1 + grow),
    )


def tight_pad_box(
    box: Sequence[int], width: int, height: int
) -> tuple[int, int, int, int]:
    """``(x0, y0, x1, y1)`` grown by v7's margin
    (:data:`TIGHT_PAD_PX` capped by the box's sides), clipped to the image —
    the trainer's ``build_sfx_prefix.margin_box``."""
    x0, y0, x1, y1 = (int(v) for v in box)
    w, h = x1 - x0, y1 - y0
    p = min(TIGHT_PAD_FRAC * max(w, h), TIGHT_PAD_SHORT_FRAC * min(w, h), TIGHT_PAD_PX)
    return (
        round(max(0, x0 - p)),
        round(max(0, y0 - p)),
        round(min(width, x1 + p)),
        round(min(height, y1 + p)),
    )


def crop_box(bgr, box: Sequence[int], pad: float = CROP_PAD, *, tight: bool = False):
    """The padded crop of an axis-aligned box, or ``None`` if it is empty.
    ``tight`` cuts v7's margin (:func:`tight_pad_box`) instead of
    ``pad``."""
    h, w = bgr.shape[:2]
    x0, y0, x1, y1 = tight_pad_box(box, w, h) if tight else pad_box(box, w, h, pad)
    if x1 <= x0 or y1 <= y0:
        return None
    return bgr[y0:y1, x0:x1]


def _by_area(crops: Sequence) -> list[int]:
    """Crop indices, smallest area first: batches of like-sized crops pad least."""
    return sorted(
        range(len(crops)), key=lambda i: crops[i].shape[0] * crops[i].shape[1]
    )


@cache
def _few_left_stop() -> type:
    """The ``generate`` stopping criterion of :data:`FEW_LEFT`: every crop stops once at
    most ``k`` crops have no end token after the ``n`` prompt tokens. Built once, like
    :func:`_greedy_recorder`."""
    import torch
    from transformers import StoppingCriteria

    class _FewLeft(StoppingCriteria):
        def __init__(self, ends, n: int, k: int) -> None:
            self.ends, self.n, self.k = ends, n, k

        def __call__(self, input_ids, scores, **kwargs):
            done = torch.isin(input_ids[:, self.n :], self.ends).any(1)
            return done | ((~done).sum() <= self.k)

    return _FewLeft


@cache
def _greedy_recorder() -> type:
    """The logits processor that records the greedy maximum per step.

    Built once and cached, not redefined per read: it subclasses a transformers
    class, so it cannot live at module scope (this module imports without
    torch), and a fresh class object per page is a fresh type per page.
    """
    from transformers import LogitsProcessor

    class _Greedy(LogitsProcessor):
        """Records ``max softmax`` per step; changes nothing."""

        def __init__(self) -> None:
            self.probs: list = []

        def __call__(self, input_ids, scores):
            self.probs.append(scores.float().log_softmax(-1).max(-1).values.exp())
            return scores

    return _Greedy


VL_NOTICES = (
    "Unrecognized keys in `rope_parameters`",
    "`PaddleOCRVLProcessor` defines",
)


class OcrReaderWeightsMissing(RuntimeError):
    """A reader directory the catalog has not filled yet."""

    def __init__(self, model_dir: Path, row: str) -> None:
        super().__init__(
            f"OCR reader weights not found in {model_dir} — run "
            f"`python -m anime_tools.downloads {row}` "
            "(or ⚙ Settings › Models in the GUI)"
        )


@contextmanager
def _without_vl_notices() -> Iterator[None]:
    """Drops what transformers says about the PaddleOCR-VL base itself: a key its
    config carries and the processor class it declares. Other warnings print."""
    import transformers  # noqa: F401  (configures the handlers filtered here)

    def keep(record: logging.LogRecord) -> bool:
        return not record.getMessage().startswith(VL_NOTICES)

    handlers = logging.getLogger("transformers").handlers
    for handler in handlers:
        handler.addFilter(keep)
    try:
        yield
    finally:
        for handler in handlers:
            handler.removeFilter(keep)


def _ensure(row_id: str, fetch: bool) -> Path:
    from anime_tools.downloads import ensure

    return ensure(
        row_id, fetch=fetch, missing=lambda d: OcrReaderWeightsMissing(d, row_id)
    )


def _load_added_tokens(adapter: Path, model, tokenizer) -> list[int]:
    """Add the tokens of ``adapter``'s :data:`OCR_READER_VOCAB_FILE` to ``tokenizer`` and
    load their embedding and ``lm_head`` rows; ``[]`` when the dir has no such file (v7,
    v6). The base's tables hold spare rows past the tokenizer (103,424 against 101,316),
    so the tokens land there and nothing is resized."""
    path = adapter / OCR_READER_VOCAB_FILE
    if not path.is_file():
        return []
    import torch
    from safetensors import safe_open
    from tokenizers import AddedToken

    with safe_open(str(path), "pt") as f:
        tokens = f.metadata()["tokens"].split("\t")
        rows = {k: f.get_tensor(k) for k in ("embed", "lm_head")}
    tokenizer.add_tokens(
        [AddedToken(t, normalized=False, special=False) for t in tokens]
    )
    ids = tokenizer.convert_tokens_to_ids(tokens)
    tables = (
        (model.get_input_embeddings().weight, "embed"),
        (model.get_output_embeddings().weight, "lm_head"),
    )
    if max(ids) >= min(w.shape[0] for w, _ in tables):
        raise RuntimeError(
            f"{path}: token ids {ids} past the base's tables "
            f"({[tuple(w.shape) for w, _ in tables]})"
        )
    with torch.no_grad():
        for w, k in tables:
            w[torch.tensor(ids, device=w.device)] = rows[k].to(w.device, w.dtype)
    return ids


@dataclass
class OcrReader:
    """The fine-tuned VL crop reader, loaded once, read many."""

    model: Any
    processor: Any
    device: str
    batch_size: int = 16
    min_edge: int = 28
    version: str = DEFAULT_VERSION
    attn: str | dict[str, str] = "sdpa"
    stream: str = "bf16"
    merge: bool = True
    fold_hearts: bool = False
    few_left: int = FEW_LEFT
    ruby: bool = False

    @classmethod
    def load(
        cls,
        *,
        device: str | None = None,
        base_dir: Path | None = None,
        adapter_dir: Path | None = None,
        batch_size: int = 16,
        fetch: bool = True,
        version: str = DEFAULT_VERSION,
        attn: str | dict[str, str] | None = None,
        stream: str = "bf16",
        merge: bool = True,
        fold_hearts: bool | None = None,
        min_pixels: int | None = None,
        few_left: int = FEW_LEFT,
        ruby: bool = False,
    ) -> OcrReader:
        """The reader in bf16 on ``device`` (auto when ``None``): for a 1.8 reader its one merged
        model dir as shipped; for the 1.6 readers the base + tower adapter merged +
        fine-tuned LM layers + added tokens.

        ``stream`` (:data:`~anime_tools.ocr._stream.STREAMS`): ``"bf16"`` runs the
        model all-bf16; ``"fp32_lean"`` puts it on the fp32 residual stream v8 was
        trained on, ``"fp32"`` on the full stream (:mod:`anime_tools.ocr._stream`;
        about a tenth slower a crop, 0.1 GiB more). ``merge=False`` keeps the tower
        adapter unmerged in fp32 instead of rounding ``W + ΔW`` into bf16; then
        :attr:`model` is a ``PeftModel``. Both are kept as attributes.

        ``base_dir`` / ``adapter_dir`` default to the catalog rows and are
        fetched when missing (``fetch=False`` raises :class:`OcrReaderWeightsMissing`
        instead). A dir passed explicitly is used as is. ``version`` picks the
        reader (:data:`READER_VERSIONS`): its catalog row and its crop margin. For a
        merged reader (:data:`MERGED_VERSIONS`) ``adapter_dir`` is the model dir,
        ``base_dir`` is not read, and ``merge`` changes nothing: the tower LoRA is in
        the weights.

        ``min_pixels`` (kept as :attr:`min_edge`) is the floor a crop is upscaled to;
        ``None`` takes the processor's, which for the 1.8 readers from v1 is the 28,224 px it trained at (1.8-v1-preview:
        37,632) and for the 1.6 readers the base's 112,896. ``few_left`` (kept as
        :attr:`few_left`, 0 = off): see :data:`FEW_LEFT`.
        ``attn`` is the attention implementation transformers loads the model
        with (``"flash_attention_2"``, ``"sdpa"``, ``"eager"``), kept as
        :attr:`attn`, or a dict that names one for ``vision_config`` and for
        ``text_config``; ``None`` is :data:`FLASH_ATTN` where FlashAttention is
        installed, else ``"sdpa"`` (:func:`resolve_attn`).

        ``fold_hearts`` (kept as :attr:`fold_hearts`): every read's hearts as
        ``♡`` (:data:`HEART_FOLD`). ``None`` folds only for a reader without a
        ``♡`` token of its own (v7, v6, a local dir with no ``vocab.safetensors``),
        which writes ``♥`` for both hearts; the 1.8 readers, v8 and v8_preview keep ``♥`` (filled)
        and ``♡`` (outlined) apart.

        ``ruby`` (kept as :attr:`ruby`): keep the ``<rt>…</rt>`` furigana markup the 1.8
        readers from v1 write in a read; off, reads come without it (:func:`strip_rt`).

        bf16 holds on every device, MPS included — measured 2026-09-09 at 860 ms
        a crop there against a CPU's 4960, same decodes.
        """
        from anime_tools._device import resolve_device
        from anime_tools.ocr._stream import STREAMS

        if version not in READER_VERSIONS:
            raise ValueError(
                f"unknown reader version {version!r}; known: {READER_VERSIONS}"
            )
        if stream not in STREAMS:
            raise ValueError(f"unknown stream {stream!r}; known: {STREAMS}")
        row = _CATALOG_ROW[version]
        merged = version in MERGED_VERSIONS
        device = resolve_device(device)
        attn = attn or resolve_attn(device)
        adapter = Path(adapter_dir) if adapter_dir else _ensure(row, fetch)
        need = (
            OCR_READER_18_FILES
            if merged
            else (*OCR_READER_ADAPTER_FILES, OCR_READER_LM_FILE)
        )
        for name in need:
            if not (adapter / name).is_file():
                raise OcrReaderWeightsMissing(adapter, row)
        if merged:
            base, merge = adapter, True
        else:
            base = Path(base_dir) if base_dir else _ensure("vl16_base", fetch)

        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        with _without_vl_notices():
            model = AutoModelForImageTextToText.from_pretrained(
                str(base),
                dtype=torch.bfloat16,
                attn_implementation=attn,
                # the base checkpoint stores a separate lm_head
                tie_word_embeddings=False,
            )
            processor = AutoProcessor.from_pretrained(str(base))
        if not merged:
            from peft import PeftModel
            from safetensors.torch import load_file

            if merge:
                model = PeftModel.from_pretrained(
                    model, str(adapter)
                ).merge_and_unload()
            # The decoder layers are a plain state dict under the base model's key
            # names; the adapter only ever touched the tower and projector.
            lm = load_file(str(adapter / OCR_READER_LM_FILE))
            unexpected = model.load_state_dict(lm, strict=False).unexpected_keys
            if unexpected:
                raise RuntimeError(
                    f"{OCR_READER_LM_FILE} carries keys the base has no home for: "
                    f"{unexpected[:5]}"
                )
            _load_added_tokens(adapter, model, processor.tokenizer)
        if fold_hearts is None:
            fold_hearts = "♡" not in processor.tokenizer.get_added_vocab()
        if stream != "bf16":
            from anime_tools.ocr._stream import install

            # on the base before peft wraps it, as the trainer installs it
            install(model, lean=stream == "fp32_lean")
        if not merge:
            from peft import PeftModel

            # peft's default autocast keeps the adapter's weights in fp32
            model = PeftModel.from_pretrained(model, str(adapter))
        model = model.to(device).eval()
        return cls(
            model=model,
            processor=processor,
            device=device,
            batch_size=batch_size,
            min_edge=int(min_pixels or processor.image_processor.size["shortest_edge"]),
            version=version,
            attn=attn,
            stream=stream,
            merge=merge,
            fold_hearts=fold_hearts,
            few_left=few_left,
            ruby=ruby,
        )

    @property
    def tight(self) -> bool:
        """Whether boxes are cut with :func:`tight_pad_box` (v8, v8_preview, v7) rather
        than :data:`CROP_PAD` (v6)."""
        return self.version != V6

    def crop_rect(
        self, box: Sequence[int], width: int, height: int
    ) -> tuple[int, int, int, int]:
        """``(x0, y0, x1, y1)``: the rectangle this reader is given for a detector
        box on a ``width`` × ``height`` page — :func:`tight_pad_box` from v7 on,
        :func:`pad_box` at :data:`CROP_PAD` for v6. The margin is the version's,
        the one it was trained on; :meth:`crop` and every ``read_*_scored`` cut
        through here."""
        if self.tight:
            return tight_pad_box(box, width, height)
        return pad_box(box, width, height)

    def crop(self, bgr, box: Sequence[int]):
        """The crop of ``box`` on the page ``bgr`` as this reader reads it
        (:meth:`crop_rect`), or ``None`` when it is empty."""
        h, w = bgr.shape[:2]
        x0, y0, x1, y1 = self.crop_rect(box, w, h)
        if x1 <= x0 or y1 <= y0:
            return None
        return bgr[y0:y1, x0:x1]

    @cached_property
    def prompt(self) -> str:
        """The chat-templated ``OCR:`` prompt.

        Templated once for the life of the reader: it depends on nothing but the
        processor, and templating it per batch was a tokenizer round trip inside
        the read loop.
        """
        return self._template(PROMPT)

    @cached_property
    def sub_prompt(self) -> str:
        """:attr:`prompt` for the secondary text (:data:`SUB_PROMPT`)."""
        return self._template(SUB_PROMPT)

    def _template(self, prompt: str) -> str:
        return self.processor.apply_chat_template(
            [
                {
                    "role": "user",
                    "content": [{"type": "image"}, {"type": "text", "text": prompt}],
                }
            ],
            add_generation_prompt=True,
            tokenize=False,
        )

    def _processor_batch(self, crops: Sequence, text: list[str]):
        """The processor call of every read: BGR crops as RGB images beside
        ``text``, left-padded, at the reader's pixel budget."""
        from PIL import Image

        return self.processor(
            text=text,
            images=[Image.fromarray(c[:, :, ::-1]) for c in crops],
            padding=True,
            padding_side="left",
            return_tensors="pt",
            images_kwargs={
                "size": {"shortest_edge": self.min_edge, "longest_edge": MAX_PIXELS}
            },
        )

    def encode(
        self,
        crops: Sequence,
        texts: Sequence[str] | None = None,
        *,
        sub: bool = False,
    ):
        """The processor batch the reader reads ``crops`` (BGR ``uint8``) from,
        on :attr:`device`. ``sub``: with the prompt for the secondary text.

        Without ``texts`` it is exactly what :meth:`read_raw_scored` hands
        ``generate``. With them, each crop's text and the EOS follow its prompt,
        and the batch carries ``labels``: the text's token ids and the EOS's at
        their positions, :data:`IGNORE_INDEX` everywhere else. Padding is on the
        left, so every crop's labels end at the last column — a forward with
        ``logits_to_keep=K`` (K = the longest label run + 1) covers them all,
        ``logits[:, :-1]`` against ``labels[:, -(K - 1):]``.

        The labels are the tail that tokenizing ``text + EOS`` alone gives. Where
        the text's first token merged with the prompt's last, so that tail is not
        in the input, they are everything past the prompt's own length instead — as
        the training collate takes them.
        """
        import torch

        prompt = self.sub_prompt if sub else self.prompt
        if texts is None:
            return self._processor_batch(crops, [prompt] * len(crops)).to(self.device)
        if len(texts) != len(crops):
            raise ValueError(f"{len(crops)} crops, {len(texts)} texts")
        tok = self.processor.tokenizer
        enc = self._processor_batch(crops, [prompt + t + tok.eos_token for t in texts])
        ids = enc["input_ids"]
        labels = torch.full_like(ids, IGNORE_INDEX)
        for r, t in enumerate(texts):
            tail = tok(t + tok.eos_token, add_special_tokens=False).input_ids
            if ids[r, -len(tail) :].tolist() == tail:
                labels[r, -len(tail) :] = ids[r, -len(tail) :]
                continue
            n_prompt = self._processor_batch([crops[r]], [prompt])["input_ids"].shape[
                -1
            ]
            n = int(enc["attention_mask"][r].sum()) - n_prompt
            labels[r, -n:] = ids[r, -n:]
        enc["labels"] = labels
        return enc.to(self.device)

    def score(
        self, crops: Sequence, texts: Sequence[str], *, sub: bool = False
    ) -> list[list[float]]:
        """How sure the reader is of a known text on each crop: per crop, the
        probability it puts on each of the text's tokens and then on the EOS,
        teacher-forced (:meth:`encode`), in input order. No gradient; a
        differentiable loss builds its own forward over :meth:`encode`.

        The product over a crop is the probability of the whole read; its last
        entry is how sure the reader is that the text ends there.
        """
        import torch

        if len(texts) != len(crops):
            raise ValueError(f"{len(crops)} crops, {len(texts)} texts")
        out: list[list[float]] = [[] for _ in crops]
        order = _by_area(crops)
        for s in range(0, len(order), self.batch_size):
            idx = order[s : s + self.batch_size]
            enc = self.encode([crops[i] for i in idx], [texts[i] for i in idx], sub=sub)
            labels = enc.pop("labels")
            keep = int((labels != IGNORE_INDEX).sum(1).max()) + 1
            with torch.inference_mode():
                logits = self.model(**enc, logits_to_keep=keep).logits[:, :-1]
                tgt = labels[:, -(keep - 1) :]
                logp = logits.float().log_softmax(-1)
                picked = logp.gather(-1, tgt.clamp_min(0)[..., None])[..., 0].exp()
            for i, probs, mask in zip(
                idx, picked.cpu(), (tgt != IGNORE_INDEX).cpu(), strict=True
            ):
                out[i] = probs[mask].tolist()
        return out

    def read_raw_scored(
        self, crops: Sequence, *, few_left: int | None = None, sub: bool = False
    ) -> list[tuple[str, float]]:
        """Every crop's raw decode with its confidence (BGR ``uint8`` arrays
        in, ``(text, confidence)`` out), in input order. Unguarded — :meth:`read_scored` is the one to call.
        ``sub``: the secondary text (:data:`SUB_PROMPT`), ``""`` where there is none.

        A batch of at least four times ``few_left`` crops (:attr:`few_left` when
        ``None``, 0 = off) closes once no more than ``few_left`` of its crops are still
        writing; those crops are read again together at the end, to their end
        (:data:`FEW_LEFT`). A crop read again sits in another batch, so its left padding
        differs.

        The confidence is the mean, over the tokens the reader emitted, of the
        probability it put on each (:func:`token_confidence`): a logits
        processor records the greedy maximum at every step, so nothing but a
        ``(batch,)`` vector per step is held — never the vocabulary-wide scores
        ``output_scores`` would keep.
        """
        import torch
        from transformers import LogitsProcessorList, StoppingCriteriaList

        if not crops:
            return []
        k = self.few_left if few_left is None else few_left
        greedy = _greedy_recorder()
        order = _by_area(crops)
        out: list[tuple[str, float]] = [("", 0.0)] * len(crops)
        tok = self.processor.tokenizer
        skip = {tok.eos_token_id, tok.pad_token_id}
        gen_eos = getattr(self.model.generation_config, "eos_token_id", None)
        gen_eos = gen_eos if isinstance(gen_eos, list) else [gen_eos]
        ends = torch.tensor(
            sorted({tok.eos_token_id, *gen_eos} - {None}), device=self.device
        )
        again: list[int] = []
        for s in range(0, len(order), self.batch_size):
            idx = order[s : s + self.batch_size]
            inputs = self.encode([crops[i] for i in idx], sub=sub)
            n = inputs["input_ids"].shape[-1]
            recorder = greedy()
            early = k > 0 and len(idx) >= 4 * k
            with torch.inference_mode():
                gen = self.model.generate(
                    **inputs,
                    max_new_tokens=MAX_NEW_TOKENS,
                    do_sample=False,
                    use_cache=True,
                    logits_processor=LogitsProcessorList([recorder]),
                    stopping_criteria=StoppingCriteriaList(
                        [_few_left_stop()(ends, n, k)] if early else []
                    ),
                )
            new = gen[:, n:]
            # closed early with no end token; a batch that ran to the cap closed nothing
            cut = (
                (~torch.isin(new, ends).any(1)).tolist()
                if early and new.shape[1] < MAX_NEW_TOKENS
                else [False] * len(idx)
            )
            steps = (
                torch.stack(recorder.probs, 1).cpu().tolist()
                if recorder.probs
                else [[] for _ in idx]
            )
            for i, toks, probs, c in zip(idx, new, steps, cut, strict=True):
                if c:
                    again.append(i)
                    continue
                ids, conf = token_confidence(toks.tolist(), probs, skip)
                out[i] = (tok.decode(ids).strip(), conf)
        if again:
            rest = self.read_raw_scored([crops[i] for i in again], few_left=0, sub=sub)
            for i, r in zip(again, rest, strict=True):
                out[i] = r
        return out

    def read_scored(
        self, crops: Sequence, *, sub: bool = False
    ) -> list[tuple[str, float] | None]:
        """:meth:`read_raw_scored` through :func:`guard`: ``(text, confidence)``
        per crop, or ``None`` for a crop the decoder ran away on or read nothing in.
        ``sub``: the crops' secondary text instead of their main text."""
        raws = self.read_raw_scored(crops, sub=sub)
        out: list[tuple[str, float] | None] = []
        for (raw, conf), c in zip(raws, crops, strict=True):
            text = guard(
                raw,
                int(c.shape[1]),
                int(c.shape[0]),
                fold_hearts=self.fold_hearts,
                ruby=self.ruby,
            )
            out.append(None if text is None else (text, conf))
        return out

    def read_boxes_scored(
        self, bgr, boxes: Sequence[Sequence[int]], *, sub: bool = False
    ) -> list:
        """One page, many boxes: :meth:`crop` each, :meth:`read_scored` them all.

        One ``(text, confidence)`` or ``None`` per box (an empty box reads as
        ``None``). The margin is the version's (:meth:`crop_rect`); there is no
        ``pad`` to pass — 0.17 and earlier took one and ignored it from v7 on."""
        return self.read_pages_scored([(bgr, boxes)], sub=sub)[0]

    def read_pages_scored(
        self,
        pages: Sequence[tuple[Any, Sequence[Sequence[int]]]],
        *,
        sub: bool = False,
    ) -> list[list]:
        """Many pages in one read: ``[(bgr, boxes), …]`` in, one
        :meth:`read_boxes_scored` answer per page out.

        Every crop of every page goes into one :meth:`read_scored`, so batches
        fill across pages and the pooled crops sort by area together. Read page
        by page, a page's handful of boxes left most ``generate`` calls far
        under ``batch_size`` (240 dataset pages, 2026-11-24: median 2 crops a
        call, 19.4 crops/s; pooled 32.8 at bs 16, 39.3 at bs 32). What
        :class:`~anime_tools.ocr.reread.RereadEngine` calls as ``read_pages``.
        """
        crops, owners = [], []
        out: list[list] = []
        for p, (bgr, boxes) in enumerate(pages):
            out.append([None] * len(boxes))
            for i, box in enumerate(boxes):
                crop = self.crop(bgr, box)
                if crop is not None and crop.size:
                    crops.append(crop)
                    owners.append((p, i))
        for (p, i), r in zip(owners, self.read_scored(crops, sub=sub), strict=True):
            out[p][i] = r
        return out


__all__ = [
    "CROP_PAD",
    "DEFAULT_VERSION",
    "ELLIPSIS",
    "FEW_LEFT",
    "FLASH_ATTN",
    "HEART_FOLD",
    "IGNORE_INDEX",
    "LATIN_GLYPH_AREA",
    "MAX_NEW_TOKENS",
    "MERGED_VERSIONS",
    "PROMPT",
    "READER_VERSIONS",
    "SHAPE_FOLD",
    "SUB_PROMPT",
    "V6",
    "V7",
    "V8",
    "V8_PREVIEW",
    "V18_PREVIEW",
    "V18_V1",
    "V18_V1_1",
    "V18_V1_2",
    "OcrReader",
    "OcrReaderWeightsMissing",
    "crop_box",
    "fold_drawn_lines",
    "guard",
    "is_latin",
    "length_cap",
    "normalize_read",
    "pad_box",
    "resolve_attn",
    "strip_rt",
    "tight_pad_box",
    "token_confidence",
]
