"""Pages to crops: the AnimeText detector's whole balloons, read by the manga reader.

Not the OCR stage's sidecar: that one is read off the resized tree with nested boxes kept, and
holds neither furigana nor secondary text.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from anime_tools._progress import ProgressBar, phase
from anime_tools.translate.pages import Crop, Page, aside, page_order

FAST_PAGES = 40
"""Pages from which :class:`~anime_tools.ocr.FastReader` pays for its compile (about a thousand
crops, a page's main and secondary reads both counted)."""
CHUNK = 64
"""Pages decoded and read together; their pixels are in RAM until they are read."""


def to_crop(box: Sequence[int], main, sub, min_score: float) -> Crop | None:
    """One box's two reads, each ``(text, confidence)`` or ``None``, as a crop. A box with
    nothing but secondary text has that as its main text."""
    from anime_tools.ocr.reader import strip_rt

    main, sub = (r if r and r[1] >= min_score else None for r in (main, sub))
    if main is None:
        main, sub = sub, None
    if main is None:
        return None
    crop = Crop(
        box=tuple(int(v) for v in box), ja=strip_rt(main[0]), score=round(main[1], 3)
    )
    if "<rt>" in main[0]:
        crop.ruby = main[0]
    if sub and (text := aside(strip_rt(sub[0]), main[0])):
        crop.sub, crop.sub_score = text, round(sub[1], 3)
    return crop


def read_pages(
    paths: Sequence[Path], *, device: str, sub: bool = True, min_score: float = 0.5
) -> list[Page]:
    """Every page with its crops in manga order. A file that does not decode is named and left
    out."""
    from anime_tools.ocr import FastReader, OcrReader, load_ocr

    print(f"Loading the detector and the reader ({device})...", flush=True)
    with phase("load ocr"):
        detector = load_ocr(device=device, det_nest="outer")
        fast = str(device).startswith("cuda") and len(paths) >= FAST_PAGES
        reader = (FastReader if fast else OcrReader).load(device=device, ruby=True)

    pages: list[Page] = []
    bar = ProgressBar(len(paths))
    for start in range(0, len(paths), CHUNK):
        chunk = paths[start : start + CHUNK]
        found, images = [], []
        for path, (lines, bgr) in zip(
            chunk, detector.read_iter(chunk, with_pixels=True), strict=True
        ):
            if bgr is None:
                print(f"cannot decode {path}", flush=True)
                continue
            found.append(Page(path=path, w=bgr.shape[1], h=bgr.shape[0]))
            images.append((bgr, [x.box for x in lines]))
        mains = reader.read_pages_scored(images)
        subs = (
            reader.read_pages_scored(images, sub=True)
            if sub
            else [[None] * len(m) for m in mains]
        )
        for page, (_, boxes), main, aside_ in zip(
            found, images, mains, subs, strict=True
        ):
            crops = (
                to_crop(b, m, s, min_score)
                for b, m, s in zip(boxes, main, aside_, strict=True)
            )
            page.crops = page_order((c for c in crops if c), page.h)
        pages += found
        bar.tick("pages read", n=len(chunk))
    return pages


__all__ = ["CHUNK", "FAST_PAGES", "read_pages", "to_crop"]
