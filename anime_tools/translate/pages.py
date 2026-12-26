"""A work's pages and their crops: which files, in which order, and ``crops.json``. Torch-free."""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

from anime_tools._json import read_json, write_json
from anime_tools._walk import glob_images_pathlib

CROPS_NAME = "crops.json"
_NOT_GLYPH = re.compile(r"[\W_]")


@dataclass
class Crop:
    """One text box. ``box`` is in the page's own pixels; ``ruby`` is the read with its ``<rt>``
    furigana, where it has any; ``sub`` is the box's secondary text (an aside at the balloon's
    edge). ``ko`` / ``sub_ko`` are their translations."""

    box: tuple[int, int, int, int]
    ja: str
    score: float = 0.0
    ruby: str = ""
    sub: str = ""
    sub_score: float = 0.0
    ko: str = ""
    sub_ko: str = ""

    def to_dict(self) -> dict[str, Any]:
        """The fields that hold something, ``box``, ``ja``, ``score`` and ``ko`` always."""
        always = {"box", "ja", "score", "ko"}
        out = {f.name: getattr(self, f.name) for f in fields(self)}
        out["box"] = list(self.box)
        return {k: v for k, v in out.items() if v or k in always}


@dataclass
class Page:
    path: Path
    w: int
    h: int
    crops: list[Crop] = field(default_factory=list)


def natural_key(path: Path) -> list[tuple[int, int | str]]:
    """``2.png`` before ``10.png``."""
    return [
        (0, int(x)) if x.isdecimal() else (1, x)
        for x in re.split(r"(\d+)", path.as_posix())
        if x
    ]


def find_pages(folder: Path, skip: Iterable[Path] = ()) -> list[Path]:
    """The images under ``folder`` in natural order, less those under a ``skip`` directory that
    is itself inside ``folder`` (the workspace of a folder that is a curation home)."""
    drop = [s for s in skip if s != folder and s.is_relative_to(folder)]
    found = (
        p
        for p in glob_images_pathlib(folder, recursive=True)
        if not any(p.is_relative_to(s) for s in drop)
    )
    return sorted(found, key=lambda p: natural_key(p.relative_to(folder)))


def work_name(folder: Path) -> str:
    """What the output folder is called: ``…/2404938/ja`` is work ``2404938_ja``."""
    name = folder.name
    return name if len(name) > 2 else f"{folder.parent.name}_{name}".strip("_")


def page_order(crops: Iterable[Crop], height: int) -> list[Crop]:
    """Manga order, roughly: bands of a sixth of the page from the top, right to left. The
    translator's training pages were in this order, so it is not
    :func:`anime_tools.ocr.reading_order`."""
    return sorted(crops, key=lambda c: (int(6 * c.box[1] / height), -c.box[2]))


def aside(sub: str, main: str) -> str:
    """The lines of a crop's secondary text that its main text does not hold: the reader's second
    prompt also gives lines of the main again, and furigana. ``main`` with its ``<rt>`` markup."""
    from anime_tools.ocr.reader import strip_rt

    readings = "".join(re.findall("<rt>(.*?)</rt>", main))
    held = [_NOT_GLYPH.sub("", x) for x in (strip_rt(main), readings)]
    out = []
    for line in sub.split("\n"):
        glyphs = _NOT_GLYPH.sub("", line)
        if glyphs and not any(glyphs in h for h in held):
            out.append(line)
    return "\n".join(out)


def save_pages(path: Path, pages: Iterable[Page]) -> None:
    rows = [
        {
            "path": str(p.path),
            "w": p.w,
            "h": p.h,
            "crops": [c.to_dict() for c in p.crops],
        }
        for p in pages
    ]
    write_json(path, rows, indent=1)


def load_pages(path: Path) -> list[Page]:
    known = {f.name for f in fields(Crop)}
    return [
        Page(
            path=Path(p["path"]),
            w=p["w"],
            h=p["h"],
            crops=[
                Crop(
                    **{k: v for k, v in c.items() if k in known}
                    | {"box": tuple(c["box"])}
                )
                for c in p["crops"]
            ],
        )
        for p in read_json(path)
    ]
