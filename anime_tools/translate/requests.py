"""The translator's request object: every flag of ``python -m anime_tools.translate``. Torch-free."""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

from anime_tools import workspace as WS
from anime_tools._device import DEVICE_HELP
from anime_tools._request import Request, arg


class TranslatorUnavailable(RuntimeError):
    """This machine or this install cannot run the translator."""


@dataclass(frozen=True, kw_only=True)
class TranslateRequest(Request):
    """Read a folder of Japanese manga pages and translate them to Korean.

    Writes index.html (the pages with the Korean over the balloons), img/, crops.json and
    terms.tsv, the work's glossary, to one folder a work. The pages themselves are only read.
    After editing terms.tsv, run again with --again.
    """

    FLAG_SEP: ClassVar[str] = "_"

    folder: str = arg(
        positional=True, nargs=1, read=lambda v: v[0], help="The folder of pages"
    )
    out: str = arg(
        "", help=f"Output folder (default: {WS.TRANSLATE}/<the folder's name>)"
    )
    series: str = arg(
        "",
        help="The work's series, for a new terms.tsv: 鬼滅の刃 (default: read off the "
        "names in the text)",
    )
    again: bool = arg(
        False, help="Translate the text crops.json already holds, without reading again"
    )
    html_only: bool = arg(False, help="Only write index.html again, from crops.json")
    page: bool = arg(
        True, off="--no_page", help="Translate each balloon without its page"
    )
    sub: bool = arg(
        True,
        off="--no_sub",
        help="Leave out secondary text (asides at a balloon's edge)",
    )
    terms: bool = arg(True, off="--no_terms", help="Neither write nor use terms.tsv")
    min_score: float = arg(0.5, help="The reader's confidence a text needs")
    limit: int = arg(0, help="Read the first N pages only (0: all)")
    slots: int = arg(128, help="Texts translated at once; lower it to use less VRAM")
    kv_share: float = arg(
        0.6, help="Share of the VRAM left after loading that the KV cache may take"
    )
    model_dir: str = arg(
        "", help="Another int8 translator folder (default: the downloaded one)"
    )
    device: str | None = arg(None, help=DEVICE_HELP)

    def __post_init__(self) -> None:
        if self.again and self.html_only:
            raise ValueError("--again and --html_only exclude each other")
        if self.limit < 0:
            raise ValueError(f"--limit {self.limit}: expected 0 or more")
        if self.slots < 1:
            raise ValueError(f"--slots {self.slots}: expected 1 or more")
        if not 0 < self.kv_share <= 1:
            raise ValueError(f"--kv_share {self.kv_share}: expected over 0, at most 1")
        if not 0 <= self.min_score <= 1:
            raise ValueError(f"--min_score {self.min_score}: expected 0 to 1")


__all__ = ["TranslateRequest", "TranslatorUnavailable"]
