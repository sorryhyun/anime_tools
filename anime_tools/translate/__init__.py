"""Japanese manga pages to Korean: a folder of pages in, a page to look at out.

    from anime_tools.translate import TranslateRequest, run_translate

    run_translate(TranslateRequest(folder="work/2513832"))

Not a stage: it reads a folder of original pages rather than ``workspace/resized/``, writes no
caption, and its unit is a work (a glossary, a page as background) rather than an image. The
steps, one module each:

* :mod:`~anime_tools.translate.read` boxes whole balloons and reads them (:mod:`anime_tools.ocr`);
* :mod:`~anime_tools.translate.glossary` keeps a work's names in ``terms.tsv``;
* :mod:`~anime_tools.translate.hy_mt3` translates each balloon with its page as background;
* :mod:`~anime_tools.translate.html` writes the page to look at.

:mod:`~anime_tools.translate.run` puts them together, and ``python -m anime_tools.translate`` is
its shell. Importing this package loads neither torch nor numpy.
"""

from anime_tools.translate.pages import Crop, Page, load_pages, save_pages
from anime_tools.translate.prompt import Ask, prompt
from anime_tools.translate.requests import TranslateRequest

__all__ = [
    "Ask",
    "Crop",
    "Page",
    "TranslateRequest",
    "Translator",
    "load_pages",
    "prompt",
    "run_translate",
    "save_pages",
]

_LAZY = {"Translator": "hy_mt3", "run_translate": "run"}


def __getattr__(name: str):
    module = _LAZY.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    import importlib

    return getattr(importlib.import_module(f"{__name__}.{module}"), name)
