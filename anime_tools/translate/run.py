"""The whole of it: read, glossary, translate, write (:func:`run_translate`)."""

from __future__ import annotations

import gc
from pathlib import Path

from anime_tools import workspace as WS
from anime_tools._device import resolve_device
from anime_tools._env import resolve_path, workspace_dir
from anime_tools._progress import phase, progress_line
from anime_tools.translate import glossary
from anime_tools.translate.html import write_html
from anime_tools.translate.pages import (
    CROPS_NAME,
    Page,
    find_pages,
    load_pages,
    save_pages,
    work_name,
)
from anime_tools.translate.prompt import Ask
from anime_tools.translate.requests import TranslateRequest


def _free_vram() -> None:
    import torch

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _read(req: TranslateRequest, folder: Path, out: Path, device: str) -> list[Page]:
    if not folder.is_dir():
        raise FileNotFoundError(f"no such folder: {folder}")
    paths = find_pages(folder, skip=(out, workspace_dir()))
    if req.limit:
        paths = paths[: req.limit]
    if not paths:
        raise FileNotFoundError(f"no images under {folder}")
    from anime_tools.translate.read import read_pages

    pages = read_pages(paths, device=device, sub=req.sub, min_score=req.min_score)
    _free_vram()  # the detector and the reader leave the card before the translator
    return pages


def draft_terms(path: Path, pages: list[Page], series: str, translator) -> None:
    """Write a new ``terms.tsv`` for the work."""
    crops = [c for p in pages for c in p.crops]
    text = "\n".join(glossary.flat(t) for c in crops for t in (c.ja, c.sub) if t)
    rows = glossary.names()
    named = (
        glossary.series_named(series, rows)
        if series
        else glossary.series_of(text, rows)
    )
    table = glossary.of_series(text, rows, named)
    words = glossary.words(text, table)
    korean = translator.translate([Ask(w) for w in words])
    glossary.draft(
        path,
        text,
        table,
        zip(words, korean, strict=True),
        glossary.rubies(c.ruby for c in crops),
    )
    print(
        f"{path}: {', '.join(named) or 'no series found (--series)'}; {len(table)} names, "
        f"{len(words)} words to look at",
        flush=True,
    )


def translate_pages(
    pages: list[Page], translator, terms: dict[str, str], *, page: bool = True
) -> None:
    """Fill in ``ko`` and ``sub_ko``. The background is the page's main texts alone, and a prompt
    carries the glossary entries that it holds."""
    todo = []
    for p in pages:
        around = tuple(c.ja for c in p.crops) if page else ()
        for c in p.crops:
            for src, dst in ((c.ja, "ko"), (c.sub, "sub_ko")):
                if src:
                    seen = "\n".join(glossary.flat(t) for t in (*around, src))
                    entries = tuple(glossary.found(seen, terms))
                    todo.append((c, dst, Ask(src, around, entries)))
                else:
                    setattr(c, dst, "")

    def progress(done: int, total: int) -> None:
        progress_line(done, total, "texts translated", every=50)

    korean = translator.translate([ask for *_, ask in todo], progress=progress)
    for (crop, dst, _), ko in zip(todo, korean, strict=True):
        setattr(crop, dst, ko)


def run_translate(req: TranslateRequest) -> Path:
    """Run ``req`` and return the ``index.html`` it wrote."""
    folder = resolve_path(req.folder).resolve()
    out = (
        resolve_path(req.out)
        if req.out
        else resolve_path(WS.TRANSLATE) / work_name(folder)
    ).resolve()
    if out == folder:
        raise ValueError(f"--out is the folder of pages itself: {out}")
    crops_file, terms_file = out / CROPS_NAME, out / glossary.TERMS_NAME
    if (req.again or req.html_only) and not crops_file.is_file():
        raise FileNotFoundError(f"no {crops_file}: run without --again / --html_only")
    if req.html_only:
        return _finish(out, load_pages(crops_file))

    from anime_tools.translate.hy_mt3 import Translator, check_available

    device = resolve_device(req.device)
    check_available(device)
    if req.again:
        pages = load_pages(crops_file)
    else:
        pages = _read(req, folder, out, device)
        out.mkdir(parents=True, exist_ok=True)
        save_pages(crops_file, pages)  # --again goes on from here
    crops = [c for p in pages for c in p.crops]
    subs = sum(bool(c.sub) for c in crops)
    print(
        f"{len(pages)} pages, {len(crops)} crops, {subs} with secondary text",
        flush=True,
    )
    if crops:
        print(f"Loading the translator ({device})...", flush=True)
        with phase("load translator"):
            translator = Translator.load(
                device=device,
                model_dir=resolve_path(req.model_dir) if req.model_dir else None,
                slots=req.slots,
                kv_share=req.kv_share,
            )
        terms: dict[str, str] = {}
        if req.terms:
            # a part of the work would draft a part of its glossary
            if not terms_file.exists() and not req.limit:
                draft_terms(terms_file, pages, req.series, translator)
            if terms_file.exists():
                terms = glossary.load(terms_file)
        print(f"{len(terms)} glossary entries in use", flush=True)
        translate_pages(pages, translator, terms, page=req.page)
        del translator
        _free_vram()
        save_pages(crops_file, pages)
    return _finish(out, pages)


def _finish(out: Path, pages: list[Page]) -> Path:
    index = write_html(out, out.name, pages)
    print(f"-> {index}", flush=True)
    return index


__all__ = ["draft_terms", "run_translate", "translate_pages"]
