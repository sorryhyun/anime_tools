"""Browsing and editing the dataset: the sidebar's rows, one item's detail, the
caption write, the exclusion toggle, the tag panel, thumbnails and file reads.

The roots every route here reads come from one settings snapshot
(:class:`~anime_tools.gui._context.RunContext`), with the per-request
``src`` / ``dst`` / ``masks`` overrides folded in — or, with ``space=temp``, the
drop area the sidebar's temp mode shows, which the ``/api/temp`` routes fill and
clear. ``D.DatasetError`` is left to
the app-wide 400 handler except where a route owes a 404 instead, which it says
at the call that produces it.
"""

from __future__ import annotations

import mimetypes
from pathlib import Path
from typing import Annotated, Any

from fastapi import APIRouter, Body, HTTPException, Request
from fastapi.responses import FileResponse, Response

from anime_tools.gui import dataset as D
from anime_tools.gui import tags as T
from anime_tools.gui._context import (
    NO_CACHE,
    RunContext,
    failing_as,
    found,
    mask_root,
    report_root,
    roots_for,
)
from anime_tools.gui.settings import edit_settings, load_settings

router = APIRouter()


def _context(body: dict[str, Any]) -> RunContext:
    """The context a POST/PUT body names: its ``space`` and the root spellings it
    may carry, blanks included (they fall back to the saved roots)."""
    return RunContext.load(
        space=str(body.get("space") or ""),
        **{k: str(body.get(k) or "") for k in D.DEFAULT_ROOTS},
    )


def _roots_payload(roots: D.Roots) -> dict[str, Any]:
    """The roots as the Settings dialog reads them, plus what a blank
    ``report_root`` / ``mask_root`` resolves to — its placeholders."""
    return {
        "roots": roots.as_dict(),
        "defaults": D.DEFAULT_ROOTS,
        "report_root": report_root({}, roots),
        "mask_root": mask_root({}, roots),
    }


@router.get("/api/dataset/roots")
def dataset_roots() -> dict[str, Any]:
    return _roots_payload(roots_for(load_settings()))


@router.put("/api/dataset/roots")
async def put_dataset_roots(request: Request) -> dict[str, Any]:
    body = await request.json()
    picked = {k: str(body.get(k) or "").strip() for k in D.DEFAULT_ROOTS}
    roots = D.resolve_roots(picked, trusted=True)
    # The only ``trusted`` resolve: saving Settings is what defines the trees
    # the panel may read (``dataset_bases``).
    with failing_as("cannot create root"):
        created = D.ensure_roots(roots)
    with edit_settings() as data:
        data[D.SETTINGS_KEY] = picked
    return {**_roots_payload(roots), "created": created}


@router.get("/api/dataset")
def dataset_list(
    src: str = "",
    dst: str = "",
    masks: str = "",
    pattern: str = "",
    q: str = "",
    limit: int = D.MAX_ITEMS,
    space: str = "",
) -> dict[str, Any]:
    return D.list_items(
        RunContext.load(space=space, src=src, dst=dst, masks=masks).roots,
        pattern=pattern or None,
        query=q,
        limit=limit,
    )


@router.get("/api/dataset/groups")
def dataset_groups(space: str = "") -> dict[str, Any]:
    """The near-twin components the **Groups** stage wrote, rels only.

    The client joins them onto the ``/api/dataset`` rows it already has, so one
    filter and one truncation serve both sidebar orderings. The path is derived
    like a stage's report, so it follows Settings.
    """
    return D.load_groups(RunContext.load(space=space).report_root)


@router.get("/api/dataset/analysis")
def dataset_analysis(rel: str, space: str = "") -> dict[str, Any]:
    """The caption panel's analysis badge: what the position stage (and its
    multiview audit phase) last recorded about this image, masks included.
    Derived like the groups manifest, so it follows Settings."""
    return D.load_analysis(RunContext.load(space=space).report_root, rel)


@router.post("/api/dataset/items")
async def dataset_items(request: Request) -> dict[str, Any]:
    """Refresh named sidebar rows: re-stat what a job wrote rather than
    re-walking the source root."""
    body = await request.json()
    rels = [str(r) for r in (body.get("rels") or [])][: D.MAX_ITEMS]
    return {"items": D.item_rows(_context(body).roots, rels)}


@router.get("/api/dataset/item")
def dataset_item(
    rel: str, src: str = "", dst: str = "", masks: str = "", space: str = ""
) -> dict[str, Any]:
    ctx = RunContext.load(space=space, src=src, dst=dst, masks=masks)
    try:
        return D.item_detail(ctx.roots, rel)
    except D.DatasetError as e:
        # 404, not the app-wide 400: the roots resolved, this image is
        # simply not in the dataset.
        raise HTTPException(404, str(e)) from e


@router.put("/api/dataset/item")
async def put_dataset_item(request: Request) -> dict[str, Any]:
    body = await request.json()
    ctx = _context(body)
    with failing_as("write failed"):
        return D.write_caption(
            ctx.roots,
            str(body.get("rel") or ""),
            str(body.get("kind") or ""),
            body.get("text") or "",
        )


@router.post("/api/dataset/exclude")
async def dataset_exclude(request: Request) -> dict[str, Any]:
    """Take one image out of the pipeline, or put it back.

    An instant action, not a job: it moves the image's files between
    ``workspace/`` and ``workspace/_excluded/`` and answers with the row as
    it now is. There is nothing to run and nothing to undo from a report —
    the inverse gesture is the same route with ``excluded: false``.
    """
    body = await request.json()
    ctx = _context(body)
    return D.set_excluded(
        ctx.roots,
        str(body.get("rel") or ""),
        excluded=bool(body.get("excluded")),
        note=str(body.get("note") or ""),
    )


@router.get("/api/temp")
def temp_summary() -> dict[str, Any]:
    """How many images the drop area holds — whether the sidebar draws its
    temp mode at all."""
    return D.temp_summary()


@router.put("/api/temp/file")
async def put_temp_file(
    request: Request, rel: str, unique: bool = False
) -> dict[str, Any]:
    """One dropped file, as the raw request body, at ``rel`` under the drop
    area's source tree — or, with ``unique``, at the first ``{stem}_N`` the
    folder does not hold yet. One file per request rather than a multipart form:
    the browser sends a drop file by file anyway, and a body needs no parser."""
    data = await request.body()
    with failing_as("write failed"):
        return D.save_temp_file(rel, data, unique=unique)


@router.delete("/api/temp/file")
def delete_temp_file(request: Request, rel: str) -> dict[str, Any]:
    """Delete one dropped image and every file the drop area made of it — the
    sidebar's Delete key. Refused while a run is over the drop area, like the
    clear below."""
    _refuse_during_temp_job(request)
    with failing_as(f"cannot delete {rel}"):
        return D.delete_temp_image(rel, RunContext.load(space=D.TEMP_SPACE).report_root)


def _refuse_during_temp_job(request: Request) -> None:
    running = request.app.state.jobs.running
    if running is not None and running.space == D.TEMP_SPACE:
        raise HTTPException(409, f"job {running.id} is running over the temp area")


@router.delete("/api/temp")
def clear_temp(request: Request) -> dict[str, Any]:
    """Empty the drop area. Refused while a run is over it, which would find
    its trees gone from under it."""
    _refuse_during_temp_job(request)
    with failing_as("cannot clear the temp area"):
        return D.clear_temp()


@router.post("/api/temp/promote")
def promote_temp(request: Request) -> dict[str, Any]:
    """Move the drop area's images into the dataset — what Export's button does
    while the sidebar is on the temp area. Refused while any job runs: one over
    the drop area would lose its trees, one over the dataset would meet images
    that were not there when it listed them."""
    running = request.app.state.jobs.running
    if running is not None:
        raise HTTPException(409, f"job {running.id} is running")
    with failing_as("cannot move the temp area into the dataset"):
        return D.promote_temp(RunContext.load().roots)


@router.post("/api/dataset/parse")
async def dataset_parse(request: Request) -> dict[str, Any]:
    """Parse an *unsaved* caption for the editor's live clause preview.

    The browser must never hand-split a caption on commas, so it asks the one
    grammar implementation (``position_clauses``) instead.
    """
    body = await request.json()
    return D.parsed_caption(str(body.get("text") or ""))


@router.get("/api/tags/describe")
def describe_tag(tag: str) -> dict[str, Any]:
    """What one Danbooru tag means — the caption panel's click-a-tag panel.

    Answers even when the KB is not downloaded (``installed: false``), so
    the panel can point at Settings > Models instead of erroring.
    """
    tag = tag.strip()
    if not tag:
        raise HTTPException(400, "tag is required")
    return T.describe(tag)


@router.post("/api/tags/groups")
def drop_groups_of(body: Annotated[dict[str, Any], Body()]) -> dict[str, Any]:
    """Which drop group each of a caption's tags falls under — the caption
    editor's group view, asked only while that view is on.

    A plain ``def``, like the describe route: the first call loads the KB, and
    FastAPI runs it in the threadpool rather than on the loop a job streams on.
    """
    tags = body.get("tags")
    if not isinstance(tags, list):
        raise HTTPException(400, "tags must be a list")
    return T.groups(s for t in tags if (s := str(t).strip()))


@router.get("/api/thumb")
def thumb(path: str, size: int = 192) -> Response:
    try:
        data = D.thumbnail(path, size)
    except D.DatasetError as e:
        raise HTTPException(404, str(e)) from e
    except Exception as e:  # unreadable / corrupt image
        raise HTTPException(415, f"cannot thumbnail: {e}") from e
    return Response(
        data,
        media_type="image/webp",
        headers={"cache-control": "max-age=3600"},
    )


@router.get("/api/files")
def files(path: str) -> FileResponse:
    # reachable collapses ".." before the containment test — resolve_path +
    # is_relative_to alone is purely textual and lets traversal through.
    p = found(path, Path.is_file)
    mime = mimetypes.guess_type(p.name)[0] or "application/octet-stream"
    return FileResponse(p, media_type=mime, headers=NO_CACHE)
