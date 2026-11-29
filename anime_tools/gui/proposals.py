"""A stage report read as per-image caption proposals — and put back again.

Keys a report's rows by *dataset rel* (what the sidebar selects) so the caption
panel can show a proposal beside the caption it would replace. :func:`undo` is the
same reading in reverse, guarded on the file still holding what the run put there.

:data:`SHAPES` is :data:`anime_tools.contract.REPLAY_SHAPES`, the objects the
stage runners replay through; the contract leaf keeps torch out of the server
process. The class, the report reader and the drift ladder come from
:mod:`anime_tools.stages.replay`.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

from anime_tools.contract import REPLAY_SHAPES, ReplaySpec
from anime_tools.gui import dataset as D
from anime_tools.stages.replay import (
    StaleReportError,
    load_report,
    report_rows,
    undo_one,
)

# Statuses a replayed row carries (``stages.replay.ReplayRow``); both mean
# "this row is a real proposal".
_REPLAY_OK = ("written", "would-write")


SHAPES = REPLAY_SHAPES
"""GUI stage id → the report shape its CLI declares (``anime_tools.contract``)."""

CAPTION_KIND: dict[str, str] = {"src": "master", "dst": "revised"}
"""Which of the two editable captions a stage's ``target_root`` names."""

# ``undo_one``'s statuses, renamed for the undo side. ``written`` and
# ``removed`` are the two that are not a skip.
_UNDO_STATUS = {
    "already-applied": "already-undone",
    "missing-caption": "missing",
    "drifted": "drifted",
    "no-proposal": "nothing-to-restore",
}


class ProposalError(ValueError):
    """The report cannot be read as proposals — the server turns this into a 400."""


@dataclass(frozen=True)
class Proposal:
    """One image's pending change, as the caption panel shows it."""

    rel: str
    image: str
    kind: str
    path: str
    before: str
    after: str
    status: str

    def to_dict(self) -> dict[str, Any]:
        return {
            **vars(self),
            # Parsed here, never in the browser: splitting on commas would
            # disagree with the grammar about every position clause.
            "before_parsed": D.parsed_caption(self.before) if self.before else None,
            "after_parsed": D.parsed_caption(self.after) if self.after else None,
        }


def load(path: Path) -> dict[str, Any]:
    """The stage's own reader, with its refusal re-typed for the HTTP layer."""
    try:
        return load_report(path)
    except StaleReportError as exc:
        raise ProposalError(str(exc)) from exc


def _rows(report: Mapping[str, Any], shape: ReplaySpec) -> list[Mapping[str, Any]]:
    try:
        return report_rows(report, shape)
    except StaleReportError as exc:
        raise ProposalError(str(exc)) from exc


def _texts(row: Mapping[str, Any], shape: ReplaySpec) -> tuple[str, str]:
    """``(before, after)``, from either report dialect: a stage's own report names
    them per its ``ReplaySpec``, a replay's always says ``before``/``after``."""
    before, after = row.get(shape.before_field), row.get(shape.after_field)
    if before is None and after is None:
        before, after = row.get("before"), row.get("after")
    return str(before or "").strip(), str(after or "").strip()


def _records_baseline(row: Mapping[str, Any], shape: ReplaySpec) -> bool:
    """Does the row say what the write target held, even to say "nothing"?

    An empty before-text is what tells :func:`~anime_tools.stages.replay.undo_one`
    the run *created* the caption, so an undo deletes it. A report written before
    its stage recorded ``target_before`` has no such key, and reading its absence
    as an empty one would delete a caption that had a text before the run. Hence
    presence, not truthiness.
    """
    return shape.before_field in row or "before" in row


def _proposes(row: Mapping[str, Any], shape: ReplaySpec) -> bool:
    status = row.get("status")
    if status is None:
        return True
    if status in _REPLAY_OK:
        return True
    return shape.ok_status is None or status == shape.ok_status


def _walk(
    report: Mapping[str, Any], shape: ReplaySpec
) -> Iterator[tuple[Mapping[str, Any], str, str]]:
    """Every row that carries a real change, with its texts."""
    for row in _rows(report, shape):
        before, after = _texts(row, shape)
        if not after or after == before or not _proposes(row, shape):
            continue
        yield row, before, after


def read(report_path: Path, roots: D.Roots, stage: str) -> dict[str, Proposal]:
    """The proposals in ``report_path``, keyed by dataset rel. Cached on
    (path, mtime), since the panel asks one image at a time as the selection
    moves."""
    shape = SHAPES.get(stage)
    if shape is None:
        raise ProposalError(f"{stage} does not propose captions")
    if not report_path.is_file():
        raise ProposalError(f"report not found: {report_path}")
    return _cached(str(report_path), report_path.stat().st_mtime, roots, stage)


@lru_cache(maxsize=8)
def _cached(path: str, mtime: float, roots: D.Roots, stage: str) -> dict[str, Proposal]:
    # `mtime` is unused on purpose: it is part of the cache key, so a re-run's
    # report misses the cache instead of serving the previous run's proposals.
    shape = SHAPES[stage]
    root = roots.src if shape.target_root == "src" else roots.dst
    out: dict[str, Proposal] = {}
    for row, before, after in _walk(load(Path(path)), shape):
        image = str(row.get("image") or "")
        rel = D.rel_for_image(roots, image)
        if rel is None:
            continue
        caption_path = str(row.get("caption_path") or "")
        out[rel] = Proposal(
            rel=rel,
            image=image,
            kind=CAPTION_KIND[shape.target_root],
            path=D.rel_to_home(root / caption_path) if caption_path else "",
            before=before,
            after=after,
            status=str(row.get("status") or "proposed"),
        )
    return out


EXPORT_STAGE = "export"
"""The one stage whose report is not a caption diff: its rows are file copies, read
back by :mod:`anime_tools.stages.export_workspace`. It shares the undo route, so
:func:`undo` branches on it at the top."""


def _undo_export(report_path: Path, roots: D.Roots) -> dict[str, Any]:
    """Unpublish an export: delete what it created, put back what it overwrote."""
    from anime_tools.stages.export_workspace import revert_export, rows_from_report

    rows, stats = revert_export(rows_from_report(load(report_path)), apply=True)
    # An export row's rel is relative to the *resized* tree, so it goes back
    # through the same sibling lookup a report's ``image`` does.
    touched = [
        D.rel_for_image(roots, r.rel)
        for r in rows
        if r.status in ("removed", "restored") and r.kind != "index"
    ]
    return {
        "stage": EXPORT_STAGE,
        "report": D.rel_to_home(report_path),
        "restored": stats.restored,
        "removed": stats.removed,
        "skipped": dict(stats.skipped.most_common()),
        "written": [r for r in touched if r],
    }


def undo(report_path: Path, roots: D.Roots, stage: str) -> dict[str, Any]:
    """Put back what the ``--apply`` run in ``report_path`` wrote.

    Only rows the file still agrees with are touched: a caption edited since the
    apply reads as ``drifted`` and is left alone. A row whose before-text is
    empty is one the run *created* a revised caption for — an image that had
    only a master — and taking that back deletes the file rather than filling it
    with the master's own text, leaving the ladder as the run found it. Returns
    the images restored and removed — what the caller reloads — plus a count per
    skip reason.
    """
    if stage == EXPORT_STAGE:
        return _undo_export(report_path, roots)
    shape = SHAPES.get(stage)
    if shape is None:
        raise ProposalError(f"{stage} writes no captions to undo")
    root = roots.src if shape.target_root == "src" else roots.dst
    report = load(report_path)
    restored: list[str] = []
    removed: list[str] = []
    skipped: Counter[str] = Counter()

    for row, before, after in _walk(report, shape):
        if str(row.get("status") or "").startswith("skip:"):
            skipped["not-written"] += 1
            continue
        caption_path = str(row.get("caption_path") or "")
        if not caption_path:
            skipped["no-caption-path"] += 1
            continue
        try:
            target = D.reachable(root / caption_path)
        except D.DatasetError:
            skipped["outside-dataset"] += 1
            continue
        image = str(row.get("image") or "")
        if not before and not _records_baseline(row, shape):
            skipped["no-baseline"] += 1
            continue
        # Restore, or — for the caption this run created — delete. Both ride the
        # stage's own drift ladder and drop the variants sidecar, which wins over
        # the caption at encode time and would be stale against either outcome.
        # A restored text is filed under ``undo`` in history.
        status = undo_one(
            target,
            after,
            before,
            apply=True,
            newline=shape.newline,
            drop_variants=shape.drop_variants,
            history_by="undo" if shape.history_by else None,
        )
        if status == "written":
            restored.append(image)
        elif status == "removed":
            removed.append(image)
        else:
            skipped[_UNDO_STATUS.get(status, status)] += 1

    images = [*restored, *removed]
    return {
        "stage": stage,
        "report": D.rel_to_home(report_path),
        "restored": len(restored),
        "removed": len(removed),
        "skipped": dict(skipped.most_common()),
        # The rels the sidebar should re-stat, like a job's ``written`` list.
        "written": [r for r in (D.rel_for_image(roots, i) for i in images) if r],
    }
