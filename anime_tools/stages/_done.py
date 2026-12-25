"""What the two slow stages have already done, per image, so ``--skip_done`` can
leave it alone.

One JSON-lines file per stage beside what the stage writes: position's in the
resized tree (``--dst``), OCR's in ``--ocr_dir``. A line is appended as each image
of an ``--apply`` run finishes and the last one for an image counts, so a run that
dies has recorded exactly what it finished. Every such run records, with
``--skip_done`` or without.

An image is done while three things hold:

- its pixels are the same (SHA-1; the file is hashed again only when its size or
  mtime moved);
- the stage's settings are, model versions included (:func:`stage_settings`);
- for position, its caption is the one the stage left, text clauses aside — the
  OCR combine rewrites those. Correct and Tag groups pass their own rewrites on
  through :meth:`DoneRecord.follow`, so only somebody else's counts as a change.

:func:`images_left` answers the same question from outside, without a model.
Torch-free.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Mapping
from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING, Any

from anime_tools._env import resolve_path
from anime_tools.captions.caption_layout import is_candidate
from anime_tools.captions.ocr_sidecar import ocr_sidecar_path
from anime_tools.captions.position_clauses import (
    compose_caption,
    flatten_caption,
    parse_caption,
)

if TYPE_CHECKING:
    from anime_tools.stages.requests import OcrRequest, PositionRequest

__all__ = [
    "DONE",
    "DoneRecord",
    "caption_key",
    "follow_rows",
    "images_left",
    "ocr_done",
    "position_start",
    "stage_settings",
]

DONE = "done"
"""The skip reason of an image ``--skip_done`` leaves alone."""

NOT_SETTINGS = frozenset(
    {
        "src",
        "dst",
        "master",
        "ocr_dir",
        "path_pattern",
        "report_dir",
        "from_report",
        "flatten",
        "apply",
        "skip_done",
        "device",
        "vl_batch_size",
        "crops",
        "qwen3",
        "max_tokens",
    }
)
"""Request fields that do not decide what a stage says about an image. A field not
named here counts, so a new knob redoes nothing until it is moved off the value the
record has for it, and nothing forgets to list it."""


def _sha1(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


def caption_key(caption: str) -> str:
    """A caption's identity to the position stage: everything but its text
    clauses."""
    parsed = parse_caption(caption)
    return _sha1(compose_caption(parsed.flat_tags, parsed.position_clauses))


def stage_settings(req: PositionRequest | OcrRequest) -> dict[str, Any]:
    """What besides the image and its caption decides the result: the request's
    knobs and, for position, the models and the clause policy behind it.

    The OCR reader's version is one of its knobs. A model that is not installed is
    left out, and a key only one side has never counts as a difference.
    """
    from anime_tools.stages.requests import PositionRequest

    values = {k: v for k, v in asdict(req).items() if k not in NOT_SETTINGS}
    if isinstance(req, PositionRequest):
        values |= _position_models(req)
    return json.loads(json.dumps(values))


def _position_models(req: PositionRequest) -> dict[str, str]:
    import yaml

    from anime_tools.captions.clause_vocabulary import clause_groups_config_path
    from anime_tools.contract import DBV4_OPTIONAL_FILES, DBV4_REQUIRED_FILES
    from anime_tools.downloads import DEFAULT_TAGGER_DIR

    policy = yaml.safe_load(clause_groups_config_path().read_text(encoding="utf-8"))
    out = {"clause_policy": _sha1(json.dumps(policy, sort_keys=True))}

    # The checkpoint's own files are small; the backbone they name is not.
    tagger = resolve_path(req.tagger_dir or DEFAULT_TAGGER_DIR)
    files = [tagger / n for n in (*DBV4_REQUIRED_FILES, *DBV4_OPTIONAL_FILES)]
    held = [p for p in files if p.is_file()]
    if held:
        out["tagger"] = _sha1("".join(f"{p.name} {_file_sha1(p)}\n" for p in held))
    sam3 = resolve_path(req.detection.checkpoint)
    if sam3.is_file():
        out["sam3"] = str(sam3.stat().st_size)
    embed = resolve_path(req.detection.prompt_embed or "none")
    if embed.is_file():
        out["soft_prompt"] = _file_sha1(embed)
    return out


def _file_sha1(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha1").hexdigest()


class DoneRecord:
    """The record of one stage over one tree, and the settings of this run."""

    def __init__(self, tree: Path, stage: str, settings: Mapping[str, Any]):
        self.path = tree / f".{stage}_done.jsonl"
        self.settings = dict(settings)
        self._images: dict[str, dict[str, Any]] = {}
        self._settings: dict[str, dict[str, Any]] = {}
        self._lines = 0
        self._appending = False
        try:
            text = self.path.read_text(encoding="utf-8")
        except FileNotFoundError:
            return
        for line in text.splitlines():
            self._lines += 1
            try:
                row = json.loads(line)
            except ValueError:
                continue  # the line a killed run was writing
            if "image" in row:
                self._images[row.pop("image")] = row
            else:
                self._settings[row["settings"]] = row["values"]

    def get(self, rel: str) -> dict[str, Any] | None:
        return self._images.get(rel)

    def current(self, rel: str, image: Path) -> bool:
        """Did the stage see these pixels, under this run's settings?"""
        entry = self._images.get(rel)
        if entry is None:
            return False
        then = self._settings.get(entry["settings"], {})
        if any(then[k] != self.settings[k] for k in then.keys() & self.settings.keys()):
            return False
        return self._pixels(entry, image) == entry["sha1"]

    def mark(self, rel: str, image: Path, **said: Any) -> None:
        """The stage is done with ``image``; ``said`` is its own note on it."""
        stat = image.stat()
        self._put(
            rel,
            {
                "size": stat.st_size,
                "mtime_ns": stat.st_mtime_ns,
                "sha1": self._pixels(self._images.get(rel), image),
                "settings": self._settings_id(),
                **said,
            },
        )

    def follow(self, rel: str, before: str, after: str) -> None:
        """Another stage rewrote the caption from ``before`` to ``after``. An entry
        that did not match ``before`` belongs to a caption somebody edited since."""
        entry = self._images.get(rel)
        key = caption_key(after)
        if entry and entry.get("caption") == caption_key(before) != key:
            self._put(rel, {**entry, "caption": key})

    @staticmethod
    def _pixels(entry: dict[str, Any] | None, image: Path) -> str:
        stat = image.stat()
        if entry and (entry["size"], entry["mtime_ns"]) == (
            stat.st_size,
            stat.st_mtime_ns,
        ):
            return entry["sha1"]
        return _file_sha1(image)

    def _settings_id(self) -> str:
        key = _sha1(json.dumps(self.settings, sort_keys=True))[:12]
        if key not in self._settings:
            self._append({"settings": key, "values": self.settings})
            self._settings[key] = self.settings
        return key

    def _put(self, rel: str, entry: dict[str, Any]) -> None:
        self._append({"image": rel, **entry})
        self._images[rel] = entry

    def _append(self, row: dict[str, Any]) -> None:
        if not self._appending:
            self._appending = True
            self._tidy()
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    def _tidy(self) -> None:
        """Before the first append: rewrite a file that is mostly superseded lines,
        and end one a killed run left in the middle of a line."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self._lines > 1000 + 4 * len(self._images):
            rows = [
                *({"settings": k, "values": v} for k, v in self._settings.items()),
                *({"image": k, **v} for k, v in self._images.items()),
            ]
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(
                "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
                encoding="utf-8",
            )
            tmp.replace(self.path)
        elif self._lines and not self.path.read_bytes().endswith(b"\n"):
            with self.path.open("a", encoding="utf-8") as handle:
                handle.write("\n")


def position_start(
    done: DoneRecord, rel: str, image: Path, caption: str, *, males: bool, audits: bool
) -> tuple[str | None, str]:
    """The text ``--skip_done`` has the position sweep work from, or ``None`` and
    why the image is left alone.

    A caption that has position clauses keeps them, whoever wrote them, unless the
    record says this stage did and nobody has touched the caption since: then new
    pixels or settings merge them back into the bag to be bound again. ``audits``
    adds the single-subject captions, which are the audit phase's work.
    """
    entry = done.get(rel)
    untouched = entry is not None and entry["caption"] == caption_key(caption)
    start = caption
    if parse_caption(caption).position_clauses:
        if entry is None or not (untouched and entry["ours"]):
            return None, "already-has-clauses"
        start = flatten_caption(caption)
    ok, reason = is_candidate(start, males=males)
    if not ok and not (audits and reason == "single-subject"):
        return None, reason
    if untouched and done.current(rel, image):
        return None, DONE
    return start, ""


def ocr_done(done: DoneRecord, rel: str, image: Path, sidecar: Path) -> bool:
    """Has the OCR stage read ``image``? One without text leaves no sidecar, which
    only the record can say. A sidecar with no record is a read from before there
    was one, and stands while it is newer than the image."""
    entry = done.get(rel)
    if entry is None:
        return sidecar.is_file() and (
            sidecar.stat().st_mtime_ns >= image.stat().st_mtime_ns
        )
    return done.current(rel, image) and (not entry["text"] or sidecar.is_file())


def follow_rows(dst: Path, rows: Iterable[Any]) -> None:
    """Pass a caption stage's applied rewrites (rows with ``image``, ``existing``,
    ``proposed``) on to the position stage's record."""
    done = DoneRecord(dst, "position", {})
    if done.path.is_file():
        for row in rows:
            done.follow(row.image, row.existing, row.proposed)


def images_left(req: PositionRequest | OcrRequest) -> list[str]:
    """The images a run of ``req`` would take to its models, as posix paths under
    ``--dst``: all it has work for, less the done ones under ``--skip_done``. For a
    caller that wants to know before it fetches a model."""
    from anime_tools._walk import walk_images
    from anime_tools.stages._walk_captions import read_caption, resolve_caption
    from anime_tools.stages.requests import OcrRequest

    dst = resolve_path(req.dst)
    images = {
        p.relative_to(dst).as_posix(): p
        for p in walk_images(dst, recursive=True, pattern=req.path_pattern)
    }
    if isinstance(req, OcrRequest):
        if not req.skip_done:
            return list(images)
        ocr_dir = resolve_path(req.ocr_dir)
        done = DoneRecord(ocr_dir, "ocr", stage_settings(req))
        return [
            rel
            for rel, image in images.items()
            if not ocr_done(done, rel, image, ocr_sidecar_path(ocr_dir / rel))
        ]

    src, master = resolve_path(req.src), resolve_path(req.master)
    done = DoneRecord(dst, "position", stage_settings(req))
    left = []
    for rel, image in images.items():
        path = resolve_caption(
            dst, src, Path(rel).with_suffix(".txt"), master_dir=master
        )
        if path is None:
            continue
        caption = read_caption(path)
        if req.skip_done:
            start, _ = position_start(
                done, rel, image, caption, males=req.bind_males, audits=req.audits
            )
            work = start is not None
        else:
            ok, reason = is_candidate(caption, males=req.bind_males)
            work = ok or (req.audits and reason == "single-subject")
        if work:
            left.append(rel)
    return left
