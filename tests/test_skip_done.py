"""``--skip_done``: the position and OCR stages leave alone what they finished.

The models are stubs; the runners, the record and the text stages between two
runs are the real ones.
"""

from __future__ import annotations

import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest
from conftest import write_png

from anime_tools.captions.ocr_sidecar import OcrLine, ocr_sidecar_path
from anime_tools.stages import images_left
from anime_tools.stages.requests import (
    CorrectRequest,
    DropGroupRequest,
    OcrRequest,
    PositionRequest,
)

TWO = "safe, 2girls, @channel, long hair, blonde hair, aqua hair, simple background"
OCR = OcrRequest(apply=True, skip_done=True)
POSITION = PositionRequest(apply=True, skip_done=True)


class Stage:
    """The dataset in ``home``, and what the stub models were asked."""

    def __init__(self, home: Path):
        self.home = home
        self.dst = home / "workspace/resized"
        self.ocr = home / "workspace/ocr"
        self.text: dict[str, str] = {}
        self.loads = 0
        self.seen: list[str] = []
        self.crops = 0
        self.subjects = 2
        self.fail_after: int | None = None

    def add(self, name: str, caption: str = TWO, *, colour: int = 128) -> Path:
        image = self.dst / name
        write_png(image, (100, 50), colour)
        image.with_suffix(".txt").write_text(caption, encoding="utf-8")
        return image

    def caption(self, name: str) -> str:
        return (self.dst / name).with_suffix(".txt").read_text(encoding="utf-8")

    def edit(self, name: str, caption: str) -> None:
        path = (self.dst / name).with_suffix(".txt")
        path.write_text(caption, encoding="utf-8")

    def files(self) -> dict[str, int]:
        return {
            str(p): p.stat().st_mtime_ns
            for root in (self.dst, self.ocr)
            for p in root.rglob("*")
            if p.is_file()
        }

    # -- the stub models

    def detect(self, _image, _threshold):
        from anime_tools.stages.position_captions import Detection

        boxes = [(0, 0, 40, 50), (60, 0, 100, 50)][: self.subjects]
        return [Detection(box=b, score=0.9) for b in boxes]

    def predict(self, _crop):
        self.crops += 1
        hair = ("blonde hair", "aqua hair")[(self.crops - 1) % 2]
        return {"kept": {hair: 0.9}, "groups": {"hair_color": hair}}

    def read(self, path: Path) -> list[OcrLine]:
        if self.fail_after is not None and len(self.seen) >= self.fail_after:
            raise RuntimeError("killed")
        self.seen.append(path.relative_to(self.dst).as_posix())
        text = self.text.get(path.name)
        if text is None:
            return []
        return [OcrLine(seq=1, box=(0, 0, 90, 40), score=0.9, text=text, det=0.9)]

    def read_iter(self, paths):
        return (self.read(p) for p in paths)

    # -- the runs

    def run(self, req) -> int:
        """Run ``req``; how often it loaded its models."""
        before, self.seen = self.loads, []
        if isinstance(req, OcrRequest):
            from anime_tools.stages import run_ocr as runner
        else:
            from anime_tools.stages import run_position as runner
        self.rows, self.stats = runner(req)
        if isinstance(req, PositionRequest) and not req.flatten:
            self.seen = [r.image for r in self.rows]
        return self.loads - before


@pytest.fixture
def stage(home, monkeypatch):
    from anime_tools.captions.clause_vocabulary import ClauseVocabulary
    from anime_tools.stages import _models, detector, ocr

    s = Stage(home)
    vocabulary = ClauseVocabulary(
        exclusive_groups=frozenset({"hair_color"}),
        tag_to_group={"blonde hair": "hair_color", "aqua hair": "hair_color"},
    )

    def load_ocr(_req, _resized_dir, _images):
        s.loads += 1
        return s

    def build(_detection, *, device=None):
        s.loads += 1
        return s.detect, None, None, None

    monkeypatch.setattr(ocr, "_load", load_ocr)
    monkeypatch.setattr(detector, "build_detect_fn", build)
    monkeypatch.setattr(_models, "load_tagger", lambda _req: (s, vocabulary, None))
    (home / "models").mkdir(exist_ok=True)
    (home / "models/danbooru_tags_classified.csv").write_text(
        "name,category,post_count,description\n"
        "2girls,0,1,[인물 > 인원수] two\n"
        "long hair,0,1,[외모 > 머리] long\n",
        encoding="utf-8",
    )
    return s


@pytest.mark.parametrize("req", [POSITION, OCR], ids=["position", "ocr"])
def test_a_second_run_loads_nothing_and_writes_nothing(stage, req):
    stage.add("a/1.png")
    stage.add("a/2.png")
    stage.text = {"1.png": "やあ"}
    assert images_left(req) == ["a/1.png", "a/2.png"]
    assert stage.run(req) == 1 and len(stage.seen) == 2
    before = stage.files()
    assert images_left(req) == []
    assert stage.run(req) == 0 and stage.seen == []
    assert stage.stats.skipped["done"] == 2
    assert stage.files() == before

    # Without the flag every run is a full one, as ever.
    full = replace(req, skip_done=False)
    assert stage.run(full) == 1
    if isinstance(req, OcrRequest):
        assert len(stage.seen) == 2


@pytest.mark.parametrize("req", [POSITION, OCR], ids=["position", "ocr"])
def test_new_and_changed_images_are_done(stage, req):
    stage.add("1.png")
    stage.add("2.png")
    stage.run(req)
    stage.add("3.png")
    assert stage.run(req) == 1 and stage.seen == ["3.png"]
    write_png(stage.dst / "1.png", (100, 50), 7)
    assert images_left(req) == ["1.png"]
    stage.run(req)
    assert stage.seen == ["1.png"]
    # The same pixels under a new mtime are the same image.
    os.utime(stage.dst / "2.png", (1, 1))
    assert images_left(req) == []


def test_changed_settings_and_models_redo_and_new_fields_do_not(stage):
    from anime_tools.stages._done import DoneRecord, stage_settings

    stage.add("1.png")
    stage.run(OCR)
    stage.run(POSITION)
    assert images_left(replace(OCR, min_det=0.3)) == ["1.png"]
    assert images_left(replace(OCR, vl_reader="v8")) == ["1.png"]
    assert images_left(replace(OCR, vl_batch_size=2, device="cpu")) == []
    assert images_left(replace(POSITION, mask_dilate=4)) == ["1.png"]
    assert images_left(replace(POSITION, crops=True, device="cpu")) == []

    policy = stage.home / "configs/clause_vocabulary.yaml"
    policy.parent.mkdir()
    policy.write_text("subject_groups: [hair_color]\n", encoding="utf-8")
    assert images_left(POSITION) == ["1.png"]
    policy.unlink()

    # A knob, or a model, only one side knows of is not a difference.
    known = DoneRecord(stage.ocr, "ocr", {**stage_settings(OCR), "new_knob": 1})
    assert known.current("1.png", stage.dst / "1.png")
    tagger = stage.home / "models/captioners/anima-tagger-pixai"
    tagger.mkdir(parents=True)
    (tagger / "vocab.json").write_text("{}")
    assert images_left(POSITION) == []
    stage.run(replace(POSITION, skip_done=False))  # clauses: not swept again
    write_png(stage.dst / "1.png", (100, 50), 9)
    stage.run(POSITION)
    (tagger / "vocab.json").write_text('{"retrained": 1}')
    assert images_left(POSITION) == ["1.png"]


def test_an_image_without_text_is_read_once_and_a_lost_sidecar_again(stage):
    stage.add("none.png")
    stage.add("text.png")
    stage.text = {"text.png": "やあ"}
    stage.run(OCR)
    assert not ocr_sidecar_path(stage.ocr / "none.png").exists()
    assert images_left(OCR) == []
    ocr_sidecar_path(stage.ocr / "text.png").unlink()
    assert images_left(OCR) == ["text.png"]


def test_a_killed_run_keeps_what_it_finished(stage):
    for name in ("1.png", "2.png", "3.png"):
        stage.add(name)
    stage.fail_after = 2
    with pytest.raises(RuntimeError):
        stage.run(OCR)
    stage.fail_after = None
    record = stage.ocr / ".ocr_done.jsonl"
    with record.open("a", encoding="utf-8") as handle:
        handle.write('{"image": "3.png", "si')  # killed in the middle of a line
    assert images_left(OCR) == ["3.png"]
    stage.run(OCR)
    assert stage.seen == ["3.png"] and images_left(OCR) == []


def test_new_pixels_bind_the_stages_own_clauses_again(stage):
    stage.add("1.png")
    stage.run(POSITION)
    first = stage.caption("1.png")
    assert "On the left, blonde hair" in first
    variants = stage.dst / "1.variants.txt"
    variants.write_text("kept")
    path = stage.dst / "1.txt"
    os.utime(path, (1, 1))

    # The same clauses: neither the caption nor its variants are written.
    write_png(stage.dst / "1.png", (100, 50), 7)
    stage.run(POSITION)
    assert stage.seen == ["1.png"] and stage.rows[0].status == "skip:unchanged"
    assert path.stat().st_mtime == 1 and variants.read_text() == "kept"

    # Other ones replace them, and nothing is said twice.
    stage.crops = 1
    write_png(stage.dst / "1.png", (100, 50), 8)
    stage.run(POSITION)
    assert "On the left, aqua hair" in stage.caption("1.png")
    assert stage.caption("1.png").count("aqua hair") == 1
    assert not variants.exists()

    # None: the caption stays, and the image is not asked about again.
    stage.subjects = 1
    before = stage.caption("1.png")
    write_png(stage.dst / "1.png", (100, 50), 9)
    stage.run(POSITION)
    assert stage.seen == ["1.png"] and stage.caption("1.png") == before
    assert images_left(POSITION) == []


def test_somebody_elses_clauses_stay_and_a_changed_bag_is_swept(stage):
    own = "2girls, blonde hair. On the right, hat."
    stage.add("own.png", own)  # no record: a tree from before it, or by hand
    stage.add("1.png")
    assert images_left(POSITION) == ["1.png"]
    stage.run(POSITION)
    edited = stage.caption("1.png").replace("blonde hair", "blonde hair, hat")
    stage.edit("1.png", edited)
    write_png(stage.dst / "1.png", (100, 50), 7)
    assert stage.run(POSITION) == 0
    assert stage.caption("1.png") == edited and stage.caption("own.png") == own
    stage.edit("1.png", TWO + ", hat")
    assert images_left(POSITION) == ["1.png"]


def test_the_text_clause_and_the_text_stages_are_no_change(stage):
    from anime_tools.stages import run_correct, run_drop_groups

    stage.subjects = 1  # no clauses, so only the caption can say "done"
    stage.add("1.png", TWO + ", very long hair")
    stage.run(POSITION)
    run_drop_groups(DropGroupRequest(implied=True, apply=True))
    run_correct(CorrectRequest(caption_trigger_word="@me", apply=True))
    caption = stage.caption("1.png")
    assert "@me" in caption and ", long hair" not in caption
    assert images_left(POSITION) == []
    stage.edit("1.png", caption + '. Japanese text reads as "やあ".')
    assert images_left(POSITION) == []
    stage.edit("1.png", caption + ", hat")
    run_correct(CorrectRequest(no_correct=True, apply=True))
    assert images_left(POSITION) == ["1.png"]


def test_a_flattened_caption_stays_flat(stage):
    stage.add("1.png")
    stage.run(POSITION)
    stage.run(replace(POSITION, skip_done=False, flatten=True))
    assert "On the left" not in stage.caption("1.png")
    assert images_left(POSITION) == []
    assert images_left(replace(POSITION, skip_done=False)) == ["1.png"]


def test_a_dry_run_records_nothing(stage):
    stage.add("1.png")
    for req in (POSITION, OCR):
        stage.run(replace(req, apply=False))
        assert images_left(req) == ["1.png"]
    assert not list(stage.home.rglob("*_done.jsonl"))


def test_a_sidecar_from_before_the_record_stands_while_it_is_newer(stage):
    stage.add("1.png")
    stage.add("2.png")
    stage.text = {"1.png": "やあ", "2.png": "やあ"}
    stage.run(OCR)
    (stage.ocr / ".ocr_done.jsonl").unlink()
    os.utime(ocr_sidecar_path(stage.ocr / "2.png"), (1, 1))
    assert images_left(OCR) == ["2.png"]


def test_the_audit_phase_sweeps_an_image_once(stage):
    stage.add("solo.png", "1girl, blonde hair")
    assert images_left(POSITION) == []
    audit = replace(POSITION, multiview_audit="report")
    stage.subjects = 1
    assert images_left(audit) == ["solo.png"]
    assert stage.run(audit) == 1
    assert images_left(audit) == [] and stage.run(audit) == 0


def test_the_record_is_rewritten_when_it_is_mostly_old_lines(home):
    from anime_tools.stages._done import DoneRecord

    image = home / "tree/1.png"
    write_png(image)
    for _ in range(3):
        done = DoneRecord(home / "tree", "ocr", {"a": 1})
        for _ in range(600):
            done.mark("1.png", image, text=True)
    lines = done.path.read_text(encoding="utf-8").splitlines()
    assert len(lines) < 1300
    assert DoneRecord(home / "tree", "ocr", {"a": 1}).current("1.png", image)


def test_images_left_needs_no_torch(stage):
    stage.add("1.png")
    code = (
        "import sys; sys.modules['torch'] = None\n"
        "from anime_tools.stages import images_left\n"
        "from anime_tools.stages.requests import OcrRequest, PositionRequest\n"
        "print(images_left(OcrRequest(skip_done=True)),"
        " images_left(PositionRequest(skip_done=True)))"
    )
    out = subprocess.run(
        [sys.executable, "-c", code],
        env={**os.environ, "ANIME_TOOLS_HOME": str(stage.home)},
        capture_output=True,
        text=True,
        check=True,
    )
    assert out.stdout.strip() == "['1.png'] ['1.png']"
