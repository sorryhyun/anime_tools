"""``Sam3Grounder`` over a stand-in processor: one encode per image, one forward
per prompt, the processor output as ``Detection``s. Nothing loads SAM3."""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from anime_tools.masking import (
    Detection,
    Sam3Grounder,
    mask_box_fill,
    union_mask,
)
from anime_tools.masking.grounder import SOFT_SOURCE


class _Proc:
    confidence_threshold = 0.3

    def __init__(self):
        self.encoded = 0
        self.prompted: list = []

    def set_image(self, image):
        self.encoded += 1
        return {"backbone_out": {}}

    def _out(self, n):
        masks = torch.zeros(n, 1, 4, 6, dtype=torch.bool)
        masks[0, 0, :2, :3] = True
        return {
            "boxes": torch.tensor([[0.0, 0.0, 3.0, 2.0], [1.0, 1.0, 5.0, 4.0]][:n]),
            "scores": torch.tensor([0.9, 0.4][:n]),
            "masks": masks,
        }

    def set_text_prompt(self, *, prompt, state):
        self.prompted.append(prompt)
        return self._out(2)

    def _forward_grounding(self, state):
        self.prompted.append("<soft>")
        return self._out(1)


class _Model:
    def _get_dummy_prompt(self):
        return None


def test_one_encode_per_image_and_one_forward_per_prompt():
    proc = _Proc()
    g = Sam3Grounder(_Model(), proc, "cpu")
    image, other = object(), object()
    dets = g.ground(image, "speech bubble")
    assert [d.source for d in dets] == ["speech bubble"] * 2
    assert dets[0].box == (0.0, 0.0, 3.0, 2.0) and dets[0].score == pytest.approx(0.9)
    assert dets[0].mask.shape == (4, 6) and dets[0].mask.dtype == bool
    assert g.ground(image, "speech bubble", threshold=0.5) == dets[:1]
    both = g.ground(image, ["speech bubble", "text"])
    assert [d.source for d in both] == ["speech bubble"] * 2 + ["text"] * 2
    assert proc.encoded == 1 and proc.prompted == ["speech bubble", "text"]
    g.ground(other, "text")
    assert proc.encoded == 2 and proc.prompted[-1] == "text"
    assert g.floor == pytest.approx(0.3)


def test_a_soft_prompt_grounds_without_the_text_encoder():
    proc = _Proc()
    g = Sam3Grounder(_Model(), proc, "cpu")
    soft = {"language_features": None}
    dets = g.ground(object(), soft)
    assert [d.source for d in dets] == [SOFT_SOURCE] and proc.prompted == ["<soft>"]


def test_the_union_and_the_fill_read_the_masks():
    m = np.zeros((4, 6), bool)
    m[:2, :3] = True
    a = Detection(box=(0, 0, 3, 2), score=1.0, mask=m)
    b = Detection(box=(0, 0, 6, 4), score=1.0, mask=None)
    assert mask_box_fill(a) == 1.0 and mask_box_fill(b) is None
    u = union_mask([a, b], (4, 6))
    assert u.dtype == np.uint8 and int(u.sum()) == 6


def test_the_stage_record_is_maskings():
    from anime_tools.stages import instance_detection

    assert instance_detection.Detection is Detection
    assert instance_detection.mask_box_fill is mask_box_fill
