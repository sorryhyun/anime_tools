"""What a grounding pass returns: a :class:`Detection` per instance, and the two
numbers read off one — how much of its box the mask fills, and the union of a set.

numpy only (no torch, no PIL, no sam3): :class:`~anime_tools.masking.grounder.Sam3Grounder`
produces these, and the position and audit stages
(:mod:`anime_tools.stages.instance_detection`) take them from here — the seam runs
one way, a stage reaches into ``masking`` and never the reverse.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Detection:
    """One grounded instance: box in pixels ``(x0, y0, x1, y1)``, score, and the
    instance mask (``(H, W)`` bool over the whole image) when the pass gave one.

    ``source`` is which prompt produced it: the text prompt itself, or
    :data:`~anime_tools.masking.grounder.SOFT_SOURCE` for a soft prompt. The
    position stage relabels its subject prompt ``"subject"``, and the label rides
    into its report.
    """

    box: tuple[float, float, float, float]
    score: float
    mask: np.ndarray | None = None
    source: str = "subject"


def as_mask2d(mask) -> np.ndarray:
    """``mask`` as an ``(H, W)`` bool array: leading singleton axes (SAM3's
    ``(1, H, W)``, a batched ``(1, 1, H, W)``) peeled off, then thresholded at
    0.5. The one squeeze every reader of a :attr:`Detection.mask` goes through."""
    region = np.asarray(mask)
    while region.ndim > 2:
        region = region[0]
    return region > 0.5


def mask_box_fill(det: Detection) -> float | None:
    """Fraction of the detection's own box that its mask actually claims.

    ``None`` when the detection carries no mask (stub tests, part boxes) so
    callers can fall back to score-only behaviour.
    """
    if det.mask is None:
        return None
    mask = as_mask2d(det.mask)
    height, width = mask.shape
    x1, y1, x2, y2 = det.box
    window = mask[
        max(0, int(y1)) : min(height, int(y2)),
        max(0, int(x1)) : min(width, int(x2)),
    ]
    return float(window.mean()) if window.size else 0.0


def union_mask(dets: Iterable[Detection], shape: tuple[int, int]) -> np.ndarray:
    """Every detection's mask OR-ed into one ``(h, w)`` ``uint8`` 0/1 mask — what a
    mask stage writes. A detection without a mask adds nothing."""
    out = np.zeros(shape, dtype=np.uint8)
    for det in dets:
        if det.mask is not None:
            out |= as_mask2d(det.mask).astype(np.uint8)
    return out


__all__ = ["Detection", "as_mask2d", "mask_box_fill", "union_mask"]
