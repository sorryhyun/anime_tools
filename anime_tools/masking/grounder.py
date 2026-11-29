"""SAM3 grounding as a library call: one image and a prompt in, the instances out.

:class:`Sam3Grounder` holds a loaded SAM3 (:func:`~anime_tools.masking._sam3.load_sam3`)
and answers "SAM3's boxes for ``speech bubble`` on this image" with a
:class:`~anime_tools.masking.detection.Detection` per instance — box, score, mask.
It is what every SAM3 pass in the package sits on: the mask stage
(:mod:`~anime_tools.masking.sam`) unions what it returns, the position and audit
stages' detector (:func:`anime_tools.stages.detector.build_detect_fn`) gates it per
retry, and the mask probe (``cli/probe_sam_masks.py``) prints and draws it.

The image is encoded once and kept: grounding a second prompt — or the same one
again, at another threshold — on the image last grounded reuses its encoding and
its raw detections. "The same image" is the same object (``is``), which is what a
loop that loads an image and grounds several prompts on it hands over.

Importing this module installs ``_sam3``'s ``np.bool`` alias; torch and sam3 load
in :meth:`Sam3Grounder.load` and the calls after it.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

from anime_tools.masking._sam3 import (
    autocast,
    ground_with_soft_prompt,
    load_sam3,
    make_processor,
)
from anime_tools.masking.detection import Detection

SOFT_SOURCE = "soft prompt"
"""The :attr:`Detection.source` of an instance a soft prompt grounded (a text
prompt's instances carry the text)."""

Prompt = str | dict
"""A text prompt, or a soft prompt :func:`~anime_tools.masking._prompts.load_soft_prompt`
loaded."""


def _catalog_checkpoint(fetch: bool) -> Path:
    """The catalog's SAM3 checkpoint (``downloads`` row ``sam3``), fetched when it
    is missing and ``fetch`` — the repo is gated, so a fetch needs an HF token
    that has accepted its terms."""
    from anime_tools.downloads import SAM3_FILENAME, ensure

    return ensure("sam3", fetch=fetch) / SAM3_FILENAME


def _detections(out: dict, source: str) -> list[Detection]:
    """A processor output's instances: one device→host copy per field, every mask
    as ``(H, W)`` bool."""
    import numpy as np
    import torch

    def host(v):
        return v.float().cpu().numpy() if torch.is_tensor(v) else np.asarray(v)

    boxes, scores = out["boxes"], out["scores"]
    if len(boxes) == 0:
        return []
    boxes, scores = host(boxes), host(scores)
    masks = out.get("masks")
    if masks is not None:
        masks = masks.cpu().numpy() if torch.is_tensor(masks) else np.asarray(masks)
    dets = []
    for i, (box, score) in enumerate(zip(boxes, scores, strict=True)):
        mask = None
        if masks is not None and i < len(masks):
            mask = np.asarray(masks[i])
            while mask.ndim > 2:
                mask = mask[0]
            mask = mask > 0.5
        dets.append(
            Detection(
                box=tuple(float(v) for v in box),
                score=float(score),
                mask=mask,
                source=source,
            )
        )
    return dets


class Sam3Grounder:
    """A loaded SAM3 that grounds prompts on images (see the module doc).

    Build one with :meth:`load`, or over a model and processor already in hand
    (``Sam3Grounder(model, processor, device)``).
    """

    def __init__(self, model: Any, processor: Any, device: str) -> None:
        self.model = model
        self.processor = processor
        self.device = str(device)
        self._image: Any = None
        self._state: dict | None = None
        self._memo: dict = {}

    @classmethod
    def load(
        cls,
        *,
        checkpoint: str | Path | None = None,
        device: str | None = None,
        floor: float | None = None,
        fetch: bool = True,
        disable_act_ckpt: bool = False,
    ) -> Sam3Grounder:
        """SAM3 on ``device`` (auto when ``None``), with the processor's floor at
        ``floor``.

        ``checkpoint`` defaults to the catalog's (``python -m anime_tools.downloads
        sam3``; fetched when missing unless ``fetch=False``); a relative path
        resolves against the curation home. ``floor`` is the processor's own
        confidence floor, applied before any box reaches :meth:`ground` — the
        lowest score a caller will ask for, with ``threshold`` re-gating on top;
        ``None`` keeps SAM3's default (0.5). The model is cached per process on
        these arguments (:func:`~anime_tools.masking._sam3.load_sam3`).
        """
        from anime_tools._device import resolve_device
        from anime_tools._env import resolve_path

        device = resolve_device(device)
        path = resolve_path(checkpoint) if checkpoint else _catalog_checkpoint(fetch)
        model, processor = load_sam3(
            path,
            device,
            confidence_threshold=floor,
            disable_act_ckpt=disable_act_ckpt,
        )
        return cls(model, processor, device)

    @property
    def floor(self) -> float:
        """The processor's confidence floor: no box under it is ever returned."""
        return float(self.processor.confidence_threshold)

    def with_floor(self, floor: float) -> Sam3Grounder:
        """A grounder on the same weights whose processor floor is ``floor``
        (``self`` when it already is)."""
        if floor == self.floor:
            return self
        return Sam3Grounder(self.model, make_processor(self.model, floor), self.device)

    def encode(self, image) -> dict:
        """``image``'s SAM3 state (``Sam3Processor.set_image``), kept until a
        different image is encoded."""
        if self._state is None or image is not self._image:
            with autocast(self.device):
                state = self.processor.set_image(image)
            self._image, self._state, self._memo = image, state, {}
        return self._state

    def _ground_one(self, state: dict, prompt: Prompt) -> list[Detection]:
        soft = isinstance(prompt, dict)
        key = ("soft", id(prompt)) if soft else prompt
        hit = self._memo.get(key)
        if hit is not None:
            return hit[1]
        with autocast(self.device):
            if soft:
                out = ground_with_soft_prompt(self.processor, self.model, state, prompt)
            else:
                out = self.processor.set_text_prompt(prompt=prompt, state=state)
        dets = _detections(out, SOFT_SOURCE if soft else prompt)
        # The prompt rides along so a soft prompt's id cannot be reused while its
        # entry stands.
        self._memo[key] = (prompt, dets)
        return dets

    def ground(
        self,
        image,
        prompts: Prompt | Sequence[Prompt],
        *,
        threshold: float | None = None,
    ) -> list[Detection]:
        """Every instance SAM3 grounds for ``prompts`` on ``image`` (a PIL RGB
        image), per prompt in the processor's order, prompts in the order given.

        ``prompts`` is one prompt or a list of them — text, or a loaded soft
        prompt — and the image is encoded once for all of them. ``threshold``
        drops instances scoring under it, on top of :attr:`floor`.
        """
        items = [prompts] if isinstance(prompts, (str, dict)) else list(prompts)
        state = self.encode(image)
        dets = [d for p in items for d in self._ground_one(state, p)]
        if threshold is not None:
            dets = [d for d in dets if d.score >= threshold]
        return dets


__all__ = ["SOFT_SOURCE", "Prompt", "Sam3Grounder"]
