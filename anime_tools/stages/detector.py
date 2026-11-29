"""The SAM3 subject detector both SAM3 stages run, built from a
:class:`~anime_tools.stages.requests.DetectionRequest`.

Torch and sam3 are imported inside :func:`build_detect_fn` and the grounder it
builds; importing this module only installs ``_sam3``'s ``np.bool`` alias.
"""

from __future__ import annotations

from dataclasses import replace

from anime_tools._device import resolve_device
from anime_tools._env import resolve_path
from anime_tools.masking._prompts import load_soft_prompt, resolve_prompt_embed

# Importing _sam3 also installs the `np.bool` alias sam3 needs before it loads.
from anime_tools.masking._sam3 import load_sam3, make_processor
from anime_tools.masking.grounder import Sam3Grounder
from anime_tools.stages.instance_detection import Detection
from anime_tools.stages.requests import DetectionRequest


def build_detect_fn(
    detection: DetectionRequest,
    *,
    device: str | None = None,
    model=None,
    processor=None,
):
    """SAM3 text-prompt detector returning per-instance boxes + masks, over a
    :class:`~anime_tools.masking.grounder.Sam3Grounder`.

    Pass ``model``/``processor`` from a previous call to build a second detector
    (different prompt) on the same loaded SAM3; ``load_sam3`` also caches per
    process, so a second stage in the same interpreter reuses the weights.

    GOTCHA 1: ``Sam3Processor`` applies its own ``confidence_threshold`` before
    the caller sees the boxes, so it must be built at the *lowest* threshold any
    retry might ask for (``detection.floor``); the score gate is applied on top
    in ``detect``.

    GOTCHA 2: ``detect_subjects`` calls back per retry and per part prompt on the
    same image; the grounder keeps the image's encoding and each prompt's raw
    detections, so a retry is a filter, not a forward.

    The subject prompt's detections are labelled ``source="subject"``, a part
    prompt's with the prompt itself.

    Returns ``(detect, part_detect, model, processor)``.
    """
    floor = detection.floor
    device = resolve_device(device)
    if model is None:
        print("Loading SAM3...", flush=True)
        model, fresh = load_sam3(
            resolve_path(detection.checkpoint), device, confidence_threshold=floor
        )
        if processor is None:
            processor = fresh
    if processor is None or processor.confidence_threshold > floor:
        processor = make_processor(model, floor)
    grounder = Sam3Grounder(model, processor, device)
    subject = detection.prompt
    subject_prompt: str | dict = subject
    embed_path = resolve_prompt_embed(detection.prompt_embed)
    if embed_path is not None:
        # The learned prompt tensor stands in for the subject phrase, so the
        # text encode is skipped.
        subject_prompt = load_soft_prompt(embed_path, device)
        print(f"soft prompt: {embed_path} (replaces {subject!r})", flush=True)

    def detect(image, score_threshold: float) -> list[Detection]:
        return [
            replace(d, source="subject")
            for d in grounder.ground(image, subject_prompt, threshold=score_threshold)
        ]

    def part_detect(image, prompt: str, score_threshold: float) -> list[Detection]:
        if prompt == subject:
            return detect(image, score_threshold)
        return grounder.ground(image, prompt, threshold=score_threshold)

    return detect, part_detect, model, processor
