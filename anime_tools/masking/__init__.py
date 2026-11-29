"""Training-mask generation: SAM3 subject masks and their merge.

The surface is two request objects (:mod:`requests`, torch-free) and the
function that runs each — ``run_sam_masks(SamMaskRequest(...))`` — with the
CLIs in ``cli/`` as shells over them; and, for one prompt on one image,
:class:`~grounder.Sam3Grounder` (``Sam3Grounder.load(...).ground(image,
"speech bubble")`` → a :class:`~detection.Detection` per instance), which every
SAM3 pass sits on. Two private cores underneath:
:mod:`_sam3` constructs SAM3 (and installs the ``np.bool`` compat alias),
:mod:`_masks` owns the ``{stem}_mask.png`` layout.

Everything is exposed lazily (PEP 562): ``gui/dataset.py`` imports ``_masks``
through this package and must not pick up ``_sam3``'s side effect or the models.
"""

__all__ = [
    "Detection",
    "MaskPrompt",
    "MergeMasksRequest",
    "Sam3Grounder",
    "SamMaskRequest",
    "mask_box_fill",
    "run_merge_masks",
    "run_sam_masks",
    "union_mask",
]

_HOME = {
    "Detection": "detection",
    "MaskPrompt": "requests",
    "MergeMasksRequest": "requests",
    "Sam3Grounder": "grounder",
    "SamMaskRequest": "requests",
    "mask_box_fill": "detection",
    "union_mask": "detection",
    "run_merge_masks": "merge",
    "run_sam_masks": "sam",
}


def __getattr__(name: str):
    module = _HOME.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    import importlib

    return getattr(importlib.import_module(f"{__name__}.{module}"), name)
