"""Where things are, for a caller outside the package — stdlib only.

The public names for the path and device answers every stage gives:

* :func:`curation_home` — ``ANIME_TOOLS_HOME``, else ``ANIMA_HOME``, else the
  current directory: what every bare-relative path resolves against.
* :func:`home` — a context manager that makes a directory the curation home
  for the block and puts the previous one back after it (``None``: no change).
  Process-wide, like the variable it sets.
* :func:`resolve_path` — a bare-relative path anchored under the home; absolute
  and ``~`` paths pass through.
* :func:`workspace_dir` / :func:`models_dir` — the home's ``workspace/`` (what
  the tools write) and ``models/`` (the fetched weights).
* :func:`resolve_device` — ``cuda``, then ``mps``, then ``cpu``, unless a device
  is named. Probing imports torch; importing this module does not.
* :func:`walk_images` — the one image walk (``recursive``, ``pattern`` the
  stages' ``path_pattern`` glob).
* :func:`mask_path_for` / :func:`find_mask` / :func:`iter_masks` — the
  ``{stem}_mask.png`` layout: where an image's mask goes, where one is (the
  mirrored path, then the legacy flat one), and every mask under a tree.

The underscore modules (:mod:`anime_tools._env`, :mod:`anime_tools._device`,
:mod:`anime_tools._walk`, :mod:`anime_tools.masking._mask_paths`) stay the
implementation, and stay supported under those names for the trainer
(``contract.TRAINER_IMPORTS``). ``tests/test_boundary.py`` pins this module
importable without torch, numpy or PIL.
"""

from __future__ import annotations

from anime_tools._device import resolve_device
from anime_tools._env import (
    curation_home,
    home,
    models_dir,
    resolve_path,
    workspace_dir,
)
from anime_tools._walk import walk_images
from anime_tools.masking._mask_paths import find_mask, iter_masks, mask_path_for

__all__ = [
    "curation_home",
    "find_mask",
    "home",
    "iter_masks",
    "mask_path_for",
    "models_dir",
    "resolve_device",
    "resolve_path",
    "walk_images",
    "workspace_dir",
]
