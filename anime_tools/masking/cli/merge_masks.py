"""``python -m anime_tools.masking.cli.merge_masks`` — the shell over
:class:`anime_tools.masking.requests.MergeMasksRequest`, which carries the flags and the doc
(``--help`` prints it)."""

from __future__ import annotations

from anime_tools.stages.registry import stage_cli

__all__ = ["build_parser", "main"]

build_parser, main = stage_cli("masks_merge")

if __name__ == "__main__":
    main()
