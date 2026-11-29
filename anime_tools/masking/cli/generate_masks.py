"""``python -m anime_tools.masking.cli.generate_masks`` — the shell over
:class:`anime_tools.masking.requests.SamMaskRequest`, which carries the flags and the doc
(``--help`` prints it)."""

from __future__ import annotations

import argparse

from anime_tools.stages.registry import stage_cli

__all__ = ["build_parser", "main"]

build_parser, main = stage_cli(
    "masks_sam", formatter_class=argparse.RawDescriptionHelpFormatter
)

if __name__ == "__main__":
    main()
