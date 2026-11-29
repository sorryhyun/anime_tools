"""``python -m anime_tools.stages.cli.position_captions`` — the shell over
:class:`anime_tools.stages.requests.PositionRequest`, which carries the flags
and the doc (``--help`` prints it). See ``docs/position_captions.md``."""

from __future__ import annotations

import shlex
from typing import TYPE_CHECKING

from anime_tools.stages.registry import stage_cli
from anime_tools.stages.requests import PositionRequest

if TYPE_CHECKING:
    from anime_tools.stages._options import PositionCaptionOptions

__all__ = ["build_parser", "main", "options_from_flag_string"]

build_parser, main = stage_cli("position")


def options_from_flag_string(
    flags: str,
) -> tuple[PositionCaptionOptions, PositionRequest]:
    """Parse a flag *string* through this CLI's own parser (the A/B and review
    CLIs take one per arm), split as a shell would split it. Returns
    ``(options, request)`` — the request too, since the detector and tagger are
    built from it."""
    req = PositionRequest.from_argv(build_parser(), shlex.split(flags))
    return req.options(), req


if __name__ == "__main__":
    main()
