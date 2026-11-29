"""``python -m anime_tools.stages.cli.resize_images`` — the shell over
:class:`anime_tools.stages.requests.ResizeRequest`, which carries the flags and the doc
(``--help`` prints it)."""

from __future__ import annotations

from anime_tools.stages.registry import stage_cli

__all__ = ["build_parser", "main"]

build_parser, main = stage_cli("resize")

if __name__ == "__main__":
    main()
