"""``python -m anime_tools.stages.cli.autotag_captions`` — the shell over
:class:`anime_tools.stages.requests.AutotagRequest`, which carries the flags and the doc
(``--help`` prints it)."""

from __future__ import annotations

from anime_tools.stages.registry import stage_cli

__all__ = ["build_parser", "main"]

build_parser, main = stage_cli("autotag")

if __name__ == "__main__":
    main()
