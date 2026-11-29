"""``python -m anime_tools.grouping.cli.build_groups`` — the shell over
:class:`anime_tools.grouping.requests.GroupRequest`, which carries the flags and
the doc (``--help`` prints it)."""

from __future__ import annotations

from anime_tools.stages.registry import stage_cli

__all__ = ["build_parser", "main"]

build_parser, main = stage_cli("groups")

if __name__ == "__main__":
    main()
