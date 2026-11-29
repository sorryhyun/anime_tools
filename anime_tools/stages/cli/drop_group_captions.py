"""``python -m anime_tools.stages.cli.drop_group_captions`` — the shell over
:class:`anime_tools.stages.requests.DropGroupRequest`, which carries the flags and the doc
(``--help`` prints it)."""

from __future__ import annotations

from anime_tools.stages.registry import stage_cli

__all__ = ["build_parser", "main"]

build_parser, main = stage_cli("drop_groups", usage_errors=(ValueError,))

if __name__ == "__main__":
    main()
