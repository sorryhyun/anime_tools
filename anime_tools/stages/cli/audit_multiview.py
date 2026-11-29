"""``python -m anime_tools.stages.cli.audit_multiview`` — the shell over
:class:`anime_tools.stages.requests.AuditRequest`, which carries the flags and the doc
(``--help`` prints it). See ``docs/multiview_audit.md``."""

from __future__ import annotations

from anime_tools.stages.registry import stage_cli

__all__ = ["build_parser", "main"]

build_parser, main = stage_cli("audit")

if __name__ == "__main__":
    main()
