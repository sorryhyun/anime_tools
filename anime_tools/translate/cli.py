"""The shell of ``python -m anime_tools.translate``: :class:`TranslateRequest`'s flags."""

from __future__ import annotations

import argparse

from anime_tools.translate.requests import TranslateRequest, TranslatorUnavailable


def build_parser() -> argparse.ArgumentParser:
    return TranslateRequest.parser(prog="python -m anime_tools.translate")


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    req = TranslateRequest.from_argv(parser, argv)
    from anime_tools.translate.run import run_translate

    try:
        run_translate(req)
    except (FileNotFoundError, ValueError, TranslatorUnavailable) as e:
        raise SystemExit(str(e)) from e
