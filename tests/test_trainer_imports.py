"""Every name the trainer imports resolves (``contract.TRAINER_IMPORTS``)."""

from __future__ import annotations

import importlib

import pytest

from anime_tools.contract import TRAINER_IMPORTS


@pytest.mark.parametrize(
    ("module", "path"), TRAINER_IMPORTS, ids=[f"{m}:{p}" for m, p in TRAINER_IMPORTS]
)
def test_trainer_import_resolves(module: str, path: str):
    try:
        obj = importlib.import_module(module)
    except ModuleNotFoundError as exc:
        if (exc.name or "").startswith("anime_tools"):
            raise
        pytest.skip(f"{module} needs the {exc.name!r} extra")
    for part in path.split("."):
        assert hasattr(obj, part), f"{module}.{path}: no {part!r}"
        obj = getattr(obj, part)


def test_trainer_imports_are_unique():
    assert len(set(TRAINER_IMPORTS)) == len(TRAINER_IMPORTS)
