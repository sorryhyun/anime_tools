"""Every name the trainer imports resolves (``contract.TRAINER_IMPORTS``)."""

from __future__ import annotations

import importlib
import types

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
    name = module
    for part in path.split("."):
        name = f"{name}.{part}"
        if not hasattr(obj, part) and isinstance(obj, types.ModuleType):
            # ``from pkg import submodule`` binds a submodule the package never
            # imported itself.
            try:
                importlib.import_module(name)
            except ModuleNotFoundError as exc:
                if exc.name != name:
                    raise
        assert hasattr(obj, part), f"{module}.{path}: no {part!r}"
        obj = getattr(obj, part)


def test_trainer_imports_are_unique():
    assert len(set(TRAINER_IMPORTS)) == len(TRAINER_IMPORTS)
