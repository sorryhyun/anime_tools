"""``TaggerCheckpoint.from_dir``: which of ``config.json`` / ``vocab.json`` /
``dataset.json`` are required, and how a missing one exits."""

from __future__ import annotations

import json

import pytest

from anime_tools.tagger.data import TaggerCheckpoint, TaggerManifest

VOCAB = {
    "tags": [
        {"name": "1girl", "index": 0, "category": "count"},
        {"name": "blue hair", "index": 1, "category": "general"},
    ],
    "ratings": ["general"],
}
DATASET = {
    "stems": ["a", "b"],
    "image_paths": ["img/a.webp", "img/b.webp"],
    "tag_indices": [[0], [0, 1]],
    "rating_indices": [0, 0],
    "n_tags": 2,
    "n_ratings": 1,
    "split": {"train": ["a"], "val": ["b"]},
}


def _ckpt(tmp_path, *, config=None, vocab=VOCAB, dataset=None):
    for name, payload in (
        ("config.json", config),
        ("vocab.json", vocab),
        ("dataset.json", dataset),
    ):
        if payload is not None:
            (tmp_path / name).write_text(json.dumps(payload), encoding="utf-8")
    return tmp_path


def test_reads_every_present_file_even_when_only_one_is_required(tmp_path):
    _ckpt(tmp_path, config={"backend": "dbv4"}, dataset=DATASET)
    ckpt = TaggerCheckpoint.from_dir(tmp_path)
    assert ckpt.vocab == VOCAB
    assert ckpt.dataset == DATASET
    assert ckpt.config == {"backend": "dbv4"}


def test_an_unrequired_absent_file_is_none_not_an_exit(tmp_path):
    """An unrequired absent file reads as ``None``."""
    _ckpt(tmp_path)
    ckpt = TaggerCheckpoint.from_dir(tmp_path, require=("vocab",))
    assert ckpt.dataset is None and ckpt.config is None


def test_missing_required_files_are_named_together(tmp_path):
    _ckpt(tmp_path, vocab=None)
    with pytest.raises(SystemExit) as e:
        TaggerCheckpoint.from_dir(tmp_path, require=("vocab", "dataset"))
    msg = str(e.value)
    assert "vocab.json" in msg and "dataset.json" in msg
    assert "run --mode build_vocab first" in msg


def test_backend_check_implies_reading_the_config(tmp_path):
    _ckpt(tmp_path, config={"backend": "pe"})
    with pytest.raises(SystemExit, match="is not a dbv4-backed checkpoint"):
        TaggerCheckpoint.from_dir(tmp_path, backend="dbv4")
    # No config.json at all fails on the file, not a None-deref in the backend test.
    (tmp_path / "bare").mkdir()
    _ckpt(tmp_path / "bare", vocab=VOCAB)
    with pytest.raises(SystemExit, match="config.json"):
        TaggerCheckpoint.from_dir(tmp_path / "bare", backend="dbv4")


def test_unknown_require_key_is_a_programming_error(tmp_path):
    _ckpt(tmp_path)
    with pytest.raises(ValueError, match="unknown checkpoint file"):
        TaggerCheckpoint.from_dir(tmp_path, require=("rules",))


def test_idx_to_name_and_n_tags(tmp_path):
    ckpt = TaggerCheckpoint.from_dir(_ckpt(tmp_path))
    assert ckpt.idx_to_name() == {0: "1girl", 1: "blue hair"}
    assert ckpt.n_tags == 2


def test_manifest_revives_the_already_read_dataset(tmp_path):
    ckpt = TaggerCheckpoint.from_dir(_ckpt(tmp_path, dataset=DATASET))
    m = ckpt.manifest()
    assert isinstance(m, TaggerManifest)
    assert m.val_stems == ["b"]
    assert m.stem_index() == {"a": 0, "b": 1}
    # Same object as the path-based reader.
    (tmp_path / "dataset.json").write_text(json.dumps(DATASET), encoding="utf-8")
    assert TaggerManifest.from_path(tmp_path / "dataset.json") == m


def test_manifest_without_one_still_points_at_build_vocab(tmp_path):
    ckpt = TaggerCheckpoint.from_dir(_ckpt(tmp_path))
    with pytest.raises(SystemExit, match="run --mode build_vocab first"):
        ckpt.manifest()


def test_load_resolves_the_dir_fetches_and_hands_the_rest_to_the_constructor(
    tmp_path, monkeypatch
):
    """``AnimaTagger.load``: the default dir under the curation home, fetched
    unless ``fetch=False``, and the constructor called with what is left."""
    pytest.importorskip("torch")
    from anime_tools.tagger import tagger as at

    monkeypatch.setenv("ANIME_TOOLS_HOME", str(tmp_path))
    fetched, built = [], []
    monkeypatch.setattr(
        at, "ensure_tagger_checkpoint", lambda p: fetched.append(p) or p / "x"
    )

    def fake_init(self, ckpt_dir, device=None, **kw):
        built.append((ckpt_dir, device, kw))

    monkeypatch.setattr(at.AnimaTagger, "__init__", fake_init)

    assert isinstance(at.AnimaTagger.load(device="cpu"), at.AnimaTagger)
    default = tmp_path / at.DEFAULT_TAGGER_DIR
    assert fetched == [default]
    assert built == [(default / "x", "cpu", {})]

    at.AnimaTagger.load("ckpt", fetch=False, character_floor=0.7)
    assert fetched == [default]
    assert built[-1] == (tmp_path / "ckpt", None, {"character_floor": 0.7})
