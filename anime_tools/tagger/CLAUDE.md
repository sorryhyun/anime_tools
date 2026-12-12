# anime_tools/tagger/

`AnimaTagger` = vocab/thresholds/optional sidecar head over an external backbone: `pixai-labs/pixai-tagger-v1.0`
(default) or the older `animetimm/*.dbv4-full` caformer (`config.json["backend"]`). Docs: `docs/anima_tagger.md` (architecture, training pipeline, calibration, the
`.env` knobs). The batch stage over a dataset is `stages/autotag.py`; `cli/autotag.py` here is
single-image/stdout only.

## The three torch-free leaves

`tagger.py` is the model and nothing else. What needs no torch sits beside it and is re-exported
from it, so the vocab build and the ComfyUI node do not load a backbone to read a tuple:

| Module | What is in it |
|---|---|
| `dbv4_meta.py` | where a checkpoint's *files* live: `BACKBONES` specs (`backbone_for`, `backend_of`, `fetch_hint`, `backbone_cached`), the backbone repo ids, the required/optional file sets; re-exports `TAGGER_HF_REPO` / `TAGGER_HF_SUBFOLDER` / `DEFAULT_TAGGER_DIR`, which are spelled in `downloads/_locations.py` (the tagger row reads them too) |
| `schema.py` | what a tag *means* to a checkpoint: `SLOT_ORDER`, `TAG_TYPE_NAMES`, `RATINGS`, `PEOPLE_COUNT_LABELS`, `TagEntry`, `dedupe_count_tags` |
| `fetch.py` | getting one onto disk: `ensure_tagger_checkpoint` (the catalog's `tagger` row through `downloads.ensure`), `ensure_tagger_backbone`, `is_backbone_dir` |

Every value in `schema.py` is baked into `vocab.json` at build time and read back at inference, so
changing one invalidates existing checkpoints. `tests/test_boundary.py` pins all three importable
without torch.

## Checkpoint

Checkpoint dir = `config.json`, `vocab.json`, `rules.yaml`, plus the optional
`thresholds.safetensors`, `groups.yaml` and `sidecar.safetensors` (the file set is spelled once, in
`contract.py`); backbone weights are fetched at load via `_hf.py` (pixai: Apache-2.0, public; dbv4: GPL-3.0, gated, under the user's HF token),
never vendored. `backends.py::build_backend(cfg)` turns `config.json` into the backend object. `data.py::TaggerCheckpoint.from_dir` is the one read of a checkpoint dir.
`dbv4_meta.py` (the constants the ComfyUI node and the GUI import) must stay importable without
torch.

## The backbone

The default backbone is pixai (`pixai_backend.py`: transformers remote code at a pinned commit, 1008² input, 1024-d attention-pool feature for the sidecar). The dbv4 backbone (`dbv4_backend.py`) runs on timm and nothing else. It could also run from an
exported ONNX graph until 2026-09-09: that existed because timm on an Apple CPU was 3.7x slower
than onnxruntime (0.49 s/img against 1.80 fp32, 2.39 bf16), and it went when `_device.py` started
answering `mps`, where torch is 5.7x *faster* than the graph ever was — 87 ms/img against 491, at
2.3e-06 on the scores. Gone with it: `dbv4_onnx.py`, `onnx_export.py`, `cli/export_onnx.py`, the
`tagger_onnx` catalog row, `ANIMA_TAGGER_BACKEND`, and `AnimaTagger.dbv4_runtime` (the autotag
report's `runtime` key). The upstream repo's own `model.onnx` was never usable anyway: its
`embedding` output is the 768-d pooled feature, while the sidecar trains on the 3072-d
`mlp_hidden` from inside timm's `MlpHead`.

What both share — `BackboneOutput` (`Dbv4Output` is the old name), `align_vocab`, `SidecarHead`, `probs_to_logits`, `default_dtype` — is `_backbone.py`, re-exported from `dbv4_backend`; each backend class carries its `feature` name and a class-level `preprocess_image`, which is what `train_sidecar` hands its DataLoader workers (`vision/_decode.py::DecodeDataset`, shared with grouping) instead of dispatching on the kind.

`default_dtype` picks the dtype per device and is the one place that decides: bf16 on CUDA,
float32 everywhere else — including MPS, where bf16 measured *slower* (102 ms/img against 87) and
1.3e-02 off.

## Derived state

`feature_cache.py` owns the backbone hidden-state cache (`backbone_cache_path(kind, arch)`, `<workspace_dir()>/anima_tagger/<backend>/`, resolved per call so it follows the curation home) (a cache built for another manifest is
misaligned row-for-row, so every reader checks the stem list in the safetensors metadata).
`derive_groups.derive_from_args` + `write_merged_groups` are the one groups-derivation path,
shared by `--mode derive_groups --apply` and `build_vocab --derive_groups`.

`stages/_models.py::load_anima_tagger` caches the tagger per `(checkpoint dir, device)` for a
process that runs several stages; `stages.release_models()` empties it.

## Tests

`test_tagger_checkpoint`, `test_tagger_dbv4_backend`,
`test_tagger_vocab_precedence`, `test_tagger_sentinel_groups`, `test_tagger_derive_groups`,
`test_tagger_calibrate_thresholds`, `test_tagger_eval_metrics`; CPU-only unless
`ANIMA_TEST_GPU=1`.
