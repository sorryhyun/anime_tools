"""``FastReader`` against ``OcrReader`` on a tiny random PaddleOCR-VL, on the CPU."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from anime_tools.ocr import fast_reader as F
from anime_tools.ocr.reader import PROMPT, SUB_PROMPT, OcrReader

IMAGE, EOS, PAD, VOCAB = 5, 2, 0, 64


def _crop(h, w):
    return np.zeros((h, w, 3), np.uint8)


def test_batches_are_cut_by_area_and_by_patches():
    small, large = _crop(20, 20), _crop(14 * 300, 14 * 100)  # 30,000 patches
    crops = [large, *[small] * 5, large, large]
    got = F.cut_batches(crops, 4, 28 * 28)
    assert got == [[1, 2, 3, 4], [5], [0, 6], [7]]
    assert F.cut_batches([], 4, 28 * 28) == []


class _Proc:
    """Left-padded ``3 image… 7 8`` prompts (``9 8`` for the secondary text), a crop's size
    in patches its grid."""

    tokenizer = SimpleNamespace(
        eos_token_id=EOS, pad_token_id=PAD, decode=lambda ids: " ".join(map(str, ids))
    )

    def apply_chat_template(self, messages, **kw):
        return messages[0]["content"][1]["text"]

    def __call__(self, *, text, images, **kw):
        import torch
        from transformers import BatchFeature

        rng = torch.Generator().manual_seed(0)
        grid = [(1, im.height // 14, im.width // 14) for im in images]
        ask = {PROMPT: 7, SUB_PROMPT: 9}
        rows = [
            [3, *[IMAGE] * (h * w // 4), ask[t], 8]
            for t, (_, h, w) in zip(text, grid, strict=True)
        ]
        n = max(map(len, rows))
        ids = torch.tensor([[PAD] * (n - len(r)) + r for r in rows])
        pixels = [
            torch.randn(h * w, 3, 14, 14, generator=rng.manual_seed(h * w))
            for _, h, w in grid
        ]
        return BatchFeature(
            {
                "input_ids": ids,
                "attention_mask": (ids != PAD).long(),
                "mm_token_type_ids": (ids == IMAGE).int(),
                "pixel_values": torch.cat(pixels),
                "image_grid_thw": torch.tensor(grid),
            }
        )


def _model(attn):
    import torch
    from transformers import PaddleOCRVLConfig, PaddleOCRVLForConditionalGeneration

    cfg = PaddleOCRVLConfig(
        text_config={
            "vocab_size": VOCAB,
            "hidden_size": 32,
            "intermediate_size": 48,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 8,
            "pad_token_id": PAD,
            "eos_token_id": EOS,
            "rope_parameters": {
                "rope_type": "default",
                "rope_theta": 1e4,
                "mrope_section": [2, 1, 1],
            },
        },
        vision_config={
            "hidden_size": 32,
            "intermediate_size": 48,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "image_size": 56,
            "patch_size": 14,
            "spatial_merge_size": 2,
        },
        image_token_id=IMAGE,
        tie_word_embeddings=False,
    )
    cfg._attn_implementation = attn
    torch.manual_seed(3)
    m = PaddleOCRVLForConditionalGeneration(cfg).eval()
    for name, p in m.named_parameters():
        if p.ndim == 2 and "embed" not in name:  # the default init only echoes a token
            torch.nn.init.normal_(p, std=0.4)
    m.generation_config.eos_token_id = EOS
    m.generation_config.pad_token_id = PAD
    return m


@pytest.mark.parametrize("few_left", [0, 1])
def test_reads_are_the_plain_readers(few_left, monkeypatch):
    pytest.importorskip("transformers")
    F._register()
    monkeypatch.setattr("anime_tools.ocr.reader.MAX_NEW_TOKENS", 24)
    monkeypatch.setattr(F, "MAX_NEW_TOKENS", 24)
    kw = {"processor": _Proc(), "device": "cpu", "batch_size": 4, "few_left": few_left}
    crops = [_crop(28 * a, 28 * b) for a, b in [(1, 2), (3, 2), (1, 1), (4, 2), (2, 2)]]
    plain = OcrReader(model=_model("sdpa"), **kw).read_raw_scored(crops)
    lm = {"vision_config": "sdpa", "text_config": F.ATTN}
    fast = F.FastReader(model=_model(lm), **kw)
    got = fast.read_raw_scored(crops)
    assert len({t for t, _ in plain}) > 3  # the crops read apart
    assert len({len(t.split()) for t, _ in plain}) > 1  # and end apart
    assert [t for t, _ in got] == [t for t, _ in plain]
    assert [c for _, c in got] == pytest.approx([c for _, c in plain], abs=1e-3)
    assert fast.read_raw_scored([]) == []
    sub = OcrReader(model=_model("sdpa"), **kw).read_raw_scored(crops, sub=True)
    assert [t for t, _ in sub] != [t for t, _ in plain]
    got = fast.read_raw_scored(crops, sub=True)
    assert [t for t, _ in got] == [t for t, _ in sub]


def test_an_unmerged_lora_is_read_through():
    torch = pytest.importorskip("torch")
    peft = pytest.importorskip("peft")
    F._register()
    kw = {"processor": _Proc(), "device": "cpu", "batch_size": 4}
    crops = [_crop(56, 28), _crop(28, 28), _crop(84, 56)]
    reads = []
    for cls, lm in ((OcrReader, "sdpa"), (F.FastReader, F.ATTN)):
        m = _model({"vision_config": "sdpa", "text_config": lm})
        base = cls(model=m, **kw).read_raw_scored(crops)
        m = peft.get_peft_model(m, peft.LoraConfig(target_modules=["q_proj", "o_proj"]))
        torch.manual_seed(1)
        for n, p in m.named_parameters():
            if "lora_B" in n:
                torch.nn.init.normal_(p, std=0.4)
        reads.append(cls(model=m, merge=False, **kw).read_raw_scored(crops))
        assert [t for t, _ in reads[-1]] != [t for t, _ in base]
    assert [t for t, _ in reads[0]] == [t for t, _ in reads[1]]


def test_the_reader_is_exported():
    from anime_tools.ocr import FastReader

    assert FastReader is F.FastReader and issubclass(FastReader, OcrReader)
    assert FastReader(model=None, processor=None, device="cpu").batch_size == F.BATCH
