"""The fp32 residual stream the reader was trained on (``OcrReader.load(stream=…)``).

The trainer (``finetune_vl16_lora.py --stream fp32_lean``, v8) runs the PaddleOCR-VL
base with the residual stream, the norms, RoPE, the tower's embeddings and the
projector in fp32 around bf16 GEMMs and bf16 attention cores; the checkpoint it saves
is bf16. :func:`install` puts a loaded bf16 model on that stream in place.

Every parameter goes to fp32 except the ``nn.Linear`` weights inside a vision block
or an LM decoder layer: those stay bf16 and run as bf16 GEMMs, input rounded and
output cast to the stream's dtype. ``embed_tokens`` and ``lm_head`` keep bf16
weights: the embedding's output is cast up, the head runs as one more bf16 GEMM with
an fp32 output.

``lean=True`` casts up only what is written to the stream: the linears whose output
is added to it (``out_proj`` / ``o_proj``, ``fc2`` / ``down_proj``) return fp32, so a
LoRA delta beside them lands on the stream unrounded; q / k / v, ``fc1``,
``gate_proj`` and ``up_proj`` return the GEMM's bf16 output.

The attention cores run on bf16 q / k / v through a wrapper registered on
transformers' ``sdpa`` and ``flash_attention_2``. The wrapper is process-wide but
casts only for modules :func:`install` marked: another model in the process (the
tagger, SAM3) calls the stock function unchanged.
"""

from __future__ import annotations

import re
from typing import Any

BLOCK = re.compile(r"\.(layers|blocks)\.\d+\.")
WRITERS = ("out_proj", "o_proj", "fc2", "down_proj")
"""The block linears whose output is added to the residual stream."""
MARK = "_anime_tools_fp32_stream"
"""Set on every module of an installed model; the attention wrapper casts only those."""
STREAMS = ("bf16", "fp32_lean", "fp32")
"""``OcrReader.load``'s ``stream`` values: all-bf16 (the default), the lean stream v8
was trained on, the full stream."""

_wrapped = False


def _bf16_linear(m: Any, out: Any = None):
    """``out``: the output's dtype; ``None`` casts back to the input's."""
    import torch
    import torch.nn.functional as F

    def forward(x):
        return F.linear(x.to(torch.bfloat16), m.weight, m.bias).to(out or x.dtype)

    return forward


def _fp32_embedding(m: Any):
    import torch.nn.functional as F

    def forward(ids):
        return F.embedding(ids, m.weight, m.padding_idx).float()

    return forward


def _bf16_attention(orig):
    import torch

    bf = torch.bfloat16

    def attn(module, query, key, value, attention_mask, *args, **kw):
        dt = query.dtype
        if dt == bf or not getattr(module, MARK, False):
            return orig(module, query, key, value, attention_mask, *args, **kw)
        if attention_mask is not None and attention_mask.is_floating_point():
            attention_mask = attention_mask.clamp(min=torch.finfo(bf).min).to(bf)
        o, w = orig(
            module, query.to(bf), key.to(bf), value.to(bf), attention_mask, *args, **kw
        )
        return o.to(dt), w

    return attn


def install(model: Any, *, lean: bool) -> int:
    """Put ``model`` (the bf16 base, before any peft wrap) on the fp32 stream in
    place; returns the number of bf16 block linears."""
    global _wrapped
    import torch
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    bf = torch.bfloat16
    model.float()
    n = 0
    for name, m in model.named_modules():
        setattr(m, MARK, True)
        if isinstance(m, torch.nn.Linear) and BLOCK.search(name + "."):
            m.to(bf)
            writer = name.rsplit(".", 1)[-1] in WRITERS
            # a writer returns fp32 in both forms
            out = torch.float32 if writer else (bf if lean else None)
            m.forward = _bf16_linear(m, out)
            n += 1
    emb, head = model.get_input_embeddings(), model.get_output_embeddings()
    emb.to(bf).forward = _fp32_embedding(emb)
    head.to(bf).forward = _bf16_linear(head, torch.float32)
    if not _wrapped:
        for key in ("sdpa", "flash_attention_2"):
            ALL_ATTENTION_FUNCTIONS.register(
                key, _bf16_attention(ALL_ATTENTION_FUNCTIONS[key])
            )
        _wrapped = True
    return n
