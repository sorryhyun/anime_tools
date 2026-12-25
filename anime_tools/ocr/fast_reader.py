"""The manga reader for bulk reads: one compiled decode step for every batch size.

:class:`FastReader` is :class:`~anime_tools.ocr.reader.OcrReader` with another decode loop
behind the same calls (``read_scored``, ``read_pages_scored``, …)::

    reader = FastReader.load(device="cuda")
    reads = reader.read_scored(crops)

It pays from about a thousand crops on: the first read of a process also compiles the step
(5 s on an RTX 5070 Ti, 18 s the first time on a machine). There, 1,024 small crops took 11.3 s
with that and 6.0 s without, against ``OcrReader``'s 9.2 s at the same batch size.
``OcrReader`` needs no compile and is the one for a page at a time.

* The batches are up to :data:`BATCH` crops, cut down for large crops to :data:`PATCHES`
  tower patches, and prepared on a worker thread while the card reads the batch before.
* The first forward (tower, projector, prompt) runs eagerly. Its KV is copied into buffers of
  ``L = prompt + MAX_NEW_TOKENS`` slots (rounded up to :data:`KV_ROUND`), and every later token
  is written in place, so no shape changes between steps. Batch size and L are symbolic in the
  graph: one compile serves every batch.
* The end is checked every :data:`CHECK` steps; tokens past a crop's end are dropped.

The model runs through its own ``forward``. What this module takes from transformers is the
``Cache`` base class, the two attention registries (:func:`_register`) and the model's
``get_rope_index``.
"""

from __future__ import annotations

import inspect
from collections import deque
from collections.abc import Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import cached_property
from typing import Any

from anime_tools.ocr.reader import (
    MAX_NEW_TOKENS,
    OcrReader,
    _by_area,
    resolve_attn,
    token_confidence,
)

BATCH = 192
"""Crops a batch holds at most, unless ``load(batch_size=…)`` says otherwise."""
PATCHES = 65536
"""Tower patches a batch holds at most."""
CHECK = 4
"""Decode steps between two reads of the finished-crop count (each is a GPU sync)."""
KV_ROUND = 64
"""L's rounding: SDPA's mask path guards on ``L % 8``."""
MAX_CROPS = 4096
"""The batch axis's upper bound in the graph; an open range fails Inductor's int32 guards."""
AHEAD = 2
"""Batches prepared ahead of the card."""
ATTN = "anime_tools_shared_kv"
"""The LM's attention implementation (:func:`_register`)."""


def cut_batches(crops: Sequence, size: int, floor: int) -> list[list[int]]:
    """Crop indices in area order, cut into batches of ``size``, halved until a batch of its
    largest crop fits :data:`PATCHES`. ``floor``: the pixels a crop is upscaled to."""
    out: list[list[int]] = []
    last = 0
    for i in _by_area(crops):
        n, p = size, max(crops[i].shape[0] * crops[i].shape[1], floor) / 14**2
        while n > 1 and n * p > PATCHES:
            n //= 2
        if n != last or len(out[-1]) == n:
            out.append([])
            last = n
        out[-1].append(i)
    return out


def _shared_kv_attention(module, query, key, value, attention_mask, **kw):
    """``sdpa``, but a single query token reads the KV without a copy per head: the heads that
    share a KV head become its queries. transformers does so only outside ``torch.compile``."""
    import torch.nn.functional as F
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    if query.shape[2] != 1:
        return ALL_ATTENTION_FUNCTIONS["sdpa"](
            module, query, key, value, attention_mask, **kw
        )
    heads, d, groups = query.shape[1], query.shape[3], key.shape[1]
    # the lean fp32 stream has q and k in fp32, v in bf16
    q = query.reshape(-1, groups, heads // groups, d).to(value.dtype)
    k = key.to(value.dtype)
    o = F.scaled_dot_product_attention(q, k, value, attn_mask=attention_mask)
    return o.reshape(-1, 1, heads, d).to(query.dtype), None


def _register() -> None:
    """Name :func:`_shared_kv_attention` to transformers, with ``sdpa``'s masks."""
    from transformers import AttentionInterface, AttentionMaskInterface
    from transformers.masking_utils import sdpa_mask

    AttentionInterface.register(ATTN, _shared_kv_attention)
    AttentionMaskInterface.register(ATTN, sdpa_mask)


def _slots() -> type:
    """The transformers cache that writes one token's KV to slot ``at`` of fixed buffers."""
    from transformers import Cache

    class Slots(Cache):
        def __init__(self, keys, values, at):
            super().__init__(layers=[])
            self.buffers, self.at = (keys, values), at

        def update(self, key_states, value_states, layer_idx, *args, **kwargs):
            k, v = (b[layer_idx] for b in self.buffers)
            k[:, :, self.at] = key_states.to(k.dtype)
            v[:, :, self.at] = value_states.to(v.dtype)
            return k, v

    return Slots


@dataclass
class FastReader(OcrReader):
    """:class:`~anime_tools.ocr.reader.OcrReader` for bulk reads. ``compile``: compile the
    decode step (on CUDA only); set it before the first read."""

    batch_size: int = BATCH
    compile: bool = True

    @classmethod
    def load(
        cls,
        *,
        device: str | None = None,
        batch_size: int = BATCH,
        attn: str | dict[str, str] | None = None,
        **kw: Any,
    ) -> FastReader:
        """:meth:`OcrReader.load <anime_tools.ocr.reader.OcrReader.load>` with its keywords.
        ``attn`` is the tower's; the LM's is always :data:`ATTN`."""
        from anime_tools._device import resolve_device

        device = resolve_device(device)
        attn = attn or resolve_attn(device)
        tower = attn if isinstance(attn, str) else attn.get("vision_config", "sdpa")
        _register()
        return super().load(
            device=device,
            batch_size=batch_size,
            attn={"vision_config": tower, "text_config": ATTN},
            **kw,
        )

    @cached_property
    def _net(self) -> Any:
        """The transformers model, out of its peft wrap (``merge=False``)."""
        m = self.model
        return m.get_base_model() if hasattr(m, "peft_config") else m

    @cached_property
    def _kv(self) -> str:
        """What ``forward`` calls the KV cache: ``past_key_values`` in older transformers."""
        names = inspect.signature(self._net.forward).parameters
        return "cache" if "cache" in names else "past_key_values"

    @cached_property
    def _next(self) -> Any:
        """:meth:`_step`, compiled where that is asked for."""
        import torch

        self._slots = _slots()  # a class made inside the graph would break it
        if self.compile and str(self.device).startswith("cuda"):
            return torch.compile(self._step)
        return self._step

    def _step(self, tok, pos, at, mask, keys, values):
        """The logits after one token a crop: ``tok`` (B,) at rope position ``pos`` (B,),
        written to slot ``at`` (1,) of ``keys`` / ``values`` (a (B, KV heads, L, D) a layer).
        ``mask`` (B, 1, 1, L) is True on the slots a crop sees, ``at`` among them."""
        return self._net(
            input_ids=tok[:, None],
            position_ids=pos[None, :, None].expand(3, -1, -1),
            attention_mask=mask,
            use_cache=True,
            logits_to_keep=1,
            **{self._kv: self._slots(keys, values, at)},
        ).logits[:, 0]

    def _prepare(self, crops: Sequence, prompt: str) -> dict[str, Any]:
        """The processor batch with its 3D positions, which take a loop over the crops: made
        on the CPU, where ``forward`` would sync the card at each."""
        enc = self._processor_batch(crops, [prompt] * len(crops))
        pos, _ = self._net.model.get_rope_index(
            enc["input_ids"],
            image_grid_thw=enc["image_grid_thw"],
            attention_mask=enc["attention_mask"],
            mm_token_type_ids=enc["mm_token_type_ids"],
        )
        names = ("input_ids", "attention_mask", "pixel_values", "image_grid_thw")
        return {**{k: enc[k] for k in names}, "position_ids": pos}

    def _prepared(
        self, crops: Sequence, batches: list[list[int]], prompt: str
    ) -> Iterator[tuple[list[int], dict[str, Any]]]:
        with ThreadPoolExecutor(1) as pool:
            jobs: deque = deque()
            for i, idx in enumerate(batches):
                for b in batches[i + len(jobs) : i + AHEAD + 1]:
                    part = [crops[j] for j in b]
                    jobs.append(pool.submit(self._prepare, part, prompt))
                yield idx, jobs.popleft().result()

    def _read_batch(
        self, inputs: dict[str, Any], ends: Any, skip: set, few_left: int
    ) -> list[tuple[str, float] | None]:
        """One prepared batch's ``(text, confidence)`` in its order, ``None`` for a crop the
        batch closed on (at most ``few_left``)."""
        import torch

        dyn, dev = torch._dynamo, self.device
        inputs = {k: v.to(dev) for k, v in inputs.items()}
        out = self._net(**inputs, use_cache=True, logits_to_keep=1)
        logits = out.logits[:, -1]
        crops, n = inputs["input_ids"].shape
        size = max(crops, 2)  # a batch of 1 would be a graph of its own
        L = -(-(n + MAX_NEW_TOKENS) // KV_ROUND) * KV_ROUND
        mask = torch.zeros(size, 1, 1, L, dtype=torch.bool, device=dev)
        mask[:crops, 0, 0, :n] = inputs["attention_mask"].bool()
        mask[crops:, 0, 0, 0] = True
        pos = torch.zeros(size, dtype=torch.long, device=dev)
        pos[:crops] = inputs["position_ids"][0, :, -1] + 1
        keys, values = [], []
        for layer in out[self._kv].layers:
            for src, dst in ((layer.keys, keys), (layer.values, values)):
                # the attention core is bf16 on every stream (_stream.py); zeros: a NaN in
                # an unwritten slot passes the mask (0 x NaN)
                dtype = src.dtype if self.stream == "bf16" else torch.bfloat16
                buf = src.new_zeros(size, src.shape[1], L, src.shape[3], dtype=dtype)
                buf[:crops, :, :n] = src
                dst.append(buf)
        del out, layer, src
        for u in (mask, *keys, *values):
            dyn.mark_dynamic(u, 0, min=2, max=MAX_CROPS)
            dyn.maybe_mark_dynamic(u, 3 if u is mask else 2)
        if size > crops:
            logits = torch.cat([logits, logits[:1]])
        done = torch.zeros(size, dtype=torch.bool, device=dev)
        done[crops:] = True
        slots = torch.arange(n, L, device=dev)
        toks, probs = [], []
        for i in range(MAX_NEW_TOKENS):
            s = logits.float()
            tok = s.argmax(-1)
            toks.append(tok)
            probs.append(s.log_softmax(-1).gather(1, tok[:, None])[:, 0].exp())
            done |= torch.isin(tok, ends)
            if i + 1 == MAX_NEW_TOKENS:
                break
            if (i + 1) % CHECK == 0 and int((~done).sum()) <= few_left:
                break
            at = slots[i : i + 1]
            mask.index_fill_(3, at, True)
            p = pos + i
            for u in (tok, p):
                dyn.mark_dynamic(u, 0, min=2, max=MAX_CROPS)
            logits = self._next(tok, p, at, mask, keys, values)
        capped = len(toks) == MAX_NEW_TOKENS
        ended = done.tolist()
        rows = torch.stack(toks, 1).tolist(), torch.stack(probs, 1).tolist()
        reads: list[tuple[str, float] | None] = []
        for r in range(crops):
            if not (ended[r] or capped):
                reads.append(None)
                continue
            ids, conf = token_confidence(rows[0][r], rows[1][r], skip)
            reads.append((self.processor.tokenizer.decode(ids).strip(), conf))
        return reads

    def read_raw_scored(
        self, crops: Sequence, *, few_left: int | None = None, sub: bool = False
    ) -> list[tuple[str, float]]:
        """:meth:`OcrReader.read_raw_scored <anime_tools.ocr.reader.OcrReader.read_raw_scored>`
        through the compiled step, with its ``few_left`` and ``sub``."""
        import torch

        k = self.few_left if few_left is None else few_left
        tok = self.processor.tokenizer
        eos = self._net.generation_config.eos_token_id
        eos = eos if isinstance(eos, list) else [eos]
        ends = torch.tensor(
            sorted({tok.eos_token_id, *eos} - {None}), device=self.device
        )
        skip = {tok.eos_token_id, tok.pad_token_id}
        out: list[tuple[str, float]] = [("", 0.0)] * len(crops)
        again: list[int] = []
        batches = cut_batches(crops, self.batch_size, self.min_edge)
        prompt = self.sub_prompt if sub else self.prompt
        with torch.no_grad():  # an inference tensor cannot be marked dynamic
            for idx, inputs in self._prepared(crops, batches, prompt):
                few = k if len(idx) >= 4 * k else 0
                reads = self._read_batch(inputs, ends, skip, few)
                for i, r in zip(idx, reads, strict=True):
                    if r is None:
                        again.append(i)
                    else:
                        out[i] = r
        if again:
            rest = self.read_raw_scored([crops[i] for i in again], few_left=0, sub=sub)
            for i, r in zip(again, rest, strict=True):
                out[i] = r
        return out


__all__ = ["ATTN", "BATCH", "PATCHES", "FastReader", "cut_batches"]
