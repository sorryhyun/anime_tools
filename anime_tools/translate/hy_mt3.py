"""The translator: Hy-MT3-7B with a LoRA on manga balloons, merged and in int8.

:meth:`Translator.load` reads one int8 file (ComfyUI's ``int8_tensorwise`` + ``convrot`` format,
catalog row ``manga_translator``) onto comfy-kitchen's W8A8 kernel: 7 GB on the card, no base
weights and no quantising. A layer's seven linears become four kernel calls, and the token table is
the int8 output head read by row, so it is on the card once.

:meth:`Translator.translate` is greedy over transformers' continuous batching. Every crop of a page
carries the page as background, and those share its KV.

Needs an NVIDIA card and the ``translate`` extra (``comfy-kitchen``, transformers 5.26).
"""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from anime_tools.downloads import HY_MT3_WEIGHTS
from anime_tools.translate.prompt import Ask, prompt
from anime_tools.translate.requests import TranslatorUnavailable

GROUP = 256
"""Columns ConvRot rotates together."""
ROWS = 16
"""Rows a kernel call is padded to a multiple of (the kernel takes multiples of 4)."""
KV_PAGE = 32
"""Tokens a KV block. Crops share whole blocks, and a prompt averages 400 tokens."""
STEP_TOKENS = 8192
"""Tokens a step, prompts included."""
ROW = "manga_translator"


def check_available(device: str) -> None:
    """Raise :class:`TranslatorUnavailable` before anything is loaded."""
    if not str(device).startswith("cuda"):
        raise TranslatorUnavailable(
            f"the translator needs an NVIDIA card (cuda), not {device!r}"
        )
    try:
        import comfy_kitchen  # noqa: F401
        import sudachipy  # noqa: F401 - the glossary's, wanted once the pages are read
        from transformers import ContinuousBatchingConfig

        if "page_size" not in ContinuousBatchingConfig.__dataclass_fields__:
            raise ImportError("transformers is older than 5.26")
    except ImportError as e:
        raise TranslatorUnavailable(
            f"the translator's packages are missing ({e}): install anime-tools[translate]"
        ) from e


def resolve_attn(device: str) -> str:
    """FlashAttention where it is installed, else ``sdpa``."""
    from anime_tools.ocr.reader import resolve_attn as reader_attn

    return "sdpa" if reader_attn(device) == "sdpa" else "flash_attention_2"


# ---- int8 modules -------------------------------------------------------


class Int8Linear(torch.nn.Module):
    """Linears that read the same input as one kernel call, their rows one under the other, each
    row on its own scale. ``act="swiglu"``: the input is ``[gate | up]`` and the kernel takes
    silu(gate) * up itself."""

    def __init__(self, parts: Sequence[tuple[torch.Tensor, torch.Tensor]], act=None):
        super().__init__()
        weight = torch.cat([w for w, _ in parts])
        scale = torch.cat([s for _, s in parts])
        self.rows = len(weight)
        pad = -self.rows % ROWS
        if pad:
            weight = torch.nn.functional.pad(weight, (0, 0, 0, pad))
            scale = torch.nn.functional.pad(scale, (0, 0, 0, pad), value=1.0)
        self.register_buffer("weight", weight, persistent=False)
        self.register_buffer("scale", scale, persistent=False)
        self.act = act

    def forward(self, x):
        import comfy_kitchen

        y = comfy_kitchen.int8_linear(
            x,
            self.weight,
            self.scale,
            out_dtype=torch.bfloat16,
            convrot=True,
            convrot_groupsize=GROUP,
            input_act=self.act,
        )
        return y[..., : self.rows]


class Int8Embedding(torch.nn.Module):
    """The token table read from the int8 output head it is tied to: a row, scaled and rotated
    back."""

    def __init__(self, head: Int8Linear):
        super().__init__()
        self.head = head

    def forward(self, ids):
        from comfy_kitchen.backends.eager.quantization import rotate_int8_convrot_weight

        w = self.head.weight[ids].float() * self.head.scale[ids]
        flat = rotate_int8_convrot_weight(w.reshape(-1, w.shape[-1]), GROUP)
        return flat.reshape(w.shape).bfloat16()


class FusedMLP(torch.nn.Module):
    def __init__(self, gate, up, down):
        super().__init__()
        self.gate_up = Int8Linear([gate, up])
        self.down = Int8Linear([down], act="swiglu")

    def forward(self, x):
        return self.down(self.gate_up(x))


def _fused_attention() -> type:
    """transformers' attention with Q, K and V from one kernel call."""
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    from transformers.models.hunyuan_v1_dense import modeling_hunyuan_v1_dense as hy

    class FusedAttention(hy.HunYuanDenseV1Attention):
        def fuse(self, q, k, v, o) -> None:
            self.widths = [len(w) for w, _ in (q, k, v)]
            self.qkv = Int8Linear([q, k, v])
            del self.q_proj, self.k_proj, self.v_proj
            self.o_proj = Int8Linear([o])

        def forward(
            self, hidden_states, position_embeddings, attention_mask, cache=None, **kw
        ):
            shape = hidden_states.shape[:-1]
            q, k, v = (
                t.view(*shape, -1, self.head_dim).transpose(1, 2)
                for t in self.qkv(hidden_states).split(self.widths, -1)
            )
            q, k = hy.apply_rotary_pos_emb(q, k, *position_embeddings)
            q, k = self.query_layernorm(q), self.key_layernorm(k)
            if cache is not None:
                k, v = cache.update(k, v, self.layer_idx, kwargs=kw)
            attend = ALL_ATTENTION_FUNCTIONS.get_interface(
                self.config._attn_implementation, hy.eager_attention_forward
            )
            o, weights = attend(
                self, q, k, v, attention_mask, dropout=0.0, scaling=self.scaling, **kw
            )
            return self.o_proj(o.reshape(*shape, -1).contiguous()), weights

    return FusedAttention


# ---- the model ----------------------------------------------------------


def load_model(folder: Path, device: str, attn: str) -> Any:
    """transformers' model with its weights from ``folder``'s int8 file."""
    from safetensors import safe_open
    from transformers import AutoConfig, AutoModelForCausalLM

    # the shipped config asks for an attention dropout, which FlashAttention may not have
    config = AutoConfig.from_pretrained(folder, attention_dropout=0.0)
    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(
            config, dtype=torch.bfloat16, attn_implementation=attn
        )
    # its frequencies are computed, not in the file
    model.model.rotary_emb = type(model.model.rotary_emb)(config=model.config)
    fused = _fused_attention()
    with safe_open(folder / HY_MT3_WEIGHTS, "pt", device=str(device)) as f:

        def int8(name: str) -> tuple[torch.Tensor, torch.Tensor]:
            conf = json.loads(bytes(f.get_tensor(f"{name}.comfy_quant").tolist()))
            if not conf.get("convrot") or conf.get("convrot_groupsize") != GROUP:
                raise ValueError(f"{folder}: {name} is in another int8 format ({conf})")
            return f.get_tensor(f"{name}.weight"), f.get_tensor(f"{name}.weight_scale")

        model.lm_head = Int8Linear([int8("model.embed_tokens")])
        model.model.embed_tokens = Int8Embedding(model.lm_head)
        for i, layer in enumerate(model.model.layers):
            at = f"model.layers.{i}"
            attention = layer.self_attn
            attention.__class__ = fused
            attention.fuse(*(int8(f"{at}.self_attn.{x}_proj") for x in "qkvo"))
            layer.mlp = FusedMLP(
                *(int8(f"{at}.mlp.{x}_proj") for x in ("gate", "up", "down"))
            )
        for name, p in list(model.named_parameters()):  # the norms
            owner, _, leaf = name.rpartition(".")
            weight = f.get_tensor(name).to(p.dtype)
            setattr(model.get_submodule(owner), leaf, torch.nn.Parameter(weight, False))
    return model.to(device).eval()


@dataclass
class Translator:
    """The model, loaded once."""

    model: Any
    tokenizer: Any
    slots: int = 128
    kv_share: float = 0.6

    @classmethod
    def load(
        cls,
        *,
        device: str | None = None,
        model_dir: str | Path | None = None,
        attn: str | None = None,
        slots: int = 128,
        kv_share: float = 0.6,
    ) -> Translator:
        """``model_dir``: another folder in the row's layout, taken as it is. ``slots``: texts at
        once. ``kv_share``: of the free VRAM, for the KV cache."""
        from transformers import AutoTokenizer

        from anime_tools._device import resolve_device
        from anime_tools.downloads import ensure

        device = resolve_device(device)
        check_available(device)
        folder = Path(model_dir) if model_dir else ensure(ROW)
        if not (folder / HY_MT3_WEIGHTS).is_file():
            raise FileNotFoundError(f"no {HY_MT3_WEIGHTS} in {folder}")
        return cls(
            model=load_model(folder, device, attn or resolve_attn(device)),
            tokenizer=AutoTokenizer.from_pretrained(folder),
            slots=slots,
            kv_share=kv_share,
        )

    def encode(self, ask: Ask) -> list[int]:
        text = self.tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt(ask.ja, ask.page, ask.terms)}],
            add_generation_prompt=True,
            tokenize=False,
        )
        return self.tokenizer(text, add_special_tokens=False).input_ids

    @torch.no_grad()
    def translate(
        self, asks: Sequence[Ask], progress: Callable[[int, int], None] | None = None
    ) -> list[str]:
        """The Korean of each, line breaks kept. ``progress``: called with (done, all)."""
        from transformers import ContinuousBatchingConfig, GenerationConfig

        if not asks:
            return []
        eos = self.tokenizer.eos_token_id
        generation = GenerationConfig(
            do_sample=False, eos_token_id=eos, pad_token_id=self.tokenizer.pad_token_id
        )
        batching = ContinuousBatchingConfig(
            max_requests_per_batch=self.slots,
            max_batch_tokens=STEP_TOKENS,
            max_memory_percent=self.kv_share,
            use_cuda_graph=False,
            # else sdpa becomes a FlashAttention binary fetched from the Hub and run
            auto_switch_to_flash=False,
            page_size=KV_PAGE,
            max_blocks_per_request=0,  # FlashAttention's block table takes blocks of 256
        )
        out = [""] * len(asks)
        done = 0
        with self.model.continuous_batching_context_manager(
            generation, continuous_batching_config=batching
        ) as manager:
            for i in schedule(asks):
                manager.add_request(
                    self.encode(asks[i]),
                    str(i),
                    24 + 2 * len(asks[i].ja),
                    eos_token_id=eos,
                )
            for r in manager:  # ends early only when the generating thread has died
                if r.error:
                    raise RuntimeError(f"text {r.request_id}: {r.error}")
                text = self.tokenizer.decode(
                    r.generated_tokens, skip_special_tokens=True
                )
                lines = (x.strip() for x in text.split("\n"))
                out[int(r.request_id)] = "\n".join(x for x in lines if x)
                done += 1
                if progress is not None:
                    progress(done, len(asks))
                if done == len(asks):
                    break
        if done < len(asks):
            raise RuntimeError(f"generation stopped at {done} of {len(asks)} texts")
        return out


def schedule(asks: Sequence[Ask]) -> list[int]:
    """The order the texts go in: one of each page before all the others, so that its background's
    KV is there to share, and the pages with the longest texts first, or one long text runs on
    alone at the end."""
    longest: dict[tuple[str, ...], int] = {}
    for a in asks:
        longest[a.page] = max(longest.get(a.page, 0), len(a.ja))
    order = sorted(
        range(len(asks)),
        key=lambda i: (longest[asks[i].page], asks[i].page, len(asks[i].ja)),
        reverse=True,
    )
    first: dict[tuple[str, ...], int] = {}
    for i in order:
        first.setdefault(asks[i].page, i)
    lead = set(first.values())
    return sorted(order, key=lambda i: i not in lead)


__all__ = [
    "Translator",
    "TranslatorUnavailable",
    "check_available",
    "load_model",
    "schedule",
]
