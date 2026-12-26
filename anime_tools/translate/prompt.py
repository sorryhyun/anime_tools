"""What the translator is asked, word for word. Stdlib only.

The LoRA was trained on these two prompts, so they are part of the model: a trainer builds its
pairs through :func:`prompt` rather than spelling them again.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

PLAIN = (
    "Translate the following text into Korean. Note that you should only output the "
    "translated result without any additional explanation:\n\n{ja}"
)
PAGE = (
    "[Background Information]\n{page}\n\nPlease translate the following text into Korean, "
    "taking the provided background information into consideration.\n\n[Source Text]\n{ja}"
)
TERMS = "Reference the following translations:\n{rows}\n"
"""The model card's terminology prompt, in front of either of the two."""
MAX_PAGE_CROPS = 40
"""The crops of a page that go in as background."""


@dataclass(frozen=True)
class Ask:
    """One text to translate. ``page``: the main text of every crop of its page, in reading
    order, its own among them. ``terms``: the (JA, KO) glossary entries it may need."""

    ja: str
    page: tuple[str, ...] = ()
    terms: tuple[tuple[str, str], ...] = ()


def prompt(ja: str, page: Sequence[str] = (), terms: Sequence = ()) -> str:
    """The user turn for ``ja``. A page with no other crop gives no background."""
    head = ""
    if terms:
        head = TERMS.format(rows="".join(f"{j} translates to {k}\n" for j, k in terms))
    if len(page) > 1:
        return head + PAGE.format(page="\n\n".join(page[:MAX_PAGE_CROPS]), ja=ja)
    return head + PLAIN.format(ja=ja)
