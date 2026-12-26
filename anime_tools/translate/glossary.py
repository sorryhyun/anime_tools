"""A work's glossary, ``terms.tsv`` beside its page: JA, KO, how often the work has it, a note.
Torch-free.

The file is written once (:func:`draft`) and is the user's from then on. A line that opens with
``#`` is a candidate and is not used.

* Used: the names of the series the work is of. The series is named by the caller, or read off
  the full names in the text (:func:`series_of`).
* Candidates: names that may be plain words, recurring words that are not plain ones
  (:func:`plain`) with the translator's own reading of them, and the furigana.

``data/names_ja_ko.jsonl`` is Wikidata's (CC0): every fictional character with a Japanese and a
Korean label and a work it is in, fetched 2026-12-25.
"""

from __future__ import annotations

import json
import re
import unicodedata
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from functools import cache
from pathlib import Path
from typing import Any

TERMS_NAME = "terms.tsv"
NAMES = Path(__file__).parent / "data" / "names_ja_ko.jsonl"
MIN_COUNT = 3
"""How often a word has to be in the work to be a candidate."""
MAX_WORDS = 30
"""How many recurring words the draft lists, the most frequent first."""

_KANJI = "一-龯々〆ヶ"
_WORD = re.compile(f"[{_KANJI}]{{2,6}}|[ァ-ヴー]{{3,}}")
_RUBY = re.compile(f"([{_KANJI}A-Za-z]+)<rt>(.*?)</rt>")
_VARIANTS = re.compile("[\U000e0100-\U000e01ef\ufe00-\ufe0f]")
_PAREN = re.compile(r"\s*[(（].*?[)）]\s*$")

Table = dict[str, tuple[str, str]]
"""JA -> (KO, the full name it is of)."""


def flat(text: str) -> str:
    """``text`` without its whitespace: a name may be broken over two lines."""
    return "".join(text.split())


def _clean(label: str) -> str:
    return _PAREN.sub("", _VARIANTS.sub("", label)).strip()


@cache
def names(path: Path = NAMES) -> tuple[dict[str, Any], ...]:
    """The characters: ``ja``, ``ko`` and the titles of their ``works``."""
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        rows.append({"ja": _clean(r["ja"]), "ko": _clean(r["ko"]), "works": r["works"]})
    return tuple(rows)


def found(text: str, table: Mapping[str, str]) -> list[tuple[str, str]]:
    """The entries ``text`` holds, the longest first; a part inside a longer entry is left out."""
    hit = []
    for ja in sorted(table, key=len, reverse=True):
        if ja in text:
            hit.append((ja, table[ja]))
            text = text.replace(ja, "\n")
    return hit


# ---- the series ---------------------------------------------------------


def _titles(row: Mapping) -> set[str]:
    return {t for w in row["works"] if (t := w.get("ja") or w.get("en"))}


def series_of(text: str, rows: Sequence[Mapping]) -> list[str]:
    """The series most of the full names in ``text`` are of; its spin-offs share the count. A
    full name is long enough to be nothing else: two words in Korean, four characters in
    Japanese."""
    n = Counter(
        t
        for r in rows
        if len(r["ja"]) >= 4 and len(r["ko"].split()) == 2 and r["ja"] in text
        for t in _titles(r)
    )
    top = max(n.values(), default=0)
    return sorted(t for t, k in n.items() if k == top)


def _title_key(title: str | None) -> str:
    return re.sub(r"[\W_]", "", unicodedata.normalize("NFKC", title or "")).lower()


def series_named(name: str, rows: Sequence[Mapping]) -> list[str]:
    """The series whose Japanese, Korean or English title holds ``name``; a short one (k-on)
    stands in too many titles and has to be the whole of it."""
    want = _title_key(name)
    if not want:
        return []
    hit = set()
    for w in (w for r in rows for w in r["works"]):
        keys = [_title_key(w.get(k)) for k in ("ja", "ko", "en")]
        if (any(want in k for k in keys) if len(want) >= 6 else want in keys) and (
            title := w.get("ja") or w.get("en")
        ):
            hit.add(title)
    return sorted(hit)


def _family_end(ja: str, text: str) -> int | None:
    """Where the family name ends: at the change of script (神崎|アオイ), else where ``text`` has
    the given name on its own most often."""
    if m := re.match(f"[{_KANJI}]+(?=[ぁ-んァ-ヴ]+$)", ja):
        return m.end()
    if not re.fullmatch(f"[{_KANJI}]{{3,}}", ja):
        return None

    def alone(i: int) -> int:
        return len(re.findall(f"(?<!{ja[i - 1]}){ja[i:]}", text))

    best = max(range(1, len(ja) - 1), key=lambda i: (alone(i), i == 2))
    return best if alone(best) else 2


def of_series(text: str, rows: Sequence[Mapping], series: Iterable[str]) -> Table:
    """The names of ``series`` that ``text`` holds, whole or in part."""
    table: Table = {}
    wanted = set(series)
    for r in rows:
        if not _titles(r) & wanted:
            continue
        ja, full = r["ja"], r["ko"]
        if len(ja) >= 2:  # 星 and 白 are names too
            table[ja] = (full, full)
        ko = full.split()
        if len(ko) != 2:
            continue
        cut = re.split("[・ 　=＝]", ja)
        if len(cut) != 2:
            i = _family_end(ja, text)
            cut = [ja[:i], ja[i:]] if i else []
        for j, k in zip(cut, ko, strict=False):
            # two kana are too often something else
            if len(j) >= 2 and not re.fullmatch("[ぁ-んァ-ヴー]{2}", j):
                table.setdefault(j, (k, full))
    return {j: table[j] for j, _ in found(text, {j: k for j, (k, _) in table.items()})}


# ---- the candidates -----------------------------------------------------


@cache
def _tokenizer() -> Any:
    from sudachipy import Dictionary

    return Dictionary(dict="small").create()


def plain(word: str) -> bool:
    """One word of Sudachi's dictionary that is no proper noun (地方, 出来), or a pronoun (俺達).
    A work's own terms come apart (赫刀) or are not in it; one that is a plain word too (呼吸) goes
    with them."""
    m = _tokenizer().tokenize(word)
    pos = [x.part_of_speech() for x in m]
    if pos[0][0] == "代名詞":
        return all(p[0] == "接尾辞" for p in pos[1:])
    return len(m) == 1 and not m[0].is_oov() and pos[0][1] != "固有名詞"


def words(text: str, table: Iterable[str]) -> list[str]:
    """The kanji and katakana words ``text`` keeps using, less what ``table`` has and the
    :func:`plain` ones."""
    for ja in sorted(table, key=len, reverse=True):
        text = text.replace(ja, "\n")
    n = Counter(_WORD.findall(text))
    often = [w for w, k in n.most_common() if k >= MIN_COUNT and not plain(w)]
    return often[:MAX_WORDS]


def rubies(texts: Iterable[str]) -> Counter[tuple[str, str]]:
    """(word, reading) of the furigana in ``texts``, which keep their ``<rt>`` markup."""
    return Counter(x for t in texts for x in _RUBY.findall(flat(t)))


def _may_be_a_word(ja: str, full: str) -> bool:
    """先生 is a character's name in Blue Archive."""
    return len(ja) == 2 and len(full.split()) == 1


# ---- the file -----------------------------------------------------------


def draft(
    path: Path,
    text: str,
    table: Table,
    recurring: Iterable[tuple[str, str]] = (),
    readings: Mapping[tuple[str, str], int] | None = None,
) -> None:
    """Write ``terms.tsv``. ``table``: :func:`of_series`'s; ``recurring``: (word, the
    translator's Korean); ``readings``: :func:`rubies`'s."""

    def row(*cells: object) -> str:
        return "\t".join(flat_cell(c) for c in cells) + "\n"

    def flat_cell(cell: object) -> str:
        return " ".join(str(cell).split())

    used = {j: x for j, x in table.items() if not _may_be_a_word(j, x[1])}
    out = [
        "# 이 작품의 용어집: 일본어, 한국어, 나온 횟수, 메모 (탭으로 구분)\n",
        "# '#'로 시작하는 줄은 후보라서 쓰지 않습니다. 쓰려면 '#'을 지우고 한국어를 고치세요.\n",
        "# 고친 뒤: python -m anime_tools.translate <폴더> --again\n",
    ]
    out += [row(j, k, text.count(j), f"위키데이터: {m}") for j, (k, m) in used.items()]
    out.append("#\n# 일반 단어일 수도 있는 이름\n")
    out += [
        row(f"#{j}", k, text.count(j), f"위키데이터: {m}")
        for j, (k, m) in table.items()
        if j not in used
    ]
    out.append("#\n# 자주 나오는 단어와 번역기가 낸 번역\n")
    out += [row(f"#{j}", k, text.count(j)) for j, k in recurring]
    out.append("#\n# 후리가나\n")
    ranked = Counter(readings or {}).most_common()
    out += [row(f"#{w}", "", k, f"읽기: {r}") for (w, r), k in ranked]
    path.write_text("".join(out), encoding="utf-8")


def load(path: Path) -> dict[str, str]:
    """The entries in use, JA -> KO."""
    table = {}
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        cells = [c.strip() for c in line.split("\t")]
        if len(cells) >= 2 and cells[0] and cells[1] and not cells[0].startswith("#"):
            table[flat(cells[0])] = cells[1]
    return table
