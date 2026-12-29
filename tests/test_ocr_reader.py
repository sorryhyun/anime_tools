"""The manga OCR reader's weight-free half: the decode guard, the crop geometry,
and the catalog rows its loader reads. Nothing here loads the model."""

from __future__ import annotations

import numpy as np
import pytest

from anime_tools import downloads as DL
from anime_tools.ocr import reader

# ---- the decode guard ---------------------------------------------------


def test_the_guard_is_torch_free():
    import subprocess
    import sys

    code = (
        "import sys, anime_tools.ocr.reader as s; s.guard('ぱんぱん', 40, 120); "
        "assert 'torch' not in sys.modules, 'torch imported'"
    )
    r = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    assert r.returncode == 0, r.stderr


def test_a_timetable_passes_the_guard():
    text = (
        "05:30 기상 06:30 출근 06:50 메이크업 07:30 아침 회의 "
        "08:00 「안녕하세요week」 방송 09:55 「안녕하세요week」 종료 "
        "10:15 「안녕하세요week」 반성회 10:45 사무활동 12:00 중식"
    )
    assert reader.guard(text, 233, 236) is not None


def test_is_latin_reads_the_letters_only():
    assert reader.is_latin("Mh! Mh!♡ 100")
    assert not reader.is_latin("100♡…")
    assert not reader.is_latin("Kiss たらっ")
    assert not reader.is_latin("괜찮아")


def test_the_length_cap_follows_the_crop_area():
    # A two-glyph crop sits at the floor; a five-glyph column and a balloon
    # block cap well above what they hold.
    assert reader.length_cap(30, 60) == reader.MIN_LENGTH_CAP
    assert reader.length_cap(40, 200) == 41
    assert reader.length_cap(300, 300) == 459
    assert reader.length_cap(0, 0) == reader.MIN_LENGTH_CAP
    # A Latin letter takes half a CJK square.
    assert reader.length_cap(40, 200, latin=True) == 82


def test_the_guard_rejects_empty_and_overlong_reads():
    assert reader.guard("", 40, 120) is None
    assert reader.guard("   ", 40, 120) is None
    assert reader.guard("ぐく" + "ー" * 30, 40, 120) is None  # 32 on a 12 cap
    # 20 distinct characters on a two-glyph crop: no repetition, too long.
    assert reader.guard("あいうえおかきくけこさしすせそたちつてと", 40, 80) is None
    # The same read on a column that could hold it passes.
    assert reader.guard("あいうえおかきくけこさしすせそたちつてと", 40, 400) is not None
    # A scanlation balloon over the CJK cap of its crop fits the Latin one.
    assert reader.guard("Yesterday's video was amazing.", 60, 64) is not None


def test_the_guard_drops_ruby_unless_asked():
    read = "本当<rt>ほんとう</rt>に\n大丈夫<rt>だいじょうぶ</rt>?"
    assert reader.strip_rt(read) == "本当に\n大丈夫?"
    assert reader.strip_rt("帰<rt>かえ") == "帰かえ"  # a tag a cut-off decode left open
    # an open tag keeps the text up to the next pair
    assert (
        reader.strip_rt("はぁ<rt>アリナ\n射精<rt>で</rt>そう") == "はぁアリナ\n射精そう"
    )
    assert reader.guard(read, 60, 120) == "本当に\n大丈夫?"
    assert reader.guard(read, 60, 120, ruby=True) == read
    # only a reading: nothing to keep
    assert reader.guard("<rt>ほんとう</rt>", 60, 60) is None
    # the markup is left out of the length test: 7 glyphs on a 12 cap
    assert (
        reader.guard("大丈夫<rt>だいじょうぶ</rt>です", 20, 20, ruby=True) is not None
    )


def test_the_guard_normalises_what_it_keeps():
    # The emoji heart (+ variation selector) → ♥, the filled heart kept apart
    # from ♡ (test_hearts_stay_apart_unless_folded); whitespace runs inside a
    # line → one space; VL's LaTeX measurement wrapping stripped.
    assert reader.guard("びく❤️", 40, 120) == "びく♥"
    assert reader.guard("あ・・・っ♥", 40, 160) == "あ…っ♥"
    # A line break is kept as one \n, a blank line dropped, a run of spaces
    # inside a line one space.
    assert reader.guard("ぱんッ\n\nぱんッ", 80, 120) == "ぱんッ\nぱんッ"
    assert (
        reader.guard(" 최근  제게 \r\n 보내는 관심이\n", 300, 120)
        == "최근 제게\n보내는 관심이"
    )
    assert reader.guard("身長: \\( 156 \\, cm \\)", 300, 40) == "身長: 156 cm"
    # A native ♡ is kept as read — the reader emits it itself.
    assert reader.guard("ぱん♡", 40, 120) == "ぱん♡"
    # Every circle → ○; Latin O stays.
    assert reader.guard("○○바이러스", 80, 120) == "○○바이러스"
    assert reader.guard("オ〇ニー ◯二〇三六年", 300, 120) == "オ○ニー ○二○三六年"
    assert reader.guard("O자키군", 80, 120) == "O자키군"
    # Every cross → ×; Latin x / X stays.
    assert reader.guard("☓☓☓と☓×✕", 300, 120) == "×××と×××"
    assert reader.guard("X파일 2x", 300, 120) == "X파일 2x"


@pytest.mark.parametrize(
    ("raw", "norm"),
    [
        ("はひ・・・・・・", "はひ…"),
        ("え...な...ない......", "え…な…ない…"),
        ("結ばれた二人は......♡", "結ばれた二人は…♡"),
        ("もう‥‥だめ", "もう…だめ"),
        ("1.5倍", "1.5倍"),  # one dot is not an ellipsis
        ("赤・青", "赤・青"),  # nor is one middle dot
    ],
)
def test_every_dot_run_is_one_ellipsis(raw, norm):
    assert reader.normalize_read(raw) == norm


@pytest.mark.parametrize(
    ("raw", "folded"),
    [
        ("ええーーーっ!?", "ええーっ!?"),
        ("でも――", "でもー"),
        ("やっだ──っ", "やっだーっ"),
        ("も－ーう", "もーう"),
        ("―――?", "ー?"),
        ("!!―!", "!!ー!"),
        ("夢ーーー", "夢ー"),
        ("ケーキ", "ケーキ"),
        ("むうーーー~~", "むうー~"),
        ("せっかく詰めたのに〰〰", "せっかく詰めたのに~"),
        ("ピンポ〰ン", "ピンポ~ン"),
        ("なっ…成島〜～", "なっ…成島~"),
        # kanji alone, and Chinese with it: the long mark
        ("二年前──…", "二年前ー…"),
        ("——全部剪掉吧?", "ー全部剪掉吧?"),
        ("NO――!!", "NOー!!"),
        ("747-400D", "747-400D"),
        ("Ｇ－3!!", "Ｇ-3!!"),
        ("Just--do", "Just-do"),
        # a read holding Hangul keeps the hyphen
        ("짜안―\n손님용", "짜안-\n손님용"),
        ("만세--!", "만세-!"),
        ("하ー아", "하ー아"),
    ],
)
def test_a_drawn_out_line_is_one_glyph(raw, folded):
    assert reader.fold_drawn_lines(raw) == folded
    assert reader.fold_drawn_lines(folded) == folded


def test_the_guard_folds_after_its_tests():
    assert reader.guard("ええーーーっ", 60, 200) == "ええーっ"


@pytest.mark.parametrize(
    "text",
    [
        # The two sincos blocks the first guard threw away (2026-09-07): the
        # dots held the trigram ``...`` four times over.
        "結ばれた二人は甘いロゾけを交わすんです......",
        "ふ...ぉ...フゥ......♡これから孕むまで毎日使ってやるからな♡",
        "はひ・・・・・・っ",
        "...あ............いや...寝たフリだな...これ.........",
    ],
)
def test_a_pause_passes_the_guard(text):
    assert reader.guard(text, 130, 300) is not None


def test_a_hundred_dots_alone_collapse_to_one():
    # One ellipsis, and no letter, so ``has_script`` drops it.
    from anime_tools.ocr.reread import has_script

    read = reader.guard("・" * 100, 60, 60)
    assert read == reader.ELLIPSIS and not has_script(read)


# ---- the crop geometry --------------------------------------------------


def test_pad_box_grows_by_the_longer_side_and_clips():
    assert reader.pad_box((10, 10, 20, 110), 200, 200, 0.12) == (0, 0, 32, 122)
    assert reader.pad_box((190, 5, 200, 105), 200, 120, 0.12) == (178, 0, 200, 117)


def test_crop_box_returns_the_padded_window_or_none():
    bgr = np.zeros((100, 200, 3), dtype=np.uint8)
    crop = reader.crop_box(bgr, (50, 20, 60, 70), 0.1)
    assert crop.shape == (60, 20, 3)  # 50 tall + 2×5, 10 wide + 2×5
    assert reader.crop_box(bgr, (50, 20, 50, 20), 0.0) is None


# ---- the catalog --------------------------------------------------------


def test_the_reader_rows_land_where_the_loader_looks(home):
    by = DL.by_id()
    v13 = by["ocr_reader_18_v1_3"]
    assert v13.dest == home / "models" / "paddleocr_vl_1.8_manga_ft_v1_3"
    assert v13.subfolder == "v1.3" and v13.revision
    assert v13.files == DL.OCR_READER_18_FILES
    v12 = by["ocr_reader_18_v1_2"]
    assert v12.dest == home / "models" / "paddleocr_vl_1.8_manga_ft_v1_2"
    assert v12.subfolder == "v1.2" and v12.revision != v13.revision
    assert v12.stages == ()
    assert v12.files == DL.OCR_READER_18_FILES
    v11 = by["ocr_reader_18_v1_1"]
    assert v11.dest == home / "models" / "paddleocr_vl_1.8_manga_ft_v1_1"
    assert v11.subfolder == "v1.1" and v11.revision != v12.revision
    assert v11.stages == ()
    assert v11.files == DL.OCR_READER_18_FILES
    assert (
        by["ocr_reader_18_v1"].dest == home / "models" / "paddleocr_vl_1.8_manga_ft_v1"
    )
    assert by["ocr_reader_18_v1"].files == DL.OCR_READER_18_FILES
    row = by["ocr_reader_18_v1"]
    assert row.subfolder == "v1" and row.revision and row.revision != v11.revision
    assert row.stages == ()
    pre = by["ocr_reader_18_v1_preview"]
    assert pre.dest == home / "models" / "paddleocr_vl_1.8_manga_ft_v1_preview"
    assert pre.subfolder == "v1-preview" and pre.revision != row.revision
    assert pre.files == DL.OCR_READER_18_FILES and pre.stages == ()
    assert "model.safetensors" in DL.OCR_READER_18_FILES
    assert by["vl16_base"].dest == home / "models" / "paddleocr_vl_1.6"
    assert by["ocr_reader"].dest == home / "models" / "paddleocr_vl_1.6_manga_lora"
    # The loader checks for exactly the files the row fetches.
    assert set(by["ocr_reader"].files) == {
        *DL.OCR_READER_ADAPTER_FILES,
        DL.OCR_READER_LM_FILE,
        DL.OCR_READER_VOCAB_FILE,
    }
    assert set(by["ocr_reader_v7"].files) == {
        *DL.OCR_READER_ADAPTER_FILES,
        DL.OCR_READER_LM_FILE,
    }
    assert "model.safetensors" in by["vl16_base"].files
    # The OCR stage reads every box with the default (2026-09-07, no other reader),
    # so the stage bar warns for its row before a run; 1.8-v1.3 is one merged dir, so the
    # 1.6 base is only the opt-in readers'. All sit in the ocr pack.
    assert by["ocr_reader_18_v1_3"].stages == ("ocr",)
    assert by["vl16_base"].stages == () and by["ocr_reader"].stages == ()
    assert by["vl16_base"].pack == by["ocr_reader"].pack == "ocr"
    assert (
        by["ocr_reader_18_v1_3"].pack
        == by["ocr_reader_18_v1_2"].pack
        == by["ocr_reader_18_v1_1"].pack
        == by["ocr_reader_18_v1"].pack
        == by["ocr_reader_18_v1_preview"].pack
        == "ocr"
    )


def test_load_without_weights_names_the_row(home):
    with pytest.raises(reader.OcrReaderWeightsMissing, match=r"ocr_reader_18_v1_3\b"):
        reader.OcrReader.load(fetch=False)
    # a 1.6 reader names its base first
    with pytest.raises(reader.OcrReaderWeightsMissing, match="ocr_reader"):
        reader.OcrReader.load(fetch=False, version="v8")


def test_token_confidence_averages_the_kept_tokens_and_stops_at_eos():
    ids, conf = reader.token_confidence(
        [5, 6, 7, 2, 0, 0], [0.9, 0.5, 0.7, 0.99, 1.0, 1.0], {2, 0}
    )
    assert ids == [5, 6, 7]
    assert conf == pytest.approx(0.7)
    # an empty decode is sure of nothing
    assert reader.token_confidence([2, 0], [0.99, 1.0], {2, 0}) == ([], 0.0)
    # a decode the step recorder never saw (no steps) is 0.0, not an error
    assert reader.token_confidence([5, 6], [], {2, 0}) == ([5, 6], 0.0)


def test_vl_notices_drop_and_other_warnings_print(capfd, monkeypatch) -> None:
    import logging
    import sys

    pytest.importorskip("transformers")
    from transformers.utils import logging as hf_logging

    from anime_tools.ocr.reader import _without_vl_notices

    log = hf_logging.get_logger("transformers.modeling_rope_utils")
    # its handler holds the stderr of whichever test imported transformers first
    for h in logging.getLogger("transformers").handlers:
        if type(h) is logging.StreamHandler:  # not pytest's own, a subclass
            monkeypatch.setattr(h, "stream", sys.stderr)
    with _without_vl_notices():
        log.warning("Unrecognized keys in `rope_parameters` for this load")
        log.warning("Some weights were not initialized")
    log.warning("Unrecognized keys in `rope_parameters` after the load")
    err = capfd.readouterr().err
    assert "for this load" not in err
    assert "Some weights were not initialized" in err
    assert "after the load" in err


def test_tight_pad_box_is_the_v7_margin_capped_by_the_sides():
    # 4 px on a box whose sides allow it
    assert reader.tight_pad_box((10, 10, 110, 60), 200, 200) == (6, 6, 114, 64)
    # 0.3 x the short side caps it (5 px wide -> 1.5 px, rounded half to even
    # like the trainer's margin_box)
    assert reader.tight_pad_box((50, 50, 55, 150), 200, 200) == (48, 48, 56, 152)
    # clipped at the page edge
    assert reader.tight_pad_box((0, 0, 100, 100), 102, 102) == (0, 0, 102, 102)
    bgr = np.zeros((200, 200, 3), dtype=np.uint8)
    assert reader.crop_box(bgr, (10, 10, 110, 60), tight=True).shape == (58, 108, 3)


def test_the_opt_in_rows_install_beside_the_default(home):
    by = DL.by_id()
    assert by["ocr_reader"].subfolder == "v8"
    v8_files = by["ocr_reader"].files
    legacy = tuple(f for f in v8_files if f != DL.OCR_READER_VOCAB_FILE)
    for row_id, name, files in (
        ("ocr_reader_v8_preview", "v8_preview", v8_files),
        ("ocr_reader_v7", "v7", legacy),
        ("ocr_reader_v6", "v6", legacy),
    ):
        row = by[row_id]
        assert row.dest == home / "models" / f"paddleocr_vl_1.6_manga_lora_{name}"
        assert row.dest != by["ocr_reader"].dest
        assert row.subfolder == name and row.revision
        assert row.revision != by["ocr_reader"].revision
        assert row.files == files and row.pack == "ocr"
    assert reader.READER_VERSIONS == (
        "1.8-v1.3",
        "1.8-v1.2",
        "1.8-v1.1",
        "1.8-v1",
        "1.8-v1-preview",
        "v8",
        "v8_preview",
        "v7",
        "v6",
    )
    assert reader.DEFAULT_VERSION == "1.8-v1.3"
    assert reader.MERGED_VERSIONS == {
        "1.8-v1.3",
        "1.8-v1.2",
        "1.8-v1.1",
        "1.8-v1",
        "1.8-v1-preview",
    }
    assert by["ocr_reader_18_v1"].dest != by["ocr_reader"].dest
    with pytest.raises(ValueError, match="unknown reader version"):
        reader.OcrReader.load(fetch=False, version="v10")


def test_added_tokens_load_into_the_spare_rows(tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("tokenizers")
    from safetensors.torch import save_file

    class _Tok:
        def __init__(self):
            self.added = []

        def add_tokens(self, toks):
            self.added += [t.content for t in toks]

        def convert_tokens_to_ids(self, toks):
            return [10 + self.added.index(t) for t in toks]

    class _Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = torch.nn.Embedding(16, 4)
            self.head = torch.nn.Linear(4, 16, bias=False)

        def get_input_embeddings(self):
            return self.emb

        def get_output_embeddings(self):
            return self.head

    model, tok = _Model(), _Tok()
    # no vocab file (v7, v6): nothing added, nothing touched
    before = model.emb.weight.detach().clone()
    assert reader._load_added_tokens(tmp_path, model, tok) == []
    assert tok.added == [] and torch.equal(model.emb.weight, before)

    rows = {"embed": torch.ones(2, 4), "lm_head": torch.full((2, 4), 2.0)}
    save_file(
        rows, str(tmp_path / DL.OCR_READER_VOCAB_FILE), metadata={"tokens": "♡\t💢"}
    )
    assert reader._load_added_tokens(tmp_path, model, tok) == [10, 11]
    assert tok.added == ["♡", "💢"]
    assert torch.equal(model.emb.weight[10:12], rows["embed"])
    assert torch.equal(model.head.weight[10:12], rows["lm_head"])
    assert torch.equal(model.emb.weight[:10], before[:10])


# ---- the reader's crop, and its inputs for a known text -------------------


def _bare(version=reader.DEFAULT_VERSION, **kw):
    return reader.OcrReader(
        model=None, processor=None, device="cpu", version=version, **kw
    )


def test_the_crop_is_the_versions_margin():
    box = (10, 10, 110, 60)
    assert _bare().crop_rect(box, 200, 200) == reader.tight_pad_box(box, 200, 200)
    assert _bare(reader.V7).crop_rect(box, 200, 200) == (6, 6, 114, 64)
    assert _bare(reader.V6).crop_rect(box, 200, 200) == reader.pad_box(box, 200, 200)
    bgr = np.zeros((200, 200, 3), np.uint8)
    assert _bare().crop(bgr, box).shape == (58, 108, 3)
    assert _bare(reader.V6).crop(bgr, box).shape == (72, 122, 3)
    assert _bare().crop(bgr, (50, 20, 50, 20)) is None


def test_a_page_read_cuts_through_the_readers_crop(monkeypatch):
    seen = []
    r = _bare(reader.V6)
    monkeypatch.setattr(
        r, "read_scored", lambda crops, sub: seen.extend(crops) or [None] * len(crops)
    )
    bgr = np.zeros((200, 200, 3), np.uint8)
    assert r.read_boxes_scored(bgr, [(10, 10, 110, 60), (5, 5, 5, 5)]) == [None, None]
    assert [c.shape for c in seen] == [(72, 122, 3)]
    with pytest.raises(TypeError):
        r.read_boxes_scored(bgr, [(10, 10, 110, 60)], 0.2)


def test_the_attention_is_flash_attention_with_sdpa_as_the_fallback(monkeypatch):
    import sys
    import types

    import transformers.utils

    monkeypatch.setitem(sys.modules, "flash_attn", types.ModuleType("flash_attn"))
    monkeypatch.setattr(
        transformers.utils, "is_flash_attn_2_available", lambda: True, raising=False
    )
    assert reader.resolve_attn("cuda") == reader.FLASH_ATTN
    assert reader.resolve_attn("cpu") == reader.resolve_attn("mps") == "sdpa"
    monkeypatch.setitem(sys.modules, "flash_attn", None)  # an import that raises
    assert reader.resolve_attn("cuda:0") == "sdpa"


class _CharTok:
    """One token a character, ``</s>`` one token, and ``:a`` merged into one —
    the boundary case where the text's first token fuses with the prompt's last."""

    eos_token, eos_token_id, pad_token_id = "</s>", 2, 0

    def ids(self, text):
        out, i = [], 0
        while i < len(text):
            if text.startswith("</s>", i):
                out.append(2)
                i += 4
            elif text.startswith(":a", i):
                out.append(999)
                i += 2
            else:
                out.append(ord(text[i]))
                i += 1
        return out

    def __call__(self, text, add_special_tokens=False):
        from types import SimpleNamespace

        return SimpleNamespace(input_ids=self.ids(text))


class _CharProc:
    def __init__(self):
        self.tokenizer = _CharTok()
        self.calls = []

    def apply_chat_template(self, messages, **kw):
        prompt = messages[0]["content"][1]["text"]
        return {reader.PROMPT: "P:", reader.SUB_PROMPT: "S2:"}[prompt]

    def __call__(
        self, *, text, images, padding, padding_side, return_tensors, images_kwargs
    ):
        import torch
        from transformers import BatchFeature

        self.calls.append((list(text), len(images), padding_side, images_kwargs))
        rows = [self.tokenizer.ids(t) for t in text]
        n = max(map(len, rows))
        ids = torch.tensor([[0] * (n - len(r)) + r for r in rows])
        mask = torch.tensor([[0] * (n - len(r)) + [1] * len(r) for r in rows])
        return BatchFeature({"input_ids": ids, "attention_mask": mask})


def test_encode_is_the_reads_batch_and_masks_the_labels():
    pytest.importorskip("transformers")
    r = _bare()
    r.processor = _CharProc()
    crops = [np.zeros((8, 8, 3), np.uint8), np.zeros((8, 8, 3), np.uint8)]
    plain = r.encode(crops)
    assert "labels" not in plain
    text, n, side, kw = r.processor.calls[-1]
    assert text == ["P:", "P:"] and n == 2 and side == "left"
    assert kw == {
        "size": {"shortest_edge": r.min_edge, "longest_edge": reader.MAX_PIXELS}
    }

    enc = r.encode(crops, ["xyz", "ab"])
    labels = enc["labels"].tolist()
    # "xyz": its tail is in the row; "ab": ":a" fused, so from the prompt's length
    assert labels[0] == [-100, -100, ord("x"), ord("y"), ord("z"), 2]
    assert labels[1] == [-100, -100, -100, -100, ord("b"), 2]
    with pytest.raises(ValueError):
        r.encode(crops, ["x"])

    r.encode(crops, sub=True)
    assert r.processor.calls[-1][0] == ["S2:", "S2:"]
    enc = r.encode(crops, ["xyz", "ab"], sub=True)
    assert enc["labels"][1].tolist() == [-100] * 5 + [ord("b"), 2]


def test_score_is_each_label_tokens_probability():
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from types import SimpleNamespace

    vocab, kept = 1000, []

    def model(*, input_ids, attention_mask, logits_to_keep):
        kept.append(logits_to_keep)
        logits = torch.zeros(input_ids.shape[0], logits_to_keep, vocab)
        # sure of the EOS, uniform elsewhere
        logits[:, -2, 2] = 50.0
        return SimpleNamespace(logits=logits)

    r = _bare()
    r.model, r.processor = model, _CharProc()
    crops = [np.zeros((8, 8, 3), np.uint8), np.zeros((4, 4, 3), np.uint8)]
    out = r.score(crops, ["xyz", "q"])
    assert [len(p) for p in out] == [4, 2]
    assert out[0][:3] == pytest.approx([1 / vocab] * 3, rel=1e-3)
    assert out[1][0] == pytest.approx(1 / vocab, rel=1e-3)
    # the last kept step predicts every row's EOS, whatever its length
    assert out[0][3] == pytest.approx(1.0) and out[1][1] == pytest.approx(1.0)
    assert kept == [5]  # the longest label run (xyz + EOS) + 1


# ---- the fp32 stream ------------------------------------------------------


def test_the_stream_attention_casts_only_installed_modules():
    torch = pytest.importorskip("torch")
    from anime_tools.ocr import _stream

    seen = []

    def core(module, q, k, v, mask, *args, **kw):
        seen.append(q.dtype)
        return q, None

    attn = _stream._bf16_attention(core)
    q = torch.zeros(1, 2, 3, 4)
    other, ours = torch.nn.Identity(), torch.nn.Identity()
    setattr(ours, _stream.MARK, True)
    assert attn(other, q, q, q, None)[0].dtype == torch.float32
    out, _ = attn(ours, q, q, q, None)
    assert seen == [torch.float32, torch.bfloat16]
    assert out.dtype == torch.float32


def test_load_refuses_an_unknown_stream(home):
    with pytest.raises(ValueError, match="stream"):
        reader.OcrReader.load(stream="fp16", fetch=False)


# ---- hearts ------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "kept", "folded"),
    [
        ("あっ♥", "あっ♥", "あっ♡"),
        ("あっ♡", "あっ♡", "あっ♡"),
        ("あっ❤️", "あっ♥", "あっ♡"),  # the emoji heart and its variation selector
        ("♥♡", "♥♡", "♡♡"),
    ],
)
def test_hearts_stay_apart_unless_folded(raw, kept, folded):
    assert reader.normalize_read(raw) == kept
    assert reader.normalize_read(raw, fold_hearts=True) == folded
    assert reader.guard(raw, 40, 120) == kept
    assert reader.guard(raw, 40, 120, fold_hearts=True) == folded
