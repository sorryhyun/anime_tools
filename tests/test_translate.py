"""Manga pages to Korean: prompts, glossary, pages, the page written, and the run around them."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
from conftest import write_png

from anime_tools import workspace as WS
from anime_tools.translate import glossary as G
from anime_tools.translate import pages as P
from anime_tools.translate import run as R
from anime_tools.translate.prompt import Ask, prompt
from anime_tools.translate.requests import TranslateRequest


def test_everything_but_the_models_is_torch_free():
    code = (
        "import sys, anime_tools.translate as T, anime_tools.translate.run, "
        "anime_tools.translate.read, anime_tools.translate.html, "
        "anime_tools.translate.cli as C; C.build_parser(); "
        "heavy = [m for m in ('torch', 'numpy', 'transformers') if m in sys.modules]; "
        "assert not heavy, heavy"
    )
    r = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    assert r.returncode == 0, r.stderr


# ---- the prompt ---------------------------------------------------------


def test_the_prompts_are_the_ones_the_lora_was_trained_on():
    assert prompt("あ") == (
        "Translate the following text into Korean. Note that you should only output the "
        "translated result without any additional explanation:\n\nあ"
    )
    # a page with no other crop is no background
    assert prompt("あ", ["あ"]) == prompt("あ")
    assert prompt("い", ["あ", "い"], [("無惨", "무잔")]) == (
        "Reference the following translations:\n無惨 translates to 무잔\n\n"
        "[Background Information]\nあ\n\nい\n\nPlease translate the following text into "
        "Korean, taking the provided background information into consideration."
        "\n\n[Source Text]\nい"
    )


# ---- the glossary -------------------------------------------------------

KIMETSU = {"id": "Q1", "ja": "鬼滅の刃", "ko": "귀멸의 칼날", "en": "Demon Slayer"}
ROWS = [
    {"ja": "竈門炭治郎", "ko": "카마도 탄지로", "works": [KIMETSU]},
    {"ja": "神崎アオイ", "ko": "칸자키 아오이", "works": [KIMETSU]},
    {"ja": "先生", "ko": "선생", "works": [KIMETSU]},
    {
        "ja": "野原しんのすけ",
        "ko": "노하라 신노스케",
        "works": [{"id": "Q2", "ja": "しん"}],
    },
]


def test_a_series_is_read_off_the_full_names_or_named():
    assert G.series_of("竈門炭治郎だ", ROWS) == ["鬼滅の刃"]
    assert G.series_of("だれもいない", ROWS) == []
    for name in ("鬼滅の刃", "귀멸의칼날", "demon slayer"):
        assert G.series_named(name, ROWS) == ["鬼滅の刃"]
    assert G.series_named("鬼滅", ROWS) == []  # short: has to be the whole title
    assert G.series_named(" ", ROWS) == []


def test_names_are_found_whole_and_in_part():
    text = "竈門炭治郎 炭治郎 アオイさん"
    table = G.of_series(text, ROWS, ["鬼滅の刃"])
    assert table == {
        "竈門炭治郎": ("카마도 탄지로", "카마도 탄지로"),
        "炭治郎": ("탄지로", "카마도 탄지로"),
        "アオイ": ("아오이", "칸자키 아오이"),
    }
    # the longest first, and no part inside a longer hit
    entries = {j: k for j, (k, _) in table.items()}
    assert G.found("竈門炭治郎", entries) == [("竈門炭治郎", "카마도 탄지로")]


def test_plain_words_are_no_candidates():
    pytest.importorskip("sudachipy")
    assert all(G.plain(w) for w in ("地方", "出来", "今日", "俺達", "ウイルス"))
    assert not any(G.plain(w) for w in ("赫刀", "鬼殺隊", "西園寺公望"))
    # the cap is on what is left, not on what the plain words leave of it
    text = "今日、" * 9 + "赫刀、" * 3 + "鬼殺隊、" * 2
    assert G.words(text, ()) == ["赫刀"]


def test_the_draft_uses_the_names_and_only_lists_the_candidates(tmp_path):
    pytest.importorskip("sudachipy")
    text = "炭治郎先生" + "柱合会議、" * 3
    table = G.of_series(text, ROWS, ["鬼滅の刃"])
    words = G.words(text, table)
    assert words == ["柱合会議"]
    path = tmp_path / G.TERMS_NAME
    G.draft(
        path,
        text,
        table,
        [("柱合会議", "주합\n회의")],
        G.rubies(["赫刀<rt>かくとう</rt>"]),
    )
    assert G.load(path) == {"炭治郎": "탄지로"}
    lines = path.read_text(encoding="utf-8").splitlines()
    assert "#柱合会議\t주합 회의\t3" in lines
    assert "#赫刀\t\t1\t읽기: かくとう" in lines
    assert any(x.startswith("#先生\t선생\t1") for x in lines)
    # the user's edit: a candidate taken in, by an editor that writes a BOM
    path.write_text("\ufeff柱合会議\t주합회의\n", encoding="utf-8")
    assert G.load(path) == {"柱合会議": "주합회의"}


def test_the_shipped_names_load():
    rows = G.names()
    assert len(rows) > 7000
    assert all(r["ja"] and r["ko"] and r["works"] for r in rows)
    text = "竈門炭治郎と我妻善逸"
    assert "鬼滅の刃" in G.series_of(text, rows)


# ---- pages --------------------------------------------------------------


def test_pages_come_in_natural_order_without_the_workspace(tmp_path):
    for name in ("10.png", "2.png", "b/1.png", "workspace/translate/x/img/0000.png"):
        write_png(tmp_path / name)
    got = P.find_pages(tmp_path, skip=[tmp_path / "workspace"])
    assert [p.relative_to(tmp_path).as_posix() for p in got] == [
        "2.png",
        "10.png",
        "b/1.png",
    ]
    # a folder inside the workspace is read
    inside = tmp_path / "workspace/translate/x/img"
    assert len(P.find_pages(inside, skip=[tmp_path / "workspace"])) == 1


def test_a_two_letter_folder_takes_its_parents_name():
    assert P.work_name(Path("/a/2404938/ja")) == "2404938_ja"
    assert P.work_name(Path("/a/2404938")) == "2404938"


def test_crops_are_in_manga_order():
    left, right, low = (
        P.Crop((0, 10, 50, 60), "左"),
        P.Crop((60, 20, 99, 60), "右"),
        P.Crop((60, 500, 99, 560), "下"),
    )
    assert P.page_order([low, left, right], 600) == [right, left, low]


def test_an_aside_drops_what_the_main_text_holds():
    main = "本当<rt>ほんとう</rt>に\n行く"
    assert P.aside("ほんとう\n行く…\nえっ", main) == "えっ"
    assert P.aside("…", main) == ""


def test_pages_round_trip(tmp_path):
    crop = P.Crop((1, 2, 3, 4), "あ", 0.9, sub="い", ko="아")
    pages = [P.Page(Path("/x/1.png"), 10, 20, [crop])]
    P.save_pages(tmp_path / P.CROPS_NAME, pages)
    assert P.load_pages(tmp_path / P.CROPS_NAME) == pages
    row = json.loads((tmp_path / P.CROPS_NAME).read_text(encoding="utf-8"))[0]
    assert "ruby" not in row["crops"][0]


def test_two_reads_make_a_crop():
    from anime_tools.translate.read import to_crop

    c = to_crop((0, 0, 9, 9), ("本<rt>ほん</rt>", 0.91234), ("ほん\nえっ", 0.8), 0.5)
    assert (c.ja, c.ruby, c.sub, c.score) == ("本", "本<rt>ほん</rt>", "えっ", 0.912)
    # secondary text alone is the crop's text
    c = to_crop((0, 0, 9, 9), ("あ", 0.2), ("えっ", 0.8), 0.5)
    assert (c.ja, c.sub) == ("えっ", "")
    assert to_crop((0, 0, 9, 9), None, None, 0.5) is None


# ---- the request --------------------------------------------------------


def test_the_request_round_trips_through_its_parser():
    req = TranslateRequest(
        folder="x", series="鬼滅の刃", again=True, sub=False, page=False, limit=3
    )
    assert TranslateRequest.from_argv(argv=req.to_argv()) == req
    assert TranslateRequest(folder="x").to_argv() == ["x"]


@pytest.mark.parametrize(
    "bad",
    [
        {"again": True, "html_only": True},
        {"limit": -1},
        {"slots": 0},
        {"kv_share": 0.0},
        {"min_score": 2.0},
    ],
)
def test_the_request_refuses(bad):
    with pytest.raises(ValueError, match="--"):
        TranslateRequest(folder="x", **bad)


# ---- the run ------------------------------------------------------------


class FakeTranslator:
    asked: list[Ask]

    def __init__(self):
        self.asked = []

    def translate(self, asks, progress=None):
        self.asked += asks
        return [f"<{a.ja}>" for a in asks]


@pytest.fixture
def work(home, monkeypatch):
    """A curation home, a folder of two pages, and both models faked."""
    pytest.importorskip("torch")
    from anime_tools.translate import hy_mt3, read

    folder = home / "pages" / "work1"
    for name in ("1.png", "2.png"):
        write_png(folder / name, (100, 100))
    reads = []

    def read_pages(paths, **kw):
        reads.append((paths, kw))
        return [
            P.Page(
                p,
                100,
                100,
                [
                    P.Crop((60, 0, 90, 30), "竈門炭治郎", 0.9, sub="えっ"),
                    P.Crop((0, 0, 30, 30), "はい", 0.6),
                ],
            )
            for p in paths
        ]

    fake = FakeTranslator()
    monkeypatch.setattr(read, "read_pages", read_pages)
    monkeypatch.setattr(hy_mt3, "check_available", lambda device: None)
    monkeypatch.setattr(hy_mt3.Translator, "load", lambda **kw: fake)
    return folder, reads, fake


def test_a_run_writes_a_work_and_goes_on_from_it(home, work):
    folder, reads, fake = work
    index = R.run_translate(TranslateRequest(folder=str(folder)))
    out = home / WS.TRANSLATE / "work1"
    assert index == out / "index.html"
    assert sorted(p.name for p in (out / "img").iterdir()) == ["0000.png", "0001.png"]
    pages = P.load_pages(out / P.CROPS_NAME)
    crop = pages[0].crops[0]
    assert (crop.ko, crop.sub_ko) == ("<竈門炭治郎>", "<えっ>")
    html = index.read_text(encoding="utf-8")
    assert "&lt;はい&gt;" in html and "__BODY__" not in html
    # each text with its page's main texts and the names that page holds
    assert fake.asked[1] == Ask(
        "えっ", ("竈門炭治郎", "はい"), (("竈門炭治郎", "카마도 탄지로"),)
    )

    # --again: the edited glossary, nothing read, the file left alone
    (out / G.TERMS_NAME).write_text("竈門\t카마도\n", encoding="utf-8")
    fake.asked.clear()
    R.run_translate(TranslateRequest(folder=str(folder), again=True, page=False))
    assert len(reads) == 1
    assert fake.asked[0] == Ask("竈門炭治郎", (), (("竈門", "카마도"),))
    assert fake.asked[2] == Ask("はい")
    assert (out / G.TERMS_NAME).read_text(encoding="utf-8") == "竈門\t카마도\n"

    # --html_only: neither model
    fake.asked.clear()
    index.unlink()
    R.run_translate(TranslateRequest(folder=str(folder), html_only=True))
    assert index.is_file() and not fake.asked


def test_a_part_of_a_work_drafts_no_glossary(home, work):
    folder, reads, _ = work
    R.run_translate(TranslateRequest(folder=str(folder), limit=1))
    assert [p.name for p in reads[0][0]] == ["1.png"]
    assert not (home / WS.TRANSLATE / "work1" / G.TERMS_NAME).exists()


def test_what_was_read_outlives_a_translator_that_fails(home, work, monkeypatch):
    from anime_tools.translate import hy_mt3

    folder, _, _ = work

    def load(**kw):
        raise RuntimeError("out of memory")

    monkeypatch.setattr(hy_mt3.Translator, "load", load)
    with pytest.raises(RuntimeError, match="out of memory"):
        R.run_translate(TranslateRequest(folder=str(folder)))
    assert P.load_pages(home / WS.TRANSLATE / "work1" / P.CROPS_NAME)


def test_missing_inputs_say_so(home, work, monkeypatch):
    folder, _, _ = work
    with pytest.raises(FileNotFoundError, match="run without --again"):
        R.run_translate(TranslateRequest(folder=str(folder), again=True))
    with pytest.raises(FileNotFoundError, match="no such folder"):
        R.run_translate(TranslateRequest(folder=str(folder / "nope")))
    with pytest.raises(ValueError, match="--out"):
        R.run_translate(TranslateRequest(folder=str(folder), out=str(folder)))


def test_no_card_is_said_before_anything_is_read(home, tmp_path):
    pytest.importorskip("torch")
    from anime_tools.translate.cli import main

    with pytest.raises(SystemExit, match="NVIDIA"):
        main([str(tmp_path), "--device", "cpu"])


# ---- the model ----------------------------------------------------------


def test_each_page_leads_with_one_text():
    pytest.importorskip("torch")
    from anime_tools.translate.hy_mt3 import schedule

    a, b = ("ああああ", "い"), ("う", "ええ")
    asks = [Ask("い", a), Ask("ああああ", a), Ask("う", b), Ask("ええ", b)]
    assert schedule(asks) == [1, 3, 0, 2]


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    """A tiny Hy-MT3 in fp32 and its int8 file, written as the research repo's export does."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("comfy_kitchen")
    from comfy_kitchen.backends.eager.quantization import rotate_int8_convrot_weight
    from safetensors.torch import save_file
    from transformers import AutoModelForCausalLM, HunYuanDenseV1Config

    from anime_tools.downloads import HY_MT3_WEIGHTS

    torch.manual_seed(0)
    config = HunYuanDenseV1Config(
        vocab_size=70,
        hidden_size=256,
        intermediate_size=512,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        tie_word_embeddings=True,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
    )
    model = AutoModelForCausalLM.from_config(config, dtype=torch.float32).eval()
    tag = json.dumps(
        {"format": "int8_tensorwise", "convrot": True, "convrot_groupsize": 256}
    )
    out = {}
    for key, w in model.state_dict().items():
        name = key.removesuffix(".weight")
        if name == "lm_head":
            continue
        if not name.endswith(("_proj", "embed_tokens")):
            out[key] = w.clone()
            continue
        w = rotate_int8_convrot_weight(w, 256)
        scale = w.abs().amax(1, keepdim=True) / 127
        out[key] = (w / scale).round().to(torch.int8)
        out[f"{name}.weight_scale"] = scale
        out[f"{name}.comfy_quant"] = torch.tensor(list(tag.encode()), dtype=torch.uint8)
    folder = tmp_path_factory.mktemp("hy_mt3")
    config.save_pretrained(folder)
    save_file(out, folder / HY_MT3_WEIGHTS)
    return model, folder


def test_the_int8_file_answers_as_the_model_it_was_made_from(tiny):
    import torch

    from anime_tools.translate.hy_mt3 import load_model

    model, folder = tiny
    got = load_model(folder, "cpu", "sdpa")
    assert not [n for n, t in got.state_dict().items() if t.is_meta]
    ids = torch.arange(3, 43)[None]
    with torch.no_grad():
        a, b = model(ids).logits, got(ids).logits.float()
    assert a.shape == b.shape == (1, 40, 70)
    assert torch.nn.functional.cosine_similarity(a, b, dim=-1).min() > 0.99


class CharTokenizer:
    """A token a character, for :func:`tiny`'s 70."""

    eos_token_id, pad_token_id = 2, 0

    def apply_chat_template(self, messages, **kw):
        return messages[0]["content"]

    def __call__(self, text, **kw):
        from types import SimpleNamespace

        return SimpleNamespace(input_ids=[3 + ord(c) % 67 for c in text[-60:]])

    def decode(self, ids, **kw):
        return "".join(chr(0x3400 + int(i)) for i in ids)


def test_batched_texts_come_out_as_one_at_a_time(tiny, monkeypatch):
    """Continuous batching on ``sdpa``, which transformers would swap for a FlashAttention
    kernel from the Hub unless told not to."""
    import torch
    from transformers.generation.continuous_batching import continuous_api

    from anime_tools.translate.hy_mt3 import Translator, load_model

    def refuse(**kw):
        raise AssertionError("looked for a FlashAttention kernel")

    monkeypatch.setattr(continuous_api, "is_flash_attn_3_available", refuse)
    model = load_model(tiny[1], "cpu", "sdpa")
    translator = Translator(model, CharTokenizer(), slots=2, kv_share=0.01)
    page = ("どうしたの", "眠れなくて", "お茶でも")
    asks = [Ask(ja, page) for ja in page]
    steps = []
    got = translator.translate(asks, progress=lambda *a: steps.append(a))
    assert steps == [(1, 3), (2, 3), (3, 3)]
    want = []
    for ask in asks:
        ids = torch.tensor([translator.encode(ask)])
        out = model.generate(
            ids,
            max_new_tokens=24 + 2 * len(ask.ja),
            do_sample=False,
            eos_token_id=2,
            pad_token_id=0,
        )
        want.append(translator.tokenizer.decode(out[0, ids.shape[1] :]))
    assert got == want and all(got)


def test_another_int8_format_is_refused(tiny, tmp_path):
    import shutil

    from safetensors.torch import load_file, save_file

    from anime_tools.downloads import HY_MT3_WEIGHTS
    from anime_tools.translate.hy_mt3 import load_model

    _, folder = tiny
    shutil.copy(folder / "config.json", tmp_path)
    tensors = load_file(folder / HY_MT3_WEIGHTS)
    key = "model.layers.0.mlp.up_proj.comfy_quant"
    tensors[key] = tensors[key].new_tensor(list(b'{"format": "int8_tensorwise"}'))
    save_file(tensors, tmp_path / HY_MT3_WEIGHTS)
    with pytest.raises(ValueError, match="another int8 format"):
        load_model(tmp_path, "cpu", "sdpa")
