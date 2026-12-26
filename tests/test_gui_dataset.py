"""Dataset browsing API: the image/caption tree, the caption writer, thumbs."""

from __future__ import annotations

import io
from pathlib import Path

import pytest
from conftest import write_png

pytest.importorskip("fastapi")


@pytest.fixture
def home(home):
    """A miniature curation home: two images, one fully derived."""
    src = home / "image_dataset"
    dst = home / "workspace" / "resized"
    masks = home / "workspace" / "masks"

    write_png(src / "a.png")
    (src / "a.txt").write_text("1girl, solo. On the left, cat.", encoding="utf-8")
    write_png(src / "sub" / "b.jpg")
    (src / "sub" / "b.txt").write_text("1boy, night", encoding="utf-8")

    write_png(dst / "sub" / "b.png")  # the resize step re-encoded jpg -> png
    (dst / "sub" / "b.txt").write_text("1boy, solo, night", encoding="utf-8")
    (dst / "sub" / "b.variants.txt").write_text(
        "# anima caption variants — auto-generated, do not hand-edit\n"
        "v0\t1boy, solo, night\nv1\tnight, 1boy, solo\n",
        encoding="utf-8",
    )
    write_png(masks / "a_mask.png")  # legacy flat layout
    return home


@pytest.fixture
def client(home, gui_client):
    return gui_client(home), home


def test_listing_joins_the_three_trees(client):
    c, _ = client
    body = c.get("/api/dataset").json()
    assert body["root"] == "image_dataset" and body["total"] == 2
    by_rel = {i["rel"]: i for i in body["items"]}
    assert by_rel["a.png"] == {
        "rel": "a.png",
        "dir": "",
        "name": "a.png",
        "stem": "a",
        # One flag per dotted ladder rung: the sidebar's dot strip. No
        # `history` — that rung is a change, not a text this row could say.
        "captions": {
            "master": True,
            "revised": False,
            "variants": False,
        },
        "resized": False,  # resize has not run over this one
        "mask": True,  # flat masks/{stem}_mask.png is the legacy fallback
        "ocr": False,  # no sidecar: the OCR stage found no text, or never ran
        "excluded": False,  # nobody has taken this image out of the pipeline
    }
    b = by_rel["sub/b.jpg"]
    assert b["dir"] == "sub" and b["captions"]["revised"] and b["captions"]["variants"]
    assert not b["mask"]
    # …and `resized` is matched on stem, so the jpg -> png re-encode still counts.
    assert b["resized"]


def test_the_listing_carries_the_caption_ladder(client):
    """The dot strip is drawn from the server's rungs, not a copy of their names."""
    from anime_tools.gui import dataset as D

    c, _ = client
    body = c.get("/api/dataset").json()
    # The dotted rungs only: `history` is the record of a change rather than a
    # text, drawn as a diff in the panel and given no dot out here.
    assert body["ladder"] == [
        {"kind": "master", "editable": True},
        {"kind": "revised", "editable": True},
        {"kind": "variants", "editable": False},
    ]
    assert "history" not in {r["kind"] for r in body["ladder"]}
    assert [r["kind"] for r in body["ladder"]] == list(body["items"][0]["captions"])
    assert D.CAPTION_KINDS == ("master", "revised")
    # A missing root still says what the rungs are, so the strip has a shape.
    assert c.get("/api/dataset", params={"src": "nowhere"}).json()["ladder"]


def test_excluding_moves_the_image_out_and_the_row_says_so(client):
    """The GUI gesture: an instant move, not a job, and the answer carries the
    row so the sidebar folds it in rather than re-walking the tree."""
    c, home = client
    excluded = home / "workspace" / "_excluded"

    body = c.post(
        "/api/dataset/exclude", json={"rel": "sub/b.jpg", "excluded": True}
    ).json()

    assert body["action"] == "excluded"
    assert body["row"]["excluded"] and not body["row"]["resized"]
    assert (excluded / "resized" / "sub" / "b.png").is_file()
    assert not (home / "workspace" / "resized" / "sub" / "b.png").exists()
    # The panel gets the whole ledger row, so it can say when and why.
    detail = c.get("/api/dataset/item", params={"rel": "sub/b.jpg"}).json()
    assert detail["excluded"]["rel"] == "sub/b.jpg"
    assert detail["resized"] is None

    back = c.post(
        "/api/dataset/exclude", json={"rel": "sub/b.jpg", "excluded": False}
    ).json()

    assert back["action"] == "restored" and not back["row"]["excluded"]
    assert (home / "workspace" / "resized" / "sub" / "b.png").is_file()
    assert (
        c.get("/api/dataset/item", params={"rel": "sub/b.jpg"}).json()["excluded"]
        is None
    )


def test_excluding_something_the_dataset_does_not_have_is_a_400(client):
    """A rel with no image behind it would be a ledger row nothing ever
    matches."""
    c, _ = client
    r = c.post("/api/dataset/exclude", json={"rel": "nope.png", "excluded": True})
    assert r.status_code == 400


def test_listing_filters(client):
    c, _ = client
    assert c.get("/api/dataset", params={"q": "sub"}).json()["total"] == 1
    assert c.get("/api/dataset", params={"pattern": "sub/*"}).json()["total"] == 1
    assert c.get("/api/dataset", params={"q": "nope"}).json()["total"] == 0
    trimmed = c.get("/api/dataset", params={"limit": 1}).json()
    assert trimmed["truncated"] and len(trimmed["items"]) == 1 and trimmed["total"] == 2


def test_the_listing_default_is_the_cap_not_a_smaller_number():
    """A listing shows the whole dataset; only ``MAX_ITEMS`` truncates it. Pinned
    in both spellings, since the route and the function each carry the default.
    """
    import inspect

    from anime_tools.gui import dataset as D
    from anime_tools.gui.routes.dataset import dataset_list

    assert inspect.signature(D.list_items).parameters["limit"].default == D.MAX_ITEMS
    assert inspect.signature(dataset_list).parameters["limit"].default == D.MAX_ITEMS


def test_a_published_mask_shows_until_the_workspace_has_one(client, home):
    """A mask only the export tree holds (one the trainer already had) is the
    row's mask; a workspace mask, once written, wins over it."""
    c, _ = client
    published = home / "post_image_dataset" / "masks" / "sub" / "b_mask.png"
    write_png(published)
    by_rel = {i["rel"]: i for i in c.get("/api/dataset").json()["items"]}
    assert by_rel["sub/b.jpg"]["mask"]
    it = c.get("/api/dataset/item", params={"rel": "sub/b.jpg"}).json()
    assert it["mask"]["path"] == "post_image_dataset/masks/sub/b_mask.png"
    assert c.get("/api/files", params={"path": it["mask"]["path"]}).status_code == 200

    # No trainer resize of it yet: nothing to draw the published mask over.
    assert it["mask_base"] is None
    write_png(home / "post_image_dataset" / "resized" / "sub" / "b.png", (6, 6))
    it = c.get("/api/dataset/item", params={"rel": "sub/b.jpg"}).json()
    assert it["mask_base"]["path"] == "post_image_dataset/resized/sub/b.png"

    write_png(home / "workspace" / "masks" / "sub" / "b_mask.png")
    it = c.get("/api/dataset/item", params={"rel": "sub/b.jpg"}).json()
    assert it["mask"]["path"] == "workspace/masks/sub/b_mask.png"
    # …and a workspace mask is drawn over the workspace's resized copy.
    assert it["mask_base"]["path"] == "workspace/resized/sub/b.png"


def test_published_ocr_shows_over_the_trainers_resized_copy(client, home):
    """The trainer's own ``<out>/ocr`` tree is read when the workspace has no
    sidecar, and its boxes are drawn over ``<out>/resized``, whose pixels they
    are in; a workspace sidecar wins and draws over the workspace copy."""
    c, _ = client

    def flags() -> dict[str, bool]:
        return {i["rel"]: i["ocr"] for i in c.get("/api/dataset").json()["items"]}

    assert flags() == {"a.png": False, "sub/b.jpg": False}
    sidecar = (
        "# anima caption ocr — auto-generated, do not hand-edit\n1\t1,1,4,4\t0.9\t{}\n"
    )
    out = home / "post_image_dataset"
    (out / "ocr" / "sub").mkdir(parents=True)
    (out / "ocr" / "sub" / "b.ocr.txt").write_text(
        sidecar.format("あ"), encoding="utf-8"
    )
    write_png(out / "resized" / "sub" / "b.png", (6, 6))
    it = c.get("/api/dataset/item", params={"rel": "sub/b.jpg"}).json()
    assert [ln["text"] for ln in it["ocr"]] == ["あ"]
    assert it["ocr_base"]["path"] == "post_image_dataset/resized/sub/b.png"
    # The sidebar's `T`, off the same lookup as the panel's lines.
    assert flags() == {"a.png": False, "sub/b.jpg": True}

    ws = home / "workspace" / "ocr" / "sub"
    ws.mkdir(parents=True)
    (ws / "b.ocr.txt").write_text(sidecar.format("い"), encoding="utf-8")
    it = c.get("/api/dataset/item", params={"rel": "sub/b.jpg"}).json()
    assert [ln["text"] for ln in it["ocr"]] == ["い"]
    assert it["ocr_base"]["path"] == "workspace/resized/sub/b.png"


def test_missing_source_root_is_reported_not_raised(client, home):
    c, _ = client
    body = c.get("/api/dataset", params={"src": "nowhere"}).json()
    assert body["missing"] and body["items"] == [] and body["root"] == "nowhere"


def test_item_detail_parses_the_caption_grammar(client):
    c, _ = client
    it = c.get("/api/dataset/item", params={"rel": "a.png"}).json()
    assert it["image"]["width"] == 8 and it["mask"]["path"].endswith("a_mask.png")
    assert it["resized"] is None
    master, revised, variants, history = it["versions"]
    assert master["kind"] == "master" and master["exists"] and master["editable"]
    # Clauses come parsed: the browser never splits a caption on commas.
    assert master["parsed"] == {
        "flat_tags": ["1girl", "solo"],
        # Offsets too: they must be slices of the text this entry carries.
        "spans": [
            {"start": 0, "end": 5, "kind": "tag", "clause": -1},
            {"start": 7, "end": 11, "kind": "tag", "clause": -1},
            {"start": 13, "end": 24, "kind": "header", "clause": 0},
            {"start": 26, "end": 29, "kind": "tag", "clause": 0},
        ],
        "clauses": [
            {
                "header": "On the left",
                "prefix": "On the ",
                "position": "left",
                "tags": ["cat"],
            }
        ],
    }
    assert revised["kind"] == "revised" and not revised["exists"]
    assert (
        revised["text"] == "" and revised["parsed"] is None and revised["mtime"] is None
    )
    # Never written, so the history rung is hollow too.
    assert history["kind"] == "history" and not history["exists"]
    # No sidecar, but the rung it would fill keeps its place on the badge row.
    assert variants["kind"] == "variants"
    assert not variants["exists"] and not variants["editable"]


def test_item_detail_matches_a_re_encoded_resized_image(client):
    """The resize step may change the extension, so dst is matched on stem."""
    c, _ = client
    it = c.get("/api/dataset/item", params={"rel": "sub/b.jpg"}).json()
    assert it["resized"]["path"] == "workspace/resized/sub/b.png"
    # The sidecar rung expands into one badge per label, each already parsed.
    assert [v["kind"] for v in it["versions"]] == [
        "master",
        "revised",
        "v0",
        "v1",
        "history",
    ]
    v0 = it["versions"][2]
    assert v0["exists"] and not v0["editable"]
    assert v0["path"].endswith("sub/b.variants.txt")
    assert v0["parsed"]["flat_tags"] == ["1boy", "solo", "night"]


def test_every_badge_has_the_same_keys_however_it_was_read(client, home):
    """A caption file and a row inside a sidecar are one wire shape, key for key."""
    c, _ = client
    (home / "workspace/resized/sub/b.history.txt").write_text(
        "# anima caption history — auto-generated, do not hand-edit\n"
        "1\t2026-01-01T00:00:00Z\tautotag\t1boy\n"
        "2\t2026-01-02T00:00:00Z\t\t1boy, night\n",
        encoding="utf-8",
    )
    it = c.get("/api/dataset/item", params={"rel": "sub/b.jpg"}).json()
    versions = it["versions"]
    assert [v["kind"] for v in versions] == [
        "master",
        "revised",
        "v0",
        "v1",
        "revised@1",
        "revised@2",
    ]
    shapes = {tuple(v) for v in versions}
    assert len(shapes) == 1
    assert shapes.pop() == (
        "kind",
        "rung",
        "note",
        "path",
        "exists",
        "editable",
        "mtime",
        "text",
        "parsed",
    )
    # An expanded entry's ``kind`` is its badge and its ``rung`` the ladder row it
    # came from; an unexpanded one is its own rung.
    assert [(v["kind"], v["rung"]) for v in versions[4:]] == [
        ("revised@1", "history"),
        ("revised@2", "history"),
    ]
    assert all(v["kind"] == v["rung"] for v in (versions[0], versions[1]))
    # Read once for the whole sidecar: every row wears the file's name and mtime.
    hist = versions[4:]
    assert {v["path"] for v in hist} == {"workspace/resized/sub/b.history.txt"}
    assert len({v["mtime"] for v in hist}) == 1
    assert [v["note"] for v in hist] == [
        "autotag · 2026-01-01T00:00:00Z",
        "2026-01-02T00:00:00Z",
    ]
    assert hist[1]["parsed"]["flat_tags"] == ["1boy", "night"]
    assert all(v["exists"] and not v["editable"] for v in hist)


def test_item_detail_rejects_unknown_and_escaping_paths(client):
    c, _ = client
    assert c.get("/api/dataset/item", params={"rel": "ghost.png"}).status_code == 404
    assert c.get("/api/dataset/item", params={"rel": "../x.png"}).status_code == 404
    assert (
        c.get("/api/dataset/item", params={"rel": "/etc/hostname"}).status_code == 404
    )


def test_writing_a_caption_round_trips(client, home):
    """A master edit lands in the workspace overlay, never in the input tree:
    the source root is read-only for the tools and Export publishes the
    overlay back to it."""
    c, _ = client
    before = (home / "image_dataset" / "a.txt").read_text(encoding="utf-8")
    r = c.put(
        "/api/dataset/item",
        json={"rel": "a.png", "kind": "master", "text": "1girl, solo, smile"},
    )
    assert r.status_code == 200, r.text
    assert (home / "workspace" / "master" / "a.txt").read_text(
        encoding="utf-8"
    ) == "1girl, solo, smile"
    assert (home / "image_dataset" / "a.txt").read_text(encoding="utf-8") == before
    assert r.json()["parsed"]["flat_tags"] == ["1girl", "solo", "smile"]
    assert r.json()["variants_stale"] is False


def test_an_edited_master_shadows_the_hand_written_one(client, home):
    """Overlay-first, the same rule `resolve_caption` applies a level down: the
    panel reads back the edit, and Export sees a row to publish."""
    c, _ = client
    c.put(
        "/api/dataset/item",
        json={"rel": "a.png", "kind": "master", "text": "1girl, solo, smile"},
    )
    versions = c.get("/api/dataset/item", params={"rel": "a.png"}).json()["versions"]
    master = next(v for v in versions if v["kind"] == "master")
    assert master["path"] == "workspace/master/a.txt"
    assert master["parsed"]["flat_tags"] == ["1girl", "solo", "smile"]


def test_writing_a_revised_caption_flags_the_stale_sidecar(client, home):
    c, _ = client
    r = c.put(
        "/api/dataset/item",
        json={
            "rel": "sub/b.jpg",
            "kind": "revised",
            "text": "1boy, solo, night, rain",
        },
    )
    assert r.json()["variants_stale"] is True
    # ...and the sidecar itself is left alone.
    assert (home / "workspace/resized/sub/b.variants.txt").exists()


def test_writing_creates_the_destination_folder(client, home):
    c, _ = client
    c.put(
        "/api/dataset/item", json={"rel": "a.png", "kind": "revised", "text": "1girl"}
    )
    assert (home / "workspace" / "resized" / "a.txt").read_text(
        encoding="utf-8"
    ) == "1girl"


def test_caption_writes_are_confined_and_validated(client):
    c, _ = client
    bad = [
        {"rel": "a.png", "kind": "variants", "text": "x"},  # generated, not editable
        {"rel": "a.png", "kind": "master", "text": "   "},  # empty is not a delete
        {"rel": "../a.png", "kind": "master", "text": "x"},
        {"rel": "ghost.png", "kind": "master", "text": "x"},
    ]
    assert [c.put("/api/dataset/item", json=b).status_code for b in bad] == [400] * 4


def test_a_caption_is_stored_as_one_line(client, home):
    """The trainer reads captions line-wise, so a pasted newline is folded away."""
    c, _ = client
    c.put(
        "/api/dataset/item",
        json={"rel": "a.png", "kind": "master", "text": " 1girl,\n solo \n"},
    )
    assert (home / "workspace" / "master" / "a.txt").read_text(
        encoding="utf-8"
    ) == "1girl, solo"


def test_parse_endpoint_is_the_only_caption_splitter(client):
    c, _ = client
    parsed = c.post(
        "/api/dataset/parse", json={"text": "a, b. In the background, c"}
    ).json()
    assert parsed["flat_tags"] == ["a", "b"]
    assert parsed["clauses"][0]["header"] == "In the background"


def test_roots_are_settable_and_persisted(client, home):
    c, _ = client
    assert c.get("/api/dataset/roots").json()["roots"]["src"]["path"] == "image_dataset"
    r = c.put("/api/dataset/roots", json={"src": "sub", "dst": "", "masks": ""})
    assert r.status_code == 200
    roots = r.json()["roots"]
    assert roots["src"] == {"path": "sub", "exists": True}
    # A blank field means "default", not "the home directory".
    assert roots["dst"]["path"] == "workspace/resized"
    assert c.get("/api/dataset/roots").json()["roots"]["src"]["path"] == "sub"


def test_saving_roots_creates_the_missing_directories(client, home):
    """Saving roots creates the directories under the home."""
    from anime_tools.gui import dataset as D

    c, _ = client
    assert not (home / "shots").exists()
    r = c.put(
        "/api/dataset/roots",
        json={"src": "shots", "dst": "out/resized", "masks": "out/masks"},
    )
    assert r.status_code == 200, r.text
    # Every root but `out`: the export tree is Export's to create.
    assert sorted(r.json()["created"]) == ["dst", "masks", "master", "src"]
    for rel in ("shots", "out/resized", "out/masks"):
        assert (home / rel).is_dir()
    made = {k: v for k, v in r.json()["roots"].items() if k not in D.EXPORT_ROOTS}
    assert all(v["exists"] for v in made.values())
    # Second save has nothing left to create.
    r2 = c.put(
        "/api/dataset/roots",
        json={"src": "shots", "dst": "out/resized", "masks": "out/masks"},
    )
    assert r2.json()["created"] == []


def test_a_root_can_be_a_tree_beside_the_home(client, home):
    """A root may point at a tree beside the home."""
    from anime_tools.gui import dataset as D

    c, _ = client
    sibling = home.parent / "anima_lora" / "image_dataset"
    write_png(sibling / "z.png")
    (home.parent / "not-mine.txt").write_text("private", encoding="utf-8")

    r = c.put("/api/dataset/roots", json={"src": "../anima_lora/image_dataset"})
    assert r.status_code == 200, r.text
    # Outside the home, so it comes back by the name it was given; `lexical`
    # collapses the `..` again.
    assert r.json()["roots"]["src"] == {
        "path": "../anima_lora/image_dataset",
        "exists": True,
    }
    assert D.lexical("../anima_lora/image_dataset") == sibling
    # The listing and the pixels follow the root out of the home...
    assert [i["rel"] for i in c.get("/api/dataset").json()["items"]] == ["z.png"]
    assert c.get("/api/thumb", params={"path": f"{sibling}/z.png"}).status_code == 200
    # ...but only that tree.
    outsider = home.parent / "not-mine.txt"
    assert c.get("/api/files", params={"path": str(outsider)}).status_code == 404


def test_a_root_outside_the_home_is_never_created(client, home):
    """A root outside the home is never created."""
    c, _ = client
    r = c.put("/api/dataset/roots", json={"src": "../escape"})
    assert r.status_code == 200, r.text
    assert "src" not in r.json()["created"]
    assert r.json()["roots"]["src"]["exists"] is False
    assert not (home.parent / "escape").exists()


def test_a_query_param_cannot_point_the_listing_anywhere(client, home):
    """A saved root widens what may be read; a request's own override never does."""
    c, _ = client
    assert c.get("/api/dataset", params={"src": "../elsewhere"}).status_code == 400


def test_reading_never_creates_a_root(client, home):
    """A typo in a root is reported missing, never created."""
    c, _ = client
    body = c.get("/api/dataset", params={"src": "typo"}).json()
    assert body["missing"] and body["items"] == [] and not (home / "typo").exists()
    # Roots saved by some other route are reported, not conjured, on a GET.
    c.put("/api/settings", json={"dataset": {"src": "ghost", "dst": "", "masks": ""}})
    roots = c.get("/api/dataset/roots").json()["roots"]
    assert roots["src"] == {"path": "ghost", "exists": False}
    assert not (home / "ghost").exists()


def test_thumbnails_are_webp_and_confined(client):
    from PIL import Image

    c, _ = client
    r = c.get("/api/thumb", params={"path": "image_dataset/a.png", "size": 32})
    assert r.status_code == 200 and r.headers["content-type"] == "image/webp"
    with Image.open(io.BytesIO(r.content)) as im:
        assert max(im.size) <= 32
    assert c.get("/api/thumb", params={"path": "/etc/hostname"}).status_code == 404
    assert (
        c.get("/api/thumb", params={"path": "image_dataset/a.txt"}).status_code == 415
    )


def test_item_pattern_selects_exactly_the_one_image():
    """Running a stage on one image narrows the ``--path_pattern`` it already takes."""
    from anime_tools._walk import filter_paths_by_glob
    from anime_tools.gui import dataset as D

    # The extension is a wildcard: the resize step may have re-encoded it.
    assert D.item_pattern("char/a.jpg") == "char/a.*"
    paths = ["/r/char/a.png", "/r/char/ab.png", "/r/other/a.png"]
    assert filter_paths_by_glob(paths, "/r", D.item_pattern("char/a.jpg")) == [
        True,
        False,
        False,
    ]

    # fnmatch metacharacters in the name stay literal…
    pat = D.item_pattern("char/b[1].png")
    assert filter_paths_by_glob(
        ["/r/char/b[1].webp", "/r/char/b1.webp"], "/r", pat
    ) == [True, False]

    # …but '|' is the pattern's own separator and cannot be escaped, so a name
    # carrying one is refused rather than silently matching nothing.
    with pytest.raises(D.DatasetError, match=r"\|"):
        D.item_pattern("char/a|b.png")
    with pytest.raises(D.DatasetError):
        D.item_pattern("../escape.png")


@pytest.mark.parametrize(
    "rel",
    [
        "/abs/a.png",
        "\\\\srv\\share\\a.png",
        "C:/a.png",
        "C:a.png",
        "../a.png",
        "a/../../b.png",
        "",
    ],
)
def test_the_rel_gate_refuses_every_anchor_on_every_host(rel):
    """``C:a.png`` and a bare leading slash are not ``is_absolute()`` on Windows,
    and ``root / rel`` would land on the drive root there: the gate tests anchors
    by Windows rules everywhere, as the exclusion ledger does."""
    from anime_tools.gui import dataset as D

    with pytest.raises(D.DatasetError, match="bad relative path"):
        D.item_pattern(rel)


# ---- group view: the grouping manifest as the sidebar's second ordering ----


def _manifest(home: Path, groups: list[dict], **over) -> Path:
    from anime_tools._json import write_json
    from anime_tools.grouping.groups import MANIFEST_VERSION

    p = home / "workspace" / "groups" / "groups.json"
    write_json(
        p,
        {
            "version": MANIFEST_VERSION,
            "source_dir": str(home / "image_dataset"),
            "groups": groups,
            **over,
        },
    )
    return p


def test_groups_subpath_is_the_stage_report_tail():
    """The view reads the file the Groups stage writes, wherever ``report_root``
    points."""
    from anime_tools.grouping.cli.build_groups import build_parser
    from anime_tools.gui.dataset import GROUPS_SUBPATH
    from anime_tools.gui.stages import report_subpath

    out = next(a for a in build_parser()._actions if a.dest == "out")
    assert report_subpath(out.default) == GROUPS_SUBPATH


def test_groups_are_rels_the_listing_can_join(client):
    c, home = client
    _manifest(
        home,
        [
            {
                "id": 0,
                "artist": "sub",
                "size": 2,
                "mean_cosine": 0.9123,
                "members": ["sub/b.jpg", "a.png"],
            }
        ],
    )
    body = c.get("/api/dataset/groups").json()
    assert not body["missing"] and not body["stale"]
    assert body["path"] == "workspace/groups/groups.json"
    assert body["source_dir"] == "image_dataset"
    assert body["groups"] == [
        {
            "id": 0,
            "artist": "sub",
            "mean_cosine": 0.9123,
            "members": ["sub/b.jpg", "a.png"],
        }
    ]
    # Every member is a rel the listing keys its rows by.
    rels = {i["rel"] for i in c.get("/api/dataset").json()["items"]}
    assert set(body["groups"][0]["members"]) <= rels


def test_groups_follow_the_report_root_setting(client, home):
    c, _ = client
    c.put("/api/settings", json={"stage_defaults": {"report_root": "elsewhere"}})
    from anime_tools._json import write_json

    write_json(home / "elsewhere/groups/groups.json", {"version": 2, "groups": []})
    body = c.get("/api/dataset/groups").json()
    assert body["path"] == "elsewhere/groups/groups.json" and not body["missing"]


def test_position_subpath_is_the_stage_report_tail():
    """The analysis badge reads the tree the position stage writes beside its
    report, wherever ``report_root`` points."""
    from anime_tools.gui.dataset import POSITION_SUBPATH
    from anime_tools.gui.stages import report_subpath
    from anime_tools.stages.requests import PositionRequest

    assert report_subpath(PositionRequest.parser().get_default("report_dir")) == (
        POSITION_SUBPATH
    )


def test_analysis_answers_what_the_position_stage_left_per_image(client):
    """A kind with nothing on file is ``None``; one with a record carries its
    label map as a ``data:`` URL the panel colours itself."""
    from anime_tools.stages._analysis import write_analysis
    from anime_tools.stages.instance_detection import Detection

    c, home = client
    assert c.get("/api/dataset/analysis", params={"rel": "sub/b.jpg"}).json() == {
        "position": None,
        "audit": None,
    }
    root = home / "workspace/captions/position/audit/analysis"
    det = Detection(box=(0, 0, 2, 2), score=0.9)
    write_analysis(root, "sub/b.jpg", {"verdict": "multiple-views"}, [det], (4, 4))
    body = c.get("/api/dataset/analysis", params={"rel": "sub/b.jpg"}).json()
    assert body["position"] is None
    assert body["audit"]["record"] == {
        "image": "sub/b.jpg",
        "verdict": "multiple-views",
    }
    assert body["audit"]["mask"].startswith("data:image/png;base64,")
    assert c.get("/api/dataset/analysis", params={"rel": "../x.png"}).status_code == 400


def test_a_one_component_dst_puts_the_reports_in_the_workspace(client):
    """Beside ``dst`` stops at the home, so a one-component ``dst`` puts the
    reports in the workspace rather than the project root."""
    c, _ = client
    c.put(
        "/api/dataset/roots",
        json={"src": "image_dataset", "dst": "post_image_dataset"},
    )
    assert c.get("/api/dataset/roots").json()["report_root"] == "workspace"
    assert c.get("/api/dataset/groups").json()["path"] == "workspace/groups/groups.json"


def test_the_mask_root_sits_beside_the_masks_root_by_default(client):
    """The mask root sits beside the ``masks`` root and moves with it; blank is
    the default, with the same stop-at-the-home rule as ``report_root``."""
    c, _ = client
    assert c.get("/api/dataset/roots").json()["mask_root"] == "workspace"
    # A one-component masks root has the home for a parent.
    c.put(
        "/api/dataset/roots",
        json={"src": "image_dataset", "dst": "workspace/resized", "masks": "masks"},
    )
    assert c.get("/api/dataset/roots").json()["mask_root"] == "workspace"


def test_the_mask_root_setting_moves_both_generators_and_the_merge(client):
    """One value, three CLIs: the two ``--mask-dir`` defaults and the merge's two
    inputs all hang off it, each keeping its own tail."""
    from anime_tools.gui import stages as S
    from anime_tools.gui._context import mask_root, root_paths, roots_for

    c, _ = client
    c.put("/api/settings", json={"stage_defaults": {"mask_root": "elsewhere"}})
    settings = c.get("/api/settings").json()
    roots = roots_for(settings)
    assert mask_root(settings, roots) == "elsewhere"

    got = {}
    for sid in ("masks_sam", "masks_merge"):
        argv = S.build_argv(
            S.schema(S.BY_ID[sid]),
            {},
            S.Bindings(roots=root_paths(roots), mask_root="elsewhere"),
        )
        got[sid] = [a for a in argv if a.startswith("elsewhere")]
    assert got["masks_sam"] == ["elsewhere/masks_sam"]
    assert got["masks_merge"] == ["elsewhere/masks_sam"]


def test_a_missing_manifest_is_not_an_error(client):
    """The Groups stage may never have run; the panel says so."""
    c, _ = client
    body = c.get("/api/dataset/groups").json()
    assert body["missing"] and body["groups"] == []
    assert body["path"] == "workspace/groups/groups.json"


def test_an_older_manifest_still_lists_its_components(client, home):
    c, _ = client
    _manifest(home, [{"id": 0, "artist": "", "members": ["a.png"]}], version=1)
    body = c.get("/api/dataset/groups").json()
    assert body["stale"] and len(body["groups"]) == 1


def test_an_unreadable_manifest_is_a_400(client, home):
    c, _ = client
    p = home / "workspace" / "groups" / "groups.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("{not json", encoding="utf-8")
    assert c.get("/api/dataset/groups").status_code == 400


def test_the_ocr_sidecar_reaches_the_panel_without_being_a_caption_version(client):
    """The OCR sidecar rides its own key rather than the caption ladder, joined
    to the item by relative path from its own tree.
    """
    c, home = client
    ocr = home / "workspace" / "ocr" / "sub"
    ocr.mkdir(parents=True)
    (ocr / "b.ocr.txt").write_text(
        "# anima caption ocr — auto-generated, do not hand-edit\n"
        "1\t10,20,300,60\t0.971\tこんにちは\n"
        "2\t5,5,90,25\t0.870\tSALE\n",
        encoding="utf-8",
    )
    it = c.get("/api/dataset/item", params={"rel": "sub/b.jpg"}).json()
    assert [ln["text"] for ln in it["ocr"]] == ["こんにちは", "SALE"]
    assert it["ocr"][0] == {
        "seq": 1,
        "box": [10, 20, 300, 60],
        "det": 0.0,  # a pre-det record: the detector's score was never kept
        "score": 0.971,
        "text": "こんにちは",
        "usable": True,
    }
    # Not a rung: no badge in the row came out of the sidecar.
    assert not any(v["kind"] == "ocr" or v.get("rung") == "ocr" for v in it["versions"])
    assert not any("こんにちは" in (v.get("text") or "") for v in it["versions"])


def test_an_ocr_row_says_whether_that_line_could_reach_a_caption(client):
    """``usable`` is ``usable_lines`` answered server-side: the panel draws the
    floors rather than re-deriving them, so the box badge of a line Export would
    drop reads as such.
    """
    c, home = client
    ocr = home / "workspace" / "ocr" / "sub"
    ocr.mkdir(parents=True)
    (ocr / "b.ocr.txt").write_text(
        "# anima caption ocr — auto-generated, do not hand-edit\n"
        "1\t10,20,300,60\t0.900\t0.971\tこんにちは\n"
        "2\t0,0,39,22\t0.900\t0.800\tはあはあ\n"  # 14.6 px glyphs: too fine
        "3\t0,0,300,60\t0.300\t0.800\tでかい\n",  # the detector was unsure
        encoding="utf-8",
    )
    rows = c.get("/api/dataset/item", params={"rel": "sub/b.jpg"}).json()["ocr"]
    assert [r["usable"] for r in rows] == [True, False, False]


def test_an_image_with_no_ocr_sidecar_answers_an_empty_list(client):
    """No sidecar and an empty sidecar answer the same: no text on file."""
    c, _ = client
    assert c.get("/api/dataset/item", params={"rel": "a.png"}).json()["ocr"] == []


def test_a_request_reads_the_settings_file_once(home, monkeypatch):
    """`RunContext` is the settings read once per request. Resolving the roots
    used to re-read it per root, through `reachable` → `dataset_bases`, on top
    of the caller's own read."""
    from anime_tools.gui import settings as SET
    from anime_tools.gui._context import RunContext

    SET.save_settings(
        {"roots": {"src": str(home / "image_dataset"), "dst": "workspace/resized"}}
    )

    reads: list = []
    real = SET.read_json
    monkeypatch.setattr(SET, "read_json", lambda p: (reads.append(p), real(p))[1])

    ctx = RunContext.load()

    assert len(reads) == 1
    assert ctx.roots.src == home / "image_dataset"


# -- the drop area: images dragged onto the window ---------------------------


def _png_bytes(tmp_path: Path) -> bytes:
    p = tmp_path / "dropped.png"
    write_png(p)
    return p.read_bytes()


def test_a_drop_lands_in_the_temp_area_and_lists_apart_from_the_dataset(
    client, tmp_path
):
    c, home = client
    temp = home / "workspace" / "_temp"
    summary = c.get("/api/temp").json()
    assert summary["count"] == 0
    # What a drop may bring is the server's list, sent so the browser does not
    # spell it again.
    assert {".png", ".txt"} <= set(summary["accept"])
    assert ".history.txt" in summary["sidecars"]

    r = c.put("/api/temp/file?rel=drop/x.png", content=_png_bytes(tmp_path))
    assert r.json() == {"rel": "drop/x.png", "image": True}
    r = c.put("/api/temp/file?rel=drop/x.txt", content=b"1girl, solo")
    assert r.json()["image"] is False
    # The drop area is a curation home of its own, laid out like the real one.
    assert (temp / "image_dataset" / "drop" / "x.png").is_file()
    assert c.get("/api/temp").json()["count"] == 1

    got = c.get("/api/dataset?space=temp").json()
    assert [i["rel"] for i in got["items"]] == ["drop/x.png"]
    assert got["root"] == "workspace/_temp/image_dataset"
    # ...and the dataset's own listing does not see it.
    assert {i["rel"] for i in c.get("/api/dataset").json()["items"]} == {
        "a.png",
        "sub/b.jpg",
    }

    item = c.get("/api/dataset/item?rel=drop/x.png&space=temp").json()
    master = next(v for v in item["versions"] if v["kind"] == "master")
    assert master["text"] == "1girl, solo"
    assert c.get("/api/dataset/item?rel=drop/x.png").status_code == 404

    # An edit stays inside the drop area too.
    c.put(
        "/api/dataset/item",
        json={"rel": "drop/x.png", "kind": "master", "text": "1girl", "space": "temp"},
    )
    assert (temp / "workspace" / "master" / "drop" / "x.txt").is_file()
    assert not (home / "workspace" / "master" / "drop").exists()


def test_a_drop_takes_images_and_captions_only(client, tmp_path):
    c, _ = client
    data = _png_bytes(tmp_path)
    for rel in ("../x.png", "x.exe", "x.variants.txt", "/abs.png"):
        assert c.put(f"/api/temp/file?rel={rel}", content=data).status_code == 400, rel
    assert c.get("/api/dataset?space=nowhere").status_code == 400


def test_clearing_the_temp_area_removes_it_whole(client, tmp_path):
    c, home = client
    c.put("/api/temp/file?rel=x.png", content=_png_bytes(tmp_path))
    assert c.delete("/api/temp").json() == {"removed": 1}
    assert not (home / "workspace" / "_temp").exists()
    assert c.get("/api/temp").json()["count"] == 0
    # The dataset is never under it.
    assert (home / "image_dataset" / "a.png").is_file()


def test_a_unique_drop_of_a_taken_name_lands_as_a_numbered_copy(client, tmp_path):
    c, home = client
    src = home / "workspace" / "_temp" / "image_dataset"
    data = _png_bytes(tmp_path)
    assert (
        c.put("/api/temp/file?rel=x.png&unique=true", content=data).json()["rel"]
        == "x.png"
    )
    assert (
        c.put("/api/temp/file?rel=x.png&unique=true", content=data).json()["rel"]
        == "x_1.png"
    )
    # Taken by stem, not by filename: a.jpg beside a.png is a pair the stages refuse.
    assert (
        c.put("/api/temp/file?rel=x.jpg&unique=true", content=data).json()["rel"]
        == "x_2.jpg"
    )
    # A caption written as named follows its image's stem.
    c.put("/api/temp/file?rel=x_1.txt", content=b"solo")
    assert (src / "x_1.txt").read_text() == "solo"
    assert sorted(p.name for p in src.iterdir()) == [
        "x.png",
        "x_1.png",
        "x_1.txt",
        "x_2.jpg",
    ]


def test_deleting_a_temp_image_takes_every_file_it_has(client, tmp_path):
    c, home = client
    temp = home / "workspace" / "_temp"
    data = _png_bytes(tmp_path)
    c.put("/api/temp/file?rel=d/x.png", content=data)
    c.put("/api/temp/file?rel=d/x.txt", content=b"1girl")
    c.put("/api/temp/file?rel=d/y.png", content=data)
    c.put(
        "/api/dataset/item",
        json={"rel": "d/x.png", "kind": "master", "text": "solo", "space": "temp"},
    )
    resized = temp / "workspace" / "resized" / "d"
    resized.mkdir(parents=True)
    (resized / "x.png").write_bytes(data)
    (resized / "x.txt").write_text("1girl, solo")

    got = c.delete("/api/temp/file?rel=d/x.png").json()
    assert got["rel"] == "d/x.png" and got["count"] == 1
    assert sorted(p.name for p in (temp / "image_dataset" / "d").iterdir()) == ["y.png"]
    assert not any((temp / "workspace" / "master").rglob("x*"))
    assert not any(resized.iterdir())
    assert [i["rel"] for i in c.get("/api/dataset?space=temp").json()["items"]] == [
        "d/y.png"
    ]
    # Only what is there can go, and only from the drop area.
    assert c.delete("/api/temp/file?rel=d/x.png").status_code == 400
    assert c.delete("/api/temp/file?rel=a.png").status_code == 400
    assert (home / "image_dataset" / "a.png").is_file()


def test_moving_the_temp_area_carries_each_image_with_its_files(client, tmp_path):
    c, home = client
    temp = home / "workspace" / "_temp"
    data = _png_bytes(tmp_path)
    c.put("/api/temp/file?rel=d/x.png", content=data)
    c.put("/api/temp/file?rel=d/x.txt", content=b"1girl")
    c.put("/api/temp/file?rel=d/y.png", content=data)
    c.put("/api/temp/file?rel=z.png", content=data)
    c.put(
        "/api/dataset/item",
        json={"rel": "d/x.png", "kind": "master", "text": "solo", "space": "temp"},
    )
    resized = temp / "workspace" / "resized" / "d"
    resized.mkdir(parents=True)
    (resized / "x.png").write_bytes(data)
    (resized / "x.txt").write_text("1girl, solo")
    # An excluded image is not the dataset's to take: it stays behind.
    r = c.post(
        "/api/dataset/exclude", json={"rel": "z.png", "excluded": True, "space": "temp"}
    )
    assert r.status_code == 200, r.text

    got = c.post("/api/temp/promote").json()
    assert got == {"moved": ["d/x.png", "d/y.png"], "left": 1}
    ws = home / "workspace"
    assert (home / "image_dataset" / "d" / "x.txt").read_text() == "1girl"
    assert (ws / "master" / "d" / "x.txt").read_text() == "solo"
    assert (ws / "resized" / "d" / "x.txt").read_text() == "1girl, solo"
    assert (ws / "resized" / "d" / "x.png").is_file()
    assert {i["rel"] for i in c.get("/api/dataset").json()["items"]} == {
        "a.png",
        "sub/b.jpg",
        "d/x.png",
        "d/y.png",
    }
    assert [i["rel"] for i in c.get("/api/dataset?space=temp").json()["items"]] == [
        "z.png"
    ]
    assert not any((temp / "workspace" / "resized").rglob("*.txt"))


def test_moving_the_temp_area_refuses_a_name_the_dataset_holds(client, tmp_path):
    c, home = client
    data = _png_bytes(tmp_path)
    c.put("/api/temp/file?rel=fresh.png", content=data)
    # sub/b.jpg is in the dataset: b.png beside it is a same-stem pair.
    c.put("/api/temp/file?rel=sub/b.png", content=data)
    r = c.post("/api/temp/promote")
    assert r.status_code == 400 and "sub/b.png" in r.json()["detail"]
    # All or nothing: the image with a free name did not move either.
    assert not (home / "image_dataset" / "fresh.png").exists()
    assert c.get("/api/temp").json()["count"] == 2


def test_moving_the_last_temp_image_clears_the_area(client, tmp_path):
    c, home = client
    c.put("/api/temp/file?rel=x.png", content=_png_bytes(tmp_path))
    assert c.post("/api/temp/promote").json() == {"moved": ["x.png"], "left": 0}
    assert not (home / "workspace" / "_temp").exists()
    assert (home / "image_dataset" / "x.png").is_file()
    # Nothing left to move is a 400, not an empty success.
    assert c.post("/api/temp/promote").status_code == 400
