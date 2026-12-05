"""OCR: what the picture *says*, as a sidecar beside nothing — its own tree.

    python examples/ocr.py --home ~/data              # dry run: report.json only
    python examples/ocr.py --home ~/data --apply      # write workspace/ocr/**/{stem}.ocr.txt
    python examples/ocr.py --image page.png           # one image, straight through the engine

The stage is the AnimeText text-block detector (torch, fetched on first use)
with every box read by the manga VL reader (torch, fetched on first use;
``python -m anime_tools.downloads ocr`` pre-fetches the pack). The ``--image``
path below is the same two models on one image anywhere on disk, through
``load_ocr(reader=True)`` — no workspace, no sidecar. OCR is not a caption: nothing
downstream encodes it, so the stage reads and writes no caption and needs no
re-encode afterwards.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from anime_tools.paths import home


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--home")
    p.add_argument(
        "--image", help="read one image directly instead of running the stage"
    )
    p.add_argument("--apply", action="store_true")
    p.add_argument("--keep_en", action="store_true", help="keep ASCII-only lines too")
    args = p.parse_args()
    with home(args.home):
        _run(args)


def _run(args: argparse.Namespace) -> None:
    if args.image:
        # --- one image, straight through -----------------------------------
        # reader=True puts the default VL reader (1.8-v1-preview) behind the detector; a
        # version string ("v7", …) picks another, and reader=False is boxes
        # only. The floors are plain fields on the engine.
        from anime_tools.ocr import load_ocr

        engine = load_ocr(reader=True)
        engine.skip_en = not args.keep_en
        for line in engine.read(Path(args.image)):
            x0, y0, x1, y1 = line.box
            print(
                f"{line.seq:3d} ({x0},{y0})-({x1},{y1}) {line.score:.2f}  {line.text}"
            )
        return

    # --- the stage ----------------------------------------------------------
    from anime_tools.stages import OcrRequest, run_ocr

    req = OcrRequest(min_chars=3, skip_en=not args.keep_en, apply=args.apply)
    print("$ python -m anime_tools.stages.cli.ocr_captions", *req.to_argv())
    _rows, _stats = run_ocr(req)

    # --- reading the sidecars back -------------------------------------------
    # workspace/ocr/<rel>/{stem}.ocr.txt mirrors the resized tree; each row is
    # ``seq ⇥ x0,y0,x1,y1 ⇥ score ⇥ text``. read_ocr tolerates hand edits.
    if args.apply:
        from anime_tools.captions.ocr_sidecar import read_ocr
        from anime_tools.paths import resolve_path

        for sidecar in sorted(resolve_path(req.ocr_dir).rglob("*.ocr.txt"))[:5]:
            print(sidecar.name, [line.text for line in read_ocr(sidecar)])


if __name__ == "__main__":
    main()
