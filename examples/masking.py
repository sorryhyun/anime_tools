"""Training masks: SAM3 subject masks and their merge.

    python examples/masking.py --home ~/data           # print the two requests
    python examples/masking.py --home ~/data --run     # generate + merge
    python examples/masking.py --image page.png        # one image: boxes + a union mask

Two request objects in ``anime_tools.masking``, each a CLI
(``python -m anime_tools.masking.cli.{generate_masks,merge_masks}``, hyphenated
flags). A mask is an 8-bit L PNG named ``{stem}_mask.png`` at the image's
relative path under the mask dir: 255 keeps a pixel in the loss, 0 ignores it.
The generator writes its **own** tree (``workspace/masks_sam/``), never the
``masks`` root, so a hand-made tree listed beside it at merge time cannot
overwrite a SAM3 mask at the same relative path; the merge takes the pixel-wise
minimum into ``workspace/masks/``, which Export publishes.

Weights: ``python -m anime_tools.downloads sam3 soft_prompt`` (or the ``masking``
pack).
"""

from __future__ import annotations

import argparse
from pathlib import Path

from anime_tools.paths import home


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--home")
    p.add_argument("--image-dir", default="workspace/resized")
    p.add_argument("--run", action="store_true")
    p.add_argument(
        "--image", help="ground one image directly instead of building the stage"
    )
    args = p.parse_args()
    with home(args.home):
        _run(args)


def _run(args: argparse.Namespace) -> None:
    if args.image:
        # --- one image, no workspace ------------------------------------------
        # The library call under every SAM3 pass: the image is encoded once for
        # all the prompts, and each instance comes back as a Detection (pixel
        # box, score, (H, W) bool mask, the prompt that found it).
        from PIL import Image

        from anime_tools.masking import Sam3Grounder, union_mask

        image = Image.open(args.image).convert("RGB")
        grounder = Sam3Grounder.load()  # catalog checkpoint, fetched; device auto
        dets = grounder.ground(image, ["girl", "speech bubble"])
        for d in dets:
            x0, y0, x1, y1 = (round(v) for v in d.box)
            print(f"{d.source:<14} {d.score:.2f}  ({x0},{y0})-({x1},{y1})")
        # OR every instance into one 0/1 mask; ×255 is a viewable L PNG. (A
        # training mask is the other polarity for what it ignores: 0 = left out
        # of the loss, which is what an `ignore` MaskPrompt writes.)
        out = Path(args.image).with_name(Path(args.image).stem + "_union.png")
        Image.fromarray(union_mask(dets, (image.height, image.width)) * 255).save(out)
        print("union mask →", out)
        return

    from anime_tools.masking import MaskPrompt, MergeMasksRequest, SamMaskRequest

    # --- SAM3 masks ----------------------------------------------------------
    # One list of regions: `keep` trains only inside them (default: the subject,
    # served by a learned soft prompt), `ignore` masks its region out. Both: keep
    # minus ignore. Balloons and lettering are ordinary ignore prompts here.
    sam = SamMaskRequest(
        image_dir=args.image_dir,
        recursive=True,
        masks=(
            MaskPrompt("keep", "text", "girl"),
            MaskPrompt("ignore", "text", "speech bubble"),
        ),
        dilate=5,
    )
    print("$ python -m anime_tools.masking.cli.generate_masks", *sam.to_argv())
    try:
        SamMaskRequest(image_dir=args.image_dir, masks=())
    except ValueError as e:
        print("  refused:", e)

    # --- merge ---------------------------------------------------------------
    # The positional input defaults to the generator's tree; a missing one is
    # skipped, and a second tree (hand-painted masks) is simply listed beside it.
    merge = MergeMasksRequest()
    print("$ python -m anime_tools.masking.cli.merge_masks", *merge.to_argv())

    # --- where a mask lives (no models) ------------------------------------------
    from anime_tools.paths import iter_masks, mask_path_for, resolve_path

    image = resolve_path(args.image_dir) / "char_a" / "001.png"
    print(
        "\nmask for",
        image.name,
        "→",
        mask_path_for(
            image, resolve_path(args.image_dir), resolve_path(merge.output_dir)
        ),
    )
    if not args.run:
        return

    from anime_tools.masking import run_merge_masks, run_sam_masks

    run_sam_masks(sam)
    n = run_merge_masks(merge)
    print(f"\n{n} merged mask(s):")
    from PIL import Image

    for rel_dir, path in iter_masks(resolve_path(merge.output_dir)):
        mask = Image.open(path)  # mode L
        kept = sum(1 for v in mask.getdata() if v) / (mask.width * mask.height)
        print(f"  {rel_dir or '.'}/{path.name}: {mask.size}, {kept:.0%} kept")


if __name__ == "__main__":
    main()
