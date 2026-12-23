# Issues

## AnimeText `denest` keeps an outer box that holds a single inner box (2026-12-19)

`anime_tools/ocr/animetext.py::denest` (`inner`, the detector's default) drops a box only when
it holds two or more smaller boxes at `NEST_TH`. A box holding exactly one passes, so both reach
the reader and the same text is read twice: once on the outer crop, once on the inner.

Seen on hitocrawl pages (anima_research `ocr_reader/labeling/hito_v4_recut.py`, private): a
caption frame boxed whole around its text block, e.g. a KO caption whose frame box
`[1413,1811,1654,2192]` holds the text box `[1433,1932,1636,2070]`. Of the `hito_v4` regions
whose AnimeText hits nested, the outer was such a frame or a balloon round one block in most
(KO 165 of 186, JA 226 of 244), and the crop on the inner box was the right one.

Why the single case is not simply dropped too: in the rest (KO 21, JA 18) the outer box is a
balloon of several lines of which the detector boxed only one; keeping the inner alone loses
the other lines. The recut tells the two apart with the page-diff ink box (outer kept when
more than 0.3 of the ink lies outside the inner boxes); at inference there is no ink box.
`explained` (area × score, `NEST_EXPLAINED` 0.2) is the guard in reach, but by area alone the
caption above is ~0.3 and the balloons that lose lines look close to 0.2 – 0.3, so whether it
separates them is unmeasured.

### Ink outside the inner box separates the two (2026-12-23)

Wanted (the user, 12-23): where AnimeText boxes both the frame and the text block, read the inner
box, whichever crop the reader reads better. Today the outer read wins: `reread.py::drop_nested`
drops the inner line once the outer read survives.

The test (anima_research `ocr_reader/labeling/hito_v5_inner.py::frame`, private) uses the two
boxes and the page's grey pixels, no reader. On the outer crop, ink is what differs by more than
60 from the inner box's ground (the median of the inner box's border pixels). The outer box is a
frame when both hold:

- the ink left outside the inner box is at most 0.03 of the ink inside it. Connected components
  that touch the outer crop's edge (2 px) or run over 0.7 of one of its sides are not counted:
  the frame line, the art outside it, a neighbour's lettering cut by the crop;
- at least 0.7 of the area outside the inner box is the inner box's ground. Without this a white
  balloon beside lettering on dark art passes, as one component that touches the edge.

Measured on hitocrawl pages (864 x 1216) where the detector gave an outer box with one inner box:

| rows | taken as a frame |
|---|---|
| JA, both boxes read the same | 54 of 60 |
| JA, the outer box reads more text | 1 of 254 (a printed field label cut by the crop) |
| KO + JA rows taken, each looked at on its crop | 77, 1 of them wrong (an SFX in pale pink on the art) |

- Most single nestings there are balloons of several lines with one line boxed, not frames, so
  dropping every outer box with one inner box would lose text far more often than it helps.
- By area alone (inner / outer >= 0.3) the same JA rows give 35 of 60 and 72 of 254: area, and
  so probably `explained`, does not separate them.
- Missed frames keep the outer box and lose no text: translucent captions with art showing
  through, a frame with a dot or a heart of its own inside.

Open:

- `denest` takes boxes only. The test needs the image, which `_settle` does not get (it has the
  head and the shape); `detect_scored`, `detect_batch` and whoever calls `boxes` would pass it.
- A frame settled there never reaches `drop_nested`, which stays as it is for the rest.
- The thresholds were set on the rows above; read them on another set (the sincos shard's 83
  pairs) before the default changes.
