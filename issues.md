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

Open: count single-nesting on hitocrawl pages and read whether `explained` (or another test,
e.g. ink outside the inner box on the outer crop) separates frames from under-boxed balloons,
before changing `denest`.
