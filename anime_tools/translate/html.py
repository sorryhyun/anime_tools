"""``index.html``: the pages with the Korean over the balloons, one at a time, beside a table of
both texts. Torch-free; the page needs no server."""

from __future__ import annotations

import shutil
from collections.abc import Sequence
from html import escape
from pathlib import Path

from anime_tools.translate.pages import Crop, Page

INDEX_NAME = "index.html"
LOW_SCORE = 0.8
"""Reads under this confidence are dimmed in the table."""

TEMPLATE = """<!DOCTYPE html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>__TITLE__</title><style>
:root{color-scheme:light dark}body{font:15px/1.45 sans-serif;margin:0 auto;padding:52px 12px 8px}
#t{position:fixed;top:0;left:0;right:0;z-index:9;background:Canvas;border-bottom:1px solid #8886;padding:8px 12px}
button{font:inherit;padding:4px 12px}.p{display:none;gap:14px}.p.on{display:flex}.p table{flex:1;min-width:0}
.l{max-height:calc(100vh - 62px);overflow:auto;flex:1;min-width:260px}
.i{position:relative;align-self:start;flex:none;user-select:none;width:min(66vw,calc((100vh - 62px)*var(--a)))}.i img{width:100%;display:block}
.b{position:absolute;box-sizing:border-box;display:flex;align-items:center;justify-content:center;text-align:center;overflow:hidden;
background:#fffffff2;color:#111;white-space:pre-line;line-height:1.15;word-break:keep-all;border-radius:4px}
.b{flex-direction:column}.s{font-size:.72em;color:#0a5c8f;margin-top:.3em}td .s{color:#2a7de1;font-size:.9em}
.ja .b,.ja .b .s{color:transparent}.ja .b{background:none;outline:2px solid #e0457b}
.hot{outline:3px solid #2a7de1!important}
table{border-collapse:collapse;width:100%;align-self:start}td{border-top:1px solid #8885;padding:5px 6px;vertical-align:top;white-space:pre-line;width:48%}
td:first-child{width:4%;opacity:.6}.low{opacity:.55}@media(max-width:800px){.p.on{display:block}.i{width:100%}.l{max-height:none}}
</style><div id="t"><button id="s">원문 보기</button> <b id="n"></b> · __TITLE__ · __N__ · 우클릭 다음 쪽, 그림 좌클릭 이전 쪽 (← → 키도 됨, Shift+우클릭은 원래 메뉴)</div>__BODY__<script>
const P=[...document.querySelectorAll(".p")];let at=0;
const fit=()=>P[at].querySelectorAll(".b").forEach(b=>{let f=Math.min(40,b.clientHeight);do b.style.fontSize=f+"px";
while((b.scrollHeight>b.clientHeight+1||b.scrollWidth>b.clientWidth+1)&&--f>6)});
const go=k=>{at=Math.max(0,Math.min(P.length-1,k));P.forEach((p,i)=>p.classList.toggle("on",i===at));
n.textContent=`${at+1} / ${P.length}`;history.replaceState(null,"","#"+(at+1));scrollTo(0,0);fit()};
addEventListener("resize",fit);addEventListener("contextmenu",e=>{if(!e.shiftKey){e.preventDefault();go(at+1)}});
addEventListener("click",e=>{if(e.target.closest(".i"))go(at-1)});
addEventListener("keydown",e=>{if(e.key==="ArrowRight")go(at+1);if(e.key==="ArrowLeft")go(at-1)});
go((parseInt(location.hash.slice(1))||1)-1);
s.onclick=()=>{s.textContent=document.body.classList.toggle("ja")?"번역 보기":"원문 보기"};
addEventListener("mouseover",e=>{const k=e.target.closest("[data-k]")?.dataset.k;
document.querySelectorAll("[data-k]").forEach(x=>x.classList.toggle("hot",x.dataset.k===k))});
</script></html>"""


def _copy(src: Path, dst: Path) -> None:
    """Copy unless ``dst`` is that file already. A page file that has gone since keeps its
    earlier copy."""
    if not src.is_file() and dst.is_file():
        return
    a = src.stat()
    if dst.is_file():
        b = dst.stat()
        if (a.st_size, a.st_mtime_ns) == (b.st_size, b.st_mtime_ns):
            return
    shutil.copy2(src, dst)


def _text(main: str, sub: str) -> str:
    return escape(main) + (f'<div class="s">{escape(sub)}</div>' if sub else "")


def _box(crop: Crop, page: Page, key: str) -> str:
    x0, y0, x1, y1 = crop.box
    w, h = page.w / 100, page.h / 100
    at = (
        f"left:{x0 / w:.2f}%;top:{y0 / h:.2f}%;"
        f"width:{(x1 - x0) / w:.2f}%;height:{(y1 - y0) / h:.2f}%"
    )
    ko = _text(crop.ko, crop.sub_ko)
    return f'<div class="b" data-k="{key}" style="{at}">{ko}</div>'


def _row(crop: Crop, number: int, key: str) -> str:
    low = ' class="low"' if crop.score < LOW_SCORE else ""
    ja, ko = _text(crop.ja, crop.sub), _text(crop.ko, crop.sub_ko)
    return f'<tr data-k="{key}"{low}><td>{number}</td><td>{ja}</td><td>{ko}</td></tr>'


def write_html(out: Path, title: str, pages: Sequence[Page]) -> Path:
    """Write ``out/index.html`` and copy the page files to ``out/img/``."""
    images = out / "img"
    images.mkdir(parents=True, exist_ok=True)
    body = []
    for i, p in enumerate(pages):
        name = f"{i:04d}{p.path.suffix.lower()}"
        _copy(p.path, images / name)
        boxes = "".join(_box(c, p, f"{i}-{j}") for j, c in enumerate(p.crops))
        rows = "".join(_row(c, j + 1, f"{i}-{j}") for j, c in enumerate(p.crops))
        body.append(
            f'<div class="p"><div class="i" style="--a:{p.w / p.h:.4f}">'
            f'<img style="aspect-ratio:{p.w}/{p.h}" src="img/{name}">{boxes}</div>'
            f'<div class="l"><table>{rows}</table></div></div>'
        )
    count = f"{len(pages)}쪽, {sum(len(p.crops) for p in pages)}크롭"
    text = TEMPLATE.replace("__TITLE__", escape(title)).replace("__N__", count)
    index = out / INDEX_NAME
    index.write_text(text.replace("__BODY__", "".join(body)), encoding="utf-8")
    return index


__all__ = ["INDEX_NAME", "write_html"]
