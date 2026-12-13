#!/usr/bin/env python3
"""Build the poster from its hand-edited source.

The source is docs/reports/2026-12-11-stream/poster/poster_src.html: plain HTML with the figures linked as PNG files of the same
folder, so it can be opened and edited as it is. This script writes, next to it,

    poster.html   the same page with every figure inside the file (one file to send or to open anywhere)
    poster.pdf    A0, rendered with the Chromium under /data/minjun_dev/toy-NEO/tools/browsers (skipped with --no-pdf)
    poster.png    the page as an image, for a quick look

and prints how many pages the PDF has: the poster must stay on one. With --preview it also writes a page that shows the poster
scaled to the window (for publishing as an Artifact).

    python scripts/arc/build_poster.py
"""
from __future__ import annotations

import argparse
import base64
import re
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
P = REPO / "docs" / "reports" / "2026-12-11-stream" / "poster"
CHROME = Path("/data/minjun_dev/toy-NEO/tools/browsers/chromium-1255/chrome-linux64/chrome")


def inline(html: str, folder: Path) -> str:
    def data(match: re.Match) -> str:
        path = folder / match.group(1)
        return f'src="data:image/png;base64,{base64.b64encode(path.read_bytes()).decode()}"'
    return re.sub(r'src="([^":]+\.png)"', data, html)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", type=Path, default=P / "poster_src.html")
    parser.add_argument("--preview", type=Path, help="also write a page that scales the poster to the window")
    parser.add_argument("--no-pdf", action="store_true")
    args = parser.parse_args()
    source = args.source.read_text()
    page = inline(source, args.source.parent)
    out = args.source.parent / "poster.html"
    out.write_text(page)
    print(f"{out}: {len(page) / 1e6:.1f} MB")
    if args.preview:
        css = re.search(r"<style>(.*?)</style>", page, re.S).group(1)
        body = re.search(r"<body>(.*)</body>", page, re.S).group(1)
        css = css.replace("@page { size: 841mm 1189mm; margin: 0 }", "").replace("html, body { margin: 0; padding: 0; background: #ffffff }", "")
        args.preview.write_text(f"""<title>NEO Poster Draft</title>
<meta name="claude:viewport-fit-sides" content="cover">
<style>
:root {{ --bg: #e9ecf1; color-scheme: light }}
body {{ background: var(--bg); padding-left: max(16px, env(safe-area-inset-left, 0px)); padding-right: max(16px, env(safe-area-inset-right, 0px)); padding-block: 16px }}
#fit {{ overflow: hidden; margin: 0 auto; background: #ffffff; box-shadow: 0 2px 14px rgba(20, 30, 50, .18) }}
#fit .sheet {{ transform-origin: 0 0 }}
{css}
</style>
<div id="fit">{body}</div>
<script>
(function () {{
  var box = document.getElementById('fit'), sheet = box.querySelector('.sheet');
  function fit() {{
    sheet.style.transform = 'none';
    var w = sheet.offsetWidth, h = sheet.offsetHeight, avail = box.parentElement.clientWidth - 32;
    var s = Math.min(1, avail / w);
    sheet.style.transform = 'scale(' + s + ')';
    box.style.width = (w * s) + 'px'; box.style.height = (h * s) + 'px';
  }}
  window.addEventListener('resize', fit); window.addEventListener('load', fit); fit();
}})();
</script>""")
    if args.no_pdf:
        return
    if not CHROME.exists():
        print(f"no browser at {CHROME}: open poster.html in Chrome and print to PDF (paper 841 x 1189 mm, no margins, background graphics on)")
        return
    profile = Path("/tmp") / "poster_profile"
    common = [str(CHROME), "--headless=new", "--no-sandbox", "--disable-gpu", f"--user-data-dir={profile}"]
    quiet = {"stdout": subprocess.DEVNULL, "stderr": subprocess.DEVNULL, "timeout": 180}
    subprocess.run([*common, "--hide-scrollbars", "--window-size=3179,4700", f"--screenshot={P / 'poster.png'}", out.as_uri()], **quiet)
    subprocess.run([*common, "--no-pdf-header-footer", f"--print-to-pdf={P / 'poster.pdf'}", out.as_uri()], **quiet)
    pages = len(re.findall(rb"/Type\s*/Page[^s]", (P / "poster.pdf").read_bytes()))
    print(f"{P / 'poster.pdf'}: {pages} page{'s' if pages != 1 else ''}" + ("" if pages == 1 else "  <-- TOO LONG: shorten text or shrink a figure until this says 1 page"))


if __name__ == "__main__":
    main()
