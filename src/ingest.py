"""Import manually saved Stardew Valley Wiki HTML pages into raw JSON.

This stage is fully offline: wiki pages are collected manually by the user and
placed in ``data/html/``. No wiki API or network requests are made here.
"""

import json, re, time
from bs4 import BeautifulSoup
from src.config import RAW, ROOT


def import_local_html():
    html_dir = ROOT / "data/html"
    files = sorted(html_dir.glob("*.html")) if html_dir.exists() else []
    if not files:
        return 0
    RAW.mkdir(parents=True, exist_ok=True)
    count = 0
    for f in files:
        title = f.stem
        if title.endswith(" - Stardew Valley Wiki"):
            title = title[: -len(" - Stardew Valley Wiki")]
        out_file = RAW / (title.replace("/", "_") + ".json")
        raw_html = f.read_text(encoding="utf-8", errors="replace")
        soup = BeautifulSoup(raw_html, "html.parser")
        body = (
            soup.select_one("#mw-content-text .mw-parser-output")
            or soup.select_one("#mw-content-text")
            or soup.body
            or soup
        )
        for tag in body.find_all(["script", "style"]):
            tag.decompose()
        for tag in body.select(".mw-editsection"):
            tag.decompose()
        m = re.search(r'"wgCurRevisionId"\s*:\s*(\d+)', raw_html)
        revid = int(m.group(1)) if m else 0
        fetched_at = time.strftime("%Y-%m-%d", time.localtime(f.stat().st_mtime))
        out_file.write_text(
            json.dumps(
                {
                    "title": title,
                    "revid": revid,
                    "url": f"https://stardewvalleywiki.com/{title.replace(' ', '_')}",
                    "html": str(body),
                    "fetched_at": fetched_at,
                }
            ),
            encoding="utf-8",
        )
        count += 1
    print(f"Imported {count} local HTML pages into {RAW}")
    return count


def run():
    if import_local_html() > 0:
        return
    raise SystemExit(
        "No local wiki HTML files found in data/html/. "
        "Save Stardew Valley Wiki pages manually as .html files in data/html/ "
        "and run `python pipeline.py ingest` again."
    )
