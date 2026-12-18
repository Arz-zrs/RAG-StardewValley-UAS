import json, re
from bs4 import BeautifulSoup
from src.config import RAW, CHUNKS, ROOT

FILTER_KEYS = {"season", "location", "weather", "time"}


def row_sentences(tbl, title):
    rows = tbl.find_all("tr")
    heads = [c.get_text(" ", strip=True) for c in rows[0].find_all(["th", "td"])]
    for tr in rows[1:]:
        cells = [c.get_text(" ", strip=True) for c in tr.find_all(["td", "th"])]
        if len(cells) == len(heads) and any(cells):
            yield dict(zip(heads, cells)), f"{title} — " + ", ".join(
                f"{h}: {v}" for h, v in zip(heads, cells)
            )


def windows(text, size=350, overlap=50):
    w = text.split()
    for i in range(0, len(w), size - overlap):
        yield " ".join(w[i : i + size])


def chunk_page(doc):
    soup = BeautifulSoup(doc["html"], "html.parser")
    base = dict(
        page_title=doc["title"],
        url=doc["url"],
        game_version="1.6.x",
        wiki_revision=doc["revid"],
        fetched_at=doc["fetched_at"],
    )
    chunks, n = [], 0
    for tbl in soup.find_all("table"):
        rows = list(row_sentences(tbl, doc["title"]))
        for i in range(0, len(rows), 12):
            grp = rows[i : i + 12]
            meta = {**base, "chunk_type": "table_row", "section": "table"}
            for d, _ in grp:  # flatten filters; omit None (Chroma!)
                for k, v in d.items():
                    if k.lower() in FILTER_KEYS:
                        meta[k.lower()] = v
            chunks.append(
                {
                    **meta,
                    "chunk_id": f"{doc['title']}_t{n}",
                    "text": "\n".join(s for _, s in grp),
                }
            )
            n += 1
        tbl.decompose()
    for h in soup.find_all(["h2", "h3"]):  # prose per section
        sec = h.get_text(" ", strip=True)
        body = " ".join(
            s.get_text(" ", strip=True)
            for s in h.find_next_siblings()
            if s.name not in ("h2", "h3") and s.name != "table"
        )
        for j, w in enumerate(windows(body)):
            chunks.append(
                {
                    **base,
                    "chunk_type": "prose",
                    "section": sec,
                    "chunk_id": f"{doc['title']}_p{n}_{j}",
                    "text": w,
                }
            )
            n += 1
    return chunks


def run():
    typed, fixed = [], []
    for f in RAW.glob("*.json"):
        doc = json.loads(f.read_text())
        typed += chunk_page(doc)
        plain = BeautifulSoup(doc["html"], "html.parser").get_text(" ", strip=True)
        fixed += [
            {
                "chunk_id": f"{doc['title']}_f{j}",
                "page_title": doc["title"],
                "url": doc["url"],
                "chunk_type": "fixed",
                "text": w,
            }
            for j, w in enumerate(windows(plain, 400, 40))
        ]
    CHUNKS.mkdir(parents=True, exist_ok=True)
    for name, data in [("typed", typed), ("fixed", fixed)]:
        (CHUNKS / f"{name}.jsonl").write_text("\n".join(json.dumps(c) for c in data))
    stats = {
        k: sum(c["chunk_type"] == k for c in typed) for k in ["table_row", "prose"]
    }
    (ROOT / "results/corpus_stats.json").write_text(json.dumps(stats))
