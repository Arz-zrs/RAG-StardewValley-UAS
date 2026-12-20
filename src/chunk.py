import json
import re
from bs4 import BeautifulSoup
from src.config import RAW, CHUNKS, RESULTS

FILTER_KEYS = {"season", "location", "weather", "time"}
GIFT_HEAD = re.compile(r"gift|loved|liked|universal", re.I)


def windows(text, size=350, overlap=50):
    if size <= overlap:
        raise ValueError("size must exceed overlap")
    w = text.split()
    for i in range(0, len(w), size - overlap):
        yield " ".join(w[i : i + size])


def row_sentences(tbl, title):
    rows = [tr for tr in tbl.find_all("tr") if tr.find_parent("table") == tbl]
    if not rows:
        return
    heads = [
        c.get_text(" ", strip=True)
        for c in rows[0].find_all(["th", "td"])
        if c.find_parent("tr") == rows[0]
    ]
    for tr in rows[1:]:
        cells = [
            c.get_text(" ", strip=True)
            for c in tr.find_all(["td", "th"])
            if c.find_parent("tr") == tr
        ]
        if not any(cells):
            continue
        if len(cells) == len(heads):
            yield dict(zip(heads, cells)), f"{title} — " + ", ".join(
                f"{h}: {v}" for h, v in zip(heads, cells)
            )
        elif len(heads) == 1 and len(cells) == 2:
            yield {cells[0]: cells[1]}, f"{title} — {cells[0]}: {cells[1]}"
        else:
            yield {}, f"{title} — " + ", ".join(c for c in cells if c)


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

    def add(kind, text, **extra):
        nonlocal n
        chunks.append(
            {
                **base,
                "chunk_type": kind,
                "chunk_id": f"{doc['title']}_{kind[0]}{n}",
                "text": text,
                **extra,
            }
        )
        n += 1

    for tbl in soup.find_all("table"):
        if tbl.find_parent("table"):
            continue
        rows = list(row_sentences(tbl, doc["title"]))
        tbl.decompose()
        if not rows:
            continue
        heads = rows[0][0]
        keyed = any(k.lower() in FILTER_KEYS for k in heads)
        recipe = any("ingredient" in k.lower() for k in heads)
        # A4.2 atomicity: keyed tables & recipes = 1 row/chunk; others grouped
        groups = (
            [(r,) for r in rows]
            if (keyed or recipe)
            else [rows[i : i + 12] for i in range(0, len(rows), 12)]
        )
        for grp in groups:
            meta = {"section": "table"}
            if keyed:  # filters from THIS row only
                for k, v in grp[0][0].items():
                    if k.lower() in FILTER_KEYS and v:
                        meta[k.lower()] = v.lower()
            add(
                "recipe" if recipe else "table_row",
                "\n".join(s for _, s in grp),
                **meta,
            )

    for h in soup.find_all(["h2", "h3"]):
        sec, parts = h.get_text(" ", strip=True), []
        anchor = (
            h.parent
            if h.parent and h.parent.name == "div" and "mw-heading" in h.parent.get("class", [])
            else h
        )
        for s in anchor.find_next_siblings():
            if s.name in ("h2", "h3") or (
                s.name == "div" and "mw-heading" in s.get("class", [])
            ):
                break  # STOP at next heading
            if s.name != "table":
                parts.append(s.get_text(" ", strip=True))
        body = " ".join(parts).strip()
        if not body:
            continue
        if GIFT_HEAD.search(sec):
            add("entity_list", body, section=sec)  # never split a gift list
        else:
            for w in windows(body, 400, 60):
                add("prose", w, section=sec)
    return chunks


def run():
    typed, fixed = [], []
    raw_files = sorted(RAW.glob("*.json"))
    for f in raw_files:
        doc = json.loads(f.read_text(encoding="utf-8"))
        typed += chunk_page(doc)
        plain = BeautifulSoup(doc["html"], "html.parser").get_text(" ", strip=True)
        for j, w in enumerate(windows(plain, 400, 40)):  # naive baseline corpus
            fixed.append(
                {
                    "chunk_id": f"{doc['title']}_f{j}",
                    "page_title": doc["title"],
                    "url": doc["url"],
                    "chunk_type": "fixed",
                    "text": w,
                    "game_version": "1.6.x",
                    "wiki_revision": doc["revid"],
                    "fetched_at": doc["fetched_at"],
                }
            )
    CHUNKS.mkdir(parents=True, exist_ok=True)
    for name, data in [("typed", typed), ("fixed", fixed)]:
        (CHUNKS / f"{name}.jsonl").write_text(
            "\n".join(json.dumps(c) for c in data), encoding="utf-8"
        )
    counts = {}
    for c in typed:
        counts[c["chunk_type"]] = counts.get(c["chunk_type"], 0) + 1
    num_hits = sum(1 for c in typed if re.search(r"\d", c["text"]))
    total_nums = sum(len(re.findall(r"\d+(?:\.\d+)?", c["text"])) for c in typed)
    stats = {
        "pages": len(raw_files),
        "typed_total": len(typed),
        "fixed_total": len(fixed),
        "by_type": counts,
        "pct_table_derived": round(
            100
            * (counts.get("table_row", 0) + counts.get("recipe", 0))
            / max(1, len(typed)),
            1,
        ),
        "pct_chunks_with_numbers": round(100 * num_hits / max(1, len(typed)), 1),
        "numeric_density": round(total_nums / max(1, len(typed)), 2),
        "unique_entities": len({c["page_title"] for c in typed}),
        "multi_constraint_rows": sum(
            1 for c in typed if sum(k in c for k in FILTER_KEYS) >= 2
        ),
    }
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "corpus_stats.json").write_text(
        json.dumps(stats, indent=2), encoding="utf-8"
    )
    print(stats)


if __name__ == "__main__":
    run()
