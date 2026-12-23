import json
import re
from bs4 import BeautifulSoup, Tag
from src.config import RAW, CHUNKS, RESULTS

FILTER_KEYS = {"season", "location", "weather", "time"}
GIFT_HEAD = re.compile(r"gift|loved|liked|universal", re.I)
SUBJECT_HEADERS = ("name", "item", "crop", "fish", "tree", "seed", "seeds", "sapling")
IMAGE_HEADERS = {"image", "img"}
QUALITY_RE = re.compile(r"(silver|gold|iridium)\s+quality", re.I)
SORT_VALUE_RE = re.compile(r"""data-sort-value\s*=\s*(?:"[^"]*"|'[^']*'|[^\s>]*)\s*>?""")
MAX_CHUNK_CHARS = 1800


def _is_hidden(el):
    style = (el.get("style") or "").replace(" ", "").lower()
    return "display:none" in style or el.get("aria-hidden") == "true"


def windows(text, size=350, overlap=50):
    if size <= overlap:
        raise ValueError("size must exceed overlap")
    w = text.split()
    for i in range(0, len(w), size - overlap):
        yield " ".join(w[i : i + size])


def _clean(text):
    text = SORT_VALUE_RE.sub("", text or "")
    return " ".join(text.split())


def _direct_rows(tbl):
    return [tr for tr in tbl.find_all("tr") if tr.find_parent("table") == tbl]


def _direct_cells(tr):
    return [c for c in tr.find_all(["td", "th"]) if c.find_parent("tr") == tr]


def _img_tokens(el):
    """Read meaningful image labels (quality/product icons) from filenames."""
    out = []
    for img in el.find_all("img"):
        src = img.get("src") or img.get("data-src") or ""
        name = src.replace("\\", "/").rsplit("/", 1)[-1]
        name = re.sub(r"^\d+px-", "", name)
        name = re.sub(r"\.[A-Za-z0-9]+$", "", name)
        name = name.replace("_", " ").strip()
        name = re.sub(r"\s*Icon$", "", name, flags=re.I).strip()
        if name and name not in out:
            out.append(name)
    return out


def _quality_label(tokens):
    for token in tokens:
        m = QUALITY_RE.search(token)
        if m:
            return m.group(1).capitalize()
    return "Base"


def _product_label(tokens, title):
    keep = []
    for token in tokens:
        if QUALITY_RE.search(token):
            continue
        if token.lower() == title.lower():
            continue
        if token not in keep:
            keep.append(token)
    return ", ".join(keep) if keep else None


def _text_without_tables(el):
    parts = []
    for child in el.children:
        if isinstance(child, Tag):
            if child.name in ("table", "script", "style", "img") or _is_hidden(child):
                continue
            t = _text_without_tables(child)
        else:
            t = _clean(str(child))
        if t:
            parts.append(t)
    return " ".join(parts).strip()


def _quality_entries(tbl, title):
    """Return [(product, quality, price)] for icon+price nested tables."""
    rows = _direct_rows(tbl)
    if not rows:
        return None
    entries = []
    for tr in rows:
        cells = _direct_cells(tr)
        if len(cells) < 2:
            return None
        tokens = _img_tokens(cells[0])
        price = _clean(_text_without_tables(cells[-1]))
        if not tokens or not price or not re.search(r"\d", price):
            return None
        entries.append(
            (
                _product_label(tokens, title),
                _quality_label(tokens),
                price,
            )
        )
    return entries or None


def _format_entries(entries):
    groups, order = {}, []
    for product, quality, price in entries:
        key = product or ""
        if key not in groups:
            groups[key] = []
            order.append(key)
        groups[key].append(f"{quality} {price}")
    parts = []
    for key in order:
        body = ", ".join(groups[key])
        parts.append(f"{key}: {body}" if key else body)
    return "; ".join(parts)


def _node_text(el, title):
    """Cell/body text; nested tables are serialized instead of flattened."""
    parts = []
    for child in el.children:
        if isinstance(child, Tag):
            if child.name in ("script", "style", "img") or _is_hidden(child):
                continue
            if child.name == "table":
                t = _compact_table(child, title)
            else:
                t = _node_text(child, title)
        else:
            t = _clean(str(child))
        if t:
            parts.append(t)
    return " ".join(parts).strip()


def _compact_table(tbl, title):
    """Human-readable text for a nested table (price/quality tables)."""
    entries = _quality_entries(tbl, title)
    if entries:
        return _format_entries(entries)

    rows = _direct_rows(tbl)
    if not rows:
        return ""
    cells = [_direct_cells(tr) for tr in rows]

    # Nested price table shape:
    #   [Sell Prices]
    #   [Base | Tiller (+10%)]
    #   [nested quality column | nested quality column]
    if len(rows) >= 3 and len(cells[0]) == 1:
        label = _clean(_node_text(cells[0][0], title))
        headers = [_clean(_node_text(c, title)) for c in cells[1]]
        columns = []
        for cell in cells[2]:
            nested = cell.find_all("table")
            if nested:
                parts = []
                for nt in nested:
                    ent = _quality_entries(nt, title)
                    if ent:
                        parts.append(_format_entries(ent))
                    else:
                        txt = _compact_table(nt, title)
                        if txt:
                            parts.append(txt)
                val = "; ".join(p for p in parts if p)
            else:
                val = _clean(_node_text(cell, title))
            columns.append(val)
        if label and headers and len(headers) == len(columns) and any(columns):
            body = "; ".join(
                f"{h or 'Value'}: {v}" for h, v in zip(headers, columns) if v
            )
            return f"{label} — {body}"

    # Generic nested fallback: keep row boundaries explicit.
    row_texts = []
    for tr_cells in cells:
        texts = [_clean(_node_text(c, title)) for c in tr_cells]
        texts = [t for t in texts if t]
        if texts:
            row_texts.append(" | ".join(texts))
    return "; ".join(row_texts)


def _has_nested_table(cell):
    return cell.find("table") is not None


def _nearest_heading(tbl):
    h = tbl.find_previous(["h2", "h3"])
    return _clean(h.get_text(" ", strip=True)) if h else ""


def _expand_cells(cells, title, use_images):
    out = []
    for cell in cells:
        span = max(1, int(cell.get("colspan") or 1))
        text = _clean(_node_text(cell, title))
        if use_images and not text:
            text = ", ".join(_img_tokens(cell))
        for _ in range(span):
            out.append(text)
    return out


def table_records(tbl, title):
    """Serialize a table into records with explicit row subjects.

    Returns (records, info) where each record has subject, text and fields.
    Table rows whose Name/Item differs from the page title are labelled by
    their own subject (not the page title) to avoid entity misattribution.
    """
    rows = _direct_rows(tbl)
    if not rows:
        return [], {"headers": [], "layout": True}

    raw = [_direct_cells(tr) for tr in rows]
    first_cells = [c for c in raw[0] if c]
    is_record = (
        len(first_cells) >= 2
        and all(c.name == "th" for c in first_cells)
    )

    records = []
    headers = []

    if is_record:
        # Expand header spans so colspan=2 "Item" aligns with image+name cells.
        header_names = []
        for cell in raw[0]:
            span = max(1, int(cell.get("colspan") or 1))
            h = _clean(_node_text(cell, title))
            for _ in range(span):
                header_names.append(h)
        headers = [h for h in header_names if h and h.lower() not in IMAGE_HEADERS]
        for tr_cells in raw[1:]:
            texts = _expand_cells(tr_cells, title, use_images=False)
            if not any(texts):
                continue
            pairs = []
            for i, value in enumerate(texts):
                header = header_names[i] if i < len(header_names) else ""
                if not value or not header:
                    continue
                if header.lower() in IMAGE_HEADERS:
                    continue
                pairs.append((header, value))
            dedup = {}
            order = []
            for header, value in pairs:
                key = header.lower()
                if key not in dedup:
                    order.append(key)
                    dedup[key] = [header, value]
                elif value and (not dedup[key][1] or key in SUBJECT_HEADERS):
                    dedup[key][1] = value
            pairs = [tuple(dedup[k]) for k in order if dedup[k][1]]

            fields = {h: v for h, v in pairs}
            subject = next(
                (
                    fields[h]
                    for h in fields
                    if h.lower() in SUBJECT_HEADERS
                    and fields[h]
                    and len(fields[h]) <= 45
                ),
                None,
            )
            if not subject and tr_cells:
                # Composite first cells (e.g. Crops "Seeds" column) concatenate
                # several facts; fall back to the linked entity's name.
                for a in tr_cells[0].find_all("a"):
                    label_text = _clean(a.get_text(" ", strip=True))
                    if label_text and len(label_text) <= 80:
                        subject = label_text
                        break
            if not subject:
                subject = (pairs[0][1] if pairs else title)[:80]
            label = (
                subject
                if subject.lower() == title.lower()
                else f"{subject} (page: {title})"
            )
            parts = [
                f"{h}: {v}"
                for h, v in pairs
                if h.lower() not in SUBJECT_HEADERS or v.lower() != subject.lower()
            ]
            body = "; ".join(parts) if parts else f"Name: {subject}"
            records.append(
                {
                    "subject": subject,
                    "text": f"{label} — {body}",
                    "fields": fields,
                }
            )
        return records, {"headers": headers, "layout": False}

    # Layout / infobox / key-value tables.
    group = ""
    for tr_cells in raw:
        cells = tr_cells
        texts = [_clean(_node_text(c, title)) for c in cells]
        if not any(texts):
            continue
        if len(cells) == 1:
            txt = texts[0]
            if not txt:
                continue
            if txt.lower() == title.lower() and not group:
                continue
            if _has_nested_table(cells[0]) or " — " in txt:
                records.append(
                    {
                        "subject": title,
                        "text": f"{title} — {txt}",
                        "fields": {},
                    }
                )
                continue
            if (
                len(txt) <= 50
                and not re.search(r"[.!?]$", txt)
                and not _has_nested_table(cells[0])
            ):
                group = txt
                continue
            prefix = f"{group}: " if group else ""
            records.append(
                {"subject": title, "text": f"{title} — {prefix}{txt}", "fields": {}}
            )
            continue

        if len(cells) == 2:
            key, value = texts
            if not key and not value:
                continue
            prefix = f"{group}: " if group else ""
            if key and value:
                line = f"{title} — {prefix}{key}: {value}"
            elif value:
                line = f"{title} — {prefix}{value}"
            else:
                line = f"{title} — {prefix}{key}"
            fields = {key: value} if key else {}
            records.append({"subject": title, "text": line, "fields": fields})
            continue

        # Multi-cell layout grids: keep the group caption and row content.
        joined = " | ".join(t for t in texts if t)
        prefix = f"{group}: " if group else ""
        records.append(
            {"subject": title, "text": f"{title} — {prefix}{joined}", "fields": {}}
        )

    return records, {"headers": headers, "layout": True}


def row_sentences(tbl, title):
    """Backward-compatible wrapper returning (fields, text) pairs."""
    records, _ = table_records(tbl, title)
    for rec in records:
        yield rec["fields"], rec["text"]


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

    def _split(text):
        if len(text) <= MAX_CHUNK_CHARS:
            return [text]
        if "\n" in text:
            out, buf = [], ""
            for line in text.split("\n"):
                if len(line) > MAX_CHUNK_CHARS:
                    if buf:
                        out.append(buf)
                        buf = ""
                    out.extend(windows(line, 350, 50))
                elif buf and len(buf) + len(line) + 1 > MAX_CHUNK_CHARS:
                    out.append(buf)
                    buf = line
                else:
                    buf = f"{buf}\n{line}" if buf else line
            if buf:
                out.append(buf)
            return out
        return list(windows(text, 350, 50))

    def add(kind, text, **extra):
        nonlocal n
        for part in _split(text):
            chunks.append(
                {
                    **base,
                    "chunk_type": kind,
                    "chunk_id": f"{doc['title']}_{kind[0]}{n}",
                    "text": part,
                    **extra,
                }
            )
            n += 1

    tables = []
    for tbl in soup.find_all("table"):
        if tbl.find_parent("table") is not None:
            continue
        while True:
            rows = _direct_rows(tbl)
            if len(rows) != 1:
                break
            cells = _direct_cells(rows[0])
            if len(cells) != 1:
                break
            inner = cells[0].find("table")
            if inner is None or inner is tbl:
                break
            tbl = inner
        tables.append(tbl)
    for tbl in tables:
        heading = _nearest_heading(tbl)
        records, info = table_records(tbl, doc["title"])
        tbl.decompose()
        if not records:
            continue
        headers = info["headers"]
        lower_headers = [h.lower() for h in headers]
        keyed = any(any(k in h for k in FILTER_KEYS) for h in lower_headers)
        recipe = any("ingredient" in h for h in lower_headers)
        price = any(("price" in h or "cost" in h) for h in lower_headers)
        table_kind = (
            "recipe"
            if recipe
            else "price"
            if price
            else "filter"
            if keyed
            else "infobox"
            if info["layout"]
            else "table"
        )

        if keyed or recipe:
            groups = [(r,) for r in records]
        else:
            groups, cur, cur_len = [], [], 0
            for rec in records:
                size = len(rec["text"]) + 1
                if cur and (len(cur) >= 12 or cur_len + size > 1000):
                    groups.append(cur)
                    cur, cur_len = [], 0
                cur.append(rec)
                cur_len += size
            if cur:
                groups.append(cur)
        for grp in groups:
            meta = {
                "section": "table",
                "heading": heading,
                "table_kind": table_kind,
            }
            subjects = []
            for rec in grp:
                s = rec["subject"]
                if s and s not in subjects:
                    subjects.append(s)
            meta["row_subjects"] = ", ".join(subjects)
            meta["row_subject"] = subjects[0] if len(subjects) == 1 else ""
            if keyed:
                for key, value in grp[0]["fields"].items():
                    k = key.lower()
                    if any(f in k for f in FILTER_KEYS) and value:
                        for f in FILTER_KEYS:
                            if f in k:
                                meta[f] = value.lower()
            add(
                "recipe" if recipe else "table_row",
                "\n".join(r["text"] for r in grp),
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
        body = _clean(" ".join(parts))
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
