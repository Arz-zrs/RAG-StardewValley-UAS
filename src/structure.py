import io, json, re, sqlite3
import pandas as pd
from bs4 import BeautifulSoup
from src.config import RAW, ROOT

SRC = {"Fish": "fish", "Crops": "crops", "Cooking": "recipes", "Bundles": "bundles"}
RENAME = {"crop": "name", "fish": "name", "recipe": "name", "bundle": "name"}
HINTS = {
    "fish": {"location", "time", "weather", "season"},
    "crops": {"seed_price", "sell_price", "growth_time", "season"},
    "recipes": {"ingredients", "ingredient"},
    "bundles": {"items", "reward", "room"},
}
TASTES = ("loved", "liked", "neutral", "disliked", "hated")


def clean_price(v):
    m = re.search(r"\d+", str(v).replace(",", ""))
    return int(m.group()) if m else None


def _pick_table(html, table):
    dfs = pd.read_html(io.StringIO(html))
    if not dfs:
        return None
    hints = HINTS.get(table, set())
    best, best_score = None, (-1, -1)
    for df in dfs:
        cols = [str(c).strip().lower().replace(" ", "_") for c in df.columns]
        df.columns = cols
        df = df.rename(columns=RENAME)
        has_name = int("name" in df.columns)
        hint_hits = len(hints & set(df.columns))
        score = (has_name, hint_hits, len(df))
        if score > best_score:
            best, best_score = df, score
    return best


def _extract_gifts():
    gd = ROOT / "data/gamedata/Data"
    if (gd / "NPCGiftTastes.json").exists() and (gd / "Objects.json").exists():
        objs = json.loads((gd / "Objects.json").read_text(encoding="utf-8"))
        tastes = json.loads((gd / "NPCGiftTastes.json").read_text(encoding="utf-8"))
        rows = []
        # Game-data order: love, like, dislike, hate, neutral
        gd_tastes = ("loved", "liked", "disliked", "hated", "neutral")
        for villager, raw in tastes.items():
            if villager.startswith("Universal_"):
                tokens = raw.split()
                taste = villager.split("_", 1)[1].lower()
                for tok in tokens:
                    name = objs.get(tok, {}).get("Name", tok)
                    rows.append((villager, taste, name))
                continue
            parts = raw.split("/")
            for i, taste in enumerate(gd_tastes):
                idx = i * 2 + 1
                if idx < len(parts):
                    for tok in parts[idx].split():
                        name = objs.get(tok, {}).get("Name", tok)
                        rows.append((villager, taste, name))
        return pd.DataFrame(rows, columns=["villager", "taste", "item"])

    rows = []
    for f in sorted(RAW.glob("*.json")):
        doc = json.loads(f.read_text(encoding="utf-8"))
        soup = BeautifulSoup(doc["html"], "html.parser")
        villager = doc["title"]
        for h in soup.find_all(["h2", "h3"]):
            sec = h.get_text(" ", strip=True).lower()
            taste = next((t for t in TASTES if t in sec), None)
            if not taste:
                continue
            anchor = (
                h.parent
                if h.parent and h.parent.name == "div" and "mw-heading" in h.parent.get("class", [])
                else h
            )
            for s in anchor.find_next_siblings():
                if s.name in ("h2", "h3") or (
                    s.name == "div" and "mw-heading" in s.get("class", [])
                ):
                    break
                for li in s.find_all("li"):
                    item = li.get_text(" ", strip=True)
                    if item:
                        rows.append((villager, taste, item))
    return pd.DataFrame(rows, columns=["villager", "taste", "item"])


def _extract_crops_from_json(gd):
    crops = json.loads((gd / "Crops.json").read_text(encoding="utf-8"))
    objs = json.loads((gd / "Objects.json").read_text(encoding="utf-8"))
    rows = []
    for seed_id, c in crops.items():
        hid = str(c.get("HarvestItemId", ""))
        h_obj = objs.get(hid, {})
        s_obj = objs.get(str(seed_id), {})
        name = h_obj.get("Name")
        if not name:
            continue
        s_price = s_obj.get("Price")
        seed_price = int(s_price) * 2 if isinstance(s_price, (int, float)) and s_price > 0 else None
        sell_price = int(h_obj["Price"]) if isinstance(h_obj.get("Price"), (int, float)) else None
        rows.append(
            {
                "name": name,
                "seed_name": s_obj.get("Name", str(seed_id)),
                "seasons": ", ".join(c.get("Seasons") or []),
                "growth_days": sum(c.get("DaysInPhase") or []),
                "regrow_days": c.get("RegrowDays", -1),
                "seed_price": seed_price,
                "sell_price": sell_price,
            }
        )
    return pd.DataFrame(rows)


def _extract_bundles_from_json(gd):
    bundles = json.loads((gd / "Bundles.json").read_text(encoding="utf-8"))
    objs = json.loads((gd / "Objects.json").read_text(encoding="utf-8"))
    rows = []
    for key, raw in bundles.items():
        room = key.split("/", 1)[0]
        parts = raw.split("/")
        name = parts[0] if parts else key
        reward = parts[1] if len(parts) > 1 else ""
        item_tokens = parts[2].split() if len(parts) > 2 else []
        items = []
        for i in range(0, len(item_tokens), 3):
            oid = item_tokens[i]
            qty = item_tokens[i + 1] if i + 1 < len(item_tokens) else "1"
            oname = objs.get(oid, {}).get("Name", oid)
            items.append(f"{qty} {oname}")
        rows.append(
            {"room": room, "name": name, "items": ", ".join(items), "reward": reward}
        )
    return pd.DataFrame(rows)


def run():
    out = ROOT / "data/structured"
    out.mkdir(parents=True, exist_ok=True)
    gd = ROOT / "data/gamedata/Data"
    con = sqlite3.connect(out / "stardew.db")
    try:
        for page, table in SRC.items():
            if table == "crops" and (gd / "Crops.json").exists() and (gd / "Objects.json").exists():
                df = _extract_crops_from_json(gd)
                df.to_sql(table, con, if_exists="replace", index=False)
                print(table, len(df), list(df.columns))
                continue
            if table == "bundles" and (gd / "Bundles.json").exists() and (gd / "Objects.json").exists():
                df = _extract_bundles_from_json(gd)
                df.to_sql(table, con, if_exists="replace", index=False)
                print(table, len(df), list(df.columns))
                continue
            p = RAW / f"{page}.json"
            if not p.exists():
                print("SKIP", page, "missing raw file")
                continue
            html = json.loads(p.read_text(encoding="utf-8"))["html"]
            df = _pick_table(html, table)
            if df is None or "name" not in df.columns:
                print("WARN", page, "columns:", list(df.columns) if df is not None else [])
                continue
            for c in ("seed_price", "sell_price"):
                if c in df:
                    df[c] = df[c].map(clean_price)
            df.to_sql(table, con, if_exists="replace", index=False)
            print(table, len(df), list(df.columns))
        gifts_df = _extract_gifts()
        gifts_df.to_sql("gifts", con, if_exists="replace", index=False)
        print("gifts", len(gifts_df), list(gifts_df.columns))
    finally:
        con.close()


if __name__ == "__main__":
    run()
