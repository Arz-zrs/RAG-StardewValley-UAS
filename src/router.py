import re, sqlite3
from src.config import ROOT

SEASONS = ["spring", "summer", "fall", "winter"]
LOCS = ["ocean", "river", "lake", "mines", "forest"]
NUM = re.compile(r"\b(profit|total|how many|cost|price)\b", re.I)
DB_PATH = ROOT / "data/structured/stardew.db"


def route(q):
    filters = {
        k: v
        for k, v in [
            ("season", next((s for s in SEASONS if s in q.lower()), None)),
            ("location", next((l for l in LOCS if l in q.lower()), None)),
        ]
        if v
    }
    if NUM.search(q) and DB_PATH.exists():
        m = re.search(r"(\d+)\s+(\w+)", q)
        if m:
            n, item = int(m.group(1)), m.group(2).capitalize()
            with sqlite3.connect(DB_PATH) as con:
                row = con.execute(
                    "SELECT seed_price,sell_price FROM crops WHERE name=?", (item,)
                ).fetchone()
            if row and row[0] is not None and row[1] is not None:
                profit = n * (row[1] - row[0])
                return {
                    "lookup": f"[L1] {item}: seed {row[0]}g, sells {row[1]}g. "
                    f"{n} × ({row[1]}−{row[0]}) = {profit}g profit.",
                    "filters": {},
                }
    return {"lookup": None, "filters": filters}
