import json, re, sqlite3
from src.config import ROOT

SEASONS = ["spring", "summer", "fall", "winter"]
LOCS = ["ocean", "river", "lake", "mines", "forest"]
COST_INTENT = re.compile(r"\b(total cost|cost to buy|buy\b.*\bseeds?)\b", re.I)
PROFIT_INTENT = re.compile(r"\b(profit|sold|sell)\b", re.I)
PRICE_INTENT = re.compile(r"\b(how much|cost|costs|price|prices|worth)\b", re.I)
DB_PATH = ROOT / "data/structured/stardew.db"
OBJECTS_PATH = ROOT / "data/gamedata/Data/Objects.json"
ITEM_PATTERNS = (
    re.compile(
        r"how much (?:does|do|is|are|would|will)\s+(?:a|an|the)?\s*"
        r"([A-Za-z][A-Za-z '&-]{1,40}?)(?:\s+(?:cost|sell|go for|worth|take)|[?.!]?$)",
        re.I,
    ),
    re.compile(
        r"(?:price|cost|value)\s+of\s+(?:a|an|the)?\s*"
        r"([A-Za-z][A-Za-z '&-]{1,40}?)(?:\s+(?:in|at|from|on)\b|[?.!]?$)",
        re.I,
    ),
    re.compile(
        r"(?:cost|price)\s+(?:for|of)\s+(?:a|an|the)?\s*"
        r"([A-Za-z][A-Za-z '&-]{1,40}?)(?:\s+(?:in|at|from|on)\b|[?.!]?$)",
        re.I,
    ),
)
_OBJECT_PRICES = None


def _object_prices():
    global _OBJECT_PRICES
    if _OBJECT_PRICES is None:
        _OBJECT_PRICES = {}
        try:
            data = json.loads(OBJECTS_PATH.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            data = {}
        for v in data.values():
            if not isinstance(v, dict):
                continue
            name, price = v.get("Name"), v.get("Price")
            if name and isinstance(price, (int, float)):
                _OBJECT_PRICES.setdefault(str(name).lower(), (str(name), int(price)))
    return _OBJECT_PRICES


def _price_lookup(q):
    if not PRICE_INTENT.search(q):
        return None
    item = None
    for pat in ITEM_PATTERNS:
        m = pat.search(q.strip())
        if m:
            item = m.group(1).strip(" '&-")
            break
    if not item or len(item.split()) > 4:
        return None
    prices = _object_prices()
    hit = prices.get(item.lower())
    if not hit and item.lower().endswith("s"):
        hit = prices.get(item.lower().rstrip("s"))
    if not hit:
        return None
    name, price = hit
    return (
        f"[L1] {name}: base sell price {price}g (raw item data; base quality). "
        "Purchase price or sapling/seed source cost may differ — use the "
        "retrieved shop/source rows for those."
    )


def route(q):
    filters = {
        k: v
        for k, v in [
            ("season", next((s for s in SEASONS if s in q.lower()), None)),
            ("location", next((l for l in LOCS if l in q.lower()), None)),
        ]
        if v
    }
    is_cost = bool(COST_INTENT.search(q))
    is_profit = bool(PROFIT_INTENT.search(q))
    m = re.search(r"(\d+)\s+(\w+)", q)
    if (is_cost ^ is_profit) and m and DB_PATH.exists():
        n, item = int(m.group(1)), m.group(2).capitalize()
        with sqlite3.connect(DB_PATH) as con:
            row = con.execute(
                "SELECT seed_price,sell_price FROM crops WHERE name=?", (item,)
            ).fetchone()
        if not row:
            print(f"router miss: {item!r} not in crops")
        elif is_cost and row[0] is not None:
            seed = int(row[0])
            cost = n * seed
            return {
                "lookup": f"[L1] {item}: seed {seed}g. {n} × {seed} = {cost}g total cost.",
                "filters": {},
            }
        elif is_profit and row[0] is not None and row[1] is not None:
            seed, sell = int(row[0]), int(row[1])
            profit = n * (sell - seed)
            return {
                "lookup": f"[L1] {item}: seed {seed}g, sells {sell}g. "
                f"{n} × ({sell}−{seed}) = {profit}g profit.",
                "filters": {},
            }
    lookup = _price_lookup(q)
    return {"lookup": lookup, "filters": filters}
