import io, json, re, sqlite3
import pandas as pd
from src.config import RAW, ROOT

SRC = {"Fish": "fish", "Crops": "crops", "Cooking": "recipes", "Bundles": "bundles"}
RENAME = {"crop": "name", "fish": "name", "recipe": "name", "bundle": "name"}

def clean_price(v):
    m = re.search(r"\d+", str(v).replace(",", ""))
    return int(m.group()) if m else None

def run():
    out = ROOT / "data/structured"
    out.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(out / "stardew.db")
    for page, table in SRC.items():
        html = json.loads((RAW / f"{page}.json").read_text(encoding="utf-8"))["html"]
        df = max(pd.read_html(io.StringIO(html)), key=len)
        df.columns = [str(c).strip().lower().replace(" ", "_") for c in df.columns]
        df = df.rename(columns=RENAME)
        for c in ("seed_price", "sell_price"):
            if c in df:
                df[c] = df[c].map(clean_price)
        if "name" not in df:
            print("WARN", page, "columns:", list(df.columns))
            continue
        df.to_sql(table, con, if_exists="replace", index=False)
        print(table, len(df), list(df.columns))
    con.close()

if __name__ == "__main__":
    run()
