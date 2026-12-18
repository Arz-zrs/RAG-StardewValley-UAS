import json
import io, sqlite3, pandas as pd
from src.config import RAW, ROOT

SRC = {"Fish": "fish", "Crops": "crops", "Cooking": "recipes", "Bundles": "bundles"}
con = sqlite3.connect(ROOT / "data/structured/stardew.db")
for page, table in SRC.items():
    html = json.loads((RAW / f"{page}.json").read_text())["html"]
    dfs = pd.read_html(io.StringIO(html))
    df = max(dfs, key=len)
    df.columns = [str(c).lower().replace(" ", "_") for c in df.columns]
    df.to_sql(table, con, if_exists="replace", index=False)
