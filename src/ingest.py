import json, re, time, requests, random
from bs4 import BeautifulSoup
from src.config import RAW, ROOT

API = "https://stardewvalleywiki.com/mediawiki/api.php"
S = requests.Session()
S.headers.update({
    "User-Agent": ("StudentRAG/1.0 (+https://github.com/Arz-zrs/RAG-StardewValley-UAS; "
                   "contact: 2410817210010@mhs.ulm.ac.id) Python/3.11 requests/2.x"),  # ← your real email
    "Accept": "application/json, text/html;q=0.5",
    "Accept-Language": "en-US,en;q=0.9",
    "Accept-Encoding": "gzip, deflate, br",
    "Referer": "https://stardewvalleywiki.com/",
    "DNT": "1",
    "Connection": "keep-alive",
})
S.headers["Accept"] = "application/json"
EXTRA_PAGES = [
    "Crops",
    "Fish",
    "Cooking",
    "Crafting",
    "Bundles",
    "Tools",
    "The Mines",
    "Island Trader",
    "Banana",
    "Coffee Bean",
    "Abigail",
]
CATS = [
    "Crops",
    "Fish",
    "Foraging",
    "Minerals",
    "Artifacts",
    "Villagers",
    "Festivals",
    "Bundles",
    "The Mines",
    "Quests",
    "Cooking",
    "Crafting",
    "Skills",
    "Tools",
]


def _get_json(params, attempts=5):
    for i in range(attempts):
        r = S.get(API, params=params, timeout=30)
        if r.status_code == 200 and r.headers.get("content-type", "").startswith(
            "application/json"
        ):
            try:
                return r.json()
            except Exception as e:
                print("JSON parse failed:", e, r.text[:120])
                return None
        if r.status_code in (403, 429, 502, 503, 504):
            wait = (2**i) + random.uniform(0, 1)
            print(
                f"HTTP {r.status_code} on {params.get('cmtitle') or params.get('page')}, retry in {wait:.1f}s"
            )
            time.sleep(wait)
            continue
        print(f"HTTP {r.status_code} on {params}; body: {r.text[:120]}")
        return None
    return None

def cat_members(cat):
    out, cont = [], {}
    while True:
        r = _get_json(
            {
                "action": "query",
                "list": "categorymembers",
                "cmtitle": f"Category:{cat}",
                "cmlimit": 500,
                "cmnamespace": 0,
                "format": "json",
                **cont,
            }
        )
        if "query" not in r or "categorymembers" not in r["query"]:
            print("API WARN", cat, r.get("error", r))
            return out
        out += [m["title"] for m in r["query"]["categorymembers"]]
        if "continue" not in r:
            return out
        cont = {"cmcontinue": r["continue"]["cmcontinue"]}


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
    RAW.mkdir(parents=True, exist_ok=True)
    titles = sorted({t for c in CATS for t in cat_members(c)} | set(EXTRA_PAGES))
    for i, t in enumerate(titles):
        f = RAW / (t.replace("/", "_") + ".json")
        if f.exists():
            continue
        try:
            resp = _get_json(
                {"action": "parse", "page": t, "prop": "text", "format": "json"}
            )
            if "parse" not in resp:
                print("SKIP", t, resp.get("error", "missing parse"))
                continue
            p = resp["parse"]
            f.write_text(
                json.dumps(
                    {
                        "title": p["title"],
                        "revid": p["revid"],
                        "url": f"https://stardewvalleywiki.com/{p['title'].replace(' ','_')}",
                        "html": p["text"]["*"],
                        "fetched_at": time.strftime("%Y-%m-%d"),
                    }
                ),
                encoding="utf-8",
            )
        except Exception as e:
            print("SKIP", t, e)
        time.sleep(1)
        if i % 50 == 0:
            print(i, "/", len(titles))
