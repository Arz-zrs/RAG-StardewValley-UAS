import json, time, requests
from src.config import RAW

API = "https://stardewvalleywiki.com/mediawiki/api.php"
S = requests.Session()
S.headers["User-Agent"] = "StudentRAG/1.0 (academic; contact: you@mail)"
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


def cat_members(cat):
    out, cont = [], {}
    while True:
        r = S.get(
            API,
            params={
                "action": "query",
                "list": "categorymembers",
                "cmtitle": f"Category:{cat}",
                "cmlimit": 500,
                "cmnamespace": 0,
                "format": "json",
                **cont,
            },
            timeout=30,
        ).json()
        out += [m["title"] for m in r["query"]["categorymembers"]]
        if "continue" not in r:
            return out
        cont = {"cmcontinue": r["continue"]["cmcontinue"]}


def run():
    RAW.mkdir(parents=True, exist_ok=True)
    titles = sorted({t for c in CATS for t in cat_members(c)})
    for i, t in enumerate(titles):
        f = RAW / (t.replace("/", "_") + ".json")
        if f.exists():
            continue
        try:
            p = S.get(
                API,
                params={"action": "parse", "page": t, "prop": "text", "format": "json"},
                timeout=30,
            ).json()["parse"]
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
