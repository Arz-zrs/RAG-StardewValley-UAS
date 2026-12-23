import argparse


def cmd_check(_):
    import os, requests, torch
    from src.config import LLM_BASE, GEN_MODEL, DEVICE

    try:
        resp = requests.get(LLM_BASE + "/models", timeout=5)
        resp.raise_for_status()
        ids = [m["id"] for m in resp.json()["data"]]
    except requests.exceptions.RequestException as e:
        raise SystemExit(
            f"Cannot reach LM Studio at {LLM_BASE} ({e}). Start LM Studio Local Server and retry."
        )
    print("server models:", ids)
    assert GEN_MODEL in ids, "RAG_GEN_MODEL must match an id above"
    print(
        "torch sees CUDA:", torch.cuda.is_available(), "(want False) | device:", DEVICE
    )
    print("HF_HOME:", os.getenv("HF_HOME"))


def cmd_ingest(_):
    from src.ingest import run

    run()


def cmd_structure(_):
    from src.structure import run

    run()


def cmd_chunk(_):
    from src.chunk import run

    run()


def cmd_index(_):
    from src.index import run

    run()


def cmd_validate(_):
    import csv, json, re, sqlite3
    from collections import Counter
    from src.config import ROOT, CHUNKS

    errors = []
    rows = list(csv.DictReader((ROOT / "testset.csv").open(encoding="utf-8")))
    ids = [r["id"] for r in rows]
    if len(ids) != len(set(ids)):
        errors.append("Duplicate ids in testset.csv")
    tiers = Counter(r["tier"] for r in rows)
    for t in ("T1", "T2", "T3", "T4", "T5"):
        if tiers[t] != 5:
            errors.append(f"Tier {t} has {tiers[t]} rows (expected 5)")
    langs = Counter(r["lang"] for r in rows)
    if langs["en"] != 22 or langs["id"] != 3:
        errors.append(f"Lang counts {dict(langs)} (expected en=22, id=3)")
    for r in rows:
        gt = r["ground_truth"].strip()
        if not gt:
            errors.append(f"id {r['id']}: empty ground_truth")
        if "must disambiguate" in gt.lower():
            errors.append(f"id {r['id']}: directive in ground_truth")
        if r["tier"] == "T4" and not re.search(r"\d", gt):
            errors.append(f"id {r['id']}: T4 ground_truth has no digits")

    sources = {r["expected_source"] for r in rows}
    for corpus in ("typed", "fixed"):
        p = CHUNKS / f"{corpus}.jsonl"
        if not p.exists():
            errors.append(f"Missing {p}")
            continue
        titles = {
            json.loads(l)["page_title"]
            for l in p.read_text(encoding="utf-8").splitlines()
            if l.strip()
        }
        missing = sorted(sources - titles)
        if missing:
            errors.append(f"{corpus}: missing expected_source pages {missing}")

    db_path = ROOT / "data/structured/stardew.db"
    if not db_path.exists():
        errors.append(f"Missing {db_path}")
    else:
        with sqlite3.connect(db_path) as con:
            has_crops = con.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='crops'"
            ).fetchone()
            if not has_crops:
                errors.append("SQLite missing 'crops' table (run ingest + structure first)")
            else:
                for item in ("Parsnip", "Cauliflower", "Kale", "Potato", "Melon"):
                    row = con.execute(
                        "SELECT seed_price, sell_price FROM crops WHERE name=?", (item,)
                    ).fetchone()
                    if not row or row[0] is None or row[1] is None:
                        errors.append(f"SQLite crops missing valid prices for {item}")

    if errors:
        for e in errors:
            print("FAIL:", e)
        raise SystemExit(1)
    print(f"validate OK: {len(rows)} rows, {len(sources)} expected_sources, 5 T4 crops verified.")


def cmd_smoke(_):
    from src.retrieve import retrieve
    from src.router import route

    route_cases = [
        ("Profit from 10 Parsnip seeds bought at 20g and sold at 35g?", "150g profit"),
        ("Total cost to buy 6 Melon seeds", "480g total cost"),
        ("How much does a banana cost?", "150g"),
        ("How much does a Coffee Bean cost or sell for?", "15g"),
        ("profit from parsnip seeds", None),
    ]
    for q, expect in route_cases:
        res = route(q)
        if expect is None:
            assert res["lookup"] is None, f"Expected no lookup for {q!r}, got {res['lookup']!r}"
        else:
            assert res["lookup"] and expect in res["lookup"], (
                f"Expected {expect!r} in lookup for {q!r}, got {res['lookup']!r}"
            )
    print("route smoke assertions OK")

    qs = [
        "Where and when can you catch a Pufferfish?",
        "Which fish can be caught in the Ocean in Summer?",
        "Woodskip",
        "Abigail loved gifts",
        "Spring Foraging Bundle items",
        "how does fishing work",
        "Parsnip growth days",
        "iron ore mine floors",
        "Pumpkin Soup recipe",
        "Di mana menangkap Pufferfish?",
        "profit from parsnip seeds",
    ]
    for q in qs:
        r = route(q)
        hits = retrieve(q, corpus="typed", hybrid=True, rerank=True, filters=r["filters"] or None)
        print(q, "->", [(h["page_title"], h["chunk_type"]) for h in hits])
        if q == "Where and when can you catch a Pufferfish?":
            assert any(
                h["page_title"] == "Fish" and "Pufferfish" in h["text"] for h in hits
            ), "Expected Fish Pufferfish row"
        if q == "Which fish can be caught in the Ocean in Summer?":
            assert any(
                "ocean" in h.get("location", "") and "summer" in h.get("season", "")
                for h in hits
            ), "Expected Ocean+Summer filtered table_row"


p = argparse.ArgumentParser(prog="stardew-rag")
sub = p.add_subparsers(dest="cmd", required=True)
for name, fn, extra in [
    ("check", cmd_check, []),
    ("ingest", cmd_ingest, []),
    ("structure", cmd_structure, []),
    ("chunk", cmd_chunk, []),
    ("validate", cmd_validate, []),
    ("index", cmd_index, []),
    ("smoke", cmd_smoke, []),
]:
    sp = sub.add_parser(name)
    for flag, kw in extra:
        sp.add_argument(flag, **kw)
    sp.set_defaults(func=fn)
a = p.parse_args()
a.func(a)
