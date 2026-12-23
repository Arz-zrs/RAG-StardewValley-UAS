import argparse, csv, json, time
from src.generate import answer
from src.config import ROOT, RESULTS, CHUNKS, CONFIGS
from src.residency import ensure_generator

DEMO_IDS = ("1", "2", "3", "4", "5", "6")


def _load_tests():
    return list(csv.DictReader((ROOT / "testset.csv").open(encoding="utf-8")))


def _load_gold():
    gold = {}
    for name in ("typed", "fixed"):
        m = {}
        for line in (CHUNKS / f"{name}.jsonl").read_text(encoding="utf-8").splitlines():
            c = json.loads(line)
            m.setdefault(c["page_title"], []).append(c["chunk_id"])
        gold[name] = m
    return gold


def run(configs="ABCDE"):
    ensure_generator()
    RESULTS.mkdir(parents=True, exist_ok=True)
    tests = _load_tests()
    gold = _load_gold()

    answers = {}
    for cfg in configs:
        path = RESULTS / f"answers_{cfg}.jsonl"
        done = (
            {json.loads(line)["id"] for line in path.read_text(encoding="utf-8").splitlines() if line.strip()}
            if path.exists()
            else set()
        )
        rows_by_id = (
            {
                json.loads(line)["id"]: json.loads(line)
                for line in path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            }
            if path.exists()
            else {}
        )
        with path.open("a", encoding="utf-8") as f:
            for t in tests:
                if t["id"] in done:
                    continue
                t0 = time.time()
                ans, contexts, hit_ids = answer(t["question"], config=cfg)
                dt = time.time() - t0
                row = {
                    "id": t["id"],
                    "tier": t["tier"],
                    "question": t["question"],
                    "ground_truth": t["ground_truth"],
                    "gold_ids": gold[CONFIGS[cfg]["corpus"]].get(
                        t["expected_source"], []
                    ),
                    "answer": ans,
                    "contexts": contexts,
                    "hit_ids": hit_ids,
                    "seconds": round(dt, 1),
                }
                f.write(json.dumps(row) + "\n")
                f.flush()
                rows_by_id[t["id"]] = row
                if t["id"] in DEMO_IDS:
                    print(f"[{t['tier']}|{cfg}|{dt:.1f}s] {ans}")
        answers[cfg] = rows_by_id
        print(cfg, "generation complete")

    demo_rows, md = [], ["# Demo transcript", ""]
    for t in tests:
        if t["id"] not in DEMO_IDS:
            continue
        md.append(f"## [{t['tier']}] {t['question']}")
        for cfg in configs:
            row = answers[cfg].get(t["id"])
            if not row:
                continue
            sec = row.get("seconds")
            label = f"**{cfg}**" + (
                f" ({sec:.1f}s)" if isinstance(sec, (int, float)) else ""
            )
            md.append(f"{label}: {row['answer']}\n")
            demo_rows.append(
                {
                    "tier": t["tier"],
                    "q": t["question"],
                    "config": cfg,
                    "answer": row["answer"],
                    "hit_ids": row["hit_ids"],
                    "seconds": sec,
                }
            )
    (RESULTS / "demo.jsonl").write_text(
        "\n".join(json.dumps(r) for r in demo_rows), encoding="utf-8"
    )
    (RESULTS / "demo.md").write_text("\n".join(md), encoding="utf-8")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--configs", default="ABCDE")
    raw = p.parse_args().configs
    cfgs = tuple(c.strip() for c in raw.split(",") if c.strip())
    if len(cfgs) == 1 and len(cfgs[0]) > 1:
        cfgs = tuple(c for c in cfgs[0].upper() if c.strip())
    run(cfgs)
