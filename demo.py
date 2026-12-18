import argparse, json, time
from src.generate import answer
from src.config import RESULTS
from src.residency import ensure_generator

QUESTIONS = [
    ("T1", "How many days does a Parsnip take to mature?"),
    ("T2", "Where and when can you catch a Pufferfish?"),
    ("T3", "Pumpkin Soup ingredients and recipe source?"),
    ("T4", "Profit from 10 Parsnip seeds bought at 20g and sold at 35g?"),
    ("T5", "Di mana dan kapan bisa menangkap Pufferfish?"),
    ("T5", "How much does a banana cost?"),
]


def run(configs=("A", "E")):
    ensure_generator()
    RESULTS.mkdir(parents=True, exist_ok=True)
    rows, md = [], ["# Demo transcript", ""]
    for tier, q in QUESTIONS:
        md.append(f"## [{tier}] {q}")
        for cfg in configs:
            t0 = time.time()
            text, ctx, hits = answer(q, config=cfg)
            dt = time.time() - t0
            print(f"[{tier}|{cfg}|{dt:.1f}s] {text}\n  sources: {hits}")
            md.append(
                f"**{cfg}** ({dt:.1f}s): {text}  \n_sources: {', '.join(hits)}_\n"
            )
            rows.append(
                {
                    "tier": tier,
                    "q": q,
                    "config": cfg,
                    "answer": text,
                    "hit_ids": hits,
                    "seconds": round(dt, 1),
                }
            )
    (RESULTS / "demo.jsonl").write_text(
        "\n".join(json.dumps(r) for r in rows), encoding="utf-8"
    )
    (RESULTS / "demo.md").write_text("\n".join(md), encoding="utf-8")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--configs", default="A,E")
    run(tuple(p.parse_args().configs.split(",")))
