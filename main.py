import argparse


def cmd_check(_):
    import os, requests, torch
    from src.config import LLM_BASE, GEN_MODEL, DEVICE

    ids = [
        m["id"] for m in requests.get(LLM_BASE + "/models", timeout=5).json()["data"]
    ]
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


def cmd_smoke(_):
    from src.retrieve import retrieve

    qs = [
        "Where and when can you catch a Pufferfish?",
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
        hits = retrieve(q, corpus="typed", hybrid=True, rerank=True)
        print(q, "->", [(h["page_title"], h["chunk_type"]) for h in hits])


def cmd_ask(a):
    from src.generate import answer

    text, contexts, hits = answer(a.q, config=a.config)
    print(text)
    print("sources:", hits)


def cmd_gen(a):
    from src.generate import run

    run(a.config)


def cmd_judge(a):
    from src.evaluate import run

    run(a.config)


def cmd_report(_):
    import pandas as pd
    from src.config import RESULTS

    names = ["faithfulness", "answer_relevancy", "context_precision", "context_recall"]
    dfs = []
    for cfg in "ABCDE":
        p = RESULTS / f"scores_{cfg}.csv"
        if p.exists():
            d = pd.read_csv(p)
            d["config"] = cfg
            dfs.append(d)
    all_ = pd.concat(dfs, ignore_index=True)
    summ = all_.groupby(["config", "tier"])[names + ["t4_exact", "hit_at_5"]].mean()
    summ.to_csv(RESULTS / "summary.csv")
    print(summ.round(3))


p = argparse.ArgumentParser(prog="stardew-rag")
sub = p.add_subparsers(dest="cmd", required=True)
for name, fn, extra in [
    ("check", cmd_check, []),
    ("ingest", cmd_ingest, []),
    ("structure", cmd_structure, []),
    ("chunk", cmd_chunk, []),
    ("index", cmd_index, []),
    ("smoke", cmd_smoke, []),
    ("ask", cmd_ask, [("--q", {}), ("--config", {"default": "E"})]),
    ("gen", cmd_gen, [("--config", {"default": "ABCDE"})]),
    ("judge", cmd_judge, [("--config", {"default": "ABCDE"})]),
    ("report", cmd_report, []),
]:
    sp = sub.add_parser(name)
    for flag, kw in extra:
        sp.add_argument(flag, **kw)
    sp.set_defaults(func=fn)
a = p.parse_args()
a.func(a)
