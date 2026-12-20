import csv, json
from src.config import ROOT, RESULTS, CHUNKS, CONFIGS
from src.llm import chat
from src.retrieve import retrieve
from src.router import route

SYS = """You are a Stardew Valley assistant. Answer ONLY from the provided context.
Cite sources inline at the end of claims using: [source: 'file.json', chunk: 'chunk_id'] (or [source: 'stardew.db', chunk: 'L1']).
When multiple sources or chunks support a claim, group them in one bracket: [source: 'file1.json', 'file2.json', chunk: 'id1', 'id2'].
Copy numbers exactly. If the answer is not in the context, say it is not in your knowledge base. Answer in the question's language."""


def answer(q, config="E"):
    cfg = CONFIGS[config]
    r = route(q) if cfg["lookup"] else {"lookup": None, "filters": {}}
    filters = (r["filters"] or None) if cfg["corpus"] == "typed" else None
    hits = retrieve(
        q,
        corpus=cfg["corpus"],
        hybrid=cfg["hybrid"],
        rerank=cfg["rerank"],
        filters=filters,
    )
    lookup = [f"[source: 'stardew.db', chunk: 'L1']\n{r['lookup']}"] if r["lookup"] else []
    ctx = lookup + [
        f"[source: '{h['page_title'].replace('/', '_')}.json', chunk: '{h['chunk_id']}']"
        + (f" ({h['section']})" if h.get("section") else "")
        + f"\n{h['text']}"
        for h in hits
    ]
    text = chat(
        [
            {"role": "system", "content": SYS},
            {
                "role": "user",
                "content": "Context:\n\n" + "\n\n".join(ctx) + f"\n\nQuestion: {q}",
            },
        ],
        temperature=0.2,
    )
    return text, lookup + [h["text"] for h in hits], [h["chunk_id"] for h in hits]

def run(configs="ABCDE"):
    RESULTS.mkdir(parents=True, exist_ok=True)
    tests = list(csv.DictReader((ROOT / "testset.csv").open(encoding="utf-8")))
    gold = {}
    for name in ("typed", "fixed"):
        m = {}
        for l in (CHUNKS / f"{name}.jsonl").read_text(encoding="utf-8").splitlines():
            c = json.loads(l)
            m.setdefault(c["page_title"], []).append(c["chunk_id"])
        gold[name] = m
    for cfg in configs:
        path = RESULTS / f"answers_{cfg}.jsonl"
        done = (
            {json.loads(l)["id"] for l in path.read_text(encoding="utf-8").splitlines()}
            if path.exists()
            else set()
        )
        with path.open("a", encoding="utf-8") as f:
            for t in tests:
                if t["id"] in done:
                    continue
                ans, contexts, hit_ids = answer(t["question"], config=cfg)
                f.write(
                    json.dumps(
                        {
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
                        }
                    )
                    + "\n"
                )
                f.flush()  # checkpoint per question
        print(cfg, "generation complete")
