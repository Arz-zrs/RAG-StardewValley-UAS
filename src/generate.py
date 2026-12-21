from src.config import CONFIGS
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
