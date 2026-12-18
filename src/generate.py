from src.llm import chat
from src.retrieve import retrieve
from src.router import route
from src.config import CONFIGS

SYS = """You are a Stardew Valley assistant. Answer ONLY from the numbered context.
Cite sources like [1] or [L1]. Copy numbers exactly. If the answer is not in the
context, say it is not in your knowledge base. Answer in the question's language."""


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
    lookup = [r["lookup"]] if r["lookup"] else []
    ctx = lookup + [
        f"[{i+1}] ({h['page_title']} · {h.get('section','')})\n{h['text']}"
        for i, h in enumerate(hits)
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
