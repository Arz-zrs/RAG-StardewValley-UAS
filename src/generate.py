import ollama
from src.retrieve import retrieve
from src.router import route
from src.config import GEN_MODEL, CONFIGS

SYS = """You are a Stardew Valley assistant. Answer ONLY from the numbered context.
Cite sources like [1] or [L1]. Copy numbers exactly. If the answer is not in the
context, say it is not in your knowledge base. Answer in the question's language."""


def answer(q, config="E"):
    cfg = CONFIGS[config]
    r = route(q) if cfg["lookup"] else {"lookup": None, "filters": {}}
    hits = retrieve(
        q,
        corpus=cfg["corpus"],
        hybrid=cfg["hybrid"],
        rerank=cfg["rerank"],
        filters=r["filters"] or None,
    )
    ctx = ([r["lookup"]] if r["lookup"] else []) + [
        f"[{i+1}] ({h['page_title']} · {h.get('section','')})\n{h['text']}"
        for i, h in enumerate(hits)
    ]
    out = ollama.chat(
        model=GEN_MODEL,
        messages=[
            {"role": "system", "content": SYS},
            {
                "role": "user",
                "content": f"Context:\n\n" + "\n\n".join(ctx) + f"\n\nQuestion: {q}",
            },
        ],
        options={"temperature": 0.2, "num_ctx": 8192},
    ) 
    return out["message"]["content"], [h["text"] for h in hits], hits
