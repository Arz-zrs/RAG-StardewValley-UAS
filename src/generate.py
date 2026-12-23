from src.config import CONFIGS
from src.llm import chat
from src.retrieve import query_item, query_plan, retrieve
from src.router import route

SYS = """You are a Stardew Valley assistant. Answer ONLY from the provided context.
Cite sources inline at the end of claims using: [source: 'file.json', chunk: 'chunk_id'] (or [source: 'stardew.db', chunk: 'L1']).
When multiple sources or chunks support a claim, group them in one bracket: [source: 'file1.json', 'file2.json', chunk: 'id1', 'id2'].
Copy numbers and their labels exactly. Do not compute percentage bonuses or invent prices that are not stated in the context.
If a cost or price question has multiple supported interpretations (for example fruit/produce base sell price vs seed/sapling/shop/trade price), you MUST answer each interpretation separately in its own sentence with its own citation. For a question like "How much does X cost?", if the context gives a seed/sapling/shop/trade price for X (such as a Banana Sapling price in Dragon Teeth from the Island Trader) as well as the item's base sell price, report BOTH; omitting one of them is an incomplete answer. If only one is supported, answer that one and do not guess the other.
Table rows are identified by their explicit row subject (such as Name or Item): a row labelled "Island Obelisk (page: Banana)" describes the Island Obelisk, so an ingredient or cost listed there (e.g. Banana (10)) is not the price of a Banana. A row for another entity that mentions the queried item as an ingredient does not give the queried item's price.
If the answer is not in the context, say it is not in your knowledge base. Answer in the question's language."""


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
    note = ""
    if len(query_plan(q)) > 1:
        item = query_item(q) or "the item"
        note = (
            f"This price question about {item} has multiple valid readings. "
            f"First give the base sell price of {item} from the context with a citation, "
            f"then give the cost of buying its seed/sapling or shop listing "
            f"(item name + price + shop/trader) from the context with a citation. "
            "Do not report a sapling's own sell price as its purchase cost. "
            "If one reading is not supported by the context, say so.\n\n"
        )
    text = chat(
        [
            {"role": "system", "content": SYS},
            {
                "role": "user",
                "content": "Context:\n\n"
                + "\n\n".join(ctx)
                + f"\n\n{note}Question: {q}",
            },
        ],
        temperature=0.0,
    )
    return text, lookup + [h["text"] for h in hits], [h["chunk_id"] for h in hits]
