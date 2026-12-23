import json, re, time, numpy as np, chromadb
from rank_bm25 import BM25Okapi
from FlagEmbedding import FlagReranker
from src.config import CHUNKS, DB, RESULTS, RERANK_MODEL
from src.llm import embed

_rr = None
_client = None
_cache = {}

PRICE_INTENT = re.compile(r"\b(how much|cost|costs|price|prices|worth)\b", re.I)
QUALIFIERS = re.compile(
    r"\b(buy|buys|buying|bought|purchase\w*|seed|seeds|sapling|saplings|"
    r"source|shop|trader|cart|store)\b",
    re.I,
)
SELL_ONLY = re.compile(r"\b(sell|sells|selling|sold)\b", re.I)
COST_WORD = re.compile(r"\b(cost|costs|price|prices|worth)\b", re.I)
ITEM_PATTERNS = (
    re.compile(
        r"how much (?:does|do|is|are|would|will)\s+(?:a|an|the)?\s*"
        r"([A-Za-z][A-Za-z '&-]{1,40}?)(?:\s+(?:cost|sell|go for|worth|take)|[?.!]?$)",
        re.I,
    ),
    re.compile(
        r"(?:price|cost|value)\s+of\s+(?:a|an|the)?\s*"
        r"([A-Za-z][A-Za-z '&-]{1,40}?)(?:\s+(?:in|at|from|on)\b|[?.!]?$)",
        re.I,
    ),
    re.compile(
        r"(?:cost|price)\s+(?:for|of)\s+(?:a|an|the)?\s*"
        r"([A-Za-z][A-Za-z '&-]{1,40}?)(?:\s+(?:in|at|from|on)\b|[?.!]?$)",
        re.I,
    ),
)


def query_item(q):
    for pat in ITEM_PATTERNS:
        m = pat.search(q.strip())
        if m:
            item = m.group(1).strip(" '&-")
            if item and len(item.split()) <= 4:
                return item
    return None


def query_plan(q):
    """Original query plus disambiguating facets for ambiguous price questions.

    "How much does a banana cost?" can mean the fruit's sell price or the
    sapling's shop/trade price. Qualified questions keep the original query
    only so explicit sell/buy/sapling intent is not diluted.
    """
    if not PRICE_INTENT.search(q):
        return [q]
    if QUALIFIERS.search(q) or (SELL_ONLY.search(q) and not COST_WORD.search(q)):
        return [q]
    item = query_item(q)
    if not item:
        return [q]
    low = item.lower()
    return [
        q,
        f"{low} sell price base quality",
        f"{low} sapling seed price buy source trader",
        f"{low} price shop trader cart unit price",
    ]


def _get_rr():
    global _rr
    if _rr is None:
        _rr = FlagReranker(RERANK_MODEL, use_fp16=False)
    return _rr


def _get_client():
    global _client
    if _client is None:
        _client = chromadb.PersistentClient(path=str(DB))
    return _client


def _load(corpus):
    if corpus not in _cache:
        ch = [
            json.loads(l)
            for l in (CHUNKS / f"{corpus}.jsonl").read_text(encoding="utf-8").splitlines()
            if l.strip()
        ]
        _cache[corpus] = (
            ch,
            BM25Okapi([c["text"].lower().split() for c in ch]),
            _get_client().get_collection(corpus),
        )
    return _cache[corpus]


def _where(filters):
    if filters and len(filters) > 1:
        return {"$and": [{kk: {"$contains": vv}} for kk, vv in filters.items()]}
    if filters:
        kk, vv = next(iter(filters.items()))
        return {kk: {"$contains": vv}}
    return None


def _price_relevant(chunk, item):
    """Keep item-focused evidence for ambiguous price queries.

    Multi-row table chunks are only kept when their row subject names the
    queried item (so a 'Coffee Bean' row in a shop table survives while a
    50-row shop price list that merely mentions it is dropped).
    """
    if item not in chunk["text"].lower():
        return False
    if chunk.get("chunk_type") in ("table_row", "recipe") and chunk.get(
        "row_subjects"
    ):
        subject = (chunk.get("row_subject") or "").lower()
        if subject:
            return item in subject
        subjects = [
            s.strip().lower()
            for s in (chunk.get("row_subjects") or "").split(",")
            if s.strip()
        ]
        # A multi-row chunk is still focused when the queried/item-named row
        # leads the chunk (e.g. "Banana Sapling" first in Island Trader stock);
        # a long price list where it is buried near the end is not.
        return bool(subjects) and item in subjects[0]
    return True


def _candidates(
    q, ch, bm25, col, corpus, hybrid, filters, where, limit, index
):
    """Return an ordered list of chunk_ids for one query."""
    q_emb = embed([q])
    n_res = 20 if hybrid else max(limit, 8)
    dense = col.query(query_embeddings=q_emb, n_results=n_res, where=where)["ids"][0]
    if not dense and where is not None:
        RESULTS.mkdir(parents=True, exist_ok=True)
        with (RESULTS / "fallback.jsonl").open("a", encoding="utf-8") as f:
            f.write(
                json.dumps(
                    {
                        "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
                        "query": q,
                        "corpus": corpus,
                        "filters": filters,
                    }
                )
                + "\n"
            )
        dense = col.query(query_embeddings=q_emb, n_results=n_res)["ids"][0]
    if not hybrid:
        return dense[:limit]
    sparse_idx = np.argsort(bm25.get_scores(q.lower().split()))[::-1][:20]
    sparse = [ch[i]["chunk_id"] for i in sparse_idx if i < len(ch)]
    rrf = {}
    for ranked in (dense, sparse):
        for r, cid in enumerate(ranked):
            if cid in index:
                rrf[cid] = rrf.get(cid, 0) + 1 / (60 + r + 1)
    return sorted(rrf, key=rrf.get, reverse=True)[:20]


def _rerank_pool(query, pool, ch, index):
    """Rerank a candidate pool against one (possibly facet-expanded) query."""
    pairs = [[query, ch[index[cid]]["text"]] for cid in pool]
    raw = _get_rr().compute_score(pairs)
    best = {cid: float(score) for cid, score in zip(pool, raw)}
    return sorted(pool, key=lambda c: best[c], reverse=True)


def retrieve(q, corpus="typed", hybrid=True, rerank=True, filters=None, k=5):
    ch, bm25, col = _load(corpus)
    index = {c["chunk_id"]: i for i, c in enumerate(ch)}
    where = _where(filters)
    queries = query_plan(q)

    if len(queries) == 1:
        per_query = _candidates(
            q, ch, bm25, col, corpus, hybrid, filters, where, k, index
        )
        pool = per_query[:k] if not hybrid else per_query[:20]
        if rerank and pool:
            pool = _rerank_pool(q, pool, ch, index)
        return [ch[index[c]] for c in pool[:k]]

    pooled = {}
    item_name = query_item(q)
    item = item_name.lower() if item_name else None
    for qq in queries:
        ranked = _candidates(
            qq, ch, bm25, col, corpus, hybrid, filters, where, max(k, 8), index
        )
        if item:
            relevant = [
                c
                for c in ranked
                if _price_relevant(ch[index[c]], item)
            ]
            if relevant:
                ranked = relevant
        for r, cid in enumerate(ranked):
            pooled[cid] = pooled.get(cid, 0) + 1 / (60 + r + 1)
    pool = sorted(pooled, key=pooled.get, reverse=True)[: max(30, k * 4)]
    if rerank and pool:
        combined = " ; ".join(queries)
        pool = _rerank_pool(combined, pool, ch, index)
    return [ch[index[c]] for c in pool[:k]]
