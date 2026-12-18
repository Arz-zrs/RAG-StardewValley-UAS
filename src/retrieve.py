import json, time, numpy as np, chromadb
from rank_bm25 import BM25Okapi
from FlagEmbedding import FlagReranker
from sentence_transformers import SentenceTransformer
from src.config import CHUNKS, DB, RESULTS, EMB_MODEL, RERANK_MODEL, DEVICE

_emb = None
_rr = None
_client = None
_cache = {}


def _get_emb():
    global _emb
    if _emb is None:
        _emb = SentenceTransformer(EMB_MODEL, device=DEVICE)
    return _emb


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


def retrieve(q, corpus="typed", hybrid=True, rerank=True, filters=None, k=5):
    ch, bm25, col = _load(corpus)
    idx = {c["chunk_id"]: i for i, c in enumerate(ch)}
    if filters and len(filters) > 1:
        where = {"$and": [{kk: {"$contains": vv}} for kk, vv in filters.items()]}
    elif filters:
        kk, vv = next(iter(filters.items()))
        where = {kk: {"$contains": vv}}
    else:
        where = None
    q_emb = _get_emb().encode([q], normalize_embeddings=True).tolist()
    n_res = 20 if hybrid else k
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
        top = dense[:k]
    else:
        sparse = np.argsort(bm25.get_scores(q.lower().split()))[::-1][:20]
        scores = {}
        for ranked in (dense, [ch[i]["chunk_id"] for i in sparse]):
            for r, cid in enumerate(ranked):
                scores[cid] = scores.get(cid, 0) + 1 / (60 + r + 1)
        top = sorted(scores, key=scores.get, reverse=True)[:20]
        if rerank and top:
            order = np.argsort(
                _get_rr().compute_score([[q, ch[idx[c]]["text"]] for c in top])
            )[::-1]
            top = [top[i] for i in order[:k]]
        else:
            top = top[:k]
    return [ch[idx[c]] for c in top]
