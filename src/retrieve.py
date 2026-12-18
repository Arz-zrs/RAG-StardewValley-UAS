import json, numpy as np, chromadb
from rank_bm25 import BM25Okapi
from FlagEmbedding import FlagReranker
from sentence_transformers import SentenceTransformer
from src.config import CHUNKS, DB, EMB_MODEL, RERANK_MODEL, DEVICE

_emb = SentenceTransformer(EMB_MODEL, device=DEVICE)
_rr  = FlagReranker(RERANK_MODEL, use_fp16=False)
_client = chromadb.PersistentClient(path=str(DB))
_cache = {}


def _load(corpus):
    if corpus not in _cache:
        ch = [
            json.loads(l) for l in (CHUNKS / f"{corpus}.jsonl").read_text().splitlines()
        ]
        _cache[corpus] = (
            ch,
            BM25Okapi([c["text"].lower().split() for c in ch]),
            _client.get_collection(corpus),
        )
    return _cache[corpus]


def retrieve(q, corpus="typed", hybrid=True, rerank=True, filters=None, k=5):
    ch, bm25, col = _load(corpus)
    idx = {c["chunk_id"]: i for i, c in enumerate(ch)}
    where = (
        {"$and": [{kk: {"$eq": vv}} for kk, vv in filters.items()]} if filters else None
    )
    dense = col.query(
        query_embeddings=_emb.encode([q], normalize_embeddings=True).tolist()
    )["ids"][0]
    if not hybrid:
        top = dense[:k]
    else:
        sparse = np.argsort(bm25.get_scores(q.lower().split()))[::-1][:20]
        scores = {}
        for ranked in (dense, [ch[i]["chunk_id"] for i in sparse]):
            for r, cid in enumerate(ranked):
                scores[cid] = scores.get(cid, 0) + 1 / (60 + r + 1)
        top = sorted(scores, key=scores.get, reverse=True)[:20]
        if rerank:
            order = np.argsort(
                _rr.compute_score([[q, ch[idx[c]]["text"]] for c in top])
            )[::-1]
            top = [top[i] for i in order[:k]]
        else:
            top = top[:k]
    return [ch[idx[c]] for c in top]
