import os
import numpy as np
from openai import OpenAI
from src.config import LLM_BASE, GEN_MODEL, EMBED_BACKEND, EMB_MODEL, LM_EMB_MODEL, DEVICE

_client = OpenAI(base_url=LLM_BASE, api_key=os.getenv("OPENAI_API_KEY", "lm-studio"))
_st_emb = None


def chat(messages, model=GEN_MODEL, temperature=0.2, max_tokens=1024):
    r = _client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=temperature,
        max_tokens=max_tokens,
    )
    return r.choices[0].message.content


def _normalize(vecs):
    arr = np.asarray(vecs, dtype=np.float32)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    return (arr / norms).tolist()


def embed(texts, batch_size=32, show_progress=False):
    if EMBED_BACKEND == "lmstudio":
        out = []
        total = len(texts)
        for i in range(0, total, batch_size):
            batch = [t[:6000] for t in texts[i : i + batch_size]]
            try:
                resp = _client.embeddings.create(model=LM_EMB_MODEL, input=batch)
            except Exception:
                # Fallback to shorter truncation if a chunk exceeds server context
                batch = [t[:2000] for t in batch]
                resp = _client.embeddings.create(model=LM_EMB_MODEL, input=batch)
            out.extend(d.embedding for d in sorted(resp.data, key=lambda x: x.index))
            if show_progress and (i + batch_size >= total or (i // batch_size) % 10 == 0):
                print(f"embedded {min(i + batch_size, total)}/{total}")
        return _normalize(out)

    global _st_emb
    if _st_emb is None:
        from sentence_transformers import SentenceTransformer

        _st_emb = SentenceTransformer(EMB_MODEL, device=DEVICE)
    return _st_emb.encode(
        texts,
        batch_size=min(batch_size, 16),
        normalize_embeddings=True,
        show_progress_bar=show_progress,
    ).tolist()
