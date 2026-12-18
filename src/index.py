import json, chromadb
from sentence_transformers import SentenceTransformer
from src.config import CHUNKS, DB, EMB_MODEL, DEVICE

def run():
    client = chromadb.PersistentClient(path=str(DB))
    emb = SentenceTransformer(EMB_MODEL, device=DEVICE)
    for name in ("typed", "fixed"):
        chunks = [
            json.loads(l)
            for l in (CHUNKS / f"{name}.jsonl").read_text(encoding="utf-8").splitlines()
        ]
        try:
            client.delete_collection(name)
        except Exception:
            pass
        col = client.create_collection(name, metadata={"hnsw:space": "cosine"})
        vecs = emb.encode(
            [c["text"] for c in chunks],
            batch_size=16,
            normalize_embeddings=True,
            show_progress_bar=True,
        )
        for i in range(0, len(chunks), 500):
            b = chunks[i : i + 500]
            col.add(
                ids=[c["chunk_id"] for c in b],
                documents=[c["text"] for c in b],
                embeddings=vecs[i : i + 500].tolist(),
                metadatas=[
                    {
                        k: v
                        for k, v in c.items()
                        if k not in ("text", "chunk_id") and v is not None
                    }
                    for c in b
                ],
            )
