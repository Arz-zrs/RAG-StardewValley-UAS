import json, chromadb
from src.config import CHUNKS, DB
from src.llm import embed


def run():
    client = chromadb.PersistentClient(path=str(DB))
    for name in ("typed", "fixed"):
        chunks = [
            json.loads(l)
            for l in (CHUNKS / f"{name}.jsonl").read_text(encoding="utf-8").splitlines()
            if l.strip()
        ]
        try:
            client.delete_collection(name)
        except Exception:
            pass
        col = client.create_collection(name, metadata={"hnsw:space": "cosine"})
        vecs = embed([c["text"] for c in chunks], batch_size=32, show_progress=True)
        for i in range(0, len(chunks), 500):
            b = chunks[i : i + 500]
            col.add(
                ids=[c["chunk_id"] for c in b],
                documents=[c["text"] for c in b],
                embeddings=vecs[i : i + 500],
                metadatas=[
                    {
                        k: v
                        for k, v in c.items()
                        if k not in ("text", "chunk_id") and v is not None
                    }
                    for c in b
                ],
            )
