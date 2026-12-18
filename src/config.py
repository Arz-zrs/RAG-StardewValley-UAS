import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LLM_BASE    = os.getenv("RAG_LLM_BASE_URL", "http://localhost:1234/v1")
GEN_MODEL   = os.getenv("RAG_GEN_MODEL")
JUDGE_MODEL = os.getenv("RAG_JUDGE_MODEL")
DEVICE      = os.getenv("RAG_DEVICE", "cpu")
EMBED_BACKEND = os.getenv("RAG_EMBED_BACKEND", "cpu")

RAW, CHUNKS, DB, RESULTS = (
    ROOT / "data/raw",
    ROOT / "data/chunks",
    ROOT / "db",
    ROOT / "results",
)
CONFIGS = {
    "A": dict(corpus="fixed", hybrid=False, rerank=False, lookup=False),
    "B": dict(corpus="fixed", hybrid=True, rerank=False, lookup=False),
    "C": dict(corpus="typed", hybrid=True, rerank=False, lookup=False),
    "D": dict(corpus="typed", hybrid=True, rerank=True, lookup=False),
    "E": dict(corpus="typed", hybrid=True, rerank=True, lookup=True),
}
