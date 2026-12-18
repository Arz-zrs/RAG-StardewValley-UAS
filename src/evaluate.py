import json, re
from datasets import Dataset
from ragas import evaluate
from ragas.metrics import (
    faithfulness,
    answer_relevancy,
    context_precision,
    context_recall,
)
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.run_config import RunConfig  # if ImportError: from ragas import RunConfig
from langchain_openai import ChatOpenAI
from langchain_huggingface import HuggingFaceEmbeddings
from src.config import JUDGE_MODEL, EMB_MODEL, RESULTS, LLM_BASE, DEVICE

NAMES = ["faithfulness", "answer_relevancy", "context_precision", "context_recall"]
METRICS = [faithfulness, answer_relevancy, context_precision, context_recall]
judge = LangchainLLMWrapper(
    ChatOpenAI(
        base_url=LLM_BASE,
        api_key="lm-studio",
        model=JUDGE_MODEL,
        temperature=0,
        timeout=600,
    )
)
jemb = LangchainEmbeddingsWrapper(
    HuggingFaceEmbeddings(
        model_name=EMB_MODEL,
        model_kwargs={"device": DEVICE},
        encode_kwargs={"normalize_embeddings": True},
    )
)
RUN = RunConfig(max_workers=1, timeout=600, max_retries=3) 


def score(rows):
    ds = Dataset.from_dict(
        {
            "question": [r["question"] for r in rows],
            "contexts": [r["contexts"] for r in rows],
            "answer": [r["answer"] for r in rows],
            "ground_truth": [r["ground_truth"] for r in rows],
        }
    )
    return evaluate(
        ds,
        metrics=METRICS,
        llm=judge,
        embeddings=jemb,
        run_config=RUN,
        show_progress=True,
    ).to_pandas()


def nums(s):
    return re.findall(r"-?\d+(?:\.\d+)?", s.replace(",", ""))


def run(configs="ABCDE"):
    RESULTS.mkdir(parents=True, exist_ok=True)
    for cfg in configs:
        rows = [
            json.loads(l)
            for l in (RESULTS / f"answers_{cfg}.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
        ]
        df = score(rows)
        assert len(df) == len(rows)  # ragas preserves input order
        df.insert(0, "id", [r["id"] for r in rows])
        df["tier"] = [r["tier"] for r in rows]
        bad = df[df[NAMES].isna().any(axis=1)]  # judge parse failures → one retry
        if len(bad):
            retry = score([rows[i] for i in bad.index])
            for c in NAMES:
                df.loc[bad.index, c] = retry[c].values
        # custom metrics beyond RAGAS
        df["t4_exact"] = [
            r["tier"] == "T4" and nums(r["ground_truth"])[0] in nums(r["answer"])
            for r in rows
        ]
        df["hit_at_5"] = [
            bool(set(r.get("gold_ids", [])) & set(r.get("hit_ids", [])[:5]))
            for r in rows
        ]
        df.to_csv(RESULTS / f"scores_{cfg}.csv", index=False)
        print(cfg, "NaNs left:", df[NAMES].isna().sum().to_dict())
        print(df.groupby("tier")[NAMES].mean())
