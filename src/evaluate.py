import json, pandas as pd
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
from langchain_ollama import ChatOllama
from langchain_huggingface import HuggingFaceEmbeddings
from ragas import RunConfig
from langchain_openai import ChatOpenAI
from src.config import JUDGE_MODEL, EMB_MODEL, RESULTS, LLM_BASE

judge = LangchainLLMWrapper(ChatOpenAI(base_url=LLM_BASE, api_key="lm-studio",
                                       model=JUDGE_MODEL, temperature=0))
jemb = LangchainEmbeddingsWrapper(HuggingFaceEmbeddings(model_name=EMB_MODEL))
for cfg in "ABCDE":
    rows = [
        json.loads(l)
        for l in (RESULTS / f"answers_{cfg}.jsonl").read_text().splitlines()
    ]
    ds = Dataset.from_dict(
        {
            "question": [r["question"] for r in rows],
            "contexts": [r["contexts"] for r in rows],
            "answer": [r["answer"] for r in rows],
            "ground_truth": [r["ground_truth"] for r in rows],
        }
    )
    df = evaluate(
        ds,
        metrics=[faithfulness, answer_relevancy, context_precision, context_recall],
        llm=judge,
        embeddings=jemb,
    ).to_pandas()
    df["tier"] = [r["tier"] for r in rows]
    df.to_csv(RESULTS / f"scores_{cfg}.csv", index=False)
    print(
        cfg,
        df.groupby("tier")[
            ["faithfulness", "answer_relevancy", "context_precision", "context_recall"]
        ].mean(),
    )
