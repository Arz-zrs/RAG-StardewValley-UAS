import asyncio, json, logging, os, re
import instructor
import pandas as pd
from openai import OpenAI
from tqdm.auto import tqdm
from ragas.embeddings.base import BaseRagasEmbedding
from ragas.llms import llm_factory
from ragas.metrics.collections import (
    AnswerRelevancy,
    ContextPrecision,
    ContextRecall,
    Faithfulness,
)
from src.config import JUDGE_MODEL, RESULTS, LLM_BASE
from src.llm import embed

NAMES = ["faithfulness", "answer_relevancy", "context_precision", "context_recall"]
JUDGE_MAX_TOKENS = int(os.getenv("RAG_JUDGE_MAX_TOKENS", "4096"))
_judge = None
_jemb = None
_metrics = None
logger = logging.getLogger(__name__)


class _AppEmbeddings(BaseRagasEmbedding):
    def embed_text(self, text, **kwargs):
        return embed([text])[0]

    def embed_texts(self, texts, **kwargs):
        return embed(texts)

    async def aembed_text(self, text, **kwargs):
        return await asyncio.to_thread(self.embed_text, text)

    async def aembed_texts(self, texts, **kwargs):
        return await asyncio.to_thread(self.embed_texts, texts)


_JUDGE_SYS = (
    "You are a strict JSON evaluation assistant. Output ONLY raw valid JSON "
    "matching the requested schema. Never wrap responses in "
    '{"name": ..., "parameters": ...}.'
)


def _get_judge_and_emb():
    global _judge, _jemb
    if _judge is None:
        _judge = llm_factory(
            JUDGE_MODEL,
            client=OpenAI(base_url=LLM_BASE, api_key="lm-studio"),
            mode=instructor.Mode.JSON_SCHEMA,
            temperature=0,
            max_tokens=JUDGE_MAX_TOKENS,
            system_prompt=_JUDGE_SYS,
        )
    if _jemb is None:
        _jemb = _AppEmbeddings()
    return _judge, _jemb


def _get_metrics():
    global _metrics
    if _metrics is None:
        judge, jemb = _get_judge_and_emb()
        _metrics = {
            "faithfulness": Faithfulness(llm=judge),
            "answer_relevancy": AnswerRelevancy(
                llm=judge, embeddings=jemb, strictness=3
            ),
            "context_precision": ContextPrecision(llm=judge),
            "context_recall": ContextRecall(llm=judge),
        }
    return _metrics


async def _score_row(metrics, row):
    values = {}
    for name in NAMES:
        metric = metrics[name]
        try:
            if name == "faithfulness":
                res = await metric.ascore(
                    user_input=row["question"],
                    response=row["answer"],
                    retrieved_contexts=row["contexts"],
                )
            elif name == "answer_relevancy":
                res = await metric.ascore(
                    user_input=row["question"],
                    response=row["answer"],
                )
            elif name == "context_precision":
                res = await metric.ascore(
                    user_input=row["question"],
                    reference=row["ground_truth"],
                    retrieved_contexts=row["contexts"],
                )
            else:
                res = await metric.ascore(
                    user_input=row["question"],
                    retrieved_contexts=row["contexts"],
                    reference=row["ground_truth"],
                )
            values[name] = res.value
        except Exception as exc:
            logger.error(
                "Row %s metric %s failed: %s(%s)",
                row.get("id"),
                name,
                type(exc).__name__,
                exc,
            )
            values[name] = float("nan")
    return values


async def _score_rows(rows):
    metrics = _get_metrics()
    results = []
    for row in tqdm(rows, desc="Evaluating"):
        results.append(await _score_row(metrics, row))
    return results


def score(rows):
    results = asyncio.run(_score_rows(rows))
    return pd.DataFrame(results, columns=NAMES)


def nums(s):
    return re.findall(r"-?\d+(?:\.\d+)?", s.replace(",", ""))


def run(configs="ABCDE"):
    RESULTS.mkdir(parents=True, exist_ok=True)
    for cfg in configs:
        ans_path = RESULTS / f"answers_{cfg}.jsonl"
        if not ans_path.exists():
            print(f"SKIP {cfg}: {ans_path} not found")
            continue
        rows = [
            json.loads(l)
            for l in ans_path.read_text(encoding="utf-8").splitlines()
            if l.strip()
        ]
        df = score(rows)
        assert len(df) == len(rows)
        df.insert(0, "id", [r["id"] for r in rows])
        df["tier"] = [r["tier"] for r in rows]
        bad = df[df[NAMES].isna().any(axis=1)]  # judge failures -> one retry
        if len(bad):
            retry = score([rows[i] for i in bad.index])
            for c in NAMES:
                df.loc[bad.index, c] = retry[c].values
        # custom metrics beyond RAGAS
        df["t4_exact"] = [
            r["tier"] == "T4"
            and bool(nums(r["ground_truth"]))
            and nums(r["ground_truth"])[0] in nums(r["answer"])
            for r in rows
        ]
        df["hit_at_5"] = [
            bool(set(r.get("gold_ids", [])) & set(r.get("hit_ids", [])[:5]))
            for r in rows
        ]
        df.to_csv(RESULTS / f"scores_{cfg}.csv", index=False)
        print(cfg, "NaNs left:", df[NAMES].isna().sum().to_dict())
        print(df.groupby("tier")[NAMES].mean())
