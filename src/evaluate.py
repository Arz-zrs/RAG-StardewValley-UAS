import asyncio, json, logging, math, os, re
import instructor
import pandas as pd
from openai import AsyncOpenAI
from tqdm.auto import tqdm
from ragas.embeddings.base import BaseRagasEmbedding
from ragas.llms import llm_factory
from ragas.llms.base import InstructorBaseRagasLLM
from ragas.metrics.collections import (
    AnswerRelevancy,
    ContextPrecision,
    ContextRecall,
    Faithfulness,
)
from ragas.metrics.collections.context_recall.util import (
    ContextRecallInput,
    ContextRecallOutput,
    ContextRecallPrompt,
)
from ragas.metrics.collections.faithfulness.util import (
    NLIStatementInput,
    NLIStatementOutput,
    NLIStatementPrompt,
    StatementGeneratorInput,
    StatementGeneratorOutput,
    StatementGeneratorPrompt,
)
from src.config import JUDGE_MODEL, RESULTS, LLM_BASE
from src.llm import embed

NAMES = ["faithfulness", "answer_relevancy", "context_precision", "context_recall"]
JUDGE_MAX_TOKENS = int(os.getenv("RAG_JUDGE_MAX_TOKENS", "2048"))
JUDGE_TIMEOUT = float(os.getenv("RAG_JUDGE_TIMEOUT", "120"))
JUDGE_RETRY_TEMPERATURE = float(os.getenv("RAG_JUDGE_RETRY_TEMPERATURE", "0.3"))
JUDGE_RETRY_MAX_TOKENS = int(os.getenv("RAG_JUDGE_RETRY_MAX_TOKENS", "1024"))
MAX_FALLBACK_STATEMENTS = 12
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


class _TimedLLM(InstructorBaseRagasLLM):
    """Per-call timeout wrapper so a looping judge cannot hang a metric."""

    def __init__(self, inner, timeout):
        self.inner = inner
        self.timeout = timeout
        self.system_prompt = getattr(inner, "system_prompt", None)

    def generate(self, prompt, response_model):
        return self.inner.generate(prompt, response_model)

    async def agenerate(self, prompt, response_model):
        try:
            return await asyncio.wait_for(
                self.inner.agenerate(prompt, response_model),
                timeout=self.timeout,
            )
        except asyncio.TimeoutError as exc:
            raise TimeoutError(
                f"judge call exceeded {self.timeout:g}s"
            ) from exc


_JUDGE_SYS = (
    "You are a strict JSON evaluation assistant. Output ONLY raw valid JSON "
    "matching the requested schema. Never wrap responses in "
    '{"name": ..., "parameters": ...}.'
)


def _build_judge(client, temperature, max_tokens):
    llm = llm_factory(
        JUDGE_MODEL,
        client=client,
        mode=instructor.Mode.JSON_SCHEMA,
        temperature=temperature,
        max_tokens=max_tokens,
        max_retries=1,
        system_prompt=_JUDGE_SYS,
    )
    return _TimedLLM(llm, JUDGE_TIMEOUT)


def _build_metrics(judge, jemb):
    return {
        "faithfulness": Faithfulness(llm=judge),
        "answer_relevancy": AnswerRelevancy(
            llm=judge, embeddings=jemb, strictness=3
        ),
        "context_precision": ContextPrecision(llm=judge),
        "context_recall": ContextRecall(llm=judge),
    }


def _is_nan(value):
    try:
        return math.isnan(float(value))
    except (TypeError, ValueError):
        return True


def _metric_kwargs(name, row):
    if name == "faithfulness":
        return dict(
            user_input=row["question"],
            response=row["answer"],
            retrieved_contexts=row["contexts"],
        )
    if name == "answer_relevancy":
        return dict(user_input=row["question"], response=row["answer"])
    if name == "context_precision":
        return dict(
            user_input=row["question"],
            reference=row["ground_truth"],
            retrieved_contexts=row["contexts"],
        )
    return dict(
        user_input=row["question"],
        retrieved_contexts=row["contexts"],
        reference=row["ground_truth"],
    )


async def _score_metric(metric, name, row):
    try:
        res = await metric.ascore(**_metric_kwargs(name, row))
        value = float(res.value)
    except Exception as exc:
        logger.error(
            "Row %s metric %s failed: %s(%s)",
            row.get("id"),
            name,
            type(exc).__name__,
            exc,
        )
        return float("nan")
    if _is_nan(value):
        logger.error("Row %s metric %s returned NaN", row.get("id"), name)
    return value


async def _score_row(metrics, row, only=None):
    values = {}
    for name in NAMES:
        if only is not None and name not in only:
            continue
        values[name] = await _score_metric(metrics[name], name, row)
    return values


async def _compact_faithfulness(judge, row):
    """Same Ragas prompts/schemas, but one statement per NLI call."""
    rid = row.get("id")
    try:
        sg_prompt = StatementGeneratorPrompt()
        statements = await judge.agenerate(
            sg_prompt.to_string(
                StatementGeneratorInput(question=row["question"], answer=row["answer"])
            ),
            StatementGeneratorOutput,
        )
        if not statements.statements:
            return float("nan")
        nli_prompt = NLIStatementPrompt()
        context = "\n".join(row["contexts"])
        verdicts = []
        for statement in statements.statements[:MAX_FALLBACK_STATEMENTS]:
            out = await judge.agenerate(
                nli_prompt.to_string(
                    NLIStatementInput(context=context, statements=[statement])
                ),
                NLIStatementOutput,
            )
            if not out.statements:
                return float("nan")
            verdicts.extend(1 if item.verdict else 0 for item in out.statements)
    except Exception as exc:
        logger.error(
            "Row %s compact faithfulness failed: %s(%s)",
            rid,
            type(exc).__name__,
            exc,
        )
        return float("nan")
    if not verdicts:
        return float("nan")
    return sum(verdicts) / len(verdicts)


async def _compact_context_recall(judge, row):
    """Same Ragas prompt/schema, but split reference and classify per sentence."""
    rid = row.get("id")
    prompt = ContextRecallPrompt()
    context = "\n".join(row["contexts"])
    parts = [
        p.strip()
        for p in re.split(r"(?<=[.!?])\s+|\n+", row["ground_truth"])
        if p.strip()
    ]
    if not parts:
        parts = [row["ground_truth"].strip()]
    attributions = []
    try:
        for part in parts[:MAX_FALLBACK_STATEMENTS]:
            out = await judge.agenerate(
                prompt.to_string(
                    ContextRecallInput(
                        question=row["question"], context=context, answer=part
                    )
                ),
                ContextRecallOutput,
            )
            if not out.classifications:
                return float("nan")
            attributions.extend(
                1 if c.attributed else 0 for c in out.classifications
            )
    except Exception as exc:
        logger.error(
            "Row %s compact context_recall failed: %s(%s)",
            rid,
            type(exc).__name__,
            exc,
        )
        return float("nan")
    if not attributions:
        return float("nan")
    return sum(attributions) / len(attributions)


async def _score_rows(rows):
    jemb = _AppEmbeddings()
    client = AsyncOpenAI(
        base_url=LLM_BASE,
        api_key=os.getenv("OPENAI_API_KEY", "lm-studio"),
        timeout=JUDGE_TIMEOUT + 5,
        max_retries=0,
    )
    try:
        primary_judge = _build_judge(client, 0.0, JUDGE_MAX_TOKENS)
        metrics = _build_metrics(primary_judge, jemb)
        retry_judge = _build_judge(
            client, JUDGE_RETRY_TEMPERATURE, JUDGE_RETRY_MAX_TOKENS
        )
        retry_metrics = _build_metrics(retry_judge, jemb)

        results = []
        for row in tqdm(rows, desc="Evaluating"):
            results.append(await _score_row(metrics, row))

        # Retry only the individual metrics that failed (NaN/exception/timeout).
        for i, row in enumerate(rows):
            failed = [n for n in NAMES if _is_nan(results[i].get(n))]
            if not failed:
                continue
            rid = row.get("id")
            logger.warning(
                "Row %s retrying failed metrics: %s", rid, ", ".join(failed)
            )
            vals = await _score_row(retry_metrics, row, only=failed)
            for name in failed:
                if not _is_nan(vals[name]):
                    results[i][name] = vals[name]
                else:
                    results[i][name] = float("nan")

            # Last resort for looping metrics: compact per-statement Ragas calls.
            for name in ("faithfulness", "context_recall"):
                if name in failed and _is_nan(results[i][name]):
                    logger.warning(
                        "Row %s metric %s trying compact fallback", rid, name
                    )
                    if name == "faithfulness":
                        val = await _compact_faithfulness(retry_judge, row)
                    else:
                        val = await _compact_context_recall(retry_judge, row)
                    if not _is_nan(val):
                        results[i][name] = val
                        logger.warning(
                            "Row %s metric %s recovered by compact fallback",
                            rid,
                            name,
                        )
                    else:
                        logger.error(
                            "Row %s metric %s left NaN after retry fallback",
                            rid,
                            name,
                        )
        return results
    finally:
        await client.close()


def score(rows):
    results = asyncio.run(_score_rows(rows))
    return pd.DataFrame(results, columns=NAMES)


def nums(s):
    return re.findall(r"-?\d+(?:\.\d+)?", s.replace(",", ""))


def run(configs="ABCDE"):
    RESULTS.mkdir(parents=True, exist_ok=True)
    print(
        f"Judge {JUDGE_MODEL}: timeout={JUDGE_TIMEOUT:g}s, "
        f"max_tokens={JUDGE_MAX_TOKENS}, "
        f"retry_temperature={JUDGE_RETRY_TEMPERATURE}, "
        f"retry_max_tokens={JUDGE_RETRY_MAX_TOKENS}"
    )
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
