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
from langchain_core.messages import SystemMessage
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_huggingface import HuggingFaceEmbeddings
from src.config import (
    JUDGE_MODEL,
    EMB_MODEL,
    LM_EMB_MODEL,
    EMBED_BACKEND,
    RESULTS,
    LLM_BASE,
    DEVICE,
)

NAMES = ["faithfulness", "answer_relevancy", "context_precision", "context_recall"]
METRICS = [faithfulness, answer_relevancy, context_precision, context_recall]
RUN = RunConfig(max_workers=1, timeout=600, max_retries=3)
_judge = None
_jemb = None


_JUDGE_SYS = SystemMessage(
    content=(
        "You are a strict JSON evaluation assistant. Follow the user prompt's output "
        "format and examples literally. Output ONLY raw valid JSON (no markdown fences, "
        'no tool calls, and never wrap responses in {"name": ..., "parameters": ...}).'
    )
)


def _clean_json_generations(res):
    for gen in res.generations:
        text = gen.text.strip()
        if text.startswith("```"):
            text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.I).strip()
            gen.text = text
            if getattr(gen, "message", None) is not None:
                gen.message.content = text
    return res


class _JudgeChatOpenAI(ChatOpenAI):
    def _prep(self, messages):
        if not messages or messages[0].type != "system":
            return [_JUDGE_SYS, *messages]
        return messages

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        return _clean_json_generations(
            super()._generate(self._prep(messages), stop=stop, run_manager=run_manager, **kwargs)
        )

    async def _agenerate(self, messages, stop=None, run_manager=None, **kwargs):
        return _clean_json_generations(
            await super()._agenerate(
                self._prep(messages), stop=stop, run_manager=run_manager, **kwargs
            )
        )


def _get_judge_and_emb():
    global _judge, _jemb
    if _judge is None:
        _judge = LangchainLLMWrapper(
            _JudgeChatOpenAI(
                base_url=LLM_BASE,
                api_key="lm-studio",
                model=JUDGE_MODEL,
                temperature=0,
                max_tokens=2048,
                timeout=600,
            )
        )
    if _jemb is None:
        if EMBED_BACKEND == "lmstudio":
            _jemb = LangchainEmbeddingsWrapper(
                OpenAIEmbeddings(
                    base_url=LLM_BASE,
                    api_key="lm-studio",
                    model=LM_EMB_MODEL,
                    check_embedding_ctx_length=False,
                )
            )
        else:
            _jemb = LangchainEmbeddingsWrapper(
                HuggingFaceEmbeddings(
                    model_name=EMB_MODEL,
                    model_kwargs={"device": DEVICE},
                    encode_kwargs={"normalize_embeddings": True},
                )
            )
    return _judge, _jemb


def score(rows):
    judge, jemb = _get_judge_and_emb()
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
