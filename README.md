# Stardew Valley RAG

A local Retrieval-Augmented Generation (RAG) pipeline and evaluation harness for the
[Stardew Valley Wiki](https://stardewvalleywiki.com/). The project compares five
retrieval/chunking configurations (`A`–`E`) on a 25-question test set using local
models served by LM Studio.

## Features

- **Two chunking strategies**
  - `fixed` — naive overlapping word windows (baseline)
  - `typed` — structure-aware chunks: table rows, recipes, entity lists, and prose windows
- **Retrieval**
  - Dense search with ChromaDB
  - Sparse search with BM25
  - Hybrid fusion using Reciprocal Rank Fusion (RRF)
  - Optional `BAAI/bge-reranker-v2-m3` reranking
- **Structured lookup**
  - SQLite database of crops, fish, recipes, bundles, and villager gifts
  - Router handles numeric crop cost/profit questions deterministically
- **Generation**
  - Local OpenAI-compatible chat model via LM Studio
  - Answers grounded in retrieved context with inline citations
- **Evaluation**
  - Ragas metrics: faithfulness, answer relevancy, context precision, context recall
  - Paired bootstrap comparison report between configurations
- **Interfaces**
  - Interactive menu, interactive chat, demo transcript generation, batch evaluation

## Requirements

- Python 3.11 (the project is tested with a local `.venv`)
- [LM Studio](https://lmstudio.ai/) running its OpenAI-compatible local server
  (`http://localhost:1234/v1` by default)
- Recommended local models:
  - Generator: `qwen2.5-7b-instruct`
  - Judge: `meta-llama-3.1-8b-instruct`
  - Embedding: `text-embedding-bge-m3` (LM Studio) or `BAAI/bge-m3`
    (local `sentence-transformers` backend)
  - Reranker: `BAAI/bge-reranker-v2-m3` (downloaded through `FlagEmbedding`)

The pipeline is designed to run on modest hardware (8 GB VRAM / 16 GB RAM):
embeddings and reranking can run on CPU while the chat models run in LM Studio.

## Setup

```powershell
# 1. Create and activate a virtual environment
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install dependencies
pip install -r requirements.txt

# 3. Create local configuration
Copy-Item .env.example .env
```

Edit `.env` and make sure the model IDs match the IDs shown in LM Studio
(`GET /v1/models` or `lms ps`).

### Key environment variables

| Variable | Description | Example |
|---|---|---|
| `RAG_LLM_BASE_URL` | OpenAI-compatible server URL | `http://localhost:1234/v1` |
| `RAG_GEN_MODEL` | Answer generation model | `qwen2.5-7b-instruct` |
| `RAG_JUDGE_MODEL` | Ragas judge model | `meta-llama-3.1-8b-instruct` |
| `RAG_EMBED_BACKEND` | Embedding backend: `lmstudio` or `cpu` | `lmstudio` |
| `RAG_LM_EMB_MODEL` | Embedding model served by LM Studio | `text-embedding-bge-m3` |
| `RAG_EMB_MODEL` | Local sentence-transformers embedding model | `BAAI/bge-m3` |
| `RAG_RERANK_MODEL` | Cross-encoder reranker | `BAAI/bge-reranker-v2-m3` |
| `RAG_DEVICE` | Device for local embedder/reranker | `cpu` |
| `RAG_JUDGE_MAX_TOKENS` | Max output tokens for judge calls | `2048` (default) |
| `RAG_JUDGE_TIMEOUT` | Per-call judge timeout in seconds | `120` (default) |
| `RAG_JUDGE_RETRY_TEMPERATURE` | Nonzero temperature for failed-metric retry judge | `0.3` (default) |
| `RAG_JUDGE_RETRY_MAX_TOKENS` | Max output tokens for failed-metric retries | `1024` (default) |
| `OPENAI_BASE_URL` / `OPENAI_API_KEY` | Local-server guardrail so stray OpenAI clients never call a remote API | `http://localhost:1234/v1` / `lm-studio` |

## Quick Start

Run the interactive menu:

```powershell
python main.py
```

Menu options:

| Option | Action |
|---:|---|
| `1` | Chat (interactive) |
| `2` | Demo (generate answers for configs `A`–`E` and write demo transcript) |
| `3` | Judge & Report (score answers with Ragas and generate comparison report) |
| `4` | Report only (rebuild report from existing score CSVs) |
| `0` | Exit |

Direct commands:

```powershell
# Interactive chat (default config E)
python main.py --chat --config E

# Chat with follow-up question rewriting
python main.py --chat --config E --rewrite

# Generate answers/test outputs for selected configs
python demo.py --configs ABCDE
python demo.py --configs A,C

# Score answers and build report
python judge.py --config ABCDE

# Rebuild report only
python judge.py --report-only
```

## Data Sources

The knowledge base is built from two manually collected local sources. **No wiki API or automatic scraping is used** anywhere in the pipeline.

1. **Stardew Valley Wiki pages saved manually as HTML**
   - Pages are collected manually by the user and saved in `data/html/` (for example
     `Banana - Stardew Valley Wiki.html`, `Cooking - Stardew Valley Wiki.html`).
   - `python pipeline.py ingest` only reads these local files and converts them into
     `data/raw/*.json`. It makes no network requests and exits with an error if
     `data/html/` has no `.html` files.
   - The raw JSON is then parsed directly by the chunker (`typed` and `fixed`
     corpora) and by the structured extractor where applicable.

2. **Stardew Valley game files extracted from XNB to JSON**
   - The relevant game data files (for example `Crops.json`, `Objects.json`,
     `Bundles.json`, `NPCGiftTastes.json`) are extracted from the game's XNB
     assets and stored in `data/gamedata/Data/`.
   - `python pipeline.py structure` prefers these game-data files when available
     for crops, bundles, and villager gift tastes, producing `data/structured/stardew.db`.
   - Wiki tables are used for structured data not present in the extracted game
     files (such as fish and cooking recipes).

The supplied dataset already contains the collected `data/html/` and
`data/gamedata/` inputs, so the pipeline can be run offline without re-downloading
the wiki. Because the data is manually curated, update `data/html/` or `data/gamedata/`
and rerun the relevant pipeline stages when the underlying game version or wiki
content changes.

## Data Pipeline

All pipeline stages are available through `pipeline.py`:

| Command | Purpose | Main outputs |
|---|---|---|
| `python pipeline.py check` | Check LM Studio connectivity and configured model IDs | Console report |
| `python pipeline.py ingest` | Convert manually saved HTML from `data/html/` into `data/raw/` (offline; no API calls) | `data/raw/*.json` |
| `python pipeline.py structure` | Extract structured tables from game files (`data/gamedata/Data/`) and wiki HTML | `data/structured/stardew.db` |
| `python pipeline.py chunk` | Build both chunk corpora and corpus statistics | `data/chunks/typed.jsonl`, `data/chunks/fixed.jsonl`, `results/corpus_stats.json` |
| `python pipeline.py index` | Embed chunks and populate ChromaDB collections | `db/` collections `typed` and `fixed` |
| `python pipeline.py validate` | Validate test set structure and expected source pages | Console checks |
| `python pipeline.py smoke` | Smoke-test router and retrieval | Console assertions |

The current corpus statistics (`results/corpus_stats.json`) are:

- 213 wiki pages
- 6,253 typed chunks (3,470 `table_row`, 1,848 `prose`, 892 `recipe`, 43 `entity_list`)
- 1,278 fixed chunks
- ~69.8% of typed chunks derived from tables/recipes
- 59.4% of typed chunks contain numbers (5.49 numeric values per chunk on average), with 176 multi-constraint table rows

### Chunking strategies

Both corpora are generated from the same `data/raw/*.json` pages by `src/chunk.py`, but they preserve different amounts of structure:

| Strategy | Splitting rule | Used by |
|---|---|---|
| `fixed` | Word windows over the full page text: 400 words with 40-word overlap. HTML is stripped and table/section structure is ignored. | `A`, `B` |
| `typed` | Structure-aware units: keyed table rows and recipe rows are atomic, gift lists stay whole, and prose is split into 400-word windows with 60-word overlap. | `C`, `D`, `E` |

`fixed` is the naive baseline. Because it ignores structure, a table header can end up in a different window from its rows, making numeric, season, and location facts harder to retrieve.

`typed` applies the following rules:

- `table_row`: a table with a header cell exactly named `season`, `location`, `weather`, or `time` is treated as a keyed table. Each row becomes one chunk, serialized as `RowSubject (page: PageTitle) - header: value; ...` so header labels and the row's own subject stay attached, and filter metadata is copied from that row. Other tables are grouped by whole records (up to 12 records or roughly 1,000 characters; oversized chunks are further split), with `data-sort-value` hidden text removed.
- Record tables (tables with a header row) use their `Name`/`Item`/`Crop`/`Fish`/`Seed` value as the row subject; when the first column is a composite cell, the first linked entity is used. Infobox/layout tables use the page title. Nested price/quality tables are rendered as labeled columns (`Sell Prices — Base: Base 150g, Silver 187g, ...; Tiller (+10%): ...`) rather than flattened value lists.
- Chunk metadata now includes `section`, `heading`, `table_kind` (`recipe`, `price`, `filter`, `infobox`, or `table`), `row_subject`, and `row_subjects`. A row whose subject differs from the page title (for example `Island Obelisk (page: Banana)`) is explicitly labeled as that entity, so its ingredients/cost are not misread as facts about the page title.
- `recipe`: a table whose header contains `ingredient` becomes one chunk per recipe row.
- `entity_list`: a section whose heading matches `gift`, `loved`, `liked`, or `universal` is kept as one chunk so a villager's gift list is not split.
- `prose`: remaining section text is split into 400-word windows with 60-word overlap, stopping at the next heading.
- Each chunk carries `chunk_id` (`<page>_t<n>`, `_p<n>`, `_r<n>`, or `_e<n>` for typed chunks; `<page>_f<n>` for fixed chunks), `page_title`, `url`, `section`, `chunk_type`, `game_version`, `wiki_revision`, and `fetched_at`. Keyed rows also carry lowercase `season`, `location`, `weather`, and/or `time` metadata used by config E filters.

### Query flow

```text
Question
  → router (optional structured crop/cost lookup + metadata filters)
  → retriever (dense Chroma + BM25 RRF, optional reranker, top-k = 5)
  → generator (Qwen via LM Studio, answer only from context + citations)
  → answers_{cfg}.jsonl
  → Ragas judge (Llama via LM Studio)
  → scores_{cfg}.csv
  → report (summary + paired bootstrap deltas)
```

Citations use the following inline format:

```text
[source: 'Banana.json', chunk: 'Banana_t0']
[source: 'stardew.db', chunk: 'L1']
```

## Configurations

Configurations are defined in `src/config.py`:

| Config | Corpus | Dense top-k | Hybrid (BM25+RRF) | Rerank | Metadata filter | Structured lookup |
|---|---|---|---|---|---|---|
| `A` | `fixed` | 5 | No | No | No | No |
| `B` | `fixed` | 20 | Yes | No | No | No |
| `C` | `typed` | 20 | Yes | No | No | No |
| `D` | `typed` | 20 | Yes | Yes | No | No |
| `E` | `typed` | 20 | Yes | Yes | Yes (season/location) | Yes (crops + item price) |

Notes:

- The `lookup` router handles numeric crop cost/profit questions such as
  `"Profit from 10 Parsnip seeds bought at 20g and sold at 35g?"`, and also
  provides a safe base-sell-price lookup for ambiguous item price questions
  such as `"How much does a banana cost?"`. The lookup uses raw object price
  data and explicitly notes that purchase/trade/sapling cost must come from the
  retrieved shop/source rows.
- Ambiguous cost/price questions trigger multi-facet retrieval and
  disambiguation notes in every config, so A–E remain comparable; only the
  lookup and metadata-filter switches differ by config.
- Metadata filters are currently applied only in config E, because the router is
  called only when `lookup=True`. Configs C and D therefore exercise typed
  chunking and reranking without metadata filters.

### Retrieval and lookup details

**Dense retrieval (A-E).** The question is embedded with the same BGE-M3 embedder used at index time and queried against the selected ChromaDB collection (`typed` or `fixed`, cosine distance with an HNSW index). Config A requests 5 dense neighbors directly. Configs B-E request 20 dense candidates so they can be fused with BM25.

**Hybrid retrieval (B-E).** `src/retrieve.py` builds a BM25Okapi index lazily in memory from the chunk texts (`text.lower().split()`) and retrieves 20 sparse candidates. Dense and sparse rankings are combined with Reciprocal Rank Fusion (RRF, k=60): each chunk receives the sum of `1/(60 + rank)` from each list, so only ranks matter and dense/BM25 scores do not need calibration. The 20 highest-scoring fused chunks become the candidate set.

**Ambiguous price query plan (A-E).** Before retrieval, `query_plan()` checks for bare cost/price questions such as `"How much does a banana cost?"` or `"How much does a Coffee Bean cost or sell for?"`. Qualified questions (buy, sell, sapling, seed, shop, etc.) use only the original query. Ambiguous questions expand into facets: the original question, a base sell-price facet, a sapling/seed source-price facet, and a shop/trader/unit-price facet. Each facet is retrieved independently, fused by RRF, and filtered to chunks relevant to the extracted item (multi-row table chunks are kept only when the item-named row leads the chunk). The fused pool is reranked against the combined facet query, so both sell-price and purchase/source-price evidence can appear in the final top-5 context.

**Reranking (D-E).** When enabled, `BAAI/bge-reranker-v2-m3` acts as a cross-encoder: for single-query questions it scores each of the 20 fused `(question, chunk)` pairs; for expanded price queries it scores the fused candidate pool against the combined facet query, sorts the scores descending, and keeps the best 5. Reranking runs on CPU with `use_fp16=False`, which improves ranking precision but adds noticeable latency.

**Metadata filters (E only).** The router extracts `season` and `location` when they appear literally in the question. On the typed dense query these become ChromaDB `$contains` filters (`$and` when there are two), because wiki cells can contain multiple values such as `"Spring, Fall"`. BM25 is deliberately left unfiltered to preserve recall. If the filtered dense query returns nothing, the query is retried without filters and the event is appended to `results/fallback.jsonl`. In the current code this path is active only in E, because `generate.answer()` calls the router only when `lookup=True`; C and D do not apply metadata filters.

**Structured lookup (E only).** The router handles deterministic arithmetic and item price lookups:

- Numeric crop cost/profit: it fires when exactly one intent is present: cost (`total cost`, `cost to buy`, `buy ... seeds`) XOR profit (`profit`, `sold`, `sell`). It extracts a number and the following word (for example, `10 Parsnip`), checks the `crops` table in `stardew.db`, and computes `n × seed_price` for cost or `n × (sell_price - seed_price)` for profit using database prices, not prices quoted in the question.
- Ambiguous item price: for questions such as `"How much does a banana cost?"`, it extracts the item and reads its base item price from `data/gamedata/Data/Objects.json`. The lookup states only the base sell price and explicitly says that purchase/trade/sapling cost must come from retrieved shop/source rows; it never turns a sapling's sell price into a fake trade cost.
- A successful lookup is prepended to the prompt as a citable `[source: 'stardew.db', chunk: 'L1']` block; normal retrieval still runs and its top-5 chunks are included.
- Multi-word item names (for example, `"Coffee Bean"`) are supported for the price lookup; unresolved items fall back to retrieval only.

**Generator disambiguation.** `src/generate.py` uses temperature `0.0` for reproducible answers, grounds table rows by their explicit subject (for example, `Island Obelisk (page: Banana)` describes the Island Obelisk, not the price of a Banana), and adds a query-specific note for ambiguous price questions. The note requires the base sell price and any seed/sapling/shop purchase cost to be reported separately with citations, and forbids treating a sapling's own sell price as its purchase cost.

## Evaluation

The test set is in `testset.csv`:

- 25 questions: 5 per tier (`T1`–`T5`)
- 22 English and 3 Indonesian questions
- The tiers are designed to test progressively harder retrieval and reasoning
  behavior:

| Tier | Count | Focus | What it tests | Test IDs |
|---|---:|---|---|---|
| `T1` | 5 | Basic single-fact lookup | Retrieve the right page/chunk and extract one direct fact (e.g., growth time, season, favorite gift, tool use, energy/health). | 1, 7, 8, 9, 10 |
| `T2` | 5 | Multi-constraint retrieval | Combine multiple conditions from the question and context, such as location, season, time, weather, bundle items, or mine floor ranges. | 2, 11, 12, 13, 14 |
| `T3` | 5 | Multi-hop / multi-part questions | Combine information across pages or sections, such as recipe/crafting ingredients plus recipe source, unlock level, or restored energy/health. | 3, 15, 16, 17, 18 |
| `T4` | 5 | Arithmetic reasoning | Retrieve prices and compute a profit or total cost. The router can answer numeric crop cost/profit queries via SQLite lookup. | 4, 19, 20, 21, 22 |
| `T5` | 5 | Cross-lingual and ambiguity handling | Three Indonesian questions against the English corpus, plus two ambiguous cost questions that require disambiguating multiple meanings and citing sources. | 5, 6, 23, 24, 25 |

`T5` ambiguity examples:

- ID `6`: `"How much does a banana cost?"` can refer to the sapling purchase cost
  or the fruit sell price; expected answer:
  `"Sapling: 5 Dragon Teeth from Island Trader; fruit sells 150g (base)"`
- ID `25`: `"How much does a Coffee Bean cost or sell for?"` can refer to the
  Traveling Cart price or the base sell price.

### Metrics

| Metric | Type | Description |
|---|---|---|
| `faithfulness` | Ragas | Whether answer claims are supported by retrieved context |
| `answer_relevancy` | Ragas | Whether the answer addresses the question |
| `context_precision` | Ragas | Whether retrieved contexts are useful for the reference answer |
| `context_recall` | Ragas | Whether the reference answer is covered by retrieved contexts |

Judge configuration:

- Uses the Ragas collections API (`Faithfulness`, `AnswerRelevancy`,
  `ContextPrecision`, `ContextRecall`) with `llm_factory` and
  `instructor.Mode.JSON_SCHEMA`.
- Uses an `AsyncOpenAI` client created and closed inside each scoring run, with
  a per-call timeout (`RAG_JUDGE_TIMEOUT`, default `120` s) and no SDK retries.
  A looping judge call is cancelled instead of hanging a full config.
- Failed metrics (exception, timeout, or `NaN`) are logged and retried
  individually with a nonzero-temperature judge
  (`RAG_JUDGE_RETRY_TEMPERATURE=0.3`, `RAG_JUDGE_RETRY_MAX_TOKENS=1024`); the
  other metrics for that row are not re-scored.
- If a retried `faithfulness` or `context_recall` still fails, the judge runs a
  compact fallback using the same Ragas prompts/schemas: faithfulness generates
  statements then scores one statement per NLI call; context recall splits the
  reference into sentences and classifies each separately. Other metrics or
  repeated failures remain `NaN` (never imputed).
- `RAG_JUDGE_MAX_TOKENS` defaults to `2048`. Make sure the judge model is loaded
  in LM Studio with a sufficient context window, for example:

```powershell
lms unload --all
lms load meta-llama-3.1-8b-instruct -c 12288 --parallel 1 -y
```

Use `-c 16384` for more headroom if memory allows (roughly 5.8 GiB GPU memory for
the 8B judge at 16K context according to LM Studio).

### Output files

Generated under `results/`:

| File | Description |
|---|---|
| `demo.md`, `demo.jsonl` | Demo transcript and structured demo rows for questions 1–6 |
| `answers_{cfg}.jsonl` | Generated answers and contexts for each config |
| `scores_{cfg}.csv` | Ragas + custom metrics per question |
| `summary.csv` | Mean metrics grouped by config and tier |
| `paired_deltas.csv` | Pairwise config comparisons (`A→B`, `B→C`, `C→D`, `D→E`, `A→E`) with bootstrap 95% CIs |
| `chat_log.jsonl` | Interactive chat history |
| `fallback.jsonl` | Queries where a filtered dense search returned no results and fell back to unfiltered search |

### Important rerun behavior

- `demo.py` stores a copy of `ground_truth` inside every `answers_{cfg}.jsonl` row.
  `src/evaluate.py` scores using that stored value, not `testset.csv`.
- `demo.py` resumes by skipping question IDs already present in `answers_{cfg}.jsonl`.
  If you change `testset.csv` (for example correcting a ground truth), either:
  1. patch/update the corresponding row in `answers_{cfg}.jsonl`, or
  2. delete/move `answers_{cfg}.jsonl` and regenerate.
- After changing ground truth or generator/retrieval behavior, rerun `judge.py`
  (or use the menu option **Judge & Report**) so `scores_{cfg}.csv` and the report
  reflect the change.

## Project Structure

```text
.
├── main.py                 # Interactive CLI menu and chat entry point
├── pipeline.py             # Data pipeline CLI: check/ingest/structure/chunk/validate/index/smoke
├── demo.py                 # Generate answers for demo questions + demo transcript
├── judge.py                # Run evaluation and build report
├── testset.csv             # 25-question evaluation test set
├── requirements.txt
├── .env.example
├── src/
│   ├── config.py           # Paths, env vars, configs A-E
│   ├── residency.py        # Warn/check which chat model is loaded in LM Studio
│   ├── ingest.py           # Import manually saved local wiki HTML (offline, no API)
│   ├── structure.py        # Extract structured SQLite tables
│   ├── chunk.py            # Typed and fixed chunkers
│   ├── index.py            # Build ChromaDB collections
│   ├── llm.py              # OpenAI-compatible chat + embedding wrapper
│   ├── router.py           # Rules + SQLite/object lookup for numeric crop and item price questions
│   ├── retrieve.py         # Dense + BM25 RRF + reranker retriever
│   ├── generate.py         # Grounded answer generation with citations
│   ├── chat.py             # Interactive chat loop
│   ├── evaluate.py         # Ragas judge and score CSV writer
│   └── report.py           # Summary and paired bootstrap report
├── data/
│   ├── html/               # Manually saved Stardew Valley Wiki HTML pages
│   ├── raw/                # Parsed wiki JSON docs (generated from data/html/)
│   ├── gamedata/           # Game data XNB files extracted to JSON (Data/*.json)
│   ├── structured/         # stardew.db (from gamedata + wiki tables)
│   └── chunks/             # typed.jsonl, fixed.jsonl
├── db/                     # ChromaDB persistence
└── results/                # Generated answers, scores, reports, logs
```

Generated directories (`data/`, `db/`, `results/`, `.venv/`, `.hf-cache/`) are
ignored by git.

## Troubleshooting

- **LM Studio connection/model errors:** run `python pipeline.py check` and verify
  `RAG_GEN_MODEL` / `RAG_JUDGE_MODEL` match `/v1/models`.
- **Wrong model resident:** unload models in LM Studio (`lms unload --all`) and load
  only the phase's model (generator for Demo/Chat, judge for Judge & Report).
- **Judge truncation/timeout errors:** if a normal answer is truncated, increase
  `RAG_JUDGE_MAX_TOKENS` while keeping the judge model's loaded context in LM
  Studio large enough (`lms load ... -c 12288` or `16384`, `--parallel 1`). If
  the judge loops, the call is cancelled after `RAG_JUDGE_TIMEOUT` seconds and
  retried per metric; check the log for `retrying failed metrics` / `compact
  fallback` and keep `RAG_JUDGE_MAX_TOKENS` modest (`2048` is enough for this
  test set).
- **Embedding backend failures:** switch `RAG_EMBED_BACKEND=cpu` to use local
  `sentence-transformers` embeddings (`RAG_EMB_MODEL=BAAI/bge-m3`) instead of LM
  Studio embeddings.
- **Stale scores after test set/code changes:** update the stored `ground_truth` in
  `answers_{cfg}.jsonl` and rerun `python judge.py --config <CFG>`.

## Attribution & Disclaimer

### Stardew Valley Wiki content

The wiki content used in this project — the manually saved pages in `data/html/`
and the derived files in `data/raw/`, `data/chunks/`, and generated answers — is
adapted from the [Stardew Valley Wiki](https://stardewvalleywiki.com/), licensed
under the
[Creative Commons Attribution-NonCommercial-ShareAlike 3.0 Unported License (CC BY-NC-SA 3.0)](https://creativecommons.org/licenses/by-nc-sa/3.0/).

- **Source:** [Stardew Valley Wiki](https://stardewvalleywiki.com/), contributed
  to by the Stardew Valley Wiki community.
- **License:** [CC BY-NC-SA 3.0](https://creativecommons.org/licenses/by-nc-sa/3.0/).
- **Changes:** Wiki pages were manually saved as HTML, parsed into JSON, split into
  retrieval chunks, embedded, and used as context for generated answers. Generated
  answers may quote or paraphrase the original wiki text.
- **Attribution:** “Stardew Valley Wiki contributors, Stardew Valley Wiki,
  CC BY-NC-SA 3.0.”

This license applies to the wiki-derived content. It does not replace the licenses
of third-party software dependencies used by this project.

### Game data and trademarks

Stardew Valley game data extracted from XNB files, along with Stardew Valley names
and assets, belongs to ConcernedApe and their respective owners. This is an
unofficial, non-commercial educational/research project and is not affiliated with
or endorsed by ConcernedApe or the Stardew Valley Wiki.

