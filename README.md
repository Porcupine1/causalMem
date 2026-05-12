# CausalMem V0

CausalMem V0 is a small research prototype for evidence-verified causal retrieval in long-horizon agent memory.

The first testable claim is:

> Verified causal-edge retrieval should be better than similarity-only retrieval and unverified causal graph traversal.

## What It Builds

- A local Python package under `src/causalmem`.
- An AMA-Bench-compatible method shape:
  - `memory_construction(traj_text, task="")`
  - `memory_retrieve(memory, question)`
- Optional OpenAI extraction with `gpt-5.4-nano` by default.
- Configurable token-budget trajectory chunking.
- Chunk-level LLM state compression into typed state records.
- Causal and temporal relationship extraction.
- Optional embedding construction through an injected embedding engine.
- Compact BM25 seed indexing over states, deltas, patterns, trusted edges, and
  event previews.
- Deterministic edge verification and confidence scoring.
- Three retrieval modes:
  - `lexical`
  - `unverified_graph`
  - `verified_graph`
- Explicit step/turn anchoring for questions that name specific trajectory
  steps or ranges.

## Quick Start

Run tests:

```bash
python3 -m pip install -e ".[dev]"
python3 -m pytest
```

Or run the dependency-free fallback test runner:

```bash
python3 scripts/run_tests.py
```

Launch the read-only workbench:

```bash
python3 -m pip install -e ".[ui]"
python3 -m streamlit run streamlit_app.py
```

The workbench includes a dataset-first Memory Store. It can discover local
JSONL files under `data/`, download the built-in AMA-Bench dataset when missing,
process selected dataset spaces in resumable batches, and cache evaluation
results for `lexical`, `unverified_graph`, and `verified_graph` retrieval.
Persistent memories and evaluation results are stored in
`.cache/causalmem/memories.sqlite`.

Inspect one trace without using an LLM:

```bash
python3 scripts/debug_trace.py --no-llm
```

Use OpenAI extraction:

```bash
export OPENAI_API_KEY=...
python3 scripts/debug_trace.py
```

The client also reads `OPENAI_API_KEY` from a local `.env` file when the
variable is not exported. LLM calls are cached at
`.cache/causalmem/openai_cache.jsonl` by default.

## AMA-Bench Integration

The core method is implemented as `causalmem.method.CausalMemMethod`.

For AMA-Bench, use `causalmem.ama_adapter.CausalMemAMAMethod` as the method class and register it in AMA-Bench's `src/method_register.py` under a method name such as `causalmem`.

The official AMA-Bench interface is:

```python
memory_construction(traj_text, task="")
memory_retrieve(memory, question)
```

## Run A Small AMA-Bench Subset

```bash
python3 scripts/run_ama_subset.py \
  --input data/test/open_end_qa_set.jsonl \
  --episode-limit 1 \
  --questions-per-episode 2 \
  --limit 2 \
  --output results/amabench_smoke.jsonl \
  --no-llm
```

The script writes JSONL diagnostics to `results/`, including retrieved-context
lengths, edge counts, verifier-filtered edges, reference-token coverage, and
per-mode context win/tie counts. Use `--episode-start` to target a smaller
non-trivial episode without processing the largest records first:

```bash
python3 scripts/run_ama_subset.py \
  --input data/test/open_end_qa_set.jsonl \
  --episode-start 5 \
  --episode-limit 1 \
  --questions-per-episode 1 \
  --limit 1 \
  --output results/causalmem_real_small_smoke.jsonl \
  --no-llm
```

The runner also supports benchmark-family filters for leaderboard-style sweeps.
Domains and task types are normalized into `TEXT2SQL`, `SOFTWARE`, `WEB`,
`GAME`, `EMBODIED_AI`, and `OPENWORLD_QA`, matching score columns such as
`GAME_score`:

```bash
python3 scripts/run_ama_subset.py \
  --input data/test/open_end_qa_set.jsonl \
  --benchmark-category GAME \
  --episode-limit 1 \
  --questions-per-episode 1 \
  --limit 1 \
  --output results/causalmem_game_smoke.jsonl \
  --no-llm
```

Each JSONL row includes `benchmark_category`, and the printed summary includes
`benchmark_categories`, `leaderboard_context_f1`, and
`leaderboard_context_recall`. When `--generate-answers` is used, answer-score
leaderboards are included as well.

For a true end-to-end smoke test with answer generation, install the OpenAI
extra and pass `--generate-answers`:

```bash
python3 -m pip install -e ".[openai]"
python3 scripts/run_ama_subset.py \
  --input data/test/open_end_qa_set.jsonl \
  --episode-start 5 \
  --episode-limit 1 \
  --questions-per-episode 1 \
  --limit 1 \
  --output results/causalmem_llm_small_smoke.jsonl \
  --generate-answers
```

Treat these smoke runs as diagnostics, not proof of the hypothesis. In current
adversarial checks, deterministic no-LLM construction often collapses to lexical
retrieval because it only produces low-confidence temporal edges; LLM extraction
can still fail on spatial/grid reasoning examples.

## Run A Persisted Full Evaluation

`scripts/run_full_eval.py` separates memory construction from QA evaluation and
stores run-local artifacts under `results/full_eval/<run-id>/`. The same
`--run-id` can be resumed; already-saved memories are skipped unless `--rebuild`
is passed.

Local smoke test:

```bash
python3 scripts/run_full_eval.py \
  --run-id smoke_full_eval_local \
  --episode-limit 1 \
  --qa-limit 2 \
  --local-embeddings \
  --no-llm-construction \
  --no-answer-generation \
  --skip-model-preflight
```

OpenAI-backed run:

```bash
python3 scripts/run_full_eval.py \
  --llm-model gpt-5.4 \
  --embedding-model text-embedding-3-large \
  --compression-workers 3 \
  --eval-workers 2
```

Outputs include `run_config.json`, `construction_records.json`,
`processing_status.json`, `records.jsonl`, and `summary.json` or
`summary.partial.json`.

## Latest Ablation Takeaways

The fresh `gpt-5.4` ablation suite under
`results/fresh_ablation_gpt54_20260511T0505Z` suggests:

- Explicit turn-window retrieval is the clearest quality win. It improved both
  answer F1 and LLM judge score on matched and balanced answer checks.
- Compact BM25 indexing over structured records plus short event previews is the
  best current cost/quality direction for seed retrieval.
- Vector routing variants added embedding cost and did not beat the deterministic
  BM25 baseline in the latest router experiment.
- Verified graph enrichment should stay available, but global edge removal is
  too blunt because it can improve retrieval proxies while hurting answer
  quality.

The official AMA-Bench dataset can be downloaded from Hugging Face:

```bash
mkdir -p data/test
curl -L -o data/test/open_end_qa_set.jsonl \
  https://huggingface.co/datasets/AMA-bench/AMA-bench/resolve/main/test/open_end_qa_set.jsonl
```

## Current Scope

Included:

- event parsing
- configurable token-budget trajectory chunking
- chunk-level state compression
- LLM or heuristic candidate edge proposal
- temporal edge extraction with relative/exact metadata
- pluggable embedding record construction
- deterministic edge verification
- confidence labels: `high`, `medium`, `low`, `rejected`
- lexical, unverified graph, and verified graph retrieval
- compact BM25 seed indexing and explicit step/turn anchoring
- graph export for UI rendering
- read-only Streamlit workbench
- construction trace diagnostics
- adversarial retrieval tests and AMA-style diagnostics
- persisted-memory full evaluation runner with resumable construction
- answer generation and LLM judge scoring in evaluation scripts
- unit tests

Not included yet:

- full causal discovery
- graph database
- editable graph UI
- custom React frontend
- exact AMA-Agent reproduction
- completed large benchmark sweep report
