#!/usr/bin/env python3
"""Run the full persisted-memory CausalMem evaluation.

This runner deliberately separates memory construction from QA evaluation:
all episode memories are persisted first, then answer generation and judging
load from the run-local SQLite store. Outputs are written incrementally so a
long run can be resumed with the same run id.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
import threading
import time
from typing import Any, Dict, Iterable, List, Mapping, Optional

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from causalmem.amabench import first_present, format_trajectory, iter_questions
from causalmem.baselines import BASELINE_MODES
from causalmem.chunker import count_tokens
from causalmem.dataset_processor import build_config_hash
from causalmem.dataset_registry import dataset_space, inspect_dataset, iter_dataset_rows
from causalmem.evaluation import answer_from_context, judge_answer_against_reference, reference_metrics
from causalmem.embedding_engine import HashEmbeddingEngine, OpenAIEmbeddingEngine
from causalmem.llm_client import CachedOpenAIClient, LLMUnavailable, _dotenv_value
from causalmem.memory_store import MemoryStore
from causalmem.method import CausalMemMethod
from causalmem.retriever import RetrievalIndex, retrieve_details
from causalmem.verifier import CHEAP_VERIFIER_NAME, CHEAP_VERIFIER_VERSION


DEFAULT_INPUT = ROOT / "data/test/open_end_qa_set.jsonl"
DEFAULT_OUTPUT_ROOT = ROOT / "results/full_eval"
DEFAULT_LLM_MODEL = "gpt-5.4"
DEFAULT_EMBEDDING_MODEL = "text-embedding-3-large"


@dataclass
class ConstructionRow:
    episode_index: int
    episode_id: Any
    status: str
    space_id: str
    task_type: str
    total_tokens: int
    turn_count: int
    construction_ms: float = 0.0
    chunks: int = 0
    events: int = 0
    nodes: int = 0
    state_records: int = 0
    edges: int = 0
    embeddings: int = 0
    verifier_rejections: int = 0
    error: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "episode_index": self.episode_index,
            "episode_id": self.episode_id,
            "status": self.status,
            "space_id": self.space_id,
            "task_type": self.task_type,
            "total_tokens": self.total_tokens,
            "turn_count": self.turn_count,
            "construction_ms": round(float(self.construction_ms), 3),
            "chunks": self.chunks,
            "events": self.events,
            "nodes": self.nodes,
            "state_records": self.state_records,
            "edges": self.edges,
            "embeddings": self.embeddings,
            "verifier_rejections": self.verifier_rejections,
            "error": self.error,
        }


class CachedEmbeddingEngine:
    """OpenAI embedding wrapper with per-text run-local JSONL caching."""

    def __init__(
        self,
        *,
        model: str,
        cache_path: Path,
        max_chars: int = 12000,
        batch_size: int = 64,
    ) -> None:
        self.model = model
        self.cache_path = cache_path
        self.max_chars = max(1000, int(max_chars))
        self.batch_size = max(1, int(batch_size))
        self._engine = OpenAIEmbeddingEngine(model=model)
        self._cache: Dict[str, List[float]] = {}
        self._load_cache()

    def embed(self, texts: Iterable[str]) -> List[List[float]]:
        normalized = [self._normalize_text(text) for text in texts]
        keys = [self._cache_key(text) for text in normalized]
        missing: List[tuple[str, str]] = [
            (key, text)
            for key, text in zip(keys, normalized)
            if key not in self._cache
        ]
        for start in range(0, len(missing), self.batch_size):
            batch = missing[start:start + self.batch_size]
            vectors = self._engine.embed([text for _, text in batch])
            if len(vectors) != len(batch):
                raise ValueError(f"Embedding API returned {len(vectors)} vectors for {len(batch)} texts.")
            for (key, _), vector in zip(batch, vectors):
                self._cache[key] = [float(value) for value in vector]
                self._append_cache(key, self._cache[key])
        return [self._cache[key] for key in keys]

    def _normalize_text(self, text: object) -> str:
        value = str(text or "")
        if len(value) <= self.max_chars:
            return value
        return value[: self.max_chars].rstrip()

    def _cache_key(self, text: str) -> str:
        payload = json.dumps({"model": self.model, "text": text}, sort_keys=True)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def _load_cache(self) -> None:
        if not self.cache_path.exists():
            return
        for line in self.cache_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                payload = json.loads(line)
            except json.JSONDecodeError:
                continue
            key = payload.get("key")
            vector = payload.get("vector")
            if isinstance(key, str) and isinstance(vector, list):
                self._cache[key] = [float(value) for value in vector]

    def _append_cache(self, key: str, vector: List[float]) -> None:
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        with self.cache_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"key": key, "vector": vector}) + "\n")


class RateLimitedLLMClient:
    """Serialize request starts across workers and retry transient rate limits."""

    def __init__(
        self,
        client: Any,
        *,
        rpm: int = 24,
        max_retries: int = 6,
        backoff_seconds: float = 10.0,
    ) -> None:
        self.client = client
        self.rpm = max(1, int(rpm))
        self.max_retries = max(0, int(max_retries))
        self.backoff_seconds = max(1.0, float(backoff_seconds))
        self._lock = threading.Lock()
        self._next_allowed_at = 0.0

    def complete(self, system_prompt: str, user_prompt: str) -> str:
        for attempt in range(self.max_retries + 1):
            self._throttle()
            try:
                return self.client.complete(system_prompt, user_prompt)
            except Exception as exc:
                if not _is_retryable_llm_error(exc) or attempt >= self.max_retries:
                    raise
                sleep_seconds = min(
                    self.backoff_seconds * (2 ** attempt),
                    120.0,
                ) + ((attempt + 1) * 0.37)
                print(f"[stream-eval] retryable LLM error: {exc}; sleeping {sleep_seconds:.1f}s", flush=True)
                time.sleep(sleep_seconds)
        raise RuntimeError("unreachable LLM retry loop")

    def _throttle(self) -> None:
        interval = 60.0 / self.rpm
        with self._lock:
            now = time.monotonic()
            wait_for = max(0.0, self._next_allowed_at - now)
            if wait_for:
                time.sleep(wait_for)
                now = time.monotonic()
            self._next_allowed_at = max(now, self._next_allowed_at) + interval


def main() -> None:
    args = _parse_args()
    dataset = inspect_dataset(
        dataset_id=args.dataset_id,
        display_name="AMA-Bench Open End QA",
        path=args.input,
    )
    run_id = args.run_id or datetime.now(timezone.utc).strftime("full_eval_%Y%m%dT%H%M%SZ")
    output_dir = args.output_root / run_id
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "caches").mkdir(exist_ok=True)
    (output_dir / "stores").mkdir(exist_ok=True)

    config = _run_config(args, dataset, run_id, output_dir)
    _write_json(output_dir / "run_config.json", config)
    _preflight(args, output_dir)
    if args.preflight_only:
        print(f"Preflight succeeded for {run_id}.")
        return

    started = time.time()
    if args.stream_evaluation_only:
        records = _run_stream_evaluation(args, output_dir)
        construction_rows = _load_construction_rows(output_dir / "construction_records.json")
        summary = _summarize_records(records, construction_rows, elapsed_seconds=time.time() - started)
        _write_outputs(output_dir, summary, records, construction_rows)
        print(f"Stream evaluation complete: {output_dir}")
        return

    store = MemoryStore(output_dir / "stores" / "full_eval.sqlite")
    store.register_dataset(dataset.to_record())

    construction_rows = _construct_all_memories(args, dataset, output_dir, store)
    _write_json(output_dir / "construction_records.json", {"records": construction_rows})
    _write_json(
        output_dir / "processing_status.json",
        _processing_status_payload(store, dataset, construction_rows),
    )
    if args.construction_only:
        summary = _summarize_records([], construction_rows, elapsed_seconds=time.time() - started)
        _write_outputs(output_dir, summary, [], construction_rows)
        print(f"Constructed memories only: {output_dir}")
        return

    records = _run_full_evaluation(args, output_dir, store)
    summary = _summarize_records(records, construction_rows, elapsed_seconds=time.time() - started)
    _write_outputs(output_dir, summary, records, construction_rows)
    print(f"Wrote full evaluation run to {output_dir}")
    print(json.dumps(summary.get("score_breakdown", {}).get("overall", {}), indent=2, sort_keys=True))


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--run-id", default="")
    parser.add_argument("--dataset-id", default="amabench_open_end_qa_full")
    parser.add_argument("--llm-model", default=DEFAULT_LLM_MODEL)
    parser.add_argument("--embedding-model", default=DEFAULT_EMBEDDING_MODEL)
    parser.add_argument("--chunk-size", type=int, default=800)
    parser.add_argument("--chunk-overlap", type=int, default=80)
    parser.add_argument("--compression-workers", type=int, default=1)
    parser.add_argument("--top-k-events", type=int, default=5)
    parser.add_argument("--max-edges", type=int, default=8)
    parser.add_argument("--max-context-chars", type=int, default=60000)
    parser.add_argument("--include-medium", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--episode-start", type=int, default=0)
    parser.add_argument("--episode-limit", type=int, default=None)
    parser.add_argument("--qa-limit", type=int, default=None)
    parser.add_argument("--question-type", default=None)
    parser.add_argument("--space-id", default=None)
    parser.add_argument("--task-type", default=None)
    parser.add_argument("--rebuild", action="store_true")
    parser.add_argument("--construction-only", action="store_true")
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--skip-model-preflight", action="store_true")
    parser.add_argument("--no-llm-construction", action="store_true")
    parser.add_argument("--no-answer-generation", action="store_true")
    parser.add_argument("--local-embeddings", action="store_true", help="Use deterministic local embeddings for smoke tests only.")
    parser.add_argument("--stream-evaluation-only", action="store_true", help="Watch a run-local store and evaluate persisted episode QA rows.")
    parser.add_argument("--eval-workers", type=int, default=2)
    parser.add_argument("--llm-rpm", type=int, default=24)
    parser.add_argument("--stream-poll-seconds", type=float, default=20.0)
    parser.add_argument("--stream-idle-exit-seconds", type=float, default=0.0)
    parser.add_argument("--embedding-max-chars", type=int, default=12000)
    parser.add_argument("--embedding-batch-size", type=int, default=64)
    return parser.parse_args()


def _run_config(args: argparse.Namespace, dataset: Any, run_id: str, output_dir: Path) -> Dict[str, Any]:
    return {
        "run_id": run_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "run_type": "evaluation",
        "evaluation_type": "full_eval",
        "input": str(args.input),
        "output_dir": str(output_dir),
        "dataset_id": args.dataset_id,
        "dataset_hash": dataset.dataset_hash,
        "total_episodes": dataset.row_count,
        "total_qa_pairs": _count_qa_pairs(args.input),
        "llm_model": args.llm_model,
        "answer_model": args.llm_model,
        "judge_model": args.llm_model,
        "embedding_model": args.embedding_model,
        "verifier_name": CHEAP_VERIFIER_NAME,
        "verifier_version": CHEAP_VERIFIER_VERSION,
        "chunk_size": args.chunk_size,
        "chunk_overlap": args.chunk_overlap,
        "compression_workers": args.compression_workers,
        "top_k_events": args.top_k_events,
        "max_edges": args.max_edges,
        "max_context_chars": args.max_context_chars,
        "include_medium": args.include_medium,
        "local_embeddings": args.local_embeddings,
        "stream_evaluation_only": args.stream_evaluation_only,
        "eval_workers": args.eval_workers,
        "llm_rpm": args.llm_rpm,
        "episode_start": args.episode_start,
        "episode_limit": args.episode_limit,
        "qa_limit": args.qa_limit,
        "question_type": args.question_type,
        "space_id": args.space_id,
        "task_type": args.task_type,
        "conditions": list(BASELINE_MODES),
        "note": (
            "Full dataset evaluation with persisted memories, generated answers, "
            "and LLM judging. Report language intentionally avoids external baseline names."
        ),
    }


def _preflight(args: argparse.Namespace, output_dir: Path) -> None:
    if not args.input.exists():
        raise FileNotFoundError(args.input)
    api_key = os.getenv("OPENAI_API_KEY") or _dotenv_value("OPENAI_API_KEY")
    offline_smoke = args.local_embeddings and args.no_llm_construction and args.no_answer_generation
    if not api_key and not offline_smoke:
        raise LLMUnavailable("OPENAI_API_KEY is not set in the environment or .env.")
    try:
        import openai  # noqa: F401
    except ImportError as exc:
        raise LLMUnavailable("The openai package is not installed. Install with `pip install -e .[openai]`.") from exc
    if args.skip_model_preflight or offline_smoke:
        return
    llm = CachedOpenAIClient(model=args.llm_model, cache_path=output_dir / "caches" / "preflight_openai.jsonl")
    llm.complete("Return exactly: ok", "ok")
    embeddings = CachedEmbeddingEngine(
        model=args.embedding_model,
        cache_path=output_dir / "caches" / "preflight_embeddings.jsonl",
        max_chars=args.embedding_max_chars,
        batch_size=args.embedding_batch_size,
    )
    embeddings.embed(["preflight"])


def _construct_all_memories(
    args: argparse.Namespace,
    dataset: Any,
    output_dir: Path,
    store: MemoryStore,
) -> List[Dict[str, Any]]:
    existing_rows = _load_construction_rows(output_dir / "construction_records.json")
    rows_by_episode = {int(row["episode_index"]): dict(row) for row in existing_rows if "episode_index" in row}
    config_hash = build_config_hash(
        use_llm=not args.no_llm_construction,
        model=args.llm_model,
        embedding_model=args.embedding_model,
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
        compression_workers=args.compression_workers,
    )
    llm_client = CachedOpenAIClient(
        model=args.llm_model,
        cache_path=output_dir / "caches" / "construction_openai.jsonl",
    )
    embedding_engine = (
        HashEmbeddingEngine()
        if args.local_embeddings
        else CachedEmbeddingEngine(
            model=args.embedding_model,
            cache_path=output_dir / "caches" / "embeddings.jsonl",
            max_chars=args.embedding_max_chars,
            batch_size=args.embedding_batch_size,
        )
    )
    method = CausalMemMethod(
        use_llm=not args.no_llm_construction,
        llm_client=llm_client,
        embedding_engine=embedding_engine,
        model=args.llm_model,
        embedding_model=args.embedding_model,
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
        compression_workers=args.compression_workers,
    )

    processed_this_run = 0
    for episode_index, episode in iter_dataset_rows(dataset.path):
        if episode_index < int(args.episode_start):
            continue
        if args.episode_limit is not None and processed_this_run >= int(args.episode_limit):
            break
        if not _episode_matches(episode, args):
            continue
        trajectory = first_present(episode, "trajectory", "traj", "traj_text", "trajectory_text", "history")
        if not trajectory:
            row = _construction_error_row(episode_index, episode, "episode has no trajectory field")
            rows_by_episode[episode_index] = row
            store.save_episode_error(args.dataset_id, episode_index, episode, dataset_space(episode), row["error"])
            processed_this_run += 1
            continue
        if not args.rebuild and store.has_processed(args.dataset_id, episode_index, config_hash):
            if episode_index not in rows_by_episode:
                rows_by_episode[episode_index] = _construction_skipped_row(episode_index, episode)
            continue

        print(f"[construct] episode={episode_index} id={episode.get('episode_id', episode_index)}", flush=True)
        started = time.perf_counter()
        try:
            traj_text = format_trajectory(trajectory)
            memory = method.memory_construction(traj_text, task=str(episode.get("task", "")))
            qas = list(iter_questions(episode))
            store.save_memory(
                dataset_id=args.dataset_id,
                episode_index=episode_index,
                episode=dict(episode),
                memory=memory,
                qa_pairs=qas,
                space_id=dataset_space(episode),
                build_config_hash=config_hash,
                embedding_model=args.embedding_model,
            )
            rows_by_episode[episode_index] = _construction_success_row(
                episode_index,
                episode,
                memory,
                construction_ms=(time.perf_counter() - started) * 1000,
            )
        except Exception as exc:
            rows_by_episode[episode_index] = _construction_error_row(episode_index, episode, str(exc))
            store.save_episode_error(args.dataset_id, episode_index, episode, dataset_space(episode), str(exc))
        processed_this_run += 1
        _write_json(output_dir / "construction_records.json", {"records": list(_sorted_rows(rows_by_episode.values()))})
        _write_json(output_dir / "processing_status.json", _processing_status_payload(store, dataset, list(rows_by_episode.values())))
    return list(_sorted_rows(rows_by_episode.values()))


def _run_full_evaluation(args: argparse.Namespace, output_dir: Path, store: MemoryStore) -> List[Dict[str, Any]]:
    records_path = output_dir / "records.jsonl"
    records_by_key = {
        _qa_key(record): record
        for record in _read_jsonl(records_path)
    }
    answer_client = CachedOpenAIClient(
        model=args.llm_model,
        cache_path=output_dir / "caches" / "answer_judge_openai.jsonl",
    )
    memory_cache: Dict[int, Any] = {}
    index_cache: Dict[int, RetrievalIndex] = {}
    qa_rows = store.list_qa_pairs(
        dataset_id=args.dataset_id,
        space_id=args.space_id,
        task_type=args.task_type,
        question_type=args.question_type,
        limit=None,
    )
    written = len(records_by_key)
    for qa in qa_rows:
        if args.qa_limit is not None and written >= int(args.qa_limit):
            break
        key = _qa_key(qa)
        if key in records_by_key:
            continue
        episode_index = int(qa["episode_index"])
        if episode_index not in memory_cache:
            memory_cache[episode_index] = store.load_memory(args.dataset_id, episode_index)
            index_cache[episode_index] = RetrievalIndex(memory_cache[episode_index])
        print(f"[eval] episode={episode_index} qa={qa.get('qa_index')} ({written + 1})", flush=True)
        record = _evaluate_qa_row(
            qa=qa,
            memory=memory_cache[episode_index],
            index=index_cache[episode_index],
            args=args,
            answer_client=answer_client,
            record_index=written,
        )
        records_by_key[key] = record
        with records_path.open("a", encoding="utf-8") as out:
            out.write(json.dumps(record, sort_keys=True) + "\n")
        written += 1
    return [records_by_key[key] for key in sorted(records_by_key)]


def _run_stream_evaluation(args: argparse.Namespace, output_dir: Path) -> List[Dict[str, Any]]:
    store_path = output_dir / "stores" / "full_eval.sqlite"
    if not store_path.exists():
        raise FileNotFoundError(f"Run-local store does not exist yet: {store_path}")
    records_dir = output_dir / "records_pending"
    records_dir.mkdir(parents=True, exist_ok=True)
    records_path = output_dir / "records.jsonl"
    completed_records = _load_all_eval_records(output_dir)
    completed_keys = {_qa_key(record) for record in completed_records}
    queued_keys: set[tuple[int, int]] = set()
    failed: Dict[tuple[int, int], str] = {}
    started_at = time.time()
    last_progress_at = time.time()

    base_client = CachedOpenAIClient(
        model=args.llm_model,
        cache_path=output_dir / "caches" / "answer_judge_openai.jsonl",
    )
    answer_client = RateLimitedLLMClient(base_client, rpm=args.llm_rpm)
    max_workers = max(1, int(args.eval_workers))
    print(
        f"[stream-eval] watching {store_path} with workers={max_workers} rpm={args.llm_rpm}",
        flush=True,
    )

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures: Dict[Any, tuple[int, int]] = {}
        while True:
            store = MemoryStore(store_path)
            qa_rows = store.list_qa_pairs(
                dataset_id=args.dataset_id,
                space_id=args.space_id,
                task_type=args.task_type,
                question_type=args.question_type,
                limit=None,
            )
            available_keys = {_qa_key(row) for row in qa_rows}
            pending_rows = [
                row for row in qa_rows
                if _qa_key(row) not in completed_keys
                and _qa_key(row) not in queued_keys
                and _qa_key(row) not in failed
            ]
            if args.qa_limit is not None:
                allowed_remaining = max(int(args.qa_limit) - len(completed_keys) - len(queued_keys), 0)
                pending_rows = pending_rows[:allowed_remaining]
            for qa in pending_rows:
                key = _qa_key(qa)
                queued_keys.add(key)
                futures[executor.submit(_evaluate_qa_from_store, args, output_dir, key, answer_client)] = key

            done = set()
            if futures:
                done, _ = wait(futures.keys(), timeout=float(args.stream_poll_seconds), return_when=FIRST_COMPLETED)
            else:
                time.sleep(float(args.stream_poll_seconds))

            for future in done:
                key = futures.pop(future)
                queued_keys.discard(key)
                try:
                    record = future.result()
                except Exception as exc:
                    failed[key] = str(exc)
                    print(f"[stream-eval] failed episode={key[0]} qa={key[1]}: {exc}", flush=True)
                    continue
                _write_stream_record(records_dir, record)
                completed_records.append(record)
                completed_keys.add(key)
                last_progress_at = time.time()
                print(
                    f"[stream-eval] wrote episode={key[0]} qa={key[1]} completed={len(completed_keys)} available={len(available_keys)}",
                    flush=True,
                )
                _merge_stream_records(output_dir)

            construction_rows = _load_construction_rows(output_dir / "construction_records.json")
            _write_stream_status(
                output_dir,
                available=len(available_keys),
                completed=len(completed_keys),
                queued=len(queued_keys),
                failed=failed,
                workers=max_workers,
                started_at=started_at,
            )
            if completed_records:
                summary = _summarize_records(
                    _dedupe_records(completed_records),
                    construction_rows,
                    elapsed_seconds=time.time() - started_at,
                )
                _write_json(output_dir / "summary.partial.json", summary)

            if _stream_complete(args, output_dir, available_keys, completed_keys, futures):
                break
            if (
                args.stream_idle_exit_seconds
                and time.time() - last_progress_at > float(args.stream_idle_exit_seconds)
                and not futures
            ):
                break

    _merge_stream_records(output_dir)
    return _dedupe_records(_load_all_eval_records(output_dir))


def _evaluate_qa_from_store(
    args: argparse.Namespace,
    output_dir: Path,
    key: tuple[int, int],
    answer_client: Any,
) -> Dict[str, Any]:
    store = MemoryStore(output_dir / "stores" / "full_eval.sqlite")
    qa_rows = store.list_qa_pairs(
        dataset_id=args.dataset_id,
        space_id=args.space_id,
        task_type=args.task_type,
        question_type=args.question_type,
        limit=None,
    )
    qa = next(
        row for row in qa_rows
        if int(row.get("episode_index", -1)) == key[0] and int(row.get("qa_index", -1)) == key[1]
    )
    memory = store.load_memory(args.dataset_id, key[0])
    index = RetrievalIndex(memory)
    return _evaluate_qa_row(
        qa=qa,
        memory=memory,
        index=index,
        args=args,
        answer_client=answer_client,
        record_index=key[0] * 10000 + key[1],
    )


def _evaluate_qa_row(
    *,
    qa: Mapping[str, Any],
    memory: Any,
    index: RetrievalIndex,
    args: argparse.Namespace,
    answer_client: CachedOpenAIClient,
    record_index: int,
) -> Dict[str, Any]:
    question = str(qa.get("question") or "")
    reference_answer = qa.get("answer")
    conditions: Dict[str, Dict[str, Any]] = {}
    verifier_summary = _verifier_edge_summary(memory)
    for mode in BASELINE_MODES:
        started = time.perf_counter()
        details = retrieve_details(
            memory,
            question,
            mode=mode,
            top_k=args.top_k_events,
            include_medium=args.include_medium,
            max_edges=args.max_edges,
            max_context_chars=args.max_context_chars,
            index=index,
        )
        retrieval_ms = round((time.perf_counter() - started) * 1000, 3)
        context = str(details.get("context", ""))
        answer = "" if args.no_answer_generation else answer_from_context(answer_client, question, context)
        judge = (
            {
                "label": "not_run",
                "score": 0.0,
                "fact_coverage": 0.0,
                "rationale": "Answer generation and judging were disabled.",
            }
            if args.no_answer_generation
            else judge_answer_against_reference(answer_client, question, reference_answer, answer)
        )
        conditions[mode] = {
            "context": context,
            "context_length": len(context),
            "context_reference_metrics": reference_metrics(context, reference_answer),
            "answer": answer,
            "answer_reference_metrics": reference_metrics(answer, reference_answer),
            "judge": judge,
            "retrieval_ms": retrieval_ms,
            "edge_count": len(details.get("edges", [])),
            "filtered_edge_count": len(details.get("filtered_edges", [])),
            "edges": details.get("edges", []),
            "filtered_edges": details.get("filtered_edges", []),
            "all_rejected_edge_count": sum(1 for edge in memory.edges if edge.confidence == "rejected"),
            "verifier_edge_summary": verifier_summary,
        }
    return {
        "index": record_index,
        "dataset_id": qa.get("dataset_id"),
        "episode_index": qa.get("episode_index"),
        "episode_id": qa.get("episode_id"),
        "qa_index": qa.get("qa_index"),
        "question_uuid": qa.get("question_uuid"),
        "question_type": qa.get("question_type"),
        "benchmark_category": qa.get("space_id"),
        "task_type": qa.get("task_type"),
        "question": question,
        "reference_answer": reference_answer,
        "conditions": conditions,
    }


def _summarize_records(
    records: List[Dict[str, Any]],
    construction_rows: List[Dict[str, Any]],
    *,
    elapsed_seconds: float,
) -> Dict[str, Any]:
    buckets: Dict[str, Dict[str, Any]] = {}
    for record in records:
        for mode, detail in record.get("conditions", {}).items():
            bucket = buckets.setdefault(mode, _new_condition_bucket())
            _update_condition_bucket(bucket, detail)
    conditions = {mode: _finalize_condition_bucket(bucket) for mode, bucket in sorted(buckets.items())}
    return {
        "examples": len(records),
        "elapsed_seconds": round(elapsed_seconds, 3),
        "conditions": conditions,
        "construction_conditions": _construction_conditions(construction_rows),
        "processing_status": _construction_status(construction_rows),
        "score_breakdown": _score_breakdown(records),
        "full_evaluation": True,
    }


def _score_breakdown(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    return {
        "overall": _score_group(records),
        "by_category": _score_groups(records, lambda record: str(record.get("benchmark_category") or "UNKNOWN")),
        "by_question_type": _score_groups(records, lambda record: str(record.get("question_type") or "UNKNOWN")),
        "by_category_question_type": _score_groups(
            records,
            lambda record: f"{record.get('benchmark_category') or 'UNKNOWN'}::{record.get('question_type') or 'UNKNOWN'}",
        ),
    }


def _score_groups(records: List[Dict[str, Any]], key_fn: Any) -> List[Dict[str, Any]]:
    groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for record in records:
        groups[str(key_fn(record))].append(record)
    rows = []
    for key, items in sorted(groups.items()):
        rows.append({"group": key, **_score_group(items)})
    return rows


def _score_group(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    condition_scores = {mode: _condition_score(records, mode) for mode in BASELINE_MODES}
    best_mode = ""
    if condition_scores:
        best_mode = max(condition_scores, key=lambda mode: condition_scores[mode]["avg_judge_score"])
    return {
        "examples": len(records),
        "best_mode": best_mode,
        "conditions": condition_scores,
    }


def _condition_score(records: List[Dict[str, Any]], mode: str) -> Dict[str, Any]:
    labels = Counter()
    score_total = 0.0
    fact_total = 0.0
    context_f1 = 0.0
    context_recall = 0.0
    answer_f1 = 0.0
    answer_recall = 0.0
    count = 0
    for record in records:
        detail = record.get("conditions", {}).get(mode, {})
        if not detail:
            continue
        count += 1
        judge = detail.get("judge", {})
        label = str(judge.get("label") or "unknown")
        labels[label] += 1
        score_total += float(judge.get("score", 0.0) or 0.0)
        fact_total += float(judge.get("fact_coverage", 0.0) or 0.0)
        context = detail.get("context_reference_metrics", {})
        answer = detail.get("answer_reference_metrics", {})
        context_f1 += float(context.get("f1", 0.0) or 0.0)
        context_recall += float(context.get("recall", 0.0) or 0.0)
        answer_f1 += float(answer.get("f1", 0.0) or 0.0)
        answer_recall += float(answer.get("recall", 0.0) or 0.0)
    denominator = max(count, 1)
    return {
        "examples": count,
        "avg_judge_score": round(score_total / denominator, 4),
        "avg_fact_coverage": round(fact_total / denominator, 4),
        "judge_labels": dict(labels),
        "avg_context_f1": round(context_f1 / denominator, 4),
        "avg_context_recall": round(context_recall / denominator, 4),
        "avg_answer_f1": round(answer_f1 / denominator, 4),
        "avg_answer_recall": round(answer_recall / denominator, 4),
    }


def _new_condition_bucket() -> Dict[str, Any]:
    return {
        "examples": 0,
        "judge_score": 0.0,
        "fact_coverage": 0.0,
        "judge_labels": Counter(),
        "answer_f1": 0.0,
        "answer_recall": 0.0,
        "context_f1": 0.0,
        "context_recall": 0.0,
        "retrieval_ms": 0.0,
        "context_length": 0.0,
        "edge_count": 0.0,
        "filtered_edge_count": 0.0,
        "confidence_counts": Counter(),
        "rejection_reasons": Counter(),
    }


def _update_condition_bucket(bucket: Dict[str, Any], detail: Mapping[str, Any]) -> None:
    bucket["examples"] += 1
    judge = detail.get("judge", {})
    bucket["judge_score"] += float(judge.get("score", 0.0) or 0.0)
    bucket["fact_coverage"] += float(judge.get("fact_coverage", 0.0) or 0.0)
    bucket["judge_labels"][str(judge.get("label") or "unknown")] += 1
    answer = detail.get("answer_reference_metrics", {})
    context = detail.get("context_reference_metrics", {})
    bucket["answer_f1"] += float(answer.get("f1", 0.0) or 0.0)
    bucket["answer_recall"] += float(answer.get("recall", 0.0) or 0.0)
    bucket["context_f1"] += float(context.get("f1", 0.0) or 0.0)
    bucket["context_recall"] += float(context.get("recall", 0.0) or 0.0)
    bucket["retrieval_ms"] += float(detail.get("retrieval_ms", 0.0) or 0.0)
    bucket["context_length"] += float(detail.get("context_length", 0.0) or 0.0)
    bucket["edge_count"] += float(detail.get("edge_count", 0.0) or 0.0)
    bucket["filtered_edge_count"] += float(detail.get("filtered_edge_count", 0.0) or 0.0)
    summary = detail.get("verifier_edge_summary", {})
    _merge_counter(bucket["confidence_counts"], summary.get("confidence_counts", {}) if isinstance(summary, dict) else {})
    _merge_counter(bucket["rejection_reasons"], summary.get("rejection_reasons", {}) if isinstance(summary, dict) else {})


def _finalize_condition_bucket(bucket: Dict[str, Any]) -> Dict[str, Any]:
    examples = max(int(bucket["examples"]), 1)
    confidence_counts = dict(bucket["confidence_counts"])
    total_edges = max(sum(int(value) for value in confidence_counts.values()), 1)
    return {
        "examples": int(bucket["examples"]),
        "avg_judge_score": round(bucket["judge_score"] / examples, 4),
        "avg_fact_coverage": round(bucket["fact_coverage"] / examples, 4),
        "judge_labels": dict(bucket["judge_labels"]),
        "avg_answer_f1": round(bucket["answer_f1"] / examples, 4),
        "avg_answer_recall": round(bucket["answer_recall"] / examples, 4),
        "avg_context_f1": round(bucket["context_f1"] / examples, 4),
        "avg_context_recall": round(bucket["context_recall"] / examples, 4),
        "avg_retrieval_ms": round(bucket["retrieval_ms"] / examples, 3),
        "avg_context_length": round(bucket["context_length"] / examples, 1),
        "avg_edge_count": round(bucket["edge_count"] / examples, 2),
        "avg_filtered_edge_count": round(bucket["filtered_edge_count"] / examples, 2),
        "confidence_counts": confidence_counts,
        "rejection_reasons": dict(bucket["rejection_reasons"]),
        "verifier_rejection_rate": round(float(confidence_counts.get("rejected", 0)) / total_edges, 4),
    }


def _construction_conditions(rows: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    completed = [row for row in rows if row.get("status") in {"saved", "skipped"}]
    denominator = max(len(completed), 1)
    return {
        "full_memory_construction": {
            "episodes": len(completed),
            "avg_construction_ms": round(sum(float(row.get("construction_ms", 0.0) or 0.0) for row in completed) / denominator, 3),
            "avg_chunks": round(sum(int(row.get("chunks", 0) or 0) for row in completed) / denominator, 2),
            "avg_state_records": round(sum(int(row.get("state_records", 0) or 0) for row in completed) / denominator, 2),
            "avg_edges": round(sum(int(row.get("edges", 0) or 0) for row in completed) / denominator, 2),
            "avg_embeddings": round(sum(int(row.get("embeddings", 0) or 0) for row in completed) / denominator, 2),
        }
    }


def _construction_status(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    statuses = Counter(str(row.get("status") or "unknown") for row in rows)
    slowest = sorted(rows, key=lambda row: float(row.get("construction_ms", 0.0) or 0.0), reverse=True)[:10]
    return {
        "processed": int(statuses.get("saved", 0) + statuses.get("skipped", 0)),
        "errors": int(statuses.get("error", 0)),
        "remaining": 0,
        "statuses": dict(statuses),
        "slowest_episodes": slowest,
    }


def _write_outputs(
    output_dir: Path,
    summary: Dict[str, Any],
    records: List[Dict[str, Any]],
    construction_rows: List[Dict[str, Any]],
) -> None:
    _write_json(output_dir / "summary.json", summary)
    _write_text(output_dir / "summary.md", _summary_markdown(summary, output_dir))
    _write_text(output_dir / "analysis.md", _analysis_markdown(summary, output_dir))
    _write_json(output_dir / "construction_records.json", {"records": construction_rows})
    _write_json(output_dir / "score_breakdown.json", summary.get("score_breakdown", {}))


def _summary_markdown(summary: Mapping[str, Any], output_dir: Path) -> str:
    lines = [
        "# Full Dataset Evaluation",
        "",
        f"- Output directory: `{output_dir}`",
        f"- Examples: {summary.get('examples', 0)}",
        f"- Elapsed seconds: {summary.get('elapsed_seconds', 0)}",
        "",
        "## Overall Scores",
        "",
        "| Mode | Judge score | Fact coverage | Correct | Partial | Incorrect | Context F1 | Answer F1 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    overall = summary.get("score_breakdown", {}).get("overall", {}).get("conditions", {})
    for mode, values in overall.items():
        labels = values.get("judge_labels", {})
        lines.append(
            "| {mode} | {score:.4f} | {fact:.4f} | {correct} | {partial} | {incorrect} | {context:.4f} | {answer:.4f} |".format(
                mode=mode,
                score=float(values.get("avg_judge_score", 0.0)),
                fact=float(values.get("avg_fact_coverage", 0.0)),
                correct=labels.get("correct", 0),
                partial=labels.get("partial", 0),
                incorrect=labels.get("incorrect", 0),
                context=float(values.get("avg_context_f1", 0.0)),
                answer=float(values.get("avg_answer_f1", 0.0)),
            )
        )
    lines.extend(["", "## Category Breakdown", ""])
    for row in summary.get("score_breakdown", {}).get("by_category", []):
        lines.append(f"- `{row.get('group')}`: best mode `{row.get('best_mode')}`, examples {row.get('examples')}")
    return "\n".join(lines) + "\n"


def _analysis_markdown(summary: Mapping[str, Any], output_dir: Path) -> str:
    overall = summary.get("score_breakdown", {}).get("overall", {})
    best_mode = overall.get("best_mode", "")
    return (
        "# Full Evaluation Analysis\n\n"
        f"The primary score is the mean LLM judge score over all evaluated QA pairs. "
        f"The best overall retrieval mode in this run is `{best_mode}`.\n\n"
        f"Artifacts are saved under `{output_dir}`. The report intentionally avoids naming external comparison systems.\n"
    )


def _episode_matches(episode: Mapping[str, Any], args: argparse.Namespace) -> bool:
    if args.space_id and args.space_id != "All" and dataset_space(dict(episode)) != args.space_id:
        return False
    if args.task_type and args.task_type != "All" and str(episode.get("task_type") or "") != args.task_type:
        return False
    return True


def _construction_success_row(
    episode_index: int,
    episode: Mapping[str, Any],
    memory: Any,
    *,
    construction_ms: float,
) -> Dict[str, Any]:
    edge_counts = memory.edge_counts()
    return ConstructionRow(
        episode_index=episode_index,
        episode_id=episode.get("episode_id", episode_index),
        status="saved",
        space_id=dataset_space(dict(episode)),
        task_type=str(episode.get("task_type") or ""),
        total_tokens=_episode_tokens(episode),
        turn_count=_episode_turn_count(episode),
        construction_ms=construction_ms,
        chunks=len(memory.chunks),
        events=len(memory.events),
        nodes=len(memory.nodes),
        state_records=len(memory.state_records),
        edges=len(memory.edges),
        embeddings=len(memory.embeddings),
        verifier_rejections=int(edge_counts.get("rejected", 0)),
    ).to_dict()


def _construction_error_row(episode_index: int, episode: Mapping[str, Any], error: str) -> Dict[str, Any]:
    return ConstructionRow(
        episode_index=episode_index,
        episode_id=episode.get("episode_id", episode_index),
        status="error",
        space_id=dataset_space(dict(episode)),
        task_type=str(episode.get("task_type") or ""),
        total_tokens=_episode_tokens(episode),
        turn_count=_episode_turn_count(episode),
        error=error,
    ).to_dict()


def _construction_skipped_row(episode_index: int, episode: Mapping[str, Any]) -> Dict[str, Any]:
    return ConstructionRow(
        episode_index=episode_index,
        episode_id=episode.get("episode_id", episode_index),
        status="skipped",
        space_id=dataset_space(dict(episode)),
        task_type=str(episode.get("task_type") or ""),
        total_tokens=_episode_tokens(episode),
        turn_count=_episode_turn_count(episode),
    ).to_dict()


def _processing_status_payload(store: MemoryStore, dataset: Any, rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    status = store.processing_status(dataset.id, dataset.row_count)
    return {
        **status,
        "construction_records": _construction_status(rows),
        "updated_at": datetime.now(timezone.utc).isoformat(),
    }


def _verifier_edge_summary(memory: Any) -> Dict[str, Any]:
    confidence_counts: Counter[str] = Counter()
    rejected_by: Counter[str] = Counter()
    rejection_reasons: Counter[str] = Counter()
    for edge in getattr(memory, "edges", []):
        confidence = str(getattr(edge, "confidence", "unscored"))
        confidence_counts[confidence] += 1
        if confidence != "rejected":
            continue
        metadata = dict(getattr(edge, "metadata", {}) or {})
        rejected_by[str(metadata.get("rejected_by_verifier") or metadata.get("verifier_name") or "unknown")] += 1
        rejection_reasons[str(metadata.get("rejection_reason") or "unspecified")] += 1
    return {
        "confidence_counts": dict(confidence_counts),
        "rejected_by": dict(rejected_by),
        "rejection_reasons": dict(rejection_reasons),
    }


def _count_qa_pairs(path: Path) -> int:
    total = 0
    for _, episode in iter_dataset_rows(path):
        total += sum(1 for _ in iter_questions(episode))
    return total


def _episode_tokens(episode: Mapping[str, Any]) -> int:
    try:
        return int(episode.get("total_tokens") or 0)
    except (TypeError, ValueError):
        trajectory = first_present(dict(episode), "trajectory", "traj", "traj_text", "trajectory_text", "history")
        return count_tokens(format_trajectory(trajectory))


def _episode_turn_count(episode: Mapping[str, Any]) -> int:
    try:
        return int(episode.get("num_turns") or 0)
    except (TypeError, ValueError):
        trajectory = first_present(dict(episode), "trajectory", "traj", "traj_text", "trajectory_text", "history")
        if isinstance(trajectory, list):
            return len(trajectory)
        return 1


def _qa_key(row: Mapping[str, Any]) -> tuple[int, int]:
    return (int(row.get("episode_index", 0)), int(row.get("qa_index", 0)))


def _load_construction_rows(path: Path) -> List[Dict[str, Any]]:
    payload = _read_json(path)
    rows = payload.get("records", []) if isinstance(payload, dict) else []
    return [dict(row) for row in rows if isinstance(row, dict)]


def _read_json(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {}
    return payload if isinstance(payload, dict) else {}


def _read_jsonl(path: Path) -> Iterable[Dict[str, Any]]:
    if not path.exists():
        return []
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rows.append(json.loads(line))
    return rows


def _load_all_eval_records(output_dir: Path) -> List[Dict[str, Any]]:
    records = list(_read_jsonl(output_dir / "records.jsonl"))
    records_dir = output_dir / "records_pending"
    if records_dir.exists():
        for path in sorted(records_dir.glob("*.json")):
            payload = _read_json(path)
            if payload:
                records.append(payload)
    return _dedupe_records(records)


def _dedupe_records(records: Iterable[Dict[str, Any]]) -> List[Dict[str, Any]]:
    by_key: Dict[tuple[int, int], Dict[str, Any]] = {}
    for record in records:
        try:
            by_key[_qa_key(record)] = dict(record)
        except (TypeError, ValueError):
            continue
    return [by_key[key] for key in sorted(by_key)]


def _write_stream_record(records_dir: Path, record: Dict[str, Any]) -> None:
    records_dir.mkdir(parents=True, exist_ok=True)
    episode_index, qa_index = _qa_key(record)
    final_path = records_dir / f"episode_{episode_index:04d}_qa_{qa_index:03d}.json"
    tmp_path = final_path.with_suffix(".json.tmp")
    tmp_path.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp_path.replace(final_path)


def _merge_stream_records(output_dir: Path) -> List[Dict[str, Any]]:
    records = _load_all_eval_records(output_dir)
    tmp_path = output_dir / "records.jsonl.tmp"
    final_path = output_dir / "records.jsonl"
    with tmp_path.open("w", encoding="utf-8") as out:
        for record in records:
            out.write(json.dumps(record, sort_keys=True) + "\n")
    tmp_path.replace(final_path)
    return records


def _write_stream_status(
    output_dir: Path,
    *,
    available: int,
    completed: int,
    queued: int,
    failed: Dict[tuple[int, int], str],
    workers: int,
    started_at: float,
) -> None:
    config = _read_json(output_dir / "run_config.json")
    total_qa = int(config.get("total_qa_pairs") or 0)
    payload = {
        "status": "streaming",
        "available_qa": available,
        "completed_qa": completed,
        "queued_qa": queued,
        "failed_qa": len(failed),
        "remaining_known_qa": max(available - completed - queued, 0),
        "remaining_total_qa": max(total_qa - completed, 0) if total_qa else None,
        "eval_workers": workers,
        "elapsed_seconds": round(time.time() - started_at, 3),
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "failures": [
            {"episode_index": key[0], "qa_index": key[1], "error": error}
            for key, error in sorted(failed.items())[:50]
        ],
    }
    _write_json(output_dir / "stream_evaluation_status.json", payload)


def _stream_complete(
    args: argparse.Namespace,
    output_dir: Path,
    available_keys: set[tuple[int, int]],
    completed_keys: set[tuple[int, int]],
    futures: Mapping[Any, tuple[int, int]],
) -> bool:
    if futures:
        return False
    if args.qa_limit is not None and len(completed_keys) >= int(args.qa_limit):
        return True
    construction_status = _read_json(output_dir / "processing_status.json")
    total = int(construction_status.get("total") or 0)
    processed = int(construction_status.get("processed") or 0)
    errors = int(construction_status.get("errors") or 0)
    remaining = int(construction_status.get("remaining", max(total - processed - errors, 0)) or 0)
    construction_done = bool(total and remaining == 0)
    return construction_done and available_keys.issubset(completed_keys)


def _is_retryable_llm_error(exc: Exception) -> bool:
    text = f"{type(exc).__name__}: {exc}".lower()
    retryable_markers = (
        "rate",
        "429",
        "timeout",
        "temporarily",
        "overloaded",
        "connection",
        "server error",
        "503",
        "502",
        "500",
    )
    return any(marker in text for marker in retryable_markers)


def _sorted_rows(rows: Iterable[Dict[str, Any]]) -> Iterable[Dict[str, Any]]:
    return sorted(rows, key=lambda row: int(row.get("episode_index", 0)))


def _merge_counter(target: Counter[str], values: Mapping[str, Any]) -> None:
    for key, value in values.items():
        target[str(key)] += int(value or 0)


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
