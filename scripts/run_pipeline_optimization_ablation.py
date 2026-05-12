#!/usr/bin/env python3
"""Ablate CausalMem pipeline optimizations with isolated run artifacts."""

from __future__ import annotations

import argparse
from collections import Counter, deque
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import re
import sys
import time
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from causalmem.amabench import first_present, format_trajectory, iter_questions, read_jsonl
from causalmem.dataset_processor import build_config_hash
from causalmem.dataset_registry import dataset_space
from causalmem.embedding_engine import DEFAULT_EMBEDDING_MODEL, HashEmbeddingEngine
from causalmem.evaluation import answer_from_context, judge_answer_against_reference, reference_metrics
from causalmem.llm_client import CachedOpenAIClient, DEFAULT_OPENAI_MODEL, LLMUnavailable, _dotenv_value
from causalmem.memory_store import MemoryStore
from causalmem.method import CausalMemMethod
from causalmem.retriever import (
    RetrievalIndex,
    _QueryIntent,
    _bm25_score,
    _compact_seed_items,
    _edge_candidate_sort_key,
    _expand_edges_verified,
    _merge_node_lists,
    _nodes_for_question_turns,
    _query_intent,
    _tokens,
    format_context,
    retrieve_details,
)
from causalmem.schemas import CONFIDENCE_ORDER, GRAPH_RETRIEVAL_RELATIONS, CausalEdge, CausalMemory, MemoryNode


CONSTRUCTION_CONDITIONS = ("compression_workers_1", "compression_workers_parallel")
RETRIEVAL_CONDITIONS = (
    "current_indexed_query_aware",
    "indexed_query_aware",
    "no_retrieval_index_query_aware",
    "indexed_fixed_ancestor",
    "sequential_current_indexed_query_aware",
)


@dataclass(frozen=True)
class BuiltMemory:
    condition: str
    memory: CausalMemory
    construction_ms: float
    store_path: Path
    build_config_hash: str


@dataclass(frozen=True)
class _EdgeCandidate:
    edge: CausalEdge
    distance: int
    proximity: int
    lexical_anchor_score: float
    embedding_score: float = 0.0
    direction: str = "ancestor"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=ROOT / "data/test/open_end_qa_set.jsonl")
    parser.add_argument(
        "--output-root",
        type=Path,
        default=ROOT / "results/fresh_ablation_gpt54_20260511T0505Z/pipeline_optimization_ablation",
    )
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--limit", type=int, default=24, help="Maximum flattened QA examples.")
    parser.add_argument("--episode-start", type=int, default=0)
    parser.add_argument("--episode-limit", type=int, default=None)
    parser.add_argument("--questions-per-episode", type=int, default=2)
    parser.add_argument("--question-type", default=None)
    parser.add_argument("--domain", default=None)
    parser.add_argument("--task-type", default=None)
    parser.add_argument("--max-total-tokens", type=int, default=None)
    parser.add_argument("--max-turns", type=int, default=None)
    parser.add_argument("--top-k-events", type=int, default=5)
    parser.add_argument("--max-edges", type=int, default=8)
    parser.add_argument("--max-context-chars", type=int, default=None)
    parser.add_argument("--chunk-size", type=int, default=800)
    parser.add_argument("--chunk-overlap", type=int, default=80)
    parser.add_argument("--compression-workers-parallel", type=int, default=3)
    parser.add_argument("--answer-workers", type=int, default=1, help="Reserved for config parity; answers are generated sequentially for stable timings.")
    parser.add_argument("--llm-model", default=DEFAULT_OPENAI_MODEL)
    parser.add_argument("--embedding-model-label", default=DEFAULT_EMBEDDING_MODEL)
    parser.add_argument("--embedding-mode", choices=["none", "hash"], default="hash")
    parser.add_argument("--no-answers", action="store_true", help="Skip answer generation and LLM judging.")
    args = parser.parse_args()

    _preflight(args)
    run_id = args.run_id or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    output_dir = args.output_root / run_id
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "caches").mkdir(exist_ok=True)
    (output_dir / "stores").mkdir(exist_ok=True)

    config = _run_config(args, run_id)
    _write_json(output_dir / "run_config.json", config)

    started = time.time()
    answer_client = CachedOpenAIClient(
        model=args.llm_model,
        cache_path=output_dir / "caches" / "answer_judge.jsonl",
    )
    records: List[Dict[str, Any]] = []
    construction_records: List[Dict[str, Any]] = []
    completed_questions = 0
    processed_episodes = 0
    records_path = output_dir / "records.jsonl"

    with records_path.open("w", encoding="utf-8") as out:
        for episode_index, episode in enumerate(read_jsonl(args.input)):
            if episode_index < args.episode_start:
                continue
            if args.episode_limit is not None and processed_episodes >= args.episode_limit:
                break
            if completed_questions >= args.limit:
                break
            if not _episode_matches(episode, args):
                continue

            trajectory = first_present(
                episode,
                "trajectory",
                "traj",
                "traj_text",
                "trajectory_text",
                "history",
            )
            if not trajectory:
                continue
            questions = list(iter_questions(episode, args.questions_per_episode, args.question_type))
            if not questions:
                continue

            traj_text = format_trajectory(trajectory)
            qas = questions
            print(f"[episode {episode_index}] constructing sequential and parallel memories", flush=True)
            built = _build_episode_memories(args, output_dir, episode_index, episode, traj_text, qas)
            construction_records.extend(_construction_rows(episode_index, episode, built))
            processed_episodes += 1

            parallel = built["compression_workers_parallel"].memory
            sequential = built["compression_workers_1"].memory
            for qa_index, qa in enumerate(questions):
                if completed_questions >= args.limit:
                    break
                question = str(qa.get("question", "")).strip()
                if not question:
                    continue
                reference_answer = first_present(qa, "answer", "reference_answer", "gold_answer")
                print(f"  [q {completed_questions + 1}/{args.limit}] qa={qa_index}", flush=True)
                record = _run_question(
                    args=args,
                    episode=episode,
                    episode_index=episode_index,
                    qa=qa,
                    qa_index=qa_index,
                    question=question,
                    reference_answer=reference_answer,
                    parallel_memory=parallel,
                    sequential_memory=sequential,
                    built=built,
                    answer_client=answer_client,
                    elapsed_since_start=time.time() - started,
                )
                out.write(json.dumps(record, sort_keys=True) + "\n")
                out.flush()
                records.append(record)
                completed_questions += 1

    summary = _summarize(records, construction_records, elapsed_seconds=time.time() - started)
    _write_json(output_dir / "summary.json", summary)
    _write_text(output_dir / "summary.md", _summary_markdown(summary, output_dir))
    _write_text(output_dir / "analysis.md", _analysis_markdown(summary, output_dir, config))
    _write_json(output_dir / "construction_records.json", {"records": construction_records})
    print(f"Wrote {len(records)} records to {records_path}")
    print(json.dumps(summary.get("attribution", {}), indent=2, sort_keys=True))


def _preflight(args: argparse.Namespace) -> None:
    if not args.input.exists():
        raise FileNotFoundError(f"Input dataset not found: {args.input}")
    if not (os.getenv("OPENAI_API_KEY") or _dotenv_value("OPENAI_API_KEY")):
        raise LLMUnavailable("OPENAI_API_KEY is not set in the environment or .env.")
    try:
        import openai  # noqa: F401
    except ImportError as exc:
        raise LLMUnavailable("The openai package is not installed. Install with `pip install -e .[openai]`.") from exc


def _run_config(args: argparse.Namespace, run_id: str) -> Dict[str, Any]:
    return {
        "run_id": run_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "input": str(args.input),
        "limit": args.limit,
        "episode_start": args.episode_start,
        "episode_limit": args.episode_limit,
        "questions_per_episode": args.questions_per_episode,
        "question_type": args.question_type,
        "domain": args.domain,
        "task_type": args.task_type,
        "max_total_tokens": args.max_total_tokens,
        "max_turns": args.max_turns,
        "top_k_events": args.top_k_events,
        "max_edges": args.max_edges,
        "max_context_chars": args.max_context_chars,
        "chunk_size": args.chunk_size,
        "chunk_overlap": args.chunk_overlap,
        "compression_workers": [1, args.compression_workers_parallel],
        "compression_workers_parallel": args.compression_workers_parallel,
        "answer_workers": args.answer_workers,
        "llm_model": args.llm_model,
        "embedding_mode": args.embedding_mode,
        "embedding_model_label": args.embedding_model_label,
        "conditions": list(RETRIEVAL_CONDITIONS),
        "construction_conditions": list(CONSTRUCTION_CONDITIONS),
        "note": (
            "Isolated pipeline ablation. Existing .cache/causalmem is untouched; "
            "construction, answer/judge caches, and SQLite stores live inside this run directory."
        ),
    }


def _episode_matches(episode: Mapping[str, Any], args: argparse.Namespace) -> bool:
    if args.domain and str(episode.get("domain", "")).lower() != args.domain.lower():
        return False
    if args.task_type and str(episode.get("task_type", "")).lower() != args.task_type.lower():
        return False
    if args.max_total_tokens is not None:
        try:
            if int(episode.get("total_tokens", 0) or 0) > args.max_total_tokens:
                return False
        except (TypeError, ValueError):
            return False
    if args.max_turns is not None:
        try:
            if int(episode.get("num_turns", 0) or 0) > args.max_turns:
                return False
        except (TypeError, ValueError):
            return False
    return True


def _build_episode_memories(
    args: argparse.Namespace,
    output_dir: Path,
    episode_index: int,
    episode: Mapping[str, Any],
    traj_text: str,
    qas: Iterable[Mapping[str, Any]],
) -> Dict[str, BuiltMemory]:
    result: Dict[str, BuiltMemory] = {}
    for condition, workers in (
        ("compression_workers_1", 1),
        ("compression_workers_parallel", args.compression_workers_parallel),
    ):
        cache_path = output_dir / "caches" / f"construction_{condition}.jsonl"
        store_path = output_dir / "stores" / f"memories_{condition}.sqlite"
        llm_client = CachedOpenAIClient(model=args.llm_model, cache_path=cache_path)
        embedding_engine = HashEmbeddingEngine(dimensions=64) if args.embedding_mode == "hash" else None
        method = CausalMemMethod(
            use_llm=True,
            llm_client=llm_client,
            embedding_engine=embedding_engine,
            model=args.llm_model,
            chunk_size=args.chunk_size,
            chunk_overlap=args.chunk_overlap,
            compression_workers=workers,
        )
        started = time.perf_counter()
        memory = method.memory_construction(traj_text, task=str(episode.get("task", "")))
        construction_ms = (time.perf_counter() - started) * 1000
        build_hash = build_config_hash(
            use_llm=True,
            model=args.llm_model,
            embedding_model=args.embedding_model_label if args.embedding_mode == "hash" else "",
            chunk_size=args.chunk_size,
            chunk_overlap=args.chunk_overlap,
            compression_workers=workers,
        )
        store = MemoryStore(store_path)
        store.register_dataset(
            {
                "dataset_id": "pipeline_optimization_ablation",
                "display_name": "Pipeline Optimization Ablation",
                "path": str(args.input),
                "download_url": "",
                "row_count": 0,
                "has_qa": True,
                "dataset_hash": "",
                "metadata": {"run_condition": condition},
            }
        )
        store.save_memory(
            dataset_id="pipeline_optimization_ablation",
            episode_index=episode_index,
            episode=dict(episode),
            memory=memory,
            qa_pairs=[dict(qa) for qa in qas],
            space_id=dataset_space(dict(episode)),
            build_config_hash=build_hash,
            embedding_model=args.embedding_model_label if args.embedding_mode == "hash" else "",
        )
        result[condition] = BuiltMemory(
            condition=condition,
            memory=memory,
            construction_ms=round(construction_ms, 3),
            store_path=store_path,
            build_config_hash=build_hash,
        )
    return result


def _construction_rows(
    episode_index: int,
    episode: Mapping[str, Any],
    built: Mapping[str, BuiltMemory],
) -> List[Dict[str, Any]]:
    rows = []
    for condition, item in built.items():
        memory = item.memory
        rows.append(
            {
                "condition": condition,
                "episode_index": episode_index,
                "episode_id": episode.get("episode_id", episode_index),
                "space_id": dataset_space(dict(episode)),
                "task_type": episode.get("task_type"),
                "construction_ms": item.construction_ms,
                "chunks": len(memory.chunks),
                "events": len(memory.events),
                "nodes": len(memory.nodes),
                "state_records": len(memory.state_records),
                "edges": len(memory.edges),
                "embeddings": len(memory.embeddings),
                "store_path": str(item.store_path),
                "build_config_hash": item.build_config_hash,
            }
        )
    return rows


def _run_question(
    *,
    args: argparse.Namespace,
    episode: Mapping[str, Any],
    episode_index: int,
    qa: Mapping[str, Any],
    qa_index: int,
    question: str,
    reference_answer: Any,
    parallel_memory: CausalMemory,
    sequential_memory: CausalMemory,
    built: Mapping[str, BuiltMemory],
    answer_client: CachedOpenAIClient,
    elapsed_since_start: float,
) -> Dict[str, Any]:
    retrievals: Dict[str, Dict[str, Any]] = {}

    retrievals["current_indexed_query_aware"] = _timed_retrieval(
        lambda: retrieve_details(
            parallel_memory,
            question,
            mode="verified_graph",
            top_k=args.top_k_events,
            include_medium=True,
            max_edges=args.max_edges,
            max_context_chars=args.max_context_chars,
        )
    )
    retrievals["indexed_query_aware"] = dict(retrievals["current_indexed_query_aware"])
    retrievals["no_retrieval_index_query_aware"] = _timed_retrieval(
        lambda: _retrieve_without_retrieval_index(
            parallel_memory,
            question,
            condition="no_retrieval_index_query_aware",
            top_k=args.top_k_events,
            max_edges=args.max_edges,
            max_context_chars=args.max_context_chars,
        )
    )
    retrievals["indexed_fixed_ancestor"] = _timed_retrieval(
        lambda: _retrieve_indexed_custom_intent(
            parallel_memory,
            question,
            condition="indexed_fixed_ancestor",
            intent=_QueryIntent(direction="ancestor", relation_boosts={}, node_type_boosts={}),
            top_k=args.top_k_events,
            max_edges=args.max_edges,
            max_context_chars=args.max_context_chars,
        )
    )
    retrievals["sequential_current_indexed_query_aware"] = _timed_retrieval(
        lambda: retrieve_details(
            sequential_memory,
            question,
            mode="verified_graph",
            top_k=args.top_k_events,
            include_medium=True,
            max_edges=args.max_edges,
            max_context_chars=args.max_context_chars,
        )
    )

    condition_details = {
        condition: _evaluate_condition(
            question=question,
            reference_answer=reference_answer,
            retrieval=retrievals[condition],
            llm_client=answer_client,
            no_answers=args.no_answers,
        )
        for condition in RETRIEVAL_CONDITIONS
    }

    return {
        "episode_index": episode_index,
        "episode_id": episode.get("episode_id", episode_index),
        "qa_index": qa_index,
        "question_uuid": qa.get("question_uuid"),
        "question_type": qa.get("type"),
        "domain": episode.get("domain"),
        "task_type": episode.get("task_type"),
        "benchmark_category": dataset_space(dict(episode)),
        "question": question,
        "reference_answer": reference_answer,
        "construction": {
            condition: {
                "construction_ms": item.construction_ms,
                "chunks": len(item.memory.chunks),
                "state_records": len(item.memory.state_records),
                "edges": len(item.memory.edges),
                "embeddings": len(item.memory.embeddings),
            }
            for condition, item in built.items()
        },
        "memory_stats": {
            "parallel": _memory_stats(parallel_memory),
            "sequential": _memory_stats(sequential_memory),
        },
        "conditions": condition_details,
        "elapsed_seconds": round(elapsed_since_start, 3),
    }


def _timed_retrieval(fn: Any) -> Dict[str, Any]:
    started = time.perf_counter()
    details = dict(fn())
    details["retrieval_ms"] = round((time.perf_counter() - started) * 1000, 3)
    return details


def _memory_stats(memory: CausalMemory) -> Dict[str, int]:
    return {
        "events": len(memory.events),
        "nodes": len(memory.nodes),
        "edges": len(memory.edges),
        "chunks": len(memory.chunks),
        "state_records": len(memory.state_records),
        "embeddings": len(memory.embeddings),
    }


def _evaluate_condition(
    *,
    question: str,
    reference_answer: Any,
    retrieval: Mapping[str, Any],
    llm_client: CachedOpenAIClient,
    no_answers: bool,
) -> Dict[str, Any]:
    context = str(retrieval.get("context", ""))
    answer = "" if no_answers else answer_from_context(llm_client, question, context)
    judge = _empty_judge() if no_answers else judge_answer_against_reference(llm_client, question, reference_answer, answer)
    index_chars = int(retrieval.get("index_chars", 0) or 0)
    return {
        "context": context,
        "context_length": len(context),
        "context_reference_metrics": reference_metrics(context, reference_answer),
        "answer": answer,
        "answer_reference_metrics": reference_metrics(answer, reference_answer) if answer else _empty_reference_metrics(),
        "judge": judge,
        "event_ids": [item.get("id") for item in retrieval.get("events", [])],
        "node_ids": [item.get("id") for item in retrieval.get("nodes", [])],
        "edge_count": len(retrieval.get("edges", [])),
        "filtered_edge_count": len(retrieval.get("filtered_edges", [])),
        "retrieval_ms": float(retrieval.get("retrieval_ms", 0.0)),
        "context_truncated": bool(retrieval.get("context_truncated", False)),
        "index_records": int(retrieval.get("index_records", 0) or 0),
        "index_chars": index_chars,
        "index_token_estimate": _token_estimate(index_chars),
        "index_hits": retrieval.get("index_hits", []),
    }


def _empty_judge() -> Dict[str, Any]:
    return {
        "label": "not_run",
        "score": 0.0,
        "rationale": "Answer generation and judging were disabled.",
        "required_facts": [],
        "satisfied_facts": [],
        "missing_facts": [],
        "contradictions": [],
        "fact_coverage": 0.0,
        "raw": "",
    }


def _empty_reference_metrics() -> Dict[str, Any]:
    return {
        "exact_contains": False,
        "matched_reference_tokens": 0,
        "reference_tokens": 0,
        "candidate_tokens": 0,
        "precision": 0.0,
        "recall": 0.0,
        "f1": 0.0,
    }


def _retrieve_indexed_custom_intent(
    memory: CausalMemory,
    question: str,
    condition: str,
    intent: _QueryIntent,
    *,
    top_k: int,
    max_edges: int,
    max_context_chars: Optional[int],
) -> Dict[str, Any]:
    index = RetrievalIndex(memory)
    ranked_node_scores = index.rank_nodes(question, intent=intent)
    explicit_nodes = _nodes_for_question_turns(question, memory.nodes)
    selected_nodes = _merge_node_lists(
        explicit_nodes,
        [node for _, node in ranked_node_scores],
        limit=max(top_k, len(explicit_nodes)),
    )
    selected_ids: Set[str] = {node.id for node in selected_nodes}
    lexical_scores = {node.id: score for score, node in ranked_node_scores}
    selected_edges, filtered_edges = _expand_edges_verified(
        memory,
        selected_ids,
        lexical_scores=lexical_scores,
        include_medium=True,
        max_edges=max_edges,
        index=index,
        intent=intent,
    )
    return _format_retrieval_result(
        memory,
        question,
        condition,
        selected_ids,
        selected_edges,
        filtered_edges,
        max_context_chars=max_context_chars,
        index_records=len(index.seed_items),
        index_chars=sum(len(item.text) for item in index.seed_items),
        index_hits=[
            {
                "id": node.id,
                "kind": node.node_type,
                "score": round(score, 6),
                "text": _clip(node.text, 300),
                "seed_node_ids": [node.id],
                "source_event_ids": list(node.source_event_ids),
            }
            for score, node in ranked_node_scores[:top_k]
        ],
    )


def _retrieve_without_retrieval_index(
    memory: CausalMemory,
    question: str,
    condition: str,
    *,
    top_k: int,
    max_edges: int,
    max_context_chars: Optional[int],
) -> Dict[str, Any]:
    intent = _query_intent(question)
    seed_items = _compact_seed_items(memory)
    hits = _rank_seed_items_without_index(question, seed_items, top_k)
    node_map = memory.node_map
    selected_ids: Set[str] = set()
    lexical_scores: Dict[str, float] = {}
    for score, item in hits:
        for node_id in tuple(item.seed_node_ids) + tuple(item.source_event_ids):
            if node_id in node_map:
                selected_ids.add(node_id)
                lexical_scores[node_id] = max(lexical_scores.get(node_id, 0.0), score)
    if not selected_ids and memory.nodes:
        selected_ids.update(node.id for node in memory.nodes[:top_k])

    selected_edges, filtered_edges = _expand_edges_verified_without_index(
        memory,
        selected_ids,
        lexical_scores=lexical_scores,
        intent=intent,
        max_edges=max_edges,
    )
    return _format_retrieval_result(
        memory,
        question,
        condition,
        selected_ids,
        selected_edges,
        filtered_edges,
        max_context_chars=max_context_chars,
        index_records=len(seed_items),
        index_chars=sum(len(item.text) for item in seed_items),
        index_hits=[
            {
                "id": item.id,
                "kind": item.kind,
                "score": round(score, 6),
                "text": _clip(item.text, 300),
                "seed_node_ids": list(item.seed_node_ids),
                "source_event_ids": list(item.source_event_ids),
            }
            for score, item in hits
        ],
    )


def _rank_seed_items_without_index(
    question: str,
    items: Sequence[Any],
    limit: int,
) -> List[tuple[float, Any]]:
    if not items:
        return []
    query_terms = _tokens(question)
    if not query_terms:
        return [(0.0, item) for item in items[:limit]]
    docs = [_tokens(f"{item.kind} {item.text}") for item in items]
    df: Dict[str, int] = {}
    for doc in docs:
        for token in set(doc):
            df[token] = df.get(token, 0) + 1
    avgdl = sum(len(doc) for doc in docs) / max(len(docs), 1)
    scored = [
        (_bm25_score(query_terms, doc, df, len(docs), avgdl), item)
        for item, doc in zip(items, docs)
    ]
    scored.sort(key=lambda pair: (pair[0], -pair[1].turn_start), reverse=True)
    ranked = [(score, item) for score, item in scored if score > 0]
    if not ranked:
        ranked = [(0.0, item) for item in items]
    return ranked[:limit]


def _expand_edges_verified_without_index(
    memory: CausalMemory,
    selected_ids: Set[str],
    *,
    lexical_scores: Mapping[str, float],
    intent: _QueryIntent,
    max_edges: int,
) -> tuple[List[CausalEdge], List[CausalEdge]]:
    if max_edges <= 0:
        return [], []
    node_map = memory.node_map
    node_ids = set(node_map)
    min_value = CONFIDENCE_ORDER["medium"]
    frontier = deque(selected_ids)
    distances = {node_id: 0 for node_id in selected_ids}
    seen_edges: Set[tuple[str, str, str, str]] = set()
    filtered_keys: Set[tuple[str, str, str, str]] = set()
    candidates: List[_EdgeCandidate] = []
    filtered: List[CausalEdge] = []

    while frontier:
        anchor_id = frontier.popleft()
        distance = distances[anchor_id]
        for edge, next_id, direction in _candidate_edges_by_scan(memory.edges, anchor_id, intent.direction):
            edge_key = (edge.source, edge.target, edge.relation, edge.evidence)
            if edge_key in seen_edges:
                continue
            seen_edges.add(edge_key)
            include = (
                edge.relation in GRAPH_RETRIEVAL_RELATIONS
                and edge.source in node_ids
                and edge.target in node_ids
                and CONFIDENCE_ORDER.get(edge.confidence, 0) >= min_value
            )
            if not include:
                if edge.relation in GRAPH_RETRIEVAL_RELATIONS and edge_key not in filtered_keys:
                    filtered.append(edge)
                    filtered_keys.add(edge_key)
                continue
            source_node = node_map.get(edge.source)
            target_node = node_map.get(edge.target)
            if source_node is None or target_node is None:
                continue
            next_distance = distance + 1
            candidates.append(
                _EdgeCandidate(
                    edge=edge,
                    distance=next_distance,
                    proximity=abs(target_node.turn_start - source_node.turn_start),
                    lexical_anchor_score=lexical_scores.get(anchor_id, 0.0),
                    direction=direction,
                )
            )
            if next_id in node_ids and (next_id not in distances or next_distance < distances[next_id]):
                distances[next_id] = next_distance
                frontier.append(next_id)

    candidates.sort(key=lambda candidate: _edge_candidate_sort_key(candidate, intent), reverse=True)
    return [candidate.edge for candidate in candidates[:max_edges]], filtered


def _candidate_edges_by_scan(
    edges: Iterable[CausalEdge],
    node_id: str,
    direction: str,
) -> Iterable[tuple[CausalEdge, str, str]]:
    for edge in edges:
        if direction in {"ancestor", "both"} and edge.target == node_id:
            yield edge, edge.source, "ancestor"
        if direction in {"descendant", "both"} and edge.source == node_id:
            yield edge, edge.target, "descendant"


def _format_retrieval_result(
    memory: CausalMemory,
    question: str,
    condition: str,
    selected_ids: Set[str],
    selected_edges: Sequence[CausalEdge],
    filtered_edges: Sequence[CausalEdge],
    *,
    max_context_chars: Optional[int],
    index_records: int,
    index_chars: int,
    index_hits: List[Dict[str, Any]],
) -> Dict[str, Any]:
    for edge in selected_edges:
        selected_ids.add(edge.source)
        selected_ids.add(edge.target)
    node_map = memory.node_map
    selected_event_ids = {
        node_id
        for node_id in selected_ids
        if node_map.get(node_id) and node_map[node_id].node_type == "event"
    }
    for node_id in selected_ids:
        node = node_map.get(node_id)
        if node is not None:
            selected_event_ids.update(node.source_event_ids)
    ordered_events = [event for event in memory.events if event.id in selected_event_ids]
    ordered_nodes = [
        node for node in memory.nodes
        if node.id in selected_ids and node.node_type != "event"
    ]
    context = format_context(
        memory,
        ordered_events,
        ordered_nodes,
        selected_edges,
        condition,
        max_context_chars=max_context_chars,
    )
    return {
        "mode": condition,
        "question": question,
        "context": context,
        "context_length": len(context),
        "events": [event.to_dict() for event in ordered_events],
        "nodes": [node.to_dict() for node in ordered_nodes],
        "edges": [edge.to_dict() for edge in selected_edges],
        "filtered_edges": [edge.to_dict() for edge in filtered_edges],
        "context_budget": max_context_chars,
        "context_truncated": "[context truncated" in context,
        "index_records": index_records,
        "index_chars": index_chars,
        "index_hits": index_hits,
    }


def _summarize(
    records: List[Dict[str, Any]],
    construction_records: List[Dict[str, Any]],
    *,
    elapsed_seconds: float,
) -> Dict[str, Any]:
    condition_totals = {condition: _new_condition_totals() for condition in RETRIEVAL_CONDITIONS}
    wins = {condition: 0 for condition in RETRIEVAL_CONDITIONS}
    baseline = "current_indexed_query_aware"
    vs_baseline = {
        condition: {"better": 0, "tie": 0, "worse": 0}
        for condition in RETRIEVAL_CONDITIONS
        if condition != baseline
    }

    for record in records:
        scores: Dict[str, float] = {}
        baseline_score = float(record["conditions"][baseline]["judge"].get("score", 0.0))
        for condition in RETRIEVAL_CONDITIONS:
            detail = record["conditions"][condition]
            total = condition_totals[condition]
            total["examples"] += 1
            total["context_f1"] += float(detail["context_reference_metrics"]["f1"])
            total["context_recall"] += float(detail["context_reference_metrics"]["recall"])
            total["answer_f1"] += float(detail["answer_reference_metrics"]["f1"])
            total["answer_recall"] += float(detail["answer_reference_metrics"]["recall"])
            total["judge_score"] += float(detail["judge"].get("score", 0.0))
            total["fact_coverage"] += float(detail["judge"].get("fact_coverage", 0.0))
            total["judge_labels"][detail["judge"].get("label", "unknown")] += 1
            total["context_length"] += int(detail["context_length"])
            total["edge_count"] += int(detail["edge_count"])
            total["filtered_edge_count"] += int(detail["filtered_edge_count"])
            total["retrieval_ms"] += float(detail.get("retrieval_ms", 0.0))
            total["index_records"] += int(detail.get("index_records", 0))
            total["index_chars"] += int(detail.get("index_chars", 0))
            total["context_truncated"] += 1 if detail.get("context_truncated") else 0
            score = float(detail["judge"].get("score", 0.0))
            scores[condition] = score
            if condition != baseline:
                if score > baseline_score:
                    vs_baseline[condition]["better"] += 1
                elif score == baseline_score:
                    vs_baseline[condition]["tie"] += 1
                else:
                    vs_baseline[condition]["worse"] += 1
        best = max(scores.values()) if scores else 0.0
        for condition, score in scores.items():
            if score == best:
                wins[condition] += 1

    construction_summary = _summarize_construction(construction_records)
    conditions = {
        condition: _finalize_condition(condition_totals[condition], wins[condition])
        for condition in RETRIEVAL_CONDITIONS
    }
    attribution = _attribution(conditions, construction_summary)
    return {
        "examples": len(records),
        "episodes": len({record["episode_index"] for record in records}),
        "elapsed_seconds": round(elapsed_seconds, 3),
        "conditions": conditions,
        "construction_conditions": construction_summary,
        "vs_baseline": vs_baseline,
        "attribution": attribution,
    }


def _new_condition_totals() -> Dict[str, Any]:
    return {
        "examples": 0,
        "context_f1": 0.0,
        "context_recall": 0.0,
        "answer_f1": 0.0,
        "answer_recall": 0.0,
        "judge_score": 0.0,
        "fact_coverage": 0.0,
        "judge_labels": Counter(),
        "context_length": 0,
        "edge_count": 0,
        "filtered_edge_count": 0,
        "retrieval_ms": 0.0,
        "index_records": 0,
        "index_chars": 0,
        "context_truncated": 0,
    }


def _finalize_condition(total: Dict[str, Any], judge_wins: int) -> Dict[str, Any]:
    examples = max(int(total["examples"]), 1)
    avg_index_chars = total["index_chars"] / examples
    return {
        "examples": int(total["examples"]),
        "avg_context_f1": round(total["context_f1"] / examples, 4),
        "avg_context_recall": round(total["context_recall"] / examples, 4),
        "avg_answer_f1": round(total["answer_f1"] / examples, 4),
        "avg_answer_recall": round(total["answer_recall"] / examples, 4),
        "avg_judge_score": round(total["judge_score"] / examples, 4),
        "avg_fact_coverage": round(total["fact_coverage"] / examples, 4),
        "judge_labels": dict(total["judge_labels"]),
        "judge_wins_or_ties": judge_wins,
        "avg_context_length": round(total["context_length"] / examples, 1),
        "avg_edge_count": round(total["edge_count"] / examples, 2),
        "avg_filtered_edge_count": round(total["filtered_edge_count"] / examples, 2),
        "avg_retrieval_ms": round(total["retrieval_ms"] / examples, 3),
        "avg_index_records": round(total["index_records"] / examples, 1),
        "avg_index_chars": round(avg_index_chars, 1),
        "avg_index_token_estimate": _token_estimate(avg_index_chars),
        "context_truncated": int(total["context_truncated"]),
    }


def _summarize_construction(construction_records: List[Dict[str, Any]]) -> Dict[str, Any]:
    buckets: Dict[str, Dict[str, Any]] = {}
    for row in construction_records:
        bucket = buckets.setdefault(
            str(row["condition"]),
            {
                "episodes": 0,
                "construction_ms": 0.0,
                "chunks": 0,
                "state_records": 0,
                "edges": 0,
                "embeddings": 0,
                "errors": 0,
            },
        )
        bucket["episodes"] += 1
        bucket["construction_ms"] += float(row.get("construction_ms", 0.0))
        bucket["chunks"] += int(row.get("chunks", 0))
        bucket["state_records"] += int(row.get("state_records", 0))
        bucket["edges"] += int(row.get("edges", 0))
        bucket["embeddings"] += int(row.get("embeddings", 0))
    result: Dict[str, Any] = {}
    for condition, bucket in buckets.items():
        episodes = max(int(bucket["episodes"]), 1)
        result[condition] = {
            "episodes": int(bucket["episodes"]),
            "avg_construction_ms": round(bucket["construction_ms"] / episodes, 3),
            "total_construction_ms": round(bucket["construction_ms"], 3),
            "avg_chunks": round(bucket["chunks"] / episodes, 2),
            "avg_state_records": round(bucket["state_records"] / episodes, 2),
            "avg_edges": round(bucket["edges"] / episodes, 2),
            "avg_embeddings": round(bucket["embeddings"] / episodes, 2),
        }
    return result


def _attribution(
    conditions: Mapping[str, Mapping[str, Any]],
    construction: Mapping[str, Mapping[str, Any]],
) -> Dict[str, Any]:
    current = conditions.get("current_indexed_query_aware", {})
    no_index = conditions.get("no_retrieval_index_query_aware", {})
    fixed = conditions.get("indexed_fixed_ancestor", {})
    sequential = conditions.get("sequential_current_indexed_query_aware", {})
    parallel_build = construction.get("compression_workers_parallel", {})
    sequential_build = construction.get("compression_workers_1", {})
    return {
        "retrieval_index": {
            "baseline": "no_retrieval_index_query_aware",
            "optimized": "current_indexed_query_aware",
            "avg_ms_baseline": no_index.get("avg_retrieval_ms", 0.0),
            "avg_ms_optimized": current.get("avg_retrieval_ms", 0.0),
            "speedup": _ratio(no_index.get("avg_retrieval_ms", 0.0), current.get("avg_retrieval_ms", 0.0)),
            "judge_delta": round(float(current.get("avg_judge_score", 0.0)) - float(no_index.get("avg_judge_score", 0.0)), 4),
            "context_f1_delta": round(float(current.get("avg_context_f1", 0.0)) - float(no_index.get("avg_context_f1", 0.0)), 4),
        },
        "query_aware_expansion": {
            "baseline": "indexed_fixed_ancestor",
            "optimized": "current_indexed_query_aware",
            "avg_ms_baseline": fixed.get("avg_retrieval_ms", 0.0),
            "avg_ms_optimized": current.get("avg_retrieval_ms", 0.0),
            "speedup": _ratio(fixed.get("avg_retrieval_ms", 0.0), current.get("avg_retrieval_ms", 0.0)),
            "judge_delta": round(float(current.get("avg_judge_score", 0.0)) - float(fixed.get("avg_judge_score", 0.0)), 4),
            "context_f1_delta": round(float(current.get("avg_context_f1", 0.0)) - float(fixed.get("avg_context_f1", 0.0)), 4),
        },
        "parallel_chunk_compression": {
            "baseline": "compression_workers_1",
            "optimized": "compression_workers_parallel",
            "avg_ms_baseline": sequential_build.get("avg_construction_ms", 0.0),
            "avg_ms_optimized": parallel_build.get("avg_construction_ms", 0.0),
            "speedup": _ratio(sequential_build.get("avg_construction_ms", 0.0), parallel_build.get("avg_construction_ms", 0.0)),
            "judge_delta": round(float(current.get("avg_judge_score", 0.0)) - float(sequential.get("avg_judge_score", 0.0)), 4),
            "context_f1_delta": round(float(current.get("avg_context_f1", 0.0)) - float(sequential.get("avg_context_f1", 0.0)), 4),
        },
    }


def _ratio(numerator: Any, denominator: Any) -> float:
    left = float(numerator or 0.0)
    right = float(denominator or 0.0)
    if right <= 0:
        return 0.0
    return round(left / right, 3)


def _summary_markdown(summary: Mapping[str, Any], output_dir: Path) -> str:
    lines = [
        "# Pipeline Optimization Ablation Summary",
        "",
        f"- Output directory: `{output_dir}`",
        f"- Examples: {summary.get('examples', 0)}",
        f"- Episodes: {summary.get('episodes', 0)}",
        f"- Elapsed seconds: {summary.get('elapsed_seconds', 0)}",
        "",
        "## Attribution",
        "",
        "| Optimization | Baseline | Optimized | Speedup | Judge Delta | Context F1 Delta |",
        "|---|---|---|---:|---:|---:|",
    ]
    for name, values in summary.get("attribution", {}).items():
        lines.append(
            "| {name} | {baseline} | {optimized} | {speedup:.3f} | {judge_delta:.4f} | {context_delta:.4f} |".format(
                name=name,
                baseline=values.get("baseline", ""),
                optimized=values.get("optimized", ""),
                speedup=float(values.get("speedup", 0.0)),
                judge_delta=float(values.get("judge_delta", 0.0)),
                context_delta=float(values.get("context_f1_delta", 0.0)),
            )
        )
    lines.extend(
        [
            "",
            "## Retrieval Conditions",
            "",
            "| Condition | Judge Score | Context F1 | Answer F1 | Retrieval ms | Index Tokens | Context Chars | Edges | Judge Labels |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---|",
        ]
    )
    for condition, values in summary.get("conditions", {}).items():
        labels = ", ".join(f"{key}={value}" for key, value in sorted(values.get("judge_labels", {}).items()))
        lines.append(
            "| {condition} | {judge:.4f} | {context:.4f} | {answer:.4f} | {retrieval_ms:.3f} | {tokens} | {chars:.1f} | {edges:.2f} | {labels} |".format(
                condition=condition,
                judge=float(values.get("avg_judge_score", 0.0)),
                context=float(values.get("avg_context_f1", 0.0)),
                answer=float(values.get("avg_answer_f1", 0.0)),
                retrieval_ms=float(values.get("avg_retrieval_ms", 0.0)),
                tokens=values.get("avg_index_token_estimate", 0),
                chars=float(values.get("avg_context_length", 0.0)),
                edges=float(values.get("avg_edge_count", 0.0)),
                labels=labels,
            )
        )
    lines.extend(
        [
            "",
            "## Construction Conditions",
            "",
            "| Condition | Episodes | Construction ms | Chunks | State Records | Edges | Embeddings |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for condition, values in summary.get("construction_conditions", {}).items():
        lines.append(
            "| {condition} | {episodes} | {construction:.3f} | {chunks:.2f} | {states:.2f} | {edges:.2f} | {embeddings:.2f} |".format(
                condition=condition,
                episodes=values.get("episodes", 0),
                construction=float(values.get("avg_construction_ms", 0.0)),
                chunks=float(values.get("avg_chunks", 0.0)),
                states=float(values.get("avg_state_records", 0.0)),
                edges=float(values.get("avg_edges", 0.0)),
                embeddings=float(values.get("avg_embeddings", 0.0)),
            )
        )
    lines.extend(
        [
            "",
            "## Method Notes",
            "",
            "- `current_indexed_query_aware` is the production `retrieve_details()` path over the parallel-built memory.",
            "- `no_retrieval_index_query_aware` recomputes BM25 seed statistics and scans graph edges during expansion.",
            "- `indexed_fixed_ancestor` keeps the index but disables question-dependent traversal and relation boosts.",
            "- `sequential_current_indexed_query_aware` uses the sequentially compressed memory to estimate downstream quality changes from parallel compression.",
            "- All caches and stores for this run are isolated under the output directory.",
        ]
    )
    return "\n".join(lines) + "\n"


def _analysis_markdown(summary: Mapping[str, Any], output_dir: Path, config: Mapping[str, Any]) -> str:
    lines = [
        "# Pipeline Optimization Ablation Analysis",
        "",
        "This report-ready note attributes observed speed and quality differences to three implementation choices:",
        "RetrievalIndex, query-aware graph expansion, and parallel chunk compression.",
        "",
        f"- Run directory: `{output_dir}`",
        f"- Input: `{config.get('input', '')}`",
        f"- LLM model: `{config.get('llm_model', '')}`",
        f"- Examples: {summary.get('examples', 0)}",
        f"- Episodes: {summary.get('episodes', 0)}",
        "",
    ]
    for name, values in summary.get("attribution", {}).items():
        speedup = float(values.get("speedup", 0.0))
        judge_delta = float(values.get("judge_delta", 0.0))
        context_delta = float(values.get("context_f1_delta", 0.0))
        lines.extend(
            [
                f"## {name.replace('_', ' ').title()}",
                "",
                f"- Baseline: `{values.get('baseline', '')}`",
                f"- Optimized: `{values.get('optimized', '')}`",
                f"- Speedup ratio: {speedup:.3f}",
                f"- Judge-score delta: {judge_delta:.4f}",
                f"- Context-F1 delta: {context_delta:.4f}",
                f"- Interpretation: {_interpret_delta(speedup, judge_delta, context_delta)}",
                "",
            ]
        )
    lines.extend(
        [
            "## Caveats",
            "",
            "- This run uses isolated clean caches, so first-call network latency is part of construction and answer/judge timing.",
            "- Retrieval timing is local Python wall time and may vary slightly across machine load.",
            "- Hash embeddings are used only to exercise the embedding store without adding OpenAI embedding latency, unless configured otherwise.",
            "- `indexed_query_aware` is intentionally an alias-style check of the current query-aware indexed path.",
            "",
        ]
    )
    return "\n".join(lines)


def _interpret_delta(speedup: float, judge_delta: float, context_delta: float) -> str:
    speed = "faster" if speedup > 1.05 else "similar speed" if speedup >= 0.95 else "slower"
    quality = "quality improved" if judge_delta > 0.01 or context_delta > 0.01 else "quality held steady" if judge_delta >= -0.01 and context_delta >= -0.01 else "quality regressed"
    return f"{speed}; {quality}."


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _write_text(path: Path, text: str) -> None:
    path.write_text(text, encoding="utf-8")


def _clip(text: Any, max_chars: int) -> str:
    value = " ".join(str(text or "").split())
    if len(value) <= max_chars:
        return value
    return value[:max_chars].rstrip() + "..."


def _token_estimate(chars: float | int) -> int:
    return int(round(float(chars) / 4))


if __name__ == "__main__":
    main()
