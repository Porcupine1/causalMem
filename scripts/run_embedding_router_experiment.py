#!/usr/bin/env python3
"""Compare compact vector routing against full embeddings and BM25 graph retrieval."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import threading
import time
from typing import Any, Dict, Iterable, List, Mapping, Optional

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from causalmem.amabench import first_present, format_trajectory, iter_questions, read_jsonl
from causalmem.embedding_engine import (
    DEFAULT_EMBEDDING_MODEL,
    OpenAIEmbeddingEngine,
    cosine_similarity,
)
from causalmem.evaluation import answer_from_context, judge_answer_against_reference, reference_metrics
from causalmem.llm_client import CachedOpenAIClient, DEFAULT_OPENAI_MODEL, LLMUnavailable, _dotenv_value
from causalmem.method import CausalMemMethod
from causalmem.retriever import _expand_edges_verified, format_context, retrieve_details
from causalmem.schemas import CONFIDENCE_ORDER, GRAPH_RETRIEVAL_RELATIONS, CausalMemory


CONDITIONS = (
    "bm25_verified",
    "vector_full_current",
    "vector_cheap_structured",
    "vector_cheap_plus_events",
)

@dataclass
class RouterRecord:
    id: str
    kind: str
    text: str
    metadata: Dict[str, Any]
    vector: List[float]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=ROOT / "data/test/open_end_qa_set.jsonl")
    parser.add_argument("--output-root", type=Path, default=ROOT / "results/embedding_router_experiment")
    parser.add_argument("--limit", type=int, default=24)
    parser.add_argument("--episode-start", type=int, default=0)
    parser.add_argument("--episode-limit", type=int, default=None)
    parser.add_argument("--max-total-tokens", type=int, default=None)
    parser.add_argument("--max-turns", type=int, default=None)
    parser.add_argument("--questions-per-episode", type=int, default=3)
    parser.add_argument("--question-type", default=None)
    parser.add_argument("--domain", default=None)
    parser.add_argument("--task-type", default=None)
    parser.add_argument("--top-k-router", type=int, default=6)
    parser.add_argument("--top-k-events", type=int, default=5)
    parser.add_argument("--max-edges", type=int, default=8)
    parser.add_argument("--compression-workers", type=int, default=2)
    parser.add_argument("--answer-workers", type=int, default=4)
    parser.add_argument("--llm-model", default=DEFAULT_OPENAI_MODEL)
    parser.add_argument("--embedding-model", default=DEFAULT_EMBEDDING_MODEL)
    parser.add_argument("--cache-path", type=Path, default=ROOT / ".cache/causalmem/openai_cache.jsonl")
    parser.add_argument("--run-id", default=None)
    args = parser.parse_args()

    _preflight(args)
    run_id = args.run_id or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    output_dir = args.output_root / run_id
    output_dir.mkdir(parents=True, exist_ok=True)

    embedding_engine = CachedEmbeddingEngine(
        OpenAIEmbeddingEngine(model=args.embedding_model),
        output_dir / "embedding_cache.jsonl",
    )
    llm_client = CachedOpenAIClient(
        model=args.llm_model,
        cache_path=args.cache_path,
    )
    method = CausalMemMethod(
        use_llm=True,
        llm_client=llm_client,
        embedding_engine=embedding_engine,
        compression_workers=args.compression_workers,
        model=args.llm_model,
    )

    config = {
        "run_id": run_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "input": str(args.input),
        "limit": args.limit,
        "episode_start": args.episode_start,
        "episode_limit": args.episode_limit,
        "max_total_tokens": args.max_total_tokens,
        "max_turns": args.max_turns,
        "questions_per_episode": args.questions_per_episode,
        "question_type": args.question_type,
        "domain": args.domain,
        "task_type": args.task_type,
        "top_k_router": args.top_k_router,
        "top_k_events": args.top_k_events,
        "max_edges": args.max_edges,
        "compression_workers": args.compression_workers,
        "answer_workers": args.answer_workers,
        "llm_model": args.llm_model,
        "embedding_model": args.embedding_model,
        "conditions": list(CONDITIONS),
    }
    _write_json(output_dir / "run_config.json", config)

    started = time.time()
    records: List[Dict[str, Any]] = []
    records_path = output_dir / "records.jsonl"
    processed_episodes = 0
    completed_questions = 0

    with records_path.open("w", encoding="utf-8") as out:
        for episode_index, episode in enumerate(read_jsonl(args.input)):
            if episode_index < args.episode_start:
                continue
            if args.episode_limit is not None and processed_episodes >= args.episode_limit:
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

            print(f"[episode {episode_index}] constructing memory for {len(questions)} question(s)", flush=True)
            memory = method.memory_construction(format_trajectory(trajectory), task=str(episode.get("task", "")))
            processed_episodes += 1
            router_indexes = {
                "vector_full_current": _full_current_records(memory),
                "vector_cheap_structured": _embed_router_records(
                    embedding_engine,
                    _cheap_structured_specs(memory),
                ),
                "vector_cheap_plus_events": _embed_router_records(
                    embedding_engine,
                    _cheap_structured_specs(memory) + _cheap_event_specs(memory),
                ),
            }

            for qa_index, qa in enumerate(questions):
                if completed_questions >= args.limit:
                    break
                question = str(qa.get("question", "")).strip()
                if not question:
                    continue
                reference_answer = first_present(qa, "answer", "reference_answer", "gold_answer")
                print(
                    f"  [q {completed_questions + 1}/{args.limit}] episode={episode_index} qa={qa_index}",
                    flush=True,
                )
                record = _run_question(
                    memory=memory,
                    episode=episode,
                    episode_index=episode_index,
                    qa=qa,
                    qa_index=qa_index,
                    question=question,
                    reference_answer=reference_answer,
                    router_indexes=router_indexes,
                    embedding_engine=embedding_engine,
                    llm_client=llm_client,
                    top_k_router=args.top_k_router,
                    top_k_events=args.top_k_events,
                    max_edges=args.max_edges,
                    answer_workers=args.answer_workers,
                    elapsed_since_start=time.time() - started,
                )
                out.write(json.dumps(record, sort_keys=True) + "\n")
                out.flush()
                records.append(record)
                completed_questions += 1

            if completed_questions >= args.limit:
                break

    summary = _summarize(records, elapsed_seconds=time.time() - started)
    _write_json(output_dir / "summary.json", summary)
    _write_text(output_dir / "summary.md", _summary_markdown(summary, output_dir))
    print(f"Wrote {len(records)} records to {records_path}")
    print(json.dumps(summary["conditions"], indent=2, sort_keys=True))


def _preflight(args: argparse.Namespace) -> None:
    if not args.input.exists():
        raise FileNotFoundError(f"Input dataset not found: {args.input}")
    api_key = os.getenv("OPENAI_API_KEY") or _dotenv_value("OPENAI_API_KEY")
    if not api_key:
        raise LLMUnavailable("OPENAI_API_KEY is not set in the environment or .env.")
    try:
        import openai  # noqa: F401
    except ImportError as exc:
        raise LLMUnavailable("The openai package is not installed. Install with `pip install -e .[openai]`.") from exc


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


def _run_question(
    *,
    memory: CausalMemory,
    episode: Mapping[str, Any],
    episode_index: int,
    qa: Mapping[str, Any],
    qa_index: int,
    question: str,
    reference_answer: Any,
    router_indexes: Mapping[str, List[RouterRecord]],
    embedding_engine: "CachedEmbeddingEngine",
    llm_client: CachedOpenAIClient,
    top_k_router: int,
    top_k_events: int,
    max_edges: int,
    answer_workers: int,
    elapsed_since_start: float,
) -> Dict[str, Any]:
    retrievals: Dict[str, Dict[str, Any]] = {}
    router_stats: Dict[str, Dict[str, Any]] = {}
    query_vector = embedding_engine.embed([question])[0]

    retrievals["bm25_verified"] = retrieve_details(
        memory,
        question,
        mode="verified_graph",
        top_k=top_k_events,
        include_medium=True,
        max_edges=max_edges,
    )
    router_stats["bm25_verified"] = {
        "router_records": 0,
        "router_chars": 0,
        "router_hits": [],
    }

    for condition in ("vector_full_current", "vector_cheap_structured", "vector_cheap_plus_events"):
        router_records = router_indexes[condition]
        retrievals[condition] = _retrieve_from_router(
            memory,
            question,
            query_vector,
            router_records,
            condition,
            top_k_router=top_k_router,
            max_edges=max_edges,
        )
        router_stats[condition] = {
            "router_records": len(router_records),
            "router_chars": sum(len(record.text) for record in router_records),
            "router_hits": retrievals[condition].get("router_hits", []),
        }

    condition_details: Dict[str, Any] = {}
    max_workers = max(1, min(answer_workers, len(CONDITIONS)))
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {
            executor.submit(
                _evaluate_condition,
                question,
                reference_answer,
                retrievals[condition],
                llm_client,
                router_records=router_stats[condition]["router_records"],
                router_chars=router_stats[condition]["router_chars"],
                router_hits=router_stats[condition]["router_hits"],
            ): condition
            for condition in CONDITIONS
        }
        for future in as_completed(futures):
            condition_details[futures[future]] = future.result()

    return {
        "episode_index": episode_index,
        "episode_id": episode.get("episode_id", episode_index),
        "qa_index": qa_index,
        "question_uuid": qa.get("question_uuid"),
        "question_type": qa.get("type"),
        "domain": episode.get("domain"),
        "task_type": episode.get("task_type"),
        "question": question,
        "reference_answer": reference_answer,
        "edge_counts": memory.edge_counts(),
        "memory_stats": {
            "events": len(memory.events),
            "nodes": len(memory.nodes),
            "edges": len(memory.edges),
            "chunks": len(memory.chunks),
            "state_records": len(memory.state_records),
            "current_embeddings": len(memory.embeddings),
        },
        "conditions": condition_details,
        "elapsed_seconds": round(elapsed_since_start, 3),
    }


def _evaluate_condition(
    question: str,
    reference_answer: Any,
    retrieval: Mapping[str, Any],
    llm_client: CachedOpenAIClient,
    *,
    router_records: int,
    router_chars: int,
    router_hits: List[Dict[str, Any]],
) -> Dict[str, Any]:
    context = str(retrieval.get("context", ""))
    answer = answer_from_context(llm_client, question, context)
    judge = _judge_answer(llm_client, question, reference_answer, answer)
    return {
        "context": context,
        "context_length": len(context),
        "context_reference_metrics": reference_metrics(context, reference_answer),
        "answer": answer,
        "answer_reference_metrics": reference_metrics(answer, reference_answer),
        "judge": judge,
        "event_ids": [item.get("id") for item in retrieval.get("events", [])],
        "node_ids": [item.get("id") for item in retrieval.get("nodes", [])],
        "edge_count": len(retrieval.get("edges", [])),
        "filtered_edge_count": len(retrieval.get("filtered_edges", [])),
        "router_records": router_records,
        "router_chars": router_chars,
        "router_token_estimate": _token_estimate(router_chars),
        "router_hits": router_hits,
    }


def _judge_answer(
    llm_client: CachedOpenAIClient,
    question: str,
    reference_answer: Any,
    candidate_answer: str,
) -> Dict[str, Any]:
    return judge_answer_against_reference(llm_client, question, reference_answer, candidate_answer)


def _retrieve_from_router(
    memory: CausalMemory,
    question: str,
    query_vector: List[float],
    records: List[RouterRecord],
    condition: str,
    *,
    top_k_router: int,
    max_edges: int,
) -> Dict[str, Any]:
    hits = _rank_router_records(query_vector, records, top_k_router)
    node_map = memory.node_map
    chunk_event_ids = {chunk.id: list(chunk.event_ids) for chunk in memory.chunks}
    selected_ids: set[str] = set()
    selected_event_ids: set[str] = set()
    lexical_scores: Dict[str, float] = {}

    for score, record in hits:
        metadata = record.metadata
        candidate_ids = []
        for key in ("node_id", "state_id"):
            value = metadata.get(key)
            if isinstance(value, str):
                candidate_ids.append(value)
        for key in ("source", "target"):
            value = metadata.get(key)
            if isinstance(value, str):
                candidate_ids.append(value)
        chunk_id = metadata.get("chunk_id")
        if isinstance(chunk_id, str):
            selected_event_ids.update(chunk_event_ids.get(chunk_id, []))
            candidate_ids.extend(chunk_event_ids.get(chunk_id, []))
        for key in ("source_event_ids", "event_ids"):
            values = metadata.get(key)
            if isinstance(values, list):
                selected_event_ids.update(str(value) for value in values)
                candidate_ids.extend(str(value) for value in values)
        for node_id in candidate_ids:
            if node_id in node_map:
                selected_ids.add(node_id)
                lexical_scores[node_id] = max(lexical_scores.get(node_id, 0.0), score)

    if not selected_ids and memory.nodes:
        for node in memory.nodes[:top_k_router]:
            selected_ids.add(node.id)

    selected_edges, filtered_edges = _expand_edges_verified(
        memory,
        selected_ids,
        lexical_scores=lexical_scores,
        include_medium=True,
        max_edges=max_edges,
    )
    for edge in selected_edges:
        selected_ids.add(edge.source)
        selected_ids.add(edge.target)

    for node_id in selected_ids:
        node = node_map.get(node_id)
        if node is None:
            continue
        if node.node_type == "event":
            selected_event_ids.add(node.id)
        selected_event_ids.update(node.source_event_ids)

    ordered_events = [event for event in memory.events if event.id in selected_event_ids]
    ordered_nodes = [
        node for node in memory.nodes
        if node.id in selected_ids and node.node_type != "event"
    ]
    context = format_context(memory, ordered_events, ordered_nodes, selected_edges, condition)
    return {
        "mode": condition,
        "question": question,
        "context": context,
        "context_length": len(context),
        "events": [event.to_dict() for event in ordered_events],
        "nodes": [node.to_dict() for node in ordered_nodes],
        "edges": [edge.to_dict() for edge in selected_edges],
        "filtered_edges": [edge.to_dict() for edge in filtered_edges],
        "router_hits": [
            {
                "id": record.id,
                "kind": record.kind,
                "score": round(score, 6),
                "text": _clip(record.text, 300),
                "metadata": record.metadata,
            }
            for score, record in hits
        ],
    }


def _rank_router_records(
    query_vector: List[float],
    records: List[RouterRecord],
    limit: int,
) -> List[tuple[float, RouterRecord]]:
    scored = [(cosine_similarity(query_vector, record.vector), record) for record in records]
    scored.sort(key=lambda item: item[0], reverse=True)
    return scored[:limit]


def _full_current_records(memory: CausalMemory) -> List[RouterRecord]:
    return [
        RouterRecord(
            id=record.id,
            kind=record.kind,
            text=record.text,
            metadata=dict(record.metadata),
            vector=list(record.vector),
        )
        for record in memory.embeddings
        if record.vector
    ]


def _embed_router_records(
    embedding_engine: "CachedEmbeddingEngine",
    specs: List[Dict[str, Any]],
) -> List[RouterRecord]:
    texts = [spec["text"] for spec in specs]
    vectors = embedding_engine.embed(texts)
    return [
        RouterRecord(
            id=str(spec["id"]),
            kind=str(spec["kind"]),
            text=str(spec["text"]),
            metadata=dict(spec["metadata"]),
            vector=[float(value) for value in vector],
        )
        for spec, vector in zip(specs, vectors)
    ]


def _cheap_structured_specs(memory: CausalMemory) -> List[Dict[str, Any]]:
    specs: List[Dict[str, Any]] = []
    node_map = memory.node_map
    for record in memory.state_records:
        text = (
            f"state turn={record.turn_start}-{record.turn_end} "
            f"entity={record.entity}: {record.state}"
        ).strip()
        specs.append(
            {
                "id": f"cheap_state_{record.id}",
                "kind": "state",
                "text": text,
                "metadata": {
                    "node_id": record.id,
                    "state_id": record.id,
                    "chunk_id": record.chunk_id,
                    "source_event_ids": list(record.metadata.get("source_event_ids", [])),
                },
            }
        )

    for node in memory.nodes:
        if node.node_type == "state_delta":
            specs.append(
                {
                    "id": f"cheap_{node.id}",
                    "kind": "state_delta",
                    "text": _delta_router_text(node),
                    "metadata": {
                        "node_id": node.id,
                        "source_event_ids": list(node.source_event_ids),
                        "entity_refs": list(node.entity_refs),
                    },
                }
            )
        elif node.node_type == "pattern":
            specs.append(
                {
                    "id": f"cheap_{node.id}",
                    "kind": "pattern",
                    "text": f"pattern turn={node.turn_start}-{node.turn_end}: {node.text}",
                    "metadata": {
                        "node_id": node.id,
                        "source_event_ids": list(node.source_event_ids),
                        "entity_refs": list(node.entity_refs),
                    },
                }
            )

    for idx, edge in enumerate(memory.edges, start=1):
        if not _should_route_edge(edge):
            continue
        source = node_map.get(edge.source)
        target = node_map.get(edge.target)
        source_text = _clip(source.text if source else edge.source, 160)
        target_text = _clip(target.text if target else edge.target, 160)
        rationale = _clip(edge.rationale, 180)
        text = (
            f"edge relation={edge.relation} confidence={edge.confidence}: "
            f"{source_text} -> {target_text}. {rationale}"
        ).strip()
        specs.append(
            {
                "id": f"cheap_edge_{idx}",
                "kind": "edge",
                "text": text,
                "metadata": {
                    "source": edge.source,
                    "target": edge.target,
                    "relation": edge.relation,
                    "confidence": edge.confidence,
                },
            }
        )
    return [spec for spec in specs if str(spec["text"]).strip()]


def _cheap_event_specs(memory: CausalMemory) -> List[Dict[str, Any]]:
    specs: List[Dict[str, Any]] = []
    for event in memory.events:
        text = (
            f"event turn={event.turn_index} action={event.action}. "
            f"observation={_clip(event.observation or event.text, 260)}"
        ).strip()
        specs.append(
            {
                "id": f"cheap_event_{event.id}",
                "kind": "event",
                "text": text,
                "metadata": {
                    "node_id": event.id,
                    "source_event_ids": [event.id],
                },
            }
        )
    return specs


def _delta_router_text(node: Any) -> str:
    metadata = dict(getattr(node, "metadata", {}) or {})
    pieces = [
        "state_delta",
        f"turn={node.turn_start}-{node.turn_end}",
        f"entities={' '.join(node.entity_refs)}" if node.entity_refs else "",
        f"before={metadata.get('before', '')}" if metadata.get("before") else "",
        f"after={metadata.get('after', '')}" if metadata.get("after") else "",
        node.text,
    ]
    return " ".join(piece for piece in pieces if piece).strip()


def _should_route_edge(edge: Any) -> bool:
    return (
        edge.relation in GRAPH_RETRIEVAL_RELATIONS
        and CONFIDENCE_ORDER.get(edge.confidence, 0) >= CONFIDENCE_ORDER["medium"]
    )


def _summarize(records: List[Dict[str, Any]], *, elapsed_seconds: float) -> Dict[str, Any]:
    totals: Dict[str, Dict[str, Any]] = {condition: _new_condition_totals() for condition in CONDITIONS}
    wins = {condition: 0 for condition in CONDITIONS}
    for record in records:
        condition_scores = {}
        for condition in CONDITIONS:
            detail = record["conditions"][condition]
            totals[condition]["examples"] += 1
            totals[condition]["context_f1"] += float(detail["context_reference_metrics"]["f1"])
            totals[condition]["context_recall"] += float(detail["context_reference_metrics"]["recall"])
            totals[condition]["answer_f1"] += float(detail["answer_reference_metrics"]["f1"])
            totals[condition]["answer_recall"] += float(detail["answer_reference_metrics"]["recall"])
            totals[condition]["judge_score"] += float(detail["judge"].get("score", 0.0))
            totals[condition]["fact_coverage"] += float(detail["judge"].get("fact_coverage", 0.0))
            totals[condition]["required_facts"] += len(detail["judge"].get("required_facts", []))
            totals[condition]["satisfied_facts"] += len(detail["judge"].get("satisfied_facts", []))
            totals[condition]["missing_facts"] += len(detail["judge"].get("missing_facts", []))
            totals[condition]["contradictions"] += len(detail["judge"].get("contradictions", []))
            totals[condition]["judge_labels"][detail["judge"].get("label", "unknown")] += 1
            totals[condition]["context_length"] += int(detail["context_length"])
            totals[condition]["router_records"] += int(detail["router_records"])
            totals[condition]["router_chars"] += int(detail["router_chars"])
            totals[condition]["edge_count"] += int(detail["edge_count"])
            condition_scores[condition] = float(detail["judge"].get("score", 0.0))
        if condition_scores:
            best = max(condition_scores.values())
            for condition, score in condition_scores.items():
                if score == best:
                    wins[condition] += 1

    return {
        "examples": len(records),
        "elapsed_seconds": round(elapsed_seconds, 3),
        "conditions": {
            condition: _finalize_condition(totals[condition], wins[condition])
            for condition in CONDITIONS
        },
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
        "required_facts": 0,
        "satisfied_facts": 0,
        "missing_facts": 0,
        "contradictions": 0,
        "judge_labels": Counter(),
        "context_length": 0,
        "router_records": 0,
        "router_chars": 0,
        "edge_count": 0,
    }


def _finalize_condition(total: Dict[str, Any], judge_wins: int) -> Dict[str, Any]:
    examples = max(int(total["examples"]), 1)
    return {
        "examples": int(total["examples"]),
        "avg_context_f1": round(total["context_f1"] / examples, 4),
        "avg_context_recall": round(total["context_recall"] / examples, 4),
        "avg_answer_f1": round(total["answer_f1"] / examples, 4),
        "avg_answer_recall": round(total["answer_recall"] / examples, 4),
        "avg_judge_score": round(total["judge_score"] / examples, 4),
        "avg_fact_coverage": round(total["fact_coverage"] / examples, 4),
        "fact_totals": {
            "required": int(total["required_facts"]),
            "satisfied": int(total["satisfied_facts"]),
            "missing": int(total["missing_facts"]),
            "contradictions": int(total["contradictions"]),
        },
        "judge_labels": dict(total["judge_labels"]),
        "judge_wins_or_ties": judge_wins,
        "avg_context_length": round(total["context_length"] / examples, 1),
        "avg_router_records": round(total["router_records"] / examples, 1),
        "avg_router_chars": round(total["router_chars"] / examples, 1),
        "avg_router_token_estimate": _token_estimate(total["router_chars"] / examples),
        "avg_edge_count": round(total["edge_count"] / examples, 2),
    }


def _summary_markdown(summary: Mapping[str, Any], output_dir: Path) -> str:
    lines = [
        "# Embedding Router Experiment Summary",
        "",
        f"- Output directory: `{output_dir}`",
        f"- Examples: {summary.get('examples', 0)}",
        f"- Elapsed seconds: {summary.get('elapsed_seconds', 0)}",
        "",
        "| Condition | Judge Score | Fact Cov | Context F1 | Answer F1 | Router Tokens | Context Chars | Judge Labels |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for condition, values in summary.get("conditions", {}).items():
        labels = ", ".join(f"{key}={value}" for key, value in sorted(values.get("judge_labels", {}).items()))
        lines.append(
            "| {condition} | {judge:.4f} | {fact_cov:.4f} | {context:.4f} | {answer:.4f} | {tokens} | {chars:.1f} | {labels} |".format(
                condition=condition,
                judge=values.get("avg_judge_score", 0.0),
                fact_cov=values.get("avg_fact_coverage", 0.0),
                context=values.get("avg_context_f1", 0.0),
                answer=values.get("avg_answer_f1", 0.0),
                tokens=values.get("avg_router_token_estimate", 0),
                chars=values.get("avg_context_length", 0.0),
                labels=labels,
            )
        )
    lines.extend(
        [
            "",
            "## Interpretation Notes",
            "",
            "- `bm25_verified` has no router embedding payload; it is the current deterministic baseline.",
            "- Vector variants first retrieve compact seed records, then hydrate events, non-event nodes, and verified incoming graph edges.",
            "- Router token counts are rough character/4 estimates and are meant as relative cost proxies.",
        ]
    )
    return "\n".join(lines) + "\n"


def _extract_json_object(text: str) -> Dict[str, Any]:
    try:
        payload = json.loads(text)
        return payload if isinstance(payload, dict) else {}
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, flags=re.DOTALL)
        if not match:
            raise
        payload = json.loads(match.group(0))
        return payload if isinstance(payload, dict) else {}


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _write_text(path: Path, text: str) -> None:
    path.write_text(text, encoding="utf-8")


def _clip(text: Any, max_chars: int) -> str:
    value = "" if text is None else str(text)
    if len(value) <= max_chars:
        return value
    return value[:max_chars].rstrip() + "..."


def _token_estimate(chars: float | int) -> int:
    return int(round(float(chars) / 4))


class CachedEmbeddingEngine:
    """Small JSONL cache wrapper around an embedding engine."""

    def __init__(self, engine: OpenAIEmbeddingEngine, cache_path: Path) -> None:
        self.engine = engine
        self.model = engine.model
        self.cache_path = cache_path
        self._cache: Dict[str, List[float]] = {}
        self._lock = threading.RLock()
        self._load()

    def embed(self, texts: Iterable[str]) -> List[List[float]]:
        items = [str(text) for text in texts]
        with self._lock:
            missing = []
            missing_keys = []
            for text in items:
                key = self._key(text)
                if key not in self._cache:
                    missing.append(text)
                    missing_keys.append(key)
        if missing:
            vectors = self.engine.embed(missing)
            if len(vectors) != len(missing):
                raise ValueError(f"Embedding engine returned {len(vectors)} vectors for {len(missing)} texts.")
            with self._lock:
                self.cache_path.parent.mkdir(parents=True, exist_ok=True)
                with self.cache_path.open("a", encoding="utf-8") as out:
                    for key, text, vector in zip(missing_keys, missing, vectors):
                        floats = [float(value) for value in vector]
                        self._cache[key] = floats
                        out.write(json.dumps({"key": key, "model": self.model, "text_hash": _sha256(text), "vector": floats}) + "\n")
        with self._lock:
            return [self._cache[self._key(text)] for text in items]

    def _load(self) -> None:
        if not self.cache_path.exists():
            return
        for line in self.cache_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                continue
            if item.get("model") == self.model and isinstance(item.get("key"), str) and isinstance(item.get("vector"), list):
                self._cache[item["key"]] = [float(value) for value in item["vector"]]

    def _key(self, text: str) -> str:
        return _sha256(json.dumps({"model": self.model, "text": text}, sort_keys=True))


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


if __name__ == "__main__":
    main()
