#!/usr/bin/env python3
"""Ablate which artifacts BM25 can seed before shared verified graph enrichment."""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import re
import sys
import time
from typing import Any, Dict, Iterable, List, Mapping, Sequence, Set

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from causalmem.amabench import first_present, format_trajectory, iter_questions, read_jsonl
from causalmem.embedding_engine import DEFAULT_EMBEDDING_MODEL
from causalmem.embeddings import _should_embed_edge
from causalmem.evaluation import answer_from_context, judge_answer_against_reference, reference_metrics
from causalmem.llm_client import CachedOpenAIClient, DEFAULT_OPENAI_MODEL, LLMUnavailable, _dotenv_value
from causalmem.method import CausalMemMethod
from causalmem.retriever import (
    _query_intent,
    _expand_edges_verified,
    _node_rank_text,
    _rank_node_scores,
    _requested_turn_numbers,
    format_context,
    retrieve_details,
)
from causalmem.schemas import CausalMemory, MemoryNode


CONDITIONS = (
    "bm25_all_nodes_verified",
    "bm25_current_embedded_verified",
    "bm25_state_only_verified",
    "bm25_cheap_structured_verified",
    "bm25_cheap_plus_events_verified",
)

@dataclass(frozen=True)
class IndexItem:
    id: str
    kind: str
    text: str
    seed_node_ids: tuple[str, ...]
    source_event_ids: tuple[str, ...]
    turn_start: int
    turn_end: int
    metadata: Mapping[str, Any]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=ROOT / "data/test/open_end_qa_set.jsonl")
    parser.add_argument("--output-root", type=Path, default=ROOT / "results/bm25_index_policy_experiment")
    parser.add_argument("--limit", type=int, default=24)
    parser.add_argument("--episode-start", type=int, default=0)
    parser.add_argument("--episode-limit", type=int, default=None)
    parser.add_argument("--max-total-tokens", type=int, default=None)
    parser.add_argument("--max-turns", type=int, default=None)
    parser.add_argument("--questions-per-episode", type=int, default=3)
    parser.add_argument("--question-type", default=None)
    parser.add_argument("--domain", default=None)
    parser.add_argument("--task-type", default=None)
    parser.add_argument("--top-k-index", type=int, default=5)
    parser.add_argument("--top-k-events", type=int, default=5)
    parser.add_argument("--max-edges", type=int, default=8)
    parser.add_argument("--max-context-chars", type=int, default=None)
    parser.add_argument("--compression-workers", type=int, default=3)
    parser.add_argument("--answer-workers", type=int, default=4)
    parser.add_argument("--llm-model", default=DEFAULT_OPENAI_MODEL)
    parser.add_argument("--embedding-model-label", default=DEFAULT_EMBEDDING_MODEL)
    parser.add_argument("--cache-path", type=Path, default=ROOT / ".cache/causalmem/openai_cache.jsonl")
    parser.add_argument("--run-id", default=None)
    args = parser.parse_args()

    _preflight(args)
    run_id = args.run_id or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    output_dir = args.output_root / run_id
    output_dir.mkdir(parents=True, exist_ok=True)

    llm_client = CachedOpenAIClient(
        model=args.llm_model,
        cache_path=args.cache_path,
    )
    method = CausalMemMethod(
        use_llm=True,
        llm_client=llm_client,
        embedding_engine=None,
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
        "top_k_index": args.top_k_index,
        "top_k_events": args.top_k_events,
        "max_edges": args.max_edges,
        "max_context_chars": args.max_context_chars,
        "compression_workers": args.compression_workers,
        "answer_workers": args.answer_workers,
        "llm_model": args.llm_model,
        "embedding_model_label": args.embedding_model_label,
        "conditions": list(CONDITIONS),
        "note": "BM25 seed candidates are restricted per policy; all policies use the same verified graph enrichment.",
    }
    _write_json(output_dir / "run_config.json", config)

    started = time.time()
    records: List[Dict[str, Any]] = []
    processed_episodes = 0
    completed_questions = 0
    records_path = output_dir / "records.jsonl"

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
            indexes = _build_policy_indexes(memory)

            for qa_index, qa in enumerate(questions):
                if completed_questions >= args.limit:
                    break
                question = str(qa.get("question", "")).strip()
                if not question:
                    continue
                print(
                    f"  [q {completed_questions + 1}/{args.limit}] episode={episode_index} qa={qa_index}",
                    flush=True,
                )
                reference_answer = first_present(qa, "answer", "reference_answer", "gold_answer")
                record = _run_question(
                    memory=memory,
                    episode=episode,
                    episode_index=episode_index,
                    qa=qa,
                    qa_index=qa_index,
                    question=question,
                    reference_answer=reference_answer,
                    indexes=indexes,
                    llm_client=llm_client,
                    top_k_index=args.top_k_index,
                    top_k_events=args.top_k_events,
                    max_edges=args.max_edges,
                    max_context_chars=args.max_context_chars,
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
    if not (os.getenv("OPENAI_API_KEY") or _dotenv_value("OPENAI_API_KEY")):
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
    indexes: Mapping[str, List[IndexItem]],
    llm_client: CachedOpenAIClient,
    top_k_index: int,
    top_k_events: int,
    max_edges: int,
    max_context_chars: int,
    answer_workers: int,
    elapsed_since_start: float,
) -> Dict[str, Any]:
    retrievals: Dict[str, Dict[str, Any]] = {}
    retrieval_started = time.perf_counter()
    retrievals["bm25_all_nodes_verified"] = retrieve_details(
        memory,
        question,
        mode="verified_graph",
        top_k=top_k_events,
        include_medium=True,
        max_edges=max_edges,
        max_context_chars=max_context_chars,
    )
    retrievals["bm25_all_nodes_verified"]["retrieval_ms"] = round((time.perf_counter() - retrieval_started) * 1000, 3)
    index_stats: Dict[str, Dict[str, Any]] = {
        "bm25_all_nodes_verified": {
            "index_records": len(memory.nodes),
            "index_chars": sum(len(_node_rank_text(node)) for node in memory.nodes),
        }
    }
    for condition in CONDITIONS:
        if condition == "bm25_all_nodes_verified":
            continue
        items = indexes[condition]
        retrieval_started = time.perf_counter()
        retrievals[condition] = _retrieve_from_index(
            memory,
            question,
            condition,
            items,
            top_k_index=top_k_index,
            max_edges=max_edges,
            max_context_chars=max_context_chars,
        )
        retrievals[condition]["retrieval_ms"] = round((time.perf_counter() - retrieval_started) * 1000, 3)
        index_stats[condition] = {
            "index_records": len(items),
            "index_chars": sum(len(item.text) for item in items),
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
                index_records=index_stats[condition]["index_records"],
                index_chars=index_stats[condition]["index_chars"],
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
    index_records: int,
    index_chars: int,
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
        "retrieval_ms": float(retrieval.get("retrieval_ms", 0.0)),
        "context_truncated": bool(retrieval.get("context_truncated", False)),
        "index_records": index_records,
        "index_chars": index_chars,
        "index_token_estimate": _token_estimate(index_chars),
        "index_hits": retrieval.get("index_hits", []),
    }


def _retrieve_from_index(
    memory: CausalMemory,
    question: str,
    condition: str,
    items: Sequence[IndexItem],
    *,
    top_k_index: int,
    max_edges: int,
    max_context_chars: int,
) -> Dict[str, Any]:
    hits = _rank_index_items(question, items, top_k_index)
    selected_ids: Set[str] = set()
    selected_event_ids: Set[str] = set()
    lexical_scores: Dict[str, float] = {}
    node_map = memory.node_map

    for score, item in hits:
        for node_id in item.seed_node_ids:
            if node_id in node_map:
                selected_ids.add(node_id)
                lexical_scores[node_id] = max(lexical_scores.get(node_id, 0.0), score)
        for event_id in item.source_event_ids:
            if event_id in node_map:
                selected_ids.add(event_id)
                lexical_scores[event_id] = max(lexical_scores.get(event_id, 0.0), score)
            selected_event_ids.add(event_id)

    if not selected_ids and memory.nodes:
        for _, item in _rank_index_items(question, items, top_k_index, include_zero=True):
            for node_id in item.seed_node_ids:
                if node_id in node_map:
                    selected_ids.add(node_id)
            for event_id in item.source_event_ids:
                if event_id in node_map:
                    selected_ids.add(event_id)

    selected_edges, filtered_edges = _expand_edges_verified(
        memory,
        selected_ids,
        lexical_scores=lexical_scores,
        include_medium=True,
        max_edges=max_edges,
        intent=_query_intent(question),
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
        "context_truncated": "[context truncated" in context,
        "events": [event.to_dict() for event in ordered_events],
        "nodes": [node.to_dict() for node in ordered_nodes],
        "edges": [edge.to_dict() for edge in selected_edges],
        "filtered_edges": [edge.to_dict() for edge in filtered_edges],
        "index_hits": [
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
    }


def _rank_index_items(
    question: str,
    items: Sequence[IndexItem],
    limit: int,
    *,
    include_zero: bool = False,
) -> List[tuple[float, IndexItem]]:
    if not items:
        return []
    explicit = _items_for_question_turns(question, items)
    selected_limit = max(limit, len(explicit))
    query_terms = _tokens(question)
    ranked: List[tuple[float, IndexItem]]
    if query_terms:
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
        ranked = [(score, item) for score, item in scored if include_zero or score > 0]
    else:
        ranked = [(0.0, item) for item in items]
    if not ranked:
        ranked = [(0.0, item) for item in items]
    return _merge_hits([(0.0, item) for item in explicit], ranked, selected_limit)


def _items_for_question_turns(question: str, items: Sequence[IndexItem]) -> List[IndexItem]:
    requested = _requested_turn_numbers(question)
    if not requested:
        return []
    return [
        item for item in items
        if any(turn in requested for turn in range(item.turn_start, item.turn_end + 1))
    ]


def _merge_hits(
    priority: Sequence[tuple[float, IndexItem]],
    ranked: Sequence[tuple[float, IndexItem]],
    limit: int,
) -> List[tuple[float, IndexItem]]:
    merged: List[tuple[float, IndexItem]] = []
    seen: Set[str] = set()
    for score, item in list(priority) + list(ranked):
        if item.id in seen:
            continue
        merged.append((score, item))
        seen.add(item.id)
        if len(merged) >= limit:
            break
    return merged


def _build_policy_indexes(memory: CausalMemory) -> Dict[str, List[IndexItem]]:
    return {
        "bm25_current_embedded_verified": _current_embedded_items(memory),
        "bm25_state_only_verified": _state_only_items(memory),
        "bm25_cheap_structured_verified": _cheap_structured_items(memory),
        "bm25_cheap_plus_events_verified": _cheap_structured_items(memory) + _cheap_event_items(memory),
    }


def _current_embedded_items(memory: CausalMemory) -> List[IndexItem]:
    # Mirrors build_embedding_records without creating vectors: chunks, states,
    # selected graph nodes, and trusted graph edges.
    items: List[IndexItem] = []
    for chunk in memory.chunks:
        text = (chunk.compressed_state or chunk.text).strip()
        if not text:
            continue
        items.append(
            IndexItem(
                id=f"current_chunk_{chunk.id}",
                kind="chunk",
                text=text,
                seed_node_ids=tuple(str(event_id) for event_id in chunk.event_ids),
                source_event_ids=tuple(str(event_id) for event_id in chunk.event_ids),
                turn_start=chunk.turn_start,
                turn_end=chunk.turn_end,
                metadata={"chunk_id": chunk.id},
            )
        )
    items.extend(_state_only_items(memory, prefix="current_state"))
    for node in memory.nodes:
        if node.node_type not in {"state_delta", "hypothesis", "pattern"}:
            continue
        if not node.text.strip():
            continue
        items.append(_item_from_node(f"current_node_{node.id}", node.node_type, node, node.text))
    items.extend(_trusted_edge_items(memory, include_evidence=True, prefix="current_edge"))
    return items


def _state_only_items(memory: CausalMemory, *, prefix: str = "cheap_state") -> List[IndexItem]:
    node_map = memory.node_map
    items: List[IndexItem] = []
    for record in memory.state_records:
        node = node_map.get(record.id)
        source_event_ids = tuple(node.source_event_ids if node else record.metadata.get("source_event_ids", []))
        items.append(
            IndexItem(
                id=f"{prefix}_{record.id}",
                kind="state",
                text=f"{record.entity}: {record.state}".strip(),
                seed_node_ids=(record.id,),
                source_event_ids=tuple(str(event_id) for event_id in source_event_ids),
                turn_start=record.turn_start,
                turn_end=record.turn_end,
                metadata={"state_id": record.id, "chunk_id": record.chunk_id},
            )
        )
    return [item for item in items if item.text.strip()]


def _cheap_structured_items(memory: CausalMemory) -> List[IndexItem]:
    items = _state_only_items(memory)
    for node in memory.nodes:
        if node.node_type == "state_delta":
            items.append(_item_from_node(f"cheap_delta_{node.id}", "state_delta", node, _delta_text(node)))
        elif node.node_type == "pattern":
            items.append(_item_from_node(f"cheap_pattern_{node.id}", "pattern", node, node.text))
    items.extend(_trusted_edge_items(memory, include_evidence=False, prefix="cheap_edge"))
    return [item for item in items if item.text.strip()]


def _cheap_event_items(memory: CausalMemory) -> List[IndexItem]:
    items: List[IndexItem] = []
    for event in memory.events:
        text = (
            f"turn={event.turn_index} action={event.action}. "
            f"observation={_clip(event.observation or event.text, 260)}"
        )
        items.append(
            IndexItem(
                id=f"cheap_event_{event.id}",
                kind="event",
                text=text,
                seed_node_ids=(event.id,),
                source_event_ids=(event.id,),
                turn_start=event.turn_index,
                turn_end=event.turn_index,
                metadata={"event_id": event.id},
            )
        )
    return items


def _trusted_edge_items(memory: CausalMemory, *, include_evidence: bool, prefix: str) -> List[IndexItem]:
    node_map = memory.node_map
    items: List[IndexItem] = []
    for idx, edge in enumerate(memory.edges, start=1):
        if not _should_embed_edge(edge):
            continue
        source = node_map.get(edge.source)
        target = node_map.get(edge.target)
        source_text = _clip(source.text if source else edge.source, 180)
        target_text = _clip(target.text if target else edge.target, 180)
        parts = [
            f"relation={edge.relation} confidence={edge.confidence}",
            f"{source_text} -> {target_text}",
            edge.rationale,
        ]
        if include_evidence:
            parts.append(edge.evidence)
        turn_start = min(_node_turn(source), _node_turn(target))
        turn_end = max(_node_turn_end(source), _node_turn_end(target))
        source_event_ids: List[str] = []
        for node in (source, target):
            if node is not None:
                source_event_ids.extend(node.source_event_ids)
        items.append(
            IndexItem(
                id=f"{prefix}_{idx}",
                kind="edge",
                text=" ".join(part for part in parts if part).strip(),
                seed_node_ids=tuple(node_id for node_id in (edge.source, edge.target) if node_id in node_map),
                source_event_ids=tuple(dict.fromkeys(source_event_ids)),
                turn_start=turn_start,
                turn_end=turn_end,
                metadata={"source": edge.source, "target": edge.target, "relation": edge.relation},
            )
        )
    return items


def _item_from_node(item_id: str, kind: str, node: MemoryNode, text: str) -> IndexItem:
    return IndexItem(
        id=item_id,
        kind=kind,
        text=text.strip(),
        seed_node_ids=(node.id,),
        source_event_ids=tuple(node.source_event_ids),
        turn_start=node.turn_start,
        turn_end=node.turn_end,
        metadata={"node_id": node.id, "entity_refs": list(node.entity_refs)},
    )


def _node_turn(node: MemoryNode | None) -> int:
    return node.turn_start if node is not None else 0


def _node_turn_end(node: MemoryNode | None) -> int:
    return node.turn_end if node is not None else 0


def _delta_text(node: MemoryNode) -> str:
    metadata = dict(node.metadata or {})
    parts = [
        f"entity={' '.join(node.entity_refs)}" if node.entity_refs else "",
        f"before={metadata.get('before')}" if metadata.get("before") else "",
        f"after={metadata.get('after')}" if metadata.get("after") else "",
        node.text,
    ]
    return " ".join(part for part in parts if part).strip()


def _judge_answer(
    llm_client: CachedOpenAIClient,
    question: str,
    reference_answer: Any,
    candidate_answer: str,
) -> Dict[str, Any]:
    return judge_answer_against_reference(llm_client, question, reference_answer, candidate_answer)


def _summarize(records: List[Dict[str, Any]], *, elapsed_seconds: float) -> Dict[str, Any]:
    totals = {condition: _new_totals() for condition in CONDITIONS}
    wins = {condition: 0 for condition in CONDITIONS}
    baseline = "bm25_all_nodes_verified"
    vs_baseline = {
        condition: {"better": 0, "tie": 0, "worse": 0}
        for condition in CONDITIONS
        if condition != baseline
    }

    for record in records:
        scores = {}
        baseline_score = float(record["conditions"][baseline]["judge"].get("score", 0.0))
        for condition in CONDITIONS:
            detail = record["conditions"][condition]
            total = totals[condition]
            total["examples"] += 1
            total["context_f1"] += float(detail["context_reference_metrics"]["f1"])
            total["context_recall"] += float(detail["context_reference_metrics"]["recall"])
            total["answer_f1"] += float(detail["answer_reference_metrics"]["f1"])
            total["answer_recall"] += float(detail["answer_reference_metrics"]["recall"])
            total["judge_score"] += float(detail["judge"].get("score", 0.0))
            total["fact_coverage"] += float(detail["judge"].get("fact_coverage", 0.0))
            total["required_facts"] += len(detail["judge"].get("required_facts", []))
            total["satisfied_facts"] += len(detail["judge"].get("satisfied_facts", []))
            total["missing_facts"] += len(detail["judge"].get("missing_facts", []))
            total["contradictions"] += len(detail["judge"].get("contradictions", []))
            total["judge_labels"][detail["judge"].get("label", "unknown")] += 1
            total["context_length"] += int(detail["context_length"])
            total["index_records"] += int(detail["index_records"])
            total["index_chars"] += int(detail["index_chars"])
            total["edge_count"] += int(detail["edge_count"])
            total["retrieval_ms"] += float(detail.get("retrieval_ms", 0.0))
            total["context_truncated"] += 1 if detail.get("context_truncated") else 0
            scores[condition] = float(detail["judge"].get("score", 0.0))
            if condition != baseline:
                if scores[condition] > baseline_score:
                    vs_baseline[condition]["better"] += 1
                elif scores[condition] == baseline_score:
                    vs_baseline[condition]["tie"] += 1
                else:
                    vs_baseline[condition]["worse"] += 1
        best = max(scores.values()) if scores else 0.0
        for condition, score in scores.items():
            if score == best:
                wins[condition] += 1

    return {
        "examples": len(records),
        "elapsed_seconds": round(elapsed_seconds, 3),
        "conditions": {
            condition: _finalize(totals[condition], wins[condition])
            for condition in CONDITIONS
        },
        "vs_baseline": vs_baseline,
    }


def _new_totals() -> Dict[str, Any]:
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
        "index_records": 0,
        "index_chars": 0,
        "edge_count": 0,
        "retrieval_ms": 0.0,
        "context_truncated": 0,
    }


def _finalize(total: Dict[str, Any], judge_wins: int) -> Dict[str, Any]:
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
        "avg_index_records": round(total["index_records"] / examples, 1),
        "avg_index_chars": round(total["index_chars"] / examples, 1),
        "avg_index_token_estimate": _token_estimate(total["index_chars"] / examples),
        "avg_edge_count": round(total["edge_count"] / examples, 2),
        "avg_retrieval_ms": round(total["retrieval_ms"] / examples, 3),
        "context_truncated": int(total["context_truncated"]),
    }


def _summary_markdown(summary: Mapping[str, Any], output_dir: Path) -> str:
    lines = [
        "# BM25 Index Policy Experiment Summary",
        "",
        f"- Output directory: `{output_dir}`",
        f"- Examples: {summary.get('examples', 0)}",
        f"- Elapsed seconds: {summary.get('elapsed_seconds', 0)}",
        "",
        "| Condition | Judge Score | Fact Cov | Context F1 | Answer F1 | Retrieval ms | Index Tokens | Context Chars | Truncated | Judge Labels |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for condition, values in summary.get("conditions", {}).items():
        labels = ", ".join(f"{key}={value}" for key, value in sorted(values.get("judge_labels", {}).items()))
        lines.append(
            "| {condition} | {judge:.4f} | {fact_cov:.4f} | {context:.4f} | {answer:.4f} | {retrieval_ms:.3f} | {tokens} | {chars:.1f} | {truncated} | {labels} |".format(
                condition=condition,
                judge=values.get("avg_judge_score", 0.0),
                fact_cov=values.get("avg_fact_coverage", 0.0),
                context=values.get("avg_context_f1", 0.0),
                answer=values.get("avg_answer_f1", 0.0),
                retrieval_ms=values.get("avg_retrieval_ms", 0.0),
                tokens=values.get("avg_index_token_estimate", 0),
                chars=values.get("avg_context_length", 0.0),
                truncated=values.get("context_truncated", 0),
                labels=labels,
            )
        )
    lines.extend(["", "## Compared With Full-Node BM25 Baseline", ""])
    for condition, counts in summary.get("vs_baseline", {}).items():
        lines.append(
            f"- `{condition}`: better={counts.get('better', 0)}, tie={counts.get('tie', 0)}, worse={counts.get('worse', 0)}"
        )
    lines.extend(
        [
            "",
            "## Interpretation Notes",
            "",
            "- Every condition uses BM25 for seed selection and the same verified graph enrichment after seeds are selected.",
            "- The difference between conditions is only which artifacts are available to BM25 as the searchable index.",
            "- `bm25_current_embedded_verified` mirrors the current embedding payload as searchable text without creating vectors.",
            "- `bm25_state_only_verified` is the cheapest structural-index condition.",
        ]
    )
    return "\n".join(lines) + "\n"


def _bm25_score(query_terms: List[str], doc_terms: List[str], df: Dict[str, int], n_docs: int, avgdl: float) -> float:
    if not doc_terms:
        return 0.0
    k1 = 1.5
    b = 0.75
    doc_len = len(doc_terms)
    term_counts: Dict[str, int] = {}
    for token in doc_terms:
        term_counts[token] = term_counts.get(token, 0) + 1
    score = 0.0
    for token in query_terms:
        freq = term_counts.get(token, 0)
        if freq == 0:
            continue
        idf = math.log(1 + (n_docs - df.get(token, 0) + 0.5) / (df.get(token, 0) + 0.5))
        denom = freq + k1 * (1 - b + b * doc_len / max(avgdl, 1e-9))
        score += idf * (freq * (k1 + 1)) / denom
    return score


def _tokens(text: str) -> List[str]:
    return [token for token in re.findall(r"[a-zA-Z0-9_]+", text.lower()) if len(token) > 1]


def _extract_json_object(text: str) -> Dict[str, Any]:
    def load(candidate: str) -> Any:
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            # Some judge responses include markdown backticks escaped as \`,
            # which is not valid JSON. Strip only invalid backslash escapes.
            cleaned = re.sub(r'\\([^"\\/bfnrtu])', r"\1", candidate)
            return json.loads(cleaned)

    try:
        payload = load(text)
        return payload if isinstance(payload, dict) else {}
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, flags=re.DOTALL)
        if not match:
            raise
        payload = load(match.group(0))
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


if __name__ == "__main__":
    main()
