#!/usr/bin/env python3
"""Retrieval-only ablations for BM25 index policies and graph expansion."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict, deque
from datetime import datetime, timezone
import json
from pathlib import Path
import statistics
import sys
import time
from typing import Any, Dict, Iterable, List, Mapping, Sequence, Set

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from causalmem.amabench import first_present, format_trajectory, iter_questions, read_jsonl
from causalmem.evaluation import reference_metrics
from causalmem.llm_client import CachedOpenAIClient, DEFAULT_OPENAI_MODEL
from causalmem.method import CausalMemMethod
from causalmem.retriever import (
    RetrievalIndex,
    _EdgeCandidate,
    _edge_candidate_sort_key,
    _edge_key,
    _expand_edges_verified,
    _query_intent,
    format_context,
)
from causalmem.schemas import CONFIDENCE_ORDER, GRAPH_RETRIEVAL_RELATIONS, CausalEdge, CausalMemory

import run_bm25_index_policy_experiment as bm25_runner


CONDITIONS = (
    "bm25_state_only_verified",
    "bm25_cheap_structured_verified",
)
EXPANSIONS = ("query_aware", "legacy_ancestor")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=ROOT / "data/test/open_end_qa_set.jsonl")
    parser.add_argument("--output-root", type=Path, default=ROOT / "results/ablation_agent")
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--limit", type=int, default=12)
    parser.add_argument("--max-total-tokens", type=int, default=10000)
    parser.add_argument("--max-turns", type=int, default=120)
    parser.add_argument("--questions-per-episode", type=int, default=3)
    parser.add_argument("--top-k-index", type=int, default=5)
    parser.add_argument("--max-edges", type=int, default=8)
    parser.add_argument("--max-context-chars", type=int, default=None)
    parser.add_argument("--compression-workers", type=int, default=3)
    parser.add_argument("--llm-model", default=DEFAULT_OPENAI_MODEL)
    parser.add_argument("--cache-path", type=Path, default=ROOT / ".cache/causalmem/openai_cache.jsonl")
    parser.add_argument("--balanced-per-space", type=int, default=2)
    parser.add_argument(
        "--balanced-run-limit",
        type=int,
        default=12,
        help="Number of balanced sampled questions to run retrieval diagnostics on.",
    )
    args = parser.parse_args()

    run_id = args.run_id or f"retrieval_expansion_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
    output_dir = args.output_root / run_id
    output_dir.mkdir(parents=True, exist_ok=False)

    dataset_summary, balanced_plan = analyze_dataset(args.input, args.balanced_per_space)
    selected = select_questions(
        args.input,
        max_total_tokens=args.max_total_tokens,
        max_turns=args.max_turns,
        questions_per_episode=args.questions_per_episode,
        limit=args.limit,
    )
    balanced_selected = select_balanced_questions(
        args.input,
        max_total_tokens=args.max_total_tokens,
        max_turns=args.max_turns,
        per_space=args.balanced_per_space,
        run_limit=args.balanced_run_limit,
    )

    client = CachedOpenAIClient(model=args.llm_model, cache_path=args.cache_path)
    method = CausalMemMethod(
        use_llm=True,
        llm_client=client,
        embedding_engine=None,
        compression_workers=args.compression_workers,
        model=args.llm_model,
    )

    config = {
        "run_id": run_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "input": str(args.input),
        "limit": args.limit,
        "max_total_tokens": args.max_total_tokens,
        "max_turns": args.max_turns,
        "questions_per_episode": args.questions_per_episode,
        "top_k_index": args.top_k_index,
        "max_edges": args.max_edges,
        "max_context_chars": args.max_context_chars,
        "compression_workers": args.compression_workers,
        "conditions": list(CONDITIONS),
        "expansions": list(EXPANSIONS),
        "balanced_per_space": args.balanced_per_space,
        "balanced_run_limit": args.balanced_run_limit,
        "note": "Retrieval-only diagnostics. Legacy expansion is implemented in this script and does not modify retriever.py.",
    }
    write_json(output_dir / "run_config.json", config)
    write_json(output_dir / "dataset_space_summary.json", dataset_summary)
    write_json(output_dir / "balanced_sample_plan.json", balanced_plan)

    records = run_retrieval_diagnostics(
        method=method,
        selected=selected,
        top_k_index=args.top_k_index,
        max_edges=args.max_edges,
        max_context_chars=args.max_context_chars,
    )
    write_jsonl(output_dir / "records.jsonl", records)

    balanced_records = run_retrieval_diagnostics(
        method=method,
        selected=balanced_selected,
        top_k_index=args.top_k_index,
        max_edges=args.max_edges,
        max_context_chars=args.max_context_chars,
    )
    write_jsonl(output_dir / "balanced_records.jsonl", balanced_records)

    summary = {
        "examples": len(records),
        "balanced_examples": len(balanced_records),
        "conditions": summarize(records),
        "balanced_conditions": summarize(balanced_records),
        "dataset": dataset_summary,
        "balanced_sample_plan": balanced_plan,
    }
    write_json(output_dir / "summary.json", summary)
    write_text(output_dir / "summary.md", summary_markdown(summary, output_dir))
    print(f"Wrote diagnostics to {output_dir}")
    print(json.dumps(summary["conditions"], indent=2, sort_keys=True))


def analyze_dataset(path: Path, per_space: int) -> tuple[Dict[str, Any], Dict[str, Any]]:
    spaces: Counter[str] = Counter()
    task_types: Counter[str] = Counter()
    space_task_types: Counter[tuple[str, str]] = Counter()
    question_types: Counter[str] = Counter()
    question_count = 0
    eligible_by_space: Dict[str, List[Dict[str, Any]]] = defaultdict(list)

    for episode_index, episode in enumerate(read_jsonl(path)):
        space = _space_label(episode)
        task_type = str(episode.get("task_type") or "unknown")
        spaces[space] += 1
        task_types[task_type] += 1
        space_task_types[(space, task_type)] += 1
        eligible = _passes_old_filters(episode, max_total_tokens=10000, max_turns=120)
        for qa_index, qa in enumerate(iter_questions(episode, None, None)):
            question_count += 1
            question_types[str(qa.get("type") or "unknown")] += 1
            if eligible:
                eligible_by_space[space].append(
                    {
                        "episode_index": episode_index,
                        "episode_id": episode.get("episode_id", episode_index),
                        "qa_index": qa_index,
                        "question_type": qa.get("type"),
                        "task_type": task_type,
                        "question_uuid": qa.get("question_uuid"),
                        "question": qa.get("question"),
                    }
                )

    summary = {
        "episodes": sum(spaces.values()),
        "questions": question_count,
        "spaces": dict(sorted(spaces.items())),
        "task_types": dict(sorted(task_types.items())),
        "question_types": dict(sorted(question_types.items())),
        "space_task_types": [
            {"space": space, "task_type": task_type, "episodes": count}
            for (space, task_type), count in sorted(space_task_types.items())
        ],
        "old_filter_eligible_questions_by_space": {
            space: len(items)
            for space, items in sorted(eligible_by_space.items())
        },
    }
    plan = {
        "per_space": per_space,
        "selected": {
            space: items[:per_space]
            for space, items in sorted(eligible_by_space.items())
        },
    }
    return summary, plan


def select_questions(
    path: Path,
    *,
    max_total_tokens: int,
    max_turns: int,
    questions_per_episode: int,
    limit: int,
) -> List[Dict[str, Any]]:
    selected: List[Dict[str, Any]] = []
    for episode_index, episode in enumerate(read_jsonl(path)):
        if not _passes_old_filters(episode, max_total_tokens=max_total_tokens, max_turns=max_turns):
            continue
        for qa_index, qa in enumerate(iter_questions(episode, questions_per_episode, None)):
            selected.append(_selection_row(episode, episode_index, qa, qa_index))
            if len(selected) >= limit:
                return selected
    return selected


def select_balanced_questions(
    path: Path,
    *,
    max_total_tokens: int,
    max_turns: int,
    per_space: int,
    run_limit: int,
) -> List[Dict[str, Any]]:
    selected_by_space: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for episode_index, episode in enumerate(read_jsonl(path)):
        if not _passes_old_filters(episode, max_total_tokens=max_total_tokens, max_turns=max_turns):
            continue
        space = _space_label(episode)
        if len(selected_by_space[space]) >= per_space:
            continue
        for qa_index, qa in enumerate(iter_questions(episode, None, None)):
            selected_by_space[space].append(_selection_row(episode, episode_index, qa, qa_index))
            if len(selected_by_space[space]) >= per_space:
                break
    selected: List[Dict[str, Any]] = []
    for space in sorted(selected_by_space):
        selected.extend(selected_by_space[space])
    return selected[:run_limit]


def run_retrieval_diagnostics(
    *,
    method: CausalMemMethod,
    selected: Sequence[Mapping[str, Any]],
    top_k_index: int,
    max_edges: int,
    max_context_chars: int | None,
) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    memory_cache: Dict[int, CausalMemory] = {}
    for idx, row in enumerate(selected, start=1):
        episode_index = int(row["episode_index"])
        if episode_index not in memory_cache:
            print(f"[episode {episode_index}] constructing memory", flush=True)
            memory_cache[episode_index] = method.memory_construction(
                format_trajectory(row["trajectory"]),
                task=str(row.get("task") or ""),
            )
        memory = memory_cache[episode_index]
        indexes = bm25_runner._build_policy_indexes(memory)
        print(f"  [retrieval {idx}/{len(selected)}] episode={episode_index} qa={row['qa_index']}", flush=True)
        condition_details: Dict[str, Dict[str, Any]] = {}
        for condition in CONDITIONS:
            for expansion in EXPANSIONS:
                started = time.perf_counter()
                retrieved = retrieve_from_index(
                    memory,
                    str(row["question"]),
                    condition,
                    indexes[condition],
                    expansion=expansion,
                    top_k_index=top_k_index,
                    max_edges=max_edges,
                    max_context_chars=max_context_chars,
                )
                retrieval_ms = round((time.perf_counter() - started) * 1000, 3)
                context = str(retrieved["context"])
                detail_key = f"{condition}__{expansion}"
                condition_details[detail_key] = {
                    "context_length": len(context),
                    "context_reference_metrics": reference_metrics(context, row.get("reference_answer")),
                    "answer_reference_metrics": reference_metrics("", row.get("reference_answer")),
                    "judge": {"label": "retrieval_only", "score": 0.0, "rationale": "No answer generation in retrieval diagnostic."},
                    "event_ids": [item.get("id") for item in retrieved.get("events", [])],
                    "node_ids": [item.get("id") for item in retrieved.get("nodes", [])],
                    "edge_count": len(retrieved.get("edges", [])),
                    "filtered_edge_count": len(retrieved.get("filtered_edges", [])),
                    "retrieval_ms": retrieval_ms,
                    "context_truncated": bool(retrieved.get("context_truncated")),
                    "index_records": len(indexes[condition]),
                    "index_chars": sum(len(item.text) for item in indexes[condition]),
                    "index_hits": retrieved.get("index_hits", []),
                    "retrieval": retrieved,
                }
        records.append(
            {
                "index": idx - 1,
                "episode_index": episode_index,
                "episode_id": row.get("episode_id"),
                "qa_index": row.get("qa_index"),
                "question_uuid": row.get("question_uuid"),
                "question_type": row.get("question_type"),
                "space": row.get("space"),
                "task_type": row.get("task_type"),
                "question": row.get("question"),
                "reference_answer": row.get("reference_answer"),
                "memory_stats": {
                    "events": len(memory.events),
                    "nodes": len(memory.nodes),
                    "edges": len(memory.edges),
                    "chunks": len(memory.chunks),
                    "state_records": len(memory.state_records),
                },
                "edge_counts": memory.edge_counts(),
                "conditions": condition_details,
            }
        )
    return records


def retrieve_from_index(
    memory: CausalMemory,
    question: str,
    condition: str,
    items: Sequence[bm25_runner.IndexItem],
    *,
    expansion: str,
    top_k_index: int,
    max_edges: int,
    max_context_chars: int | None,
) -> Dict[str, Any]:
    hits = bm25_runner._rank_index_items(question, items, top_k_index)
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
        for _, item in bm25_runner._rank_index_items(question, items, top_k_index, include_zero=True):
            for node_id in item.seed_node_ids:
                if node_id in node_map:
                    selected_ids.add(node_id)
            for event_id in item.source_event_ids:
                if event_id in node_map:
                    selected_ids.add(event_id)

    if expansion == "query_aware":
        selected_edges, filtered_edges = _expand_edges_verified(
            memory,
            selected_ids,
            lexical_scores=lexical_scores,
            include_medium=True,
            max_edges=max_edges,
            intent=_query_intent(question),
        )
    elif expansion == "legacy_ancestor":
        selected_edges, filtered_edges = expand_edges_legacy_ancestor(
            memory,
            selected_ids,
            lexical_scores=lexical_scores,
            include_medium=True,
            max_edges=max_edges,
        )
    else:
        raise ValueError(f"Unknown expansion: {expansion}")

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
    ordered_nodes = [node for node in memory.nodes if node.id in selected_ids and node.node_type != "event"]
    label = f"{condition}_{expansion}"
    context = format_context(
        memory,
        ordered_events,
        ordered_nodes,
        selected_edges,
        label,
        max_context_chars=max_context_chars,
    )
    return {
        "mode": label,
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
                "text": bm25_runner._clip(item.text, 300),
                "seed_node_ids": list(item.seed_node_ids),
                "source_event_ids": list(item.source_event_ids),
            }
            for score, item in hits
        ],
    }


def expand_edges_legacy_ancestor(
    memory: CausalMemory,
    selected_ids: Set[str],
    *,
    lexical_scores: Mapping[str, float],
    include_medium: bool,
    max_edges: int,
) -> tuple[List[CausalEdge], List[CausalEdge]]:
    index = RetrievalIndex(memory)
    node_ids = set(index.node_map)
    min_conf = "medium" if include_medium else "high"
    min_value = CONFIDENCE_ORDER[min_conf]
    frontier = deque(selected_ids)
    distances = {node_id: 0 for node_id in selected_ids}
    seen_edges: Set[tuple[str, str, str, str]] = set()
    filtered_keys: Set[tuple[str, str, str, str]] = set()
    candidates = []
    filtered: List[CausalEdge] = []
    intent = _query_intent("")

    while frontier:
        anchor_id = frontier.popleft()
        target_distance = distances[anchor_id]
        for edge in index.incoming_edges.get(anchor_id, []):
            edge_key = _edge_key(edge)
            if edge_key in seen_edges:
                continue
            seen_edges.add(edge_key)
            graph_relevant = (
                edge.relation in GRAPH_RETRIEVAL_RELATIONS
                and edge.source in node_ids
                and edge.target in node_ids
            )
            if not graph_relevant or CONFIDENCE_ORDER.get(edge.confidence, 0) < min_value:
                if graph_relevant and edge_key not in filtered_keys:
                    filtered.append(edge)
                    filtered_keys.add(edge_key)
                continue

            source_node = index.node_map.get(edge.source)
            target_node = index.node_map.get(edge.target)
            if source_node is None or target_node is None:
                continue
            next_distance = target_distance + 1
            proximity = abs(target_node.turn_start - source_node.turn_start)
            candidates.append(
                _EdgeCandidate(
                    edge=edge,
                    distance=next_distance,
                    proximity=proximity,
                    lexical_anchor_score=lexical_scores.get(anchor_id, 0.0),
                    direction="ancestor",
                )
            )
            next_id = edge.source
            if next_id in node_ids and (next_id not in distances or next_distance < distances[next_id]):
                distances[next_id] = next_distance
                frontier.append(next_id)

    candidates.sort(key=lambda candidate: _edge_candidate_sort_key(candidate, intent), reverse=True)
    return [candidate.edge for candidate in candidates[:max_edges]], filtered


def summarize(records: Sequence[Mapping[str, Any]]) -> Dict[str, Dict[str, Any]]:
    totals: Dict[str, Dict[str, Any]] = {}
    for record in records:
        for condition, detail in record.get("conditions", {}).items():
            bucket = totals.setdefault(
                condition,
                {
                    "examples": 0,
                    "context_f1": [],
                    "context_recall": [],
                    "answer_f1": [],
                    "context_length": [],
                    "edge_count": [],
                    "filtered_edge_count": [],
                    "retrieval_ms": [],
                    "judge_labels": Counter(),
                    "context_truncated": 0,
                    "index_records": [],
                    "index_chars": [],
                },
            )
            metrics = detail["context_reference_metrics"]
            bucket["examples"] += 1
            bucket["context_f1"].append(float(metrics.get("f1", 0.0)))
            bucket["context_recall"].append(float(metrics.get("recall", 0.0)))
            bucket["answer_f1"].append(float(detail["answer_reference_metrics"].get("f1", 0.0)))
            bucket["context_length"].append(int(detail["context_length"]))
            bucket["edge_count"].append(int(detail["edge_count"]))
            bucket["filtered_edge_count"].append(int(detail["filtered_edge_count"]))
            bucket["retrieval_ms"].append(float(detail["retrieval_ms"]))
            bucket["judge_labels"][detail["judge"].get("label", "unknown")] += 1
            bucket["context_truncated"] += 1 if detail.get("context_truncated") else 0
            bucket["index_records"].append(int(detail["index_records"]))
            bucket["index_chars"].append(int(detail["index_chars"]))

    finalized: Dict[str, Dict[str, Any]] = {}
    for condition, bucket in sorted(totals.items()):
        finalized[condition] = {
            "examples": bucket["examples"],
            "avg_context_f1": _mean(bucket["context_f1"]),
            "avg_context_recall": _mean(bucket["context_recall"]),
            "avg_answer_f1": _mean(bucket["answer_f1"]),
            "avg_judge_score": 0.0,
            "judge_labels": dict(bucket["judge_labels"]),
            "avg_context_length": _mean(bucket["context_length"], ndigits=1),
            "avg_edge_count": _mean(bucket["edge_count"], ndigits=2),
            "avg_filtered_edge_count": _mean(bucket["filtered_edge_count"], ndigits=2),
            "avg_retrieval_ms": _mean(bucket["retrieval_ms"], ndigits=3),
            "avg_index_records": _mean(bucket["index_records"], ndigits=1),
            "avg_index_chars": _mean(bucket["index_chars"], ndigits=1),
            "context_truncated": bucket["context_truncated"],
        }
    return finalized


def summary_markdown(summary: Mapping[str, Any], output_dir: Path) -> str:
    lines = [
        "# Retrieval Ablation Diagnostics",
        "",
        f"- Output directory: `{output_dir}`",
        f"- Main examples: {summary.get('examples', 0)}",
        f"- Balanced examples: {summary.get('balanced_examples', 0)}",
        "",
        "## Main Expansion Comparison",
        "",
        "| Condition | Context F1 | Context Recall | Context Chars | Edges | Filtered Edges | Retrieval ms | Judge Labels |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for condition, values in summary.get("conditions", {}).items():
        labels = ", ".join(f"{key}={value}" for key, value in sorted(values.get("judge_labels", {}).items()))
        lines.append(
            f"| {condition} | {values.get('avg_context_f1', 0):.4f} | {values.get('avg_context_recall', 0):.4f} | "
            f"{values.get('avg_context_length', 0):.1f} | {values.get('avg_edge_count', 0):.2f} | "
            f"{values.get('avg_filtered_edge_count', 0):.2f} | {values.get('avg_retrieval_ms', 0):.3f} | {labels} |"
        )
    lines.extend(
        [
            "",
            "## Balanced Expansion Comparison",
            "",
            "| Condition | Context F1 | Context Recall | Context Chars | Edges | Retrieval ms |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for condition, values in summary.get("balanced_conditions", {}).items():
        lines.append(
            f"| {condition} | {values.get('avg_context_f1', 0):.4f} | {values.get('avg_context_recall', 0):.4f} | "
            f"{values.get('avg_context_length', 0):.1f} | {values.get('avg_edge_count', 0):.2f} | "
            f"{values.get('avg_retrieval_ms', 0):.3f} |"
        )
    return "\n".join(lines) + "\n"


def _selection_row(episode: Mapping[str, Any], episode_index: int, qa: Mapping[str, Any], qa_index: int) -> Dict[str, Any]:
    return {
        "episode_index": episode_index,
        "episode_id": episode.get("episode_id", episode_index),
        "qa_index": qa_index,
        "question_uuid": qa.get("question_uuid"),
        "question_type": qa.get("type"),
        "space": _space_label(episode),
        "task_type": episode.get("task_type"),
        "task": episode.get("task"),
        "trajectory": first_present(episode, "trajectory", "traj", "traj_text", "trajectory_text", "history"),
        "question": str(qa.get("question", "")).strip(),
        "reference_answer": first_present(qa, "answer", "reference_answer", "gold_answer"),
    }


def _space_label(episode: Mapping[str, Any]) -> str:
    return str(episode.get("domain") or episode.get("space_id") or episode.get("benchmark_category") or "unknown")


def _passes_old_filters(episode: Mapping[str, Any], *, max_total_tokens: int, max_turns: int) -> bool:
    try:
        if int(episode.get("total_tokens", 0) or 0) > max_total_tokens:
            return False
        if int(episode.get("num_turns", 0) or 0) > max_turns:
            return False
    except (TypeError, ValueError):
        return False
    return bool(first_present(episode, "trajectory", "traj", "traj_text", "trajectory_text", "history"))


def _mean(values: Sequence[float | int], *, ndigits: int = 4) -> float:
    if not values:
        return 0.0
    return round(float(statistics.fmean(values)), ndigits)


def write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def write_jsonl(path: Path, records: Iterable[Mapping[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, sort_keys=True) + "\n")


def write_text(path: Path, text: str) -> None:
    path.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
