#!/usr/bin/env python3
"""Diagnostic-only retrieval/component ablations for CausalMem iter2."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict, deque
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import re
from pathlib import Path
import statistics
import sys
import time
from typing import Any, Callable, Dict, Iterable, List, Mapping, Sequence, Set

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
    _candidate_edges_for_direction,
    _edge_candidate_sort_key,
    _edge_key,
    _nodes_for_question_turns,
    _query_intent,
    _rank_node_scores,
    _requested_turn_numbers,
    format_context,
    retrieve_details,
)
from causalmem.schemas import CONFIDENCE_ORDER, GRAPH_RETRIEVAL_RELATIONS, CausalEdge, CausalMemory, MemoryNode


@dataclass(frozen=True)
class Variant:
    name: str
    production_fix: str


VARIANTS: tuple[Variant, ...] = (
    Variant(
        "current_query_aware",
        "Keep src/causalmem/retriever.py retrieve_details as-is: query-aware verified graph expansion with max_edges=8.",
    ),
    Variant(
        "legacy_ancestor_only",
        "In _query_intent/_collect_graph_edge_candidates, force ancestor-only traversal and remove query-direction descendant/both expansion.",
    ),
    Variant(
        "max_edges_0",
        "Set retrieve_details/retrieve_context default max_edges to 0 or gate graph expansion off for the answer path.",
    ),
    Variant(
        "depth1_per_anchor_cap1",
        "Add traversal depth=1 and per-anchor edge cap=1 to _collect_graph_edge_candidates before global edge sorting.",
    ),
    Variant(
        "no_updates_continues_edges",
        "Exclude relation in {'updates', 'continues'} from GRAPH_RETRIEVAL_RELATIONS during retrieval expansion.",
    ),
    Variant(
        "no_zero_score_anchor_expansion",
        "Seed graph traversal only from selected nodes with positive lexical/semantic score; do not expand from zero-score fallback anchors.",
    ),
    Variant(
        "improved_explicit_turn_window",
        "Replace _requested_turn_numbers with a parser for unicode ranges/lists and prioritize event nodes in a +/-1 turn window.",
    ),
    Variant(
        "requested_first_no_state_summary",
        "Change format_context to order requested-turn evidence first and omit the State summary excerpt from answer context.",
    ),
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=ROOT / "data/test/open_end_qa_set.jsonl")
    parser.add_argument("--output-root", type=Path, default=ROOT / "results/iter2_retrieval_fix_agent")
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--limit", type=int, default=24)
    parser.add_argument("--max-total-tokens", type=int, default=10000)
    parser.add_argument("--max-turns", type=int, default=120)
    parser.add_argument("--questions-per-episode", type=int, default=3)
    parser.add_argument("--top-k-events", type=int, default=5)
    parser.add_argument("--max-edges", type=int, default=8)
    parser.add_argument("--max-context-chars", type=int, default=None)
    parser.add_argument("--compression-workers", type=int, default=3)
    parser.add_argument("--llm-model", default=DEFAULT_OPENAI_MODEL)
    parser.add_argument("--cache-path", type=Path, default=ROOT / ".cache/causalmem/openai_cache.jsonl")
    parser.add_argument("--balanced-per-space", type=int, default=2)
    parser.add_argument("--balanced-run-limit", type=int, default=12)
    parser.add_argument("--skip-balanced", action="store_true")
    args = parser.parse_args()

    run_id = args.run_id or f"retrieval_component_ablation_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
    output_dir = args.output_root / run_id
    output_dir.mkdir(parents=True, exist_ok=False)

    selected = select_questions(
        args.input,
        max_total_tokens=args.max_total_tokens,
        max_turns=args.max_turns,
        questions_per_episode=args.questions_per_episode,
        limit=args.limit,
    )
    balanced_selected = [] if args.skip_balanced else select_balanced_questions(
        args.input,
        max_total_tokens=args.max_total_tokens,
        max_turns=args.max_turns,
        per_space=args.balanced_per_space,
        run_limit=args.balanced_run_limit,
    )
    dataset_summary, balanced_plan = analyze_dataset(args.input, args.balanced_per_space)

    config = {
        "run_id": run_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "input": str(args.input),
        "limit": args.limit,
        "max_total_tokens": args.max_total_tokens,
        "max_turns": args.max_turns,
        "questions_per_episode": args.questions_per_episode,
        "top_k_events": args.top_k_events,
        "max_edges": args.max_edges,
        "max_context_chars": args.max_context_chars,
        "compression_workers": args.compression_workers,
        "llm_model": args.llm_model,
        "variants": [variant.name for variant in VARIANTS],
        "note": "Diagnostic-only script. Does not modify src/causalmem/retriever.py; all ablations are wrappers or local expansion functions.",
        "production_fix_map": {variant.name: variant.production_fix for variant in VARIANTS},
    }
    write_json(output_dir / "run_config.json", config)
    write_json(output_dir / "dataset_space_summary.json", dataset_summary)
    write_json(output_dir / "balanced_sample_plan.json", balanced_plan)

    client = CachedOpenAIClient(model=args.llm_model, cache_path=args.cache_path)
    method = CausalMemMethod(
        use_llm=True,
        llm_client=client,
        embedding_engine=None,
        compression_workers=args.compression_workers,
        model=args.llm_model,
    )

    memory_cache: Dict[int, CausalMemory] = {}
    started = time.time()
    records = run_sample(
        "main_old_filter",
        selected,
        method=method,
        memory_cache=memory_cache,
        top_k_events=args.top_k_events,
        max_edges=args.max_edges,
        max_context_chars=args.max_context_chars,
    )
    write_jsonl(output_dir / "records.jsonl", records)

    balanced_records: List[Dict[str, Any]] = []
    if balanced_selected:
        balanced_records = run_sample(
            "balanced_old_filter",
            balanced_selected,
            method=method,
            memory_cache=memory_cache,
            top_k_events=args.top_k_events,
            max_edges=args.max_edges,
            max_context_chars=args.max_context_chars,
        )
        write_jsonl(output_dir / "balanced_records.jsonl", balanced_records)

    summary = {
        "examples": len(records),
        "balanced_examples": len(balanced_records),
        "elapsed_seconds": round(time.time() - started, 3),
        "conditions": summarize(records),
        "balanced_conditions": summarize(balanced_records),
        "vs_current": compare_to_baseline(records, "current_query_aware"),
        "balanced_vs_current": compare_to_baseline(balanced_records, "current_query_aware"),
        "helps_hurts": helps_hurts(records, "current_query_aware"),
        "balanced_helps_hurts": helps_hurts(balanced_records, "current_query_aware"),
        "top2_for_answer_generation": choose_top2(summarize(records), compare_to_baseline(records, "current_query_aware")),
        "production_fix_map": {variant.name: variant.production_fix for variant in VARIANTS},
        "dataset": dataset_summary,
        "balanced_sample_plan": balanced_plan,
    }
    write_json(output_dir / "summary.json", summary)
    write_text(output_dir / "summary.md", summary_markdown(summary, output_dir))
    print(f"Wrote diagnostics to {output_dir}")
    print(json.dumps(summary["conditions"], indent=2, sort_keys=True))


def run_sample(
    sample_name: str,
    selected: Sequence[Mapping[str, Any]],
    *,
    method: CausalMemMethod,
    memory_cache: Dict[int, CausalMemory],
    top_k_events: int,
    max_edges: int,
    max_context_chars: int | None,
) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    for idx, row in enumerate(selected, start=1):
        episode_index = int(row["episode_index"])
        if episode_index not in memory_cache:
            print(f"[{sample_name}] constructing memory episode={episode_index}", flush=True)
            memory_cache[episode_index] = method.memory_construction(
                format_trajectory(row["trajectory"]),
                task=str(row.get("task") or ""),
            )
        memory = memory_cache[episode_index]
        question = str(row.get("question") or "")
        reference_answer = row.get("reference_answer")
        print(f"  [{sample_name} {idx}/{len(selected)}] episode={episode_index} qa={row.get('qa_index')}", flush=True)

        condition_details: Dict[str, Dict[str, Any]] = {}
        for variant in VARIANTS:
            started = time.perf_counter()
            retrieved = retrieve_variant(
                memory,
                question,
                variant.name,
                top_k_events=top_k_events,
                max_edges=max_edges,
                max_context_chars=max_context_chars,
            )
            retrieval_ms = round((time.perf_counter() - started) * 1000, 3)
            context = str(retrieved["context"])
            turn_metrics = turn_coverage_metrics(memory, retrieved, question, reference_answer)
            condition_details[variant.name] = {
                "context": context,
                "context_length": len(context),
                "context_reference_metrics": reference_metrics(context, reference_answer),
                "requested_turn_coverage": turn_metrics["requested_turn_coverage"],
                "reference_turn_coverage": turn_metrics["reference_turn_coverage"],
                "reference_turn_source": turn_metrics["reference_turn_source"],
                "event_ids": [item.get("id") for item in retrieved.get("events", [])],
                "event_turns": turn_metrics["retrieved_turns"],
                "node_ids": [item.get("id") for item in retrieved.get("nodes", [])],
                "edge_count": len(retrieved.get("edges", [])),
                "filtered_edge_count": len(retrieved.get("filtered_edges", [])),
                "retrieval_ms": retrieval_ms,
                "context_truncated": bool(retrieved.get("context_truncated")),
                "retrieval": stripped_retrieval(retrieved),
            }
        records.append(
            {
                "sample": sample_name,
                "index": idx - 1,
                "episode_index": episode_index,
                "episode_id": row.get("episode_id"),
                "qa_index": row.get("qa_index"),
                "question_uuid": row.get("question_uuid"),
                "question_type": row.get("question_type"),
                "space": row.get("space"),
                "task_type": row.get("task_type"),
                "question": question,
                "reference_answer": reference_answer,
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


def retrieve_variant(
    memory: CausalMemory,
    question: str,
    variant: str,
    *,
    top_k_events: int,
    max_edges: int,
    max_context_chars: int | None,
) -> Dict[str, Any]:
    if variant == "current_query_aware":
        return retrieve_details(
            memory,
            question,
            mode="verified_graph",
            top_k=top_k_events,
            include_medium=True,
            max_edges=max_edges,
            max_context_chars=max_context_chars,
        )
    if variant == "max_edges_0":
        return retrieve_details(
            memory,
            question,
            mode="verified_graph",
            top_k=top_k_events,
            include_medium=True,
            max_edges=0,
            max_context_chars=max_context_chars,
        )

    kwargs: Dict[str, Any] = {}
    if variant == "legacy_ancestor_only":
        kwargs["expansion"] = "legacy_ancestor"
    elif variant == "depth1_per_anchor_cap1":
        kwargs["max_depth"] = 1
        kwargs["per_anchor_cap"] = 1
    elif variant == "no_updates_continues_edges":
        kwargs["exclude_relations"] = {"updates", "continues"}
    elif variant == "no_zero_score_anchor_expansion":
        kwargs["positive_anchor_only"] = True
    elif variant == "improved_explicit_turn_window":
        kwargs["requested_turns_fn"] = improved_requested_turn_numbers
        kwargs["explicit_events_only"] = True
        kwargs["explicit_window"] = 1
    elif variant == "requested_first_no_state_summary":
        kwargs["requested_first"] = True
        kwargs["omit_state_summary"] = True
    else:
        raise ValueError(f"Unknown variant: {variant}")

    return retrieve_custom(
        memory,
        question,
        label=variant,
        top_k=top_k_events,
        max_edges=max_edges,
        max_context_chars=max_context_chars,
        **kwargs,
    )


def retrieve_custom(
    memory: CausalMemory,
    question: str,
    *,
    label: str,
    top_k: int,
    max_edges: int,
    max_context_chars: int | None,
    expansion: str = "query_aware",
    requested_turns_fn: Callable[[str], Set[int]] = _requested_turn_numbers,
    explicit_events_only: bool = False,
    explicit_window: int = 0,
    max_depth: int | None = None,
    per_anchor_cap: int | None = None,
    exclude_relations: Set[str] | None = None,
    positive_anchor_only: bool = False,
    requested_first: bool = False,
    omit_state_summary: bool = False,
) -> Dict[str, Any]:
    index = RetrievalIndex(memory)
    intent = _query_intent(question)
    ranked_node_scores = _rank_node_scores(question, memory.nodes, index=index, intent=intent)
    explicit_nodes = explicit_nodes_for_turns(
        question,
        memory.nodes,
        requested_turns_fn=requested_turns_fn,
        events_only=explicit_events_only,
        window=explicit_window,
    )
    selected_nodes = merge_node_lists(
        explicit_nodes,
        [node for _, node in ranked_node_scores],
        limit=max(top_k, len(explicit_nodes)),
    )
    selected_ids = {node.id for node in selected_nodes}
    lexical_scores = {node.id: score for score, node in ranked_node_scores}

    if expansion == "legacy_ancestor":
        selected_edges, filtered_edges = expand_edges(
            memory,
            question,
            selected_ids,
            lexical_scores=lexical_scores,
            max_edges=max_edges,
            direction_override="ancestor",
            use_empty_intent=True,
        )
    else:
        selected_edges, filtered_edges = expand_edges(
            memory,
            question,
            selected_ids,
            lexical_scores=lexical_scores,
            max_edges=max_edges,
            max_depth=max_depth,
            per_anchor_cap=per_anchor_cap,
            exclude_relations=exclude_relations or set(),
            positive_anchor_only=positive_anchor_only,
        )

    for edge in selected_edges:
        selected_ids.add(edge.source)
        selected_ids.add(edge.target)

    selected_event_ids = {
        node_id for node_id in selected_ids
        if index.node_map.get(node_id) and index.node_map[node_id].node_type == "event"
    }
    for node_id in selected_ids:
        node = index.node_map.get(node_id)
        if node is not None:
            selected_event_ids.update(node.source_event_ids)

    ordered_events = [event for event in memory.events if event.id in selected_event_ids]
    ordered_nodes = [node for node in memory.nodes if node.id in selected_ids and node.node_type != "event"]
    if requested_first or omit_state_summary:
        requested = requested_turns_fn(question)
        context = format_context_local(
            memory,
            ordered_events,
            ordered_nodes,
            selected_edges,
            label,
            requested_turns=requested,
            requested_first=requested_first,
            omit_state_summary=omit_state_summary,
            max_context_chars=max_context_chars,
        )
    else:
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
        "context_length": len(context),
        "events": [event.to_dict() for event in ordered_events],
        "nodes": [node.to_dict() for node in ordered_nodes],
        "edges": [edge.to_dict() for edge in selected_edges],
        "filtered_edges": [edge.to_dict() for edge in filtered_edges],
        "context_budget": max_context_chars,
        "context_truncated": "[context truncated" in context,
    }


def expand_edges(
    memory: CausalMemory,
    question: str,
    selected_ids: Set[str],
    *,
    lexical_scores: Mapping[str, float],
    max_edges: int,
    direction_override: str | None = None,
    use_empty_intent: bool = False,
    max_depth: int | None = None,
    per_anchor_cap: int | None = None,
    exclude_relations: Set[str] | None = None,
    positive_anchor_only: bool = False,
) -> tuple[List[CausalEdge], List[CausalEdge]]:
    if max_edges <= 0:
        return [], []
    index = RetrievalIndex(memory)
    node_ids = set(index.node_map)
    min_value = CONFIDENCE_ORDER["medium"]
    intent = _query_intent("") if use_empty_intent else _query_intent(question)
    direction = direction_override or intent.direction
    excluded = exclude_relations or set()
    start_ids = set(selected_ids)
    if positive_anchor_only:
        start_ids = {node_id for node_id in selected_ids if lexical_scores.get(node_id, 0.0) > 0}

    frontier = deque(start_ids)
    distances = {node_id: 0 for node_id in start_ids}
    seen_edges: Set[tuple[str, str, str, str]] = set()
    filtered_keys: Set[tuple[str, str, str, str]] = set()
    candidates: List[_EdgeCandidate] = []
    filtered: List[CausalEdge] = []

    while frontier:
        anchor_id = frontier.popleft()
        target_distance = distances[anchor_id]
        if max_depth is not None and target_distance >= max_depth:
            continue
        anchor_candidates: List[_EdgeCandidate] = []
        for edge, next_id, edge_direction in _candidate_edges_for_direction(index, anchor_id, direction):
            edge_key = _edge_key(edge)
            if edge_key in seen_edges:
                continue
            seen_edges.add(edge_key)

            graph_relevant = edge.relation in GRAPH_RETRIEVAL_RELATIONS and edge.source in node_ids and edge.target in node_ids
            allowed = (
                graph_relevant
                and edge.relation not in excluded
                and CONFIDENCE_ORDER.get(edge.confidence, 0) >= min_value
            )
            if not allowed:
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
            anchor_candidates.append(
                _EdgeCandidate(
                    edge=edge,
                    distance=next_distance,
                    proximity=proximity,
                    lexical_anchor_score=lexical_scores.get(anchor_id, 0.0),
                    direction=edge_direction,
                )
            )
            can_continue = max_depth is None or next_distance < max_depth
            if (
                can_continue
                and next_id in node_ids
                and (not positive_anchor_only or lexical_scores.get(next_id, 0.0) > 0)
                and (next_id not in distances or next_distance < distances[next_id])
            ):
                distances[next_id] = next_distance
                frontier.append(next_id)

        anchor_candidates.sort(key=lambda candidate: _edge_candidate_sort_key(candidate, intent), reverse=True)
        if per_anchor_cap is not None:
            anchor_candidates = anchor_candidates[:per_anchor_cap]
        candidates.extend(anchor_candidates)

    candidates.sort(key=lambda candidate: _edge_candidate_sort_key(candidate, intent), reverse=True)
    return [candidate.edge for candidate in candidates[:max_edges]], filtered


def explicit_nodes_for_turns(
    question: str,
    nodes: Sequence[MemoryNode],
    *,
    requested_turns_fn: Callable[[str], Set[int]],
    events_only: bool,
    window: int,
) -> List[MemoryNode]:
    requested = requested_turns_fn(question)
    if not requested:
        return []
    expanded = set(requested)
    for turn in requested:
        expanded.update(range(max(0, turn - window), turn + window + 1))
    if events_only:
        return [node for node in nodes if node.node_type == "event" and node.turn_start in expanded]
    return [node for node in nodes if any(turn in expanded for turn in range(node.turn_start, node.turn_end + 1))]


def merge_node_lists(priority: Sequence[MemoryNode], ranked: Sequence[MemoryNode], limit: int) -> List[MemoryNode]:
    merged: List[MemoryNode] = []
    seen: Set[str] = set()
    for node in list(priority) + list(ranked):
        if node.id in seen:
            continue
        merged.append(node)
        seen.add(node.id)
        if len(merged) >= limit:
            break
    return merged


def improved_requested_turn_numbers(question: str) -> Set[int]:
    text = question.replace("\u2013", "-").replace("\u2014", "-").replace("\u2212", "-")
    requested: Set[int] = set(_requested_turn_numbers(text))

    for start, end in re.findall(
        r"\b(?:step|turn)s?\s+(\d+)\s*[-]\s*(\d+)\b",
        text,
        flags=re.IGNORECASE,
    ):
        low, high = sorted((int(start), int(end)))
        requested.update(range(low, high + 1))

    for prefix, body in re.findall(
        r"\b((?:step|turn)s?)\s+((?:\d+\s*(?:,|and|&)?\s*){2,})",
        text,
        flags=re.IGNORECASE,
    ):
        del prefix
        for value in re.findall(r"\d+", body):
            requested.add(int(value))

    for start, end in re.findall(
        r"\b(?:from|between)\s+(?:step|turn)?\s*(\d+)\s*(?:to|through|and|-)\s*(?:step|turn)?\s*(\d+)\b",
        text,
        flags=re.IGNORECASE,
    ):
        low, high = sorted((int(start), int(end)))
        requested.update(range(low, high + 1))

    return requested


def format_context_local(
    memory: CausalMemory,
    events: Sequence[Any],
    nodes: Sequence[MemoryNode],
    edges: Sequence[CausalEdge],
    mode: str,
    *,
    requested_turns: Set[int],
    requested_first: bool,
    omit_state_summary: bool,
    max_context_chars: int | None,
) -> str:
    ordered_events = list(events)
    if requested_first and requested_turns:
        requested_events = [event for event in ordered_events if event_turn_number(event) in requested_turns]
        other_events = [event for event in ordered_events if event_turn_number(event) not in requested_turns]
        ordered_events = requested_events + other_events

    ordered_nodes = list(nodes)
    if requested_first and requested_turns:
        requested_nodes = [node for node in ordered_nodes if any(turn in requested_turns for turn in range(node.turn_start, node.turn_end + 1))]
        other_nodes = [node for node in ordered_nodes if node not in requested_nodes]
        ordered_nodes = requested_nodes + other_nodes

    lines = [f"Retrieval mode: {mode}", "", "Retrieved events:"]
    seen_texts: Set[str] = set()
    for event in ordered_events:
        lines.append(f"[{event.id}] turn={event_turn_number(event)}: {event.text}")
        seen_texts.add(normalize_text(event.text))

    if ordered_nodes:
        lines.extend(["", "Retrieved memory nodes:"])
        for node in ordered_nodes:
            turn_label = str(node.turn_start) if node.turn_start == node.turn_end else f"{node.turn_start}-{node.turn_end}"
            lines.append(f"[{node.id}] type={node.node_type} turn={turn_label}: {node.text}")
            seen_texts.add(normalize_text(node.text))

    if edges:
        lines.extend(["", "Retrieved edges:"])
        for edge in edges:
            lines.append(
                f"[{edge.source} -> {edge.target}] relation={edge.relation} "
                f"confidence={edge.confidence} score={edge.score}"
            )
            evidence_key = normalize_text(edge.evidence)
            if edge.evidence and evidence_key not in seen_texts:
                lines.append(f"Evidence: {edge.evidence}")
                seen_texts.add(evidence_key)

    if not omit_state_summary:
        summary = memory.state_summary.strip()
        if summary:
            lines.extend(["", "State summary excerpt:", summary[:1200].rstrip() + ("\n[truncated]" if len(summary) > 1200 else "")])
    return trim_context("\n".join(lines).strip(), max_context_chars)


def turn_coverage_metrics(
    memory: CausalMemory,
    retrieved: Mapping[str, Any],
    question: str,
    reference_answer: Any,
) -> Dict[str, Any]:
    del memory
    retrieved_turns = set()
    for event in retrieved.get("events", []):
        metadata = event.get("metadata", {}) if isinstance(event, Mapping) else {}
        turn_number = metadata.get("turn_number")
        retrieved_turns.add(int(turn_number if isinstance(turn_number, int) else event.get("turn_index", 0)))
    for node in retrieved.get("nodes", []):
        start = int(node.get("turn_start", 0))
        end = int(node.get("turn_end", start))
        retrieved_turns.update(range(start, end + 1))

    requested_turns = improved_requested_turn_numbers(question)
    reference_text = "" if reference_answer is None else str(reference_answer)
    reference_turns = improved_requested_turn_numbers(reference_text)
    source = "reference_answer"
    if not reference_turns:
        reference_turns = set(requested_turns)
        source = "question_fallback" if reference_turns else "not_computable"
    return {
        "retrieved_turns": sorted(retrieved_turns),
        "requested_turn_coverage": coverage_fraction(requested_turns, retrieved_turns),
        "reference_turn_coverage": coverage_fraction(reference_turns, retrieved_turns),
        "reference_turn_source": source,
    }


def coverage_fraction(expected: Set[int], observed: Set[int]) -> float | None:
    if not expected:
        return None
    return round(len(expected & observed) / len(expected), 4)


def stripped_retrieval(retrieved: Mapping[str, Any]) -> Dict[str, Any]:
    return {
        "mode": retrieved.get("mode"),
        "context_length": len(str(retrieved.get("context", ""))),
        "context_truncated": bool(retrieved.get("context_truncated")),
        "events": retrieved.get("events", []),
        "nodes": retrieved.get("nodes", []),
        "edges": retrieved.get("edges", []),
        "filtered_edges": retrieved.get("filtered_edges", []),
    }


def summarize(records: Sequence[Mapping[str, Any]]) -> Dict[str, Dict[str, Any]]:
    buckets: Dict[str, Dict[str, Any]] = {}
    for record in records:
        for condition, detail in record.get("conditions", {}).items():
            bucket = buckets.setdefault(condition, new_bucket())
            metrics = detail["context_reference_metrics"]
            bucket["examples"] += 1
            bucket["context_f1"].append(float(metrics.get("f1", 0.0)))
            bucket["context_recall"].append(float(metrics.get("recall", 0.0)))
            bucket["context_length"].append(int(detail.get("context_length", 0)))
            bucket["edge_count"].append(int(detail.get("edge_count", 0)))
            bucket["filtered_edge_count"].append(int(detail.get("filtered_edge_count", 0)))
            bucket["retrieval_ms"].append(float(detail.get("retrieval_ms", 0.0)))
            bucket["context_truncated"] += 1 if detail.get("context_truncated") else 0
            requested_cov = detail.get("requested_turn_coverage")
            reference_cov = detail.get("reference_turn_coverage")
            if requested_cov is not None:
                bucket["requested_turn_coverage"].append(float(requested_cov))
            if reference_cov is not None:
                bucket["reference_turn_coverage"].append(float(reference_cov))
                bucket["reference_turn_coverage_n"] += 1
            bucket["reference_turn_sources"][detail.get("reference_turn_source", "unknown")] += 1

    return {
        condition: {
            "examples": bucket["examples"],
            "avg_context_f1": mean(bucket["context_f1"]),
            "avg_context_recall": mean(bucket["context_recall"]),
            "avg_requested_turn_coverage": mean(bucket["requested_turn_coverage"]),
            "avg_reference_turn_coverage": mean(bucket["reference_turn_coverage"]),
            "reference_turn_coverage_n": bucket["reference_turn_coverage_n"],
            "reference_turn_sources": dict(bucket["reference_turn_sources"]),
            "avg_context_length": mean(bucket["context_length"], ndigits=1),
            "avg_edge_count": mean(bucket["edge_count"], ndigits=2),
            "avg_filtered_edge_count": mean(bucket["filtered_edge_count"], ndigits=2),
            "avg_retrieval_ms": mean(bucket["retrieval_ms"], ndigits=3),
            "context_truncated": bucket["context_truncated"],
        }
        for condition, bucket in sorted(buckets.items())
    }


def new_bucket() -> Dict[str, Any]:
    return {
        "examples": 0,
        "context_f1": [],
        "context_recall": [],
        "requested_turn_coverage": [],
        "reference_turn_coverage": [],
        "reference_turn_coverage_n": 0,
        "reference_turn_sources": Counter(),
        "context_length": [],
        "edge_count": [],
        "filtered_edge_count": [],
        "retrieval_ms": [],
        "context_truncated": 0,
    }


def compare_to_baseline(records: Sequence[Mapping[str, Any]], baseline: str) -> Dict[str, Dict[str, Any]]:
    totals: Dict[str, Dict[str, Any]] = {}
    for record in records:
        base_detail = record.get("conditions", {}).get(baseline)
        if not base_detail:
            continue
        base_f1 = float(base_detail["context_reference_metrics"].get("f1", 0.0))
        base_recall = float(base_detail["context_reference_metrics"].get("recall", 0.0))
        for condition, detail in record.get("conditions", {}).items():
            if condition == baseline:
                continue
            bucket = totals.setdefault(condition, {"better": 0, "tie": 0, "worse": 0, "delta_f1": [], "delta_recall": []})
            f1 = float(detail["context_reference_metrics"].get("f1", 0.0))
            recall = float(detail["context_reference_metrics"].get("recall", 0.0))
            delta = f1 - base_f1
            if delta > 0.0001:
                bucket["better"] += 1
            elif delta < -0.0001:
                bucket["worse"] += 1
            else:
                bucket["tie"] += 1
            bucket["delta_f1"].append(delta)
            bucket["delta_recall"].append(recall - base_recall)

    return {
        condition: {
            "better": bucket["better"],
            "tie": bucket["tie"],
            "worse": bucket["worse"],
            "avg_delta_f1": mean(bucket["delta_f1"]),
            "avg_delta_recall": mean(bucket["delta_recall"]),
        }
        for condition, bucket in sorted(totals.items())
    }


def helps_hurts(records: Sequence[Mapping[str, Any]], baseline: str, limit: int = 5) -> Dict[str, Dict[str, List[Dict[str, Any]]]]:
    result: Dict[str, Dict[str, List[Dict[str, Any]]]] = {}
    for variant in [item.name for item in VARIANTS if item.name != baseline]:
        deltas: List[Dict[str, Any]] = []
        for record in records:
            base = record["conditions"][baseline]
            detail = record["conditions"][variant]
            delta_f1 = float(detail["context_reference_metrics"].get("f1", 0.0)) - float(base["context_reference_metrics"].get("f1", 0.0))
            delta_recall = float(detail["context_reference_metrics"].get("recall", 0.0)) - float(base["context_reference_metrics"].get("recall", 0.0))
            deltas.append(
                {
                    "episode_index": record.get("episode_index"),
                    "qa_index": record.get("qa_index"),
                    "question_uuid": record.get("question_uuid"),
                    "space": record.get("space"),
                    "task_type": record.get("task_type"),
                    "question": record.get("question"),
                    "delta_f1": round(delta_f1, 4),
                    "delta_recall": round(delta_recall, 4),
                    "variant_f1": detail["context_reference_metrics"].get("f1", 0.0),
                    "baseline_f1": base["context_reference_metrics"].get("f1", 0.0),
                    "variant_edges": detail.get("edge_count", 0),
                    "baseline_edges": base.get("edge_count", 0),
                    "variant_chars": detail.get("context_length", 0),
                    "baseline_chars": base.get("context_length", 0),
                }
            )
        result[variant] = {
            "helps": sorted([item for item in deltas if item["delta_f1"] > 0], key=lambda item: item["delta_f1"], reverse=True)[:limit],
            "hurts": sorted([item for item in deltas if item["delta_f1"] < 0], key=lambda item: item["delta_f1"])[:limit],
        }
    return result


def choose_top2(summary: Mapping[str, Mapping[str, Any]], comparisons: Mapping[str, Mapping[str, Any]]) -> List[Dict[str, Any]]:
    candidates = []
    for variant in VARIANTS:
        if variant.name in {"current_query_aware", "legacy_ancestor_only"}:
            continue
        metrics = summary.get(variant.name, {})
        comparison = comparisons.get(variant.name, {})
        candidates.append(
            {
                "variant": variant.name,
                "avg_context_f1": metrics.get("avg_context_f1", 0.0),
                "avg_context_recall": metrics.get("avg_context_recall", 0.0),
                "avg_reference_turn_coverage": metrics.get("avg_reference_turn_coverage", 0.0),
                "avg_context_length": metrics.get("avg_context_length", 0.0),
                "better": comparison.get("better", 0),
                "worse": comparison.get("worse", 0),
                "avg_delta_f1": comparison.get("avg_delta_f1", 0.0),
                "production_fix": variant.production_fix,
            }
        )
    candidates.sort(
        key=lambda item: (
            float(item["avg_context_f1"]),
            float(item["avg_context_recall"]),
            int(item["better"]) - int(item["worse"]),
            -float(item["avg_context_length"]),
        ),
        reverse=True,
    )
    return candidates[:2]


def analyze_dataset(path: Path, per_space: int) -> tuple[Dict[str, Any], Dict[str, Any]]:
    spaces: Counter[str] = Counter()
    question_count = 0
    eligible_by_space: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for episode_index, episode in enumerate(read_jsonl(path)):
        space = space_label(episode)
        spaces[space] += 1
        eligible = passes_old_filters(episode, max_total_tokens=10000, max_turns=120)
        for qa_index, qa in enumerate(iter_questions(episode, None, None)):
            question_count += 1
            if eligible:
                eligible_by_space[space].append(
                    {
                        "episode_index": episode_index,
                        "episode_id": episode.get("episode_id", episode_index),
                        "qa_index": qa_index,
                        "question_type": qa.get("type"),
                        "task_type": episode.get("task_type"),
                        "question_uuid": qa.get("question_uuid"),
                        "question": qa.get("question"),
                    }
                )
    summary = {
        "episodes": sum(spaces.values()),
        "questions": question_count,
        "spaces": dict(sorted(spaces.items())),
        "old_filter_eligible_questions_by_space": {space: len(items) for space, items in sorted(eligible_by_space.items())},
    }
    plan = {"per_space": per_space, "selected": {space: items[:per_space] for space, items in sorted(eligible_by_space.items())}}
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
        if not passes_old_filters(episode, max_total_tokens=max_total_tokens, max_turns=max_turns):
            continue
        for qa_index, qa in enumerate(iter_questions(episode, questions_per_episode, None)):
            selected.append(selection_row(episode, episode_index, qa, qa_index))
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
        if not passes_old_filters(episode, max_total_tokens=max_total_tokens, max_turns=max_turns):
            continue
        space = space_label(episode)
        if len(selected_by_space[space]) >= per_space:
            continue
        for qa_index, qa in enumerate(iter_questions(episode, None, None)):
            selected_by_space[space].append(selection_row(episode, episode_index, qa, qa_index))
            if len(selected_by_space[space]) >= per_space:
                break
    selected: List[Dict[str, Any]] = []
    for space in sorted(selected_by_space):
        selected.extend(selected_by_space[space])
    return selected[:run_limit]


def selection_row(episode: Mapping[str, Any], episode_index: int, qa: Mapping[str, Any], qa_index: int) -> Dict[str, Any]:
    return {
        "episode_index": episode_index,
        "episode_id": episode.get("episode_id", episode_index),
        "qa_index": qa_index,
        "question_uuid": qa.get("question_uuid"),
        "question_type": qa.get("type"),
        "space": space_label(episode),
        "task_type": episode.get("task_type"),
        "task": episode.get("task"),
        "trajectory": first_present(episode, "trajectory", "traj", "traj_text", "trajectory_text", "history"),
        "question": str(qa.get("question", "")).strip(),
        "reference_answer": first_present(qa, "answer", "reference_answer", "gold_answer"),
    }


def passes_old_filters(episode: Mapping[str, Any], *, max_total_tokens: int, max_turns: int) -> bool:
    try:
        if int(episode.get("total_tokens", 0) or 0) > max_total_tokens:
            return False
        if int(episode.get("num_turns", 0) or 0) > max_turns:
            return False
    except (TypeError, ValueError):
        return False
    return bool(first_present(episode, "trajectory", "traj", "traj_text", "trajectory_text", "history"))


def space_label(episode: Mapping[str, Any]) -> str:
    return str(episode.get("domain") or episode.get("space_id") or episode.get("benchmark_category") or "unknown")


def event_turn_number(event: Any) -> int:
    metadata = getattr(event, "metadata", {}) or {}
    turn_number = metadata.get("turn_number")
    return int(turn_number if isinstance(turn_number, int) else getattr(event, "turn_index", 0))


def normalize_text(text: str) -> str:
    return " ".join(str(text).split()).lower()


def trim_context(context: str, max_context_chars: int | None) -> str:
    if max_context_chars is None or max_context_chars <= 0 or len(context) <= max_context_chars:
        return context
    marker = "\n[context truncated to fit retrieval budget]"
    budget = max(max_context_chars - len(marker), 0)
    return context[:budget].rstrip() + marker


def mean(values: Sequence[float | int], *, ndigits: int = 4) -> float:
    if not values:
        return 0.0
    return round(float(statistics.fmean(values)), ndigits)


def summary_markdown(summary: Mapping[str, Any], output_dir: Path) -> str:
    lines = [
        "# Iter2 Retrieval Fix Agent Diagnostics",
        "",
        f"- Output directory: `{output_dir}`",
        f"- Main old-filter examples: {summary.get('examples', 0)}",
        f"- Balanced examples: {summary.get('balanced_examples', 0)}",
        f"- Elapsed seconds: {summary.get('elapsed_seconds', 0)}",
        "",
        "## Main Matched Sample",
        "",
        "| Variant | F1 | Recall | Ref-turn cov | Chars | Edges | ms | vs current |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    comparisons = summary.get("vs_current", {})
    for condition, values in summary.get("conditions", {}).items():
        comp = comparisons.get(condition, {})
        vs = "" if not comp else f"+{comp.get('better', 0)}/={comp.get('tie', 0)}/-{comp.get('worse', 0)} df1={comp.get('avg_delta_f1', 0):.4f}"
        lines.append(
            f"| {condition} | {values.get('avg_context_f1', 0):.4f} | {values.get('avg_context_recall', 0):.4f} | "
            f"{values.get('avg_reference_turn_coverage', 0):.4f} | {values.get('avg_context_length', 0):.1f} | "
            f"{values.get('avg_edge_count', 0):.2f} | {values.get('avg_retrieval_ms', 0):.3f} | {vs} |"
        )
    lines.extend(["", "## Balanced Sample", "", "| Variant | F1 | Recall | Ref-turn cov | Chars | Edges | ms |", "|---|---:|---:|---:|---:|---:|---:|"])
    for condition, values in summary.get("balanced_conditions", {}).items():
        lines.append(
            f"| {condition} | {values.get('avg_context_f1', 0):.4f} | {values.get('avg_context_recall', 0):.4f} | "
            f"{values.get('avg_reference_turn_coverage', 0):.4f} | {values.get('avg_context_length', 0):.1f} | "
            f"{values.get('avg_edge_count', 0):.2f} | {values.get('avg_retrieval_ms', 0):.3f} |"
        )
    lines.extend(["", "## Top 2 For Answer Generation", ""])
    for item in summary.get("top2_for_answer_generation", []):
        lines.append(
            f"- `{item.get('variant')}`: F1={item.get('avg_context_f1', 0):.4f}, "
            f"recall={item.get('avg_context_recall', 0):.4f}, fix={item.get('production_fix')}"
        )
    return "\n".join(lines) + "\n"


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
