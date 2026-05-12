#!/usr/bin/env python3
"""Balanced answer-generation BM25 policy experiment.

This diagnostic wrapper intentionally reuses the existing BM25 policy runner
without changing source files. It only changes sample selection and summary
aggregation.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
import statistics
import sys
import time
from typing import Any, Dict, Iterable, List, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from causalmem.amabench import first_present, format_trajectory, iter_questions, read_jsonl
from causalmem.llm_client import CachedOpenAIClient, DEFAULT_OPENAI_MODEL, LLMUnavailable, _dotenv_value
from causalmem.method import CausalMemMethod

import run_bm25_index_policy_experiment as bm25_runner


DEFAULT_SPACES = ("Game", "TEXT2SQL", "WEB")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=ROOT / "data/test/open_end_qa_set.jsonl")
    parser.add_argument("--output-root", type=Path, default=ROOT / "results/iter2_balanced_answer_agent")
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--spaces", nargs="+", default=list(DEFAULT_SPACES))
    parser.add_argument("--per-space", type=int, default=4)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--max-total-tokens", type=int, default=10000)
    parser.add_argument("--max-turns", type=int, default=120)
    parser.add_argument("--unfiltered", action="store_true")
    parser.add_argument("--top-k-index", type=int, default=5)
    parser.add_argument("--top-k-events", type=int, default=5)
    parser.add_argument("--max-edges", type=int, default=8)
    parser.add_argument("--max-context-chars", type=int, default=None)
    parser.add_argument("--compression-workers", type=int, default=3)
    parser.add_argument("--answer-workers", type=int, default=4)
    parser.add_argument("--retrieval-only", action="store_true")
    parser.add_argument("--no-llm-construction", action="store_true")
    parser.add_argument("--llm-model", default=DEFAULT_OPENAI_MODEL)
    parser.add_argument("--cache-path", type=Path, default=ROOT / ".cache/causalmem/openai_cache.jsonl")
    args = parser.parse_args()

    preflight(args)
    run_id = args.run_id or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    output_dir = args.output_root / run_id
    output_dir.mkdir(parents=True, exist_ok=False)

    selected, dataset_summary, sample_plan = select_balanced_questions(
        args.input,
        spaces=args.spaces,
        per_space=args.per_space,
        limit=args.limit,
        max_total_tokens=None if args.unfiltered else args.max_total_tokens,
        max_turns=None if args.unfiltered else args.max_turns,
    )
    if not selected:
        raise RuntimeError("No questions selected for the balanced experiment.")

    config = {
        "run_id": run_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "input": str(args.input),
        "spaces": list(args.spaces),
        "per_space": args.per_space,
        "limit": args.limit,
        "unfiltered": bool(args.unfiltered),
        "max_total_tokens": None if args.unfiltered else args.max_total_tokens,
        "max_turns": None if args.unfiltered else args.max_turns,
        "top_k_index": args.top_k_index,
        "top_k_events": args.top_k_events,
        "max_edges": args.max_edges,
        "max_context_chars": args.max_context_chars,
        "compression_workers": args.compression_workers,
        "answer_workers": args.answer_workers,
        "retrieval_only": bool(args.retrieval_only),
        "no_llm_construction": bool(args.no_llm_construction),
        "llm_model": args.llm_model,
        "conditions": list(bm25_runner.CONDITIONS),
        "note": "Balanced answer-generation run unless retrieval_only is true; no context cap unless max_context_chars is set.",
    }
    write_json(output_dir / "run_config.json", config)
    write_json(output_dir / "dataset_space_summary.json", dataset_summary)
    write_json(output_dir / "balanced_sample_plan.json", sample_plan)

    client = CachedOpenAIClient(model=args.llm_model, cache_path=args.cache_path)
    method = CausalMemMethod(
        use_llm=not args.no_llm_construction,
        llm_client=client,
        embedding_engine=None,
        compression_workers=args.compression_workers,
        model=args.llm_model,
    )

    started = time.time()
    run_function = run_retrieval_only if args.retrieval_only else run_balanced_answers
    records = run_function(
        method=method,
        llm_client=client,
        selected=selected,
        top_k_index=args.top_k_index,
        top_k_events=args.top_k_events,
        max_edges=args.max_edges,
        max_context_chars=args.max_context_chars,
        answer_workers=args.answer_workers,
        output_path=output_dir / "records.jsonl",
        started=started,
    )
    write_jsonl(output_dir / "selected_questions.jsonl", selected)

    summary = summarize(records, elapsed_seconds=time.time() - started)
    summary["sample"] = {
        "spaces": dict(Counter(str(row.get("space", "unknown")) for row in selected)),
        "question_types": dict(Counter(str(row.get("question_type", "unknown")) for row in selected)),
        "task_types": dict(Counter(str(row.get("task_type", "unknown")) for row in selected)),
    }
    summary["dataset"] = dataset_summary
    write_json(output_dir / "summary.json", summary)
    write_text(output_dir / "summary.md", summary_markdown(summary, output_dir))

    print(f"Wrote {len(records)} records to {output_dir / 'records.jsonl'}")
    print(json.dumps(summary["conditions"], indent=2, sort_keys=True))


def preflight(args: argparse.Namespace) -> None:
    if not args.input.exists():
        raise FileNotFoundError(f"Input dataset not found: {args.input}")
    if not (args.cache_path.exists() or _dotenv_value("OPENAI_API_KEY")):
        raise LLMUnavailable("OPENAI_API_KEY is not set and cache file does not exist.")


def select_balanced_questions(
    path: Path,
    *,
    spaces: Sequence[str],
    per_space: int,
    limit: int | None,
    max_total_tokens: int | None,
    max_turns: int | None,
) -> tuple[List[Dict[str, Any]], Dict[str, Any], Dict[str, Any]]:
    requested_spaces = [str(space) for space in spaces]
    requested_space_set = set(requested_spaces)
    eligible_by_space_type: Dict[str, Dict[str, List[Dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    eligible_counts: Counter[str] = Counter()
    all_counts: Counter[str] = Counter()
    task_type_counts: Counter[tuple[str, str]] = Counter()
    question_type_counts: Counter[str] = Counter()

    for episode_index, episode in enumerate(read_jsonl(path)):
        space = space_label(episode)
        all_counts[space] += 1
        task_type = str(episode.get("task_type") or "unknown")
        task_type_counts[(space, task_type)] += 1
        eligible = passes_filters(episode, max_total_tokens=max_total_tokens, max_turns=max_turns)
        if eligible:
            eligible_counts[space] += 1
        if space not in requested_space_set or not eligible:
            continue
        for qa_index, qa in enumerate(iter_questions(episode, None, None)):
            question_type = str(qa.get("type") or "unknown")
            question_type_counts[question_type] += 1
            row = selection_row(episode, episode_index, qa, qa_index)
            eligible_by_space_type[space][question_type].append(row)

    selected_by_space: Dict[str, List[Dict[str, Any]]] = {}
    for space in requested_spaces:
        selected_by_space[space] = round_robin_by_question_type(
            eligible_by_space_type.get(space, {}),
            per_space,
        )

    selected: List[Dict[str, Any]] = []
    for space in requested_spaces:
        selected.extend(selected_by_space.get(space, []))
    if limit is not None:
        selected = selected[:limit]

    dataset_summary = {
        "episodes_by_space": dict(sorted(all_counts.items())),
        "eligible_episodes_by_space": dict(sorted(eligible_counts.items())),
        "space_task_types": [
            {"space": space, "task_type": task_type, "episodes": count}
            for (space, task_type), count in sorted(task_type_counts.items())
        ],
        "question_types_seen_for_requested_spaces": dict(sorted(question_type_counts.items())),
    }
    sample_plan = {
        "selection": "deterministic round-robin by question type within each requested space",
        "requested_spaces": requested_spaces,
        "per_space": per_space,
        "selected": {
            space: [
                {
                    "episode_index": row["episode_index"],
                    "episode_id": row.get("episode_id"),
                    "qa_index": row.get("qa_index"),
                    "question_type": row.get("question_type"),
                    "task_type": row.get("task_type"),
                    "question_uuid": row.get("question_uuid"),
                    "question": row.get("question"),
                }
                for row in rows
            ]
            for space, rows in selected_by_space.items()
        },
    }
    return selected, dataset_summary, sample_plan


def round_robin_by_question_type(
    grouped: Mapping[str, Sequence[Dict[str, Any]]],
    limit: int,
) -> List[Dict[str, Any]]:
    selected: List[Dict[str, Any]] = []
    ordered_types = sorted(grouped)
    offsets = {question_type: 0 for question_type in ordered_types}
    while len(selected) < limit and ordered_types:
        made_progress = False
        for question_type in ordered_types:
            rows = grouped[question_type]
            offset = offsets[question_type]
            if offset >= len(rows):
                continue
            selected.append(dict(rows[offset]))
            offsets[question_type] = offset + 1
            made_progress = True
            if len(selected) >= limit:
                break
        if not made_progress:
            break
    return selected


def run_balanced_answers(
    *,
    method: CausalMemMethod,
    llm_client: CachedOpenAIClient,
    selected: Sequence[Mapping[str, Any]],
    top_k_index: int,
    top_k_events: int,
    max_edges: int,
    max_context_chars: int | None,
    answer_workers: int,
    output_path: Path,
    started: float,
) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    memory_cache: Dict[int, Any] = {}
    with output_path.open("w", encoding="utf-8") as out:
        for idx, row in enumerate(selected, start=1):
            episode_index = int(row["episode_index"])
            if episode_index not in memory_cache:
                print(f"[episode {episode_index}] constructing memory", flush=True)
                memory_cache[episode_index] = method.memory_construction(
                    format_trajectory(row["trajectory"]),
                    task=str(row.get("task") or ""),
                )
            memory = memory_cache[episode_index]
            print(
                f"  [q {idx}/{len(selected)}] space={row.get('space')} episode={episode_index} qa={row.get('qa_index')}",
                flush=True,
            )
            indexes = bm25_runner._build_policy_indexes(memory)
            record = bm25_runner._run_question(
                memory=memory,
                episode=row,
                episode_index=episode_index,
                qa=row,
                qa_index=int(row["qa_index"]),
                question=str(row["question"]),
                reference_answer=row.get("reference_answer"),
                indexes=indexes,
                llm_client=llm_client,
                top_k_index=top_k_index,
                top_k_events=top_k_events,
                max_edges=max_edges,
                max_context_chars=max_context_chars,
                answer_workers=answer_workers,
                elapsed_since_start=time.time() - started,
            )
            record["space"] = row.get("space")
            record["domain"] = row.get("space")
            record["task_type"] = row.get("task_type")
            record["question_type"] = row.get("question_type")
            record["sample_index"] = idx - 1
            out.write(json.dumps(record, sort_keys=True) + "\n")
            out.flush()
            records.append(record)
    return records


def run_retrieval_only(
    *,
    method: CausalMemMethod,
    llm_client: CachedOpenAIClient,
    selected: Sequence[Mapping[str, Any]],
    top_k_index: int,
    top_k_events: int,
    max_edges: int,
    max_context_chars: int | None,
    answer_workers: int,
    output_path: Path,
    started: float,
) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    memory_cache: Dict[int, Any] = {}
    with output_path.open("w", encoding="utf-8") as out:
        for idx, row in enumerate(selected, start=1):
            episode_index = int(row["episode_index"])
            if episode_index not in memory_cache:
                print(f"[episode {episode_index}] constructing memory", flush=True)
                memory_cache[episode_index] = method.memory_construction(
                    format_trajectory(row["trajectory"]),
                    task=str(row.get("task") or ""),
                )
            memory = memory_cache[episode_index]
            print(
                f"  [retrieval {idx}/{len(selected)}] space={row.get('space')} episode={episode_index} qa={row.get('qa_index')}",
                flush=True,
            )
            retrievals = build_retrieval_details(
                memory=memory,
                question=str(row["question"]),
                reference_answer=row.get("reference_answer"),
                top_k_index=top_k_index,
                top_k_events=top_k_events,
                max_edges=max_edges,
                max_context_chars=max_context_chars,
            )
            record = {
                "episode_index": episode_index,
                "episode_id": row.get("episode_id"),
                "qa_index": row.get("qa_index"),
                "question_uuid": row.get("question_uuid"),
                "question_type": row.get("question_type"),
                "space": row.get("space"),
                "domain": row.get("space"),
                "task_type": row.get("task_type"),
                "question": row.get("question"),
                "reference_answer": row.get("reference_answer"),
                "edge_counts": memory.edge_counts(),
                "memory_stats": {
                    "events": len(memory.events),
                    "nodes": len(memory.nodes),
                    "edges": len(memory.edges),
                    "chunks": len(memory.chunks),
                    "state_records": len(memory.state_records),
                },
                "conditions": retrievals,
                "sample_index": idx - 1,
                "elapsed_seconds": round(time.time() - started, 3),
            }
            out.write(json.dumps(record, sort_keys=True) + "\n")
            out.flush()
            records.append(record)
    return records


def build_retrieval_details(
    *,
    memory: Any,
    question: str,
    reference_answer: Any,
    top_k_index: int,
    top_k_events: int,
    max_edges: int,
    max_context_chars: int | None,
) -> Dict[str, Dict[str, Any]]:
    indexes = bm25_runner._build_policy_indexes(memory)
    details: Dict[str, Dict[str, Any]] = {}
    retrieval_started = time.perf_counter()
    full = bm25_runner.retrieve_details(
        memory,
        question,
        mode="verified_graph",
        top_k=top_k_events,
        include_medium=True,
        max_edges=max_edges,
        max_context_chars=max_context_chars,
    )
    full["retrieval_ms"] = round((time.perf_counter() - retrieval_started) * 1000, 3)
    details["bm25_all_nodes_verified"] = retrieval_detail(
        full,
        reference_answer=reference_answer,
        index_records=len(memory.nodes),
        index_chars=sum(len(bm25_runner._node_rank_text(node)) for node in memory.nodes),
    )
    for condition in bm25_runner.CONDITIONS:
        if condition == "bm25_all_nodes_verified":
            continue
        items = indexes[condition]
        retrieval_started = time.perf_counter()
        retrieved = bm25_runner._retrieve_from_index(
            memory,
            question,
            condition,
            items,
            top_k_index=top_k_index,
            max_edges=max_edges,
            max_context_chars=max_context_chars,
        )
        retrieved["retrieval_ms"] = round((time.perf_counter() - retrieval_started) * 1000, 3)
        details[condition] = retrieval_detail(
            retrieved,
            reference_answer=reference_answer,
            index_records=len(items),
            index_chars=sum(len(item.text) for item in items),
        )
    return details


def retrieval_detail(
    retrieval: Mapping[str, Any],
    *,
    reference_answer: Any,
    index_records: int,
    index_chars: int,
) -> Dict[str, Any]:
    context = str(retrieval.get("context", ""))
    return {
        "context": context,
        "context_length": len(context),
        "context_reference_metrics": bm25_runner.reference_metrics(context, reference_answer),
        "answer": "",
        "answer_reference_metrics": bm25_runner.reference_metrics("", reference_answer),
        "judge": {"label": "retrieval_only", "score": 0.0, "rationale": "Network blocked answer generation/judging."},
        "event_ids": [item.get("id") for item in retrieval.get("events", [])],
        "node_ids": [item.get("id") for item in retrieval.get("nodes", [])],
        "edge_count": len(retrieval.get("edges", [])),
        "filtered_edge_count": len(retrieval.get("filtered_edges", [])),
        "retrieval_ms": float(retrieval.get("retrieval_ms", 0.0)),
        "context_truncated": bool(retrieval.get("context_truncated", False)),
        "index_records": index_records,
        "index_chars": index_chars,
        "index_hits": retrieval.get("index_hits", []),
    }


def summarize(records: Sequence[Mapping[str, Any]], *, elapsed_seconds: float) -> Dict[str, Any]:
    return {
        "examples": len(records),
        "elapsed_seconds": round(elapsed_seconds, 3),
        "conditions": summarize_group(records),
        "by_space": [
            {"space": key, "conditions": summarize_group(rows)}
            for key, rows in sorted(group_records(records, "space").items())
        ],
        "by_question_type": [
            {"question_type": key, "conditions": summarize_group(rows)}
            for key, rows in sorted(group_records(records, "question_type").items())
        ],
        "by_space_question_type": [
            {
                "space": key[0],
                "question_type": key[1],
                "conditions": summarize_group(rows),
            }
            for key, rows in sorted(group_records(records, ("space", "question_type")).items())
        ],
        "vs_all_nodes": compare_to_baseline(records, "bm25_all_nodes_verified"),
    }


def summarize_group(records: Sequence[Mapping[str, Any]]) -> Dict[str, Dict[str, Any]]:
    buckets: Dict[str, Dict[str, Any]] = {}
    for record in records:
        for condition, detail in record.get("conditions", {}).items():
            bucket = buckets.setdefault(condition, new_bucket())
            bucket["examples"] += 1
            bucket["context_f1"].append(float(detail["context_reference_metrics"].get("f1", 0.0)))
            bucket["context_recall"].append(float(detail["context_reference_metrics"].get("recall", 0.0)))
            bucket["answer_f1"].append(float(detail["answer_reference_metrics"].get("f1", 0.0)))
            bucket["answer_recall"].append(float(detail["answer_reference_metrics"].get("recall", 0.0)))
            bucket["judge_score"].append(float(detail["judge"].get("score", 0.0)))
            bucket["fact_coverage"].append(float(detail["judge"].get("fact_coverage", 0.0)))
            bucket["required_facts"] += len(detail["judge"].get("required_facts", []))
            bucket["satisfied_facts"] += len(detail["judge"].get("satisfied_facts", []))
            bucket["missing_facts"] += len(detail["judge"].get("missing_facts", []))
            bucket["contradictions"] += len(detail["judge"].get("contradictions", []))
            bucket["context_length"].append(int(detail.get("context_length", 0)))
            bucket["edge_count"].append(int(detail.get("edge_count", 0)))
            bucket["retrieval_ms"].append(float(detail.get("retrieval_ms", 0.0)))
            bucket["judge_labels"][str(detail["judge"].get("label", "unknown"))] += 1
            bucket["context_truncated"] += 1 if detail.get("context_truncated") else 0
    return {condition: finalize_bucket(bucket) for condition, bucket in sorted(buckets.items())}


def new_bucket() -> Dict[str, Any]:
    return {
        "examples": 0,
        "context_f1": [],
        "context_recall": [],
        "answer_f1": [],
        "answer_recall": [],
        "judge_score": [],
        "fact_coverage": [],
        "required_facts": 0,
        "satisfied_facts": 0,
        "missing_facts": 0,
        "contradictions": 0,
        "context_length": [],
        "edge_count": [],
        "retrieval_ms": [],
        "judge_labels": Counter(),
        "context_truncated": 0,
    }


def finalize_bucket(bucket: Mapping[str, Any]) -> Dict[str, Any]:
    return {
        "examples": int(bucket["examples"]),
        "avg_judge_score": mean(bucket["judge_score"]),
        "avg_fact_coverage": mean(bucket["fact_coverage"]),
        "fact_totals": {
            "required": int(bucket["required_facts"]),
            "satisfied": int(bucket["satisfied_facts"]),
            "missing": int(bucket["missing_facts"]),
            "contradictions": int(bucket["contradictions"]),
        },
        "avg_answer_f1": mean(bucket["answer_f1"]),
        "avg_answer_recall": mean(bucket["answer_recall"]),
        "avg_context_f1": mean(bucket["context_f1"]),
        "avg_context_recall": mean(bucket["context_recall"]),
        "avg_context_chars": mean(bucket["context_length"], ndigits=1),
        "avg_edge_count": mean(bucket["edge_count"], ndigits=2),
        "avg_retrieval_ms": mean(bucket["retrieval_ms"], ndigits=3),
        "judge_labels": dict(bucket["judge_labels"]),
        "context_truncated": int(bucket["context_truncated"]),
    }


def compare_to_baseline(records: Sequence[Mapping[str, Any]], baseline: str) -> Dict[str, Dict[str, int]]:
    counts: Dict[str, Dict[str, int]] = {}
    for record in records:
        baseline_score = float(record["conditions"][baseline]["judge"].get("score", 0.0))
        for condition, detail in record["conditions"].items():
            if condition == baseline:
                continue
            bucket = counts.setdefault(condition, {"better": 0, "tie": 0, "worse": 0})
            score = float(detail["judge"].get("score", 0.0))
            if score > baseline_score:
                bucket["better"] += 1
            elif score < baseline_score:
                bucket["worse"] += 1
            else:
                bucket["tie"] += 1
    return counts


def group_records(
    records: Sequence[Mapping[str, Any]],
    key: str | tuple[str, str],
) -> Dict[Any, List[Mapping[str, Any]]]:
    grouped: Dict[Any, List[Mapping[str, Any]]] = defaultdict(list)
    for record in records:
        if isinstance(key, tuple):
            group_key = tuple(str(record.get(part) or "unknown") for part in key)
        else:
            group_key = str(record.get(key) or "unknown")
        grouped[group_key].append(record)
    return grouped


def summary_markdown(summary: Mapping[str, Any], output_dir: Path) -> str:
    lines = [
        "# Balanced Answer Policy Experiment",
        "",
        f"- Output directory: `{output_dir}`",
        f"- Examples: {summary.get('examples', 0)}",
        f"- Elapsed seconds: {summary.get('elapsed_seconds', 0)}",
        "",
        "## Overall",
        "",
        "| Condition | Judge | Fact Cov | Answer F1 | Context F1 | Context Recall | Context Chars | Edges | Retrieval ms | Labels |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    lines.extend(condition_rows(summary.get("conditions", {})))
    lines.extend(["", "## By Space", ""])
    for group in summary.get("by_space", []):
        lines.append(f"### {group.get('space')}")
        lines.append("")
        lines.append("| Condition | Judge | Fact Cov | Answer F1 | Context Recall | Context Chars | Edges | Labels |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---|")
        lines.extend(condition_rows(group.get("conditions", {}), compact=True))
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def condition_rows(conditions: Mapping[str, Mapping[str, Any]], *, compact: bool = False) -> List[str]:
    rows: List[str] = []
    for condition, values in conditions.items():
        labels = ", ".join(f"{key}={value}" for key, value in sorted(values.get("judge_labels", {}).items()))
        if compact:
            rows.append(
                f"| {condition} | {values.get('avg_judge_score', 0):.4f} | "
                f"{values.get('avg_fact_coverage', 0):.4f} | "
                f"{values.get('avg_answer_f1', 0):.4f} | {values.get('avg_context_recall', 0):.4f} | "
                f"{values.get('avg_context_chars', 0):.1f} | {values.get('avg_edge_count', 0):.2f} | {labels} |"
            )
        else:
            rows.append(
                f"| {condition} | {values.get('avg_judge_score', 0):.4f} | "
                f"{values.get('avg_fact_coverage', 0):.4f} | "
                f"{values.get('avg_answer_f1', 0):.4f} | {values.get('avg_context_f1', 0):.4f} | "
                f"{values.get('avg_context_recall', 0):.4f} | {values.get('avg_context_chars', 0):.1f} | "
                f"{values.get('avg_edge_count', 0):.2f} | {values.get('avg_retrieval_ms', 0):.3f} | {labels} |"
            )
    return rows


def selection_row(episode: Mapping[str, Any], episode_index: int, qa: Mapping[str, Any], qa_index: int) -> Dict[str, Any]:
    return {
        "episode_index": episode_index,
        "episode_id": episode.get("episode_id", episode_index),
        "qa_index": qa_index,
        "question_uuid": qa.get("question_uuid"),
        "question_type": qa.get("type"),
        "space": space_label(episode),
        "domain": space_label(episode),
        "task_type": episode.get("task_type"),
        "task": episode.get("task"),
        "trajectory": first_present(episode, "trajectory", "traj", "traj_text", "trajectory_text", "history"),
        "question": str(qa.get("question", "")).strip(),
        "reference_answer": first_present(qa, "answer", "reference_answer", "gold_answer"),
    }


def passes_filters(
    episode: Mapping[str, Any],
    *,
    max_total_tokens: int | None,
    max_turns: int | None,
) -> bool:
    if not first_present(episode, "trajectory", "traj", "traj_text", "trajectory_text", "history"):
        return False
    try:
        if max_total_tokens is not None and int(episode.get("total_tokens", 0) or 0) > max_total_tokens:
            return False
        if max_turns is not None and int(episode.get("num_turns", 0) or 0) > max_turns:
            return False
    except (TypeError, ValueError):
        return False
    return True


def space_label(episode: Mapping[str, Any]) -> str:
    return str(episode.get("domain") or episode.get("space_id") or episode.get("benchmark_category") or "unknown")


def mean(values: Sequence[float | int], *, ndigits: int = 4) -> float:
    if not values:
        return 0.0
    return round(float(statistics.fmean(values)), ndigits)


def write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def write_jsonl(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")


def write_text(path: Path, text: str) -> None:
    path.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
