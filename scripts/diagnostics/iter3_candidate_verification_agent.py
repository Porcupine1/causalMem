#!/usr/bin/env python3
"""Iter3 diagnostic verification for CausalMem retrieval/answer candidates."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import statistics
import sys
import time
from typing import Any, Dict, Iterable, List, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "scripts" / "diagnostics"))

from causalmem.amabench import first_present, format_trajectory, iter_questions, read_jsonl
from causalmem.evaluation import answer_from_context, reference_metrics
from causalmem.llm_client import CachedOpenAIClient, DEFAULT_OPENAI_MODEL, _dotenv_value
from causalmem.method import CausalMemMethod

import iter2_retrieval_fix_agent_ablation_diagnostics as iter2
import run_bm25_index_policy_experiment as bm25_runner


VARIANTS = (
    "current_query_aware",
    "improved_explicit_turn_window",
    "max_edges_0",
    "combined_turn_window_max_edges_0",
)
BASELINE = "current_query_aware"

PRODUCTION_FIX_MAP = {
    "current_query_aware": "Keep current query-aware verified graph expansion.",
    "improved_explicit_turn_window": (
        "Replace requested-turn parsing with unicode range/list handling and prioritize event nodes "
        "in a +/-1 explicit-turn window."
    ),
    "max_edges_0": "Gate verified graph expansion off for answer-path retrieval, or set max_edges=0.",
    "combined_turn_window_max_edges_0": (
        "Apply improved explicit-turn parser/window and disable graph expansion on the answer path."
    ),
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=ROOT / "data/test/open_end_qa_set.jsonl")
    parser.add_argument("--output-root", type=Path, default=ROOT / "results/iter3_candidate_verification_agent")
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--limit", type=int, default=24)
    parser.add_argument("--max-total-tokens", type=int, default=10000)
    parser.add_argument("--max-turns", type=int, default=120)
    parser.add_argument("--questions-per-episode", type=int, default=3)
    parser.add_argument("--top-k-events", type=int, default=5)
    parser.add_argument("--max-edges", type=int, default=8)
    parser.add_argument("--max-context-chars", type=int, default=None)
    parser.add_argument("--compression-workers", type=int, default=3)
    parser.add_argument("--answer-workers", type=int, default=4)
    parser.add_argument("--retrieval-only", action="store_true")
    parser.add_argument("--skip-balanced", action="store_true")
    parser.add_argument("--balanced-spaces", nargs="+", default=["Game", "TEXT2SQL", "WEB"])
    parser.add_argument("--balanced-per-space", type=int, default=4)
    parser.add_argument("--balanced-limit", type=int, default=12)
    parser.add_argument("--llm-model", default=DEFAULT_OPENAI_MODEL)
    parser.add_argument("--seed-cache", type=Path, default=ROOT / ".cache/causalmem/openai_cache.jsonl")
    args = parser.parse_args()

    run_id = args.run_id or f"iter3_candidate_verification_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
    output_dir = args.output_root / run_id
    output_dir.mkdir(parents=True, exist_ok=False)
    cache_path = output_dir / "openai_cache.jsonl"
    if args.seed_cache.exists():
        shutil.copyfile(args.seed_cache, cache_path)

    selected = select_old_filter_questions(
        args.input,
        max_total_tokens=args.max_total_tokens,
        max_turns=args.max_turns,
        questions_per_episode=args.questions_per_episode,
        limit=args.limit,
    )
    balanced_selected = [] if args.skip_balanced else select_old_filter_balanced_questions(
        args.input,
        spaces=args.balanced_spaces,
        per_space=args.balanced_per_space,
        limit=args.balanced_limit,
        max_total_tokens=args.max_total_tokens,
        max_turns=args.max_turns,
    )

    run_config = {
        "run_id": run_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "input": str(args.input),
        "variants": list(VARIANTS),
        "baseline": BASELINE,
        "limit": args.limit,
        "max_total_tokens": args.max_total_tokens,
        "max_turns": args.max_turns,
        "questions_per_episode": args.questions_per_episode,
        "top_k_events": args.top_k_events,
        "max_edges": args.max_edges,
        "max_context_chars": args.max_context_chars,
        "compression_workers": args.compression_workers,
        "answer_workers": args.answer_workers,
        "retrieval_only": bool(args.retrieval_only),
        "llm_model": args.llm_model,
        "cache_path": str(cache_path),
        "seed_cache": str(args.seed_cache),
        "production_fix_map": PRODUCTION_FIX_MAP,
    }
    write_json(output_dir / "run_config.json", run_config)
    write_jsonl(output_dir / "selected_questions.jsonl", selected)
    if balanced_selected:
        write_jsonl(output_dir / "balanced_selected_questions.jsonl", balanced_selected)

    client = CachedOpenAIClient(model=args.llm_model, cache_path=cache_path)
    method = CausalMemMethod(
        use_llm=True,
        llm_client=client,
        embedding_engine=None,
        compression_workers=args.compression_workers,
        model=args.llm_model,
    )
    memory_cache: Dict[int, Any] = {}
    started = time.time()

    records = run_sample(
        "matched24_old_filter",
        selected,
        method=method,
        llm_client=client,
        memory_cache=memory_cache,
        top_k_events=args.top_k_events,
        max_edges=args.max_edges,
        max_context_chars=args.max_context_chars,
        answer_workers=args.answer_workers,
        retrieval_only=args.retrieval_only,
    )
    write_jsonl(output_dir / "records.jsonl", records)

    balanced_records: List[Dict[str, Any]] = []
    if balanced_selected:
        balanced_records = run_sample(
            "balanced12_old_filter",
            balanced_selected,
            method=method,
            llm_client=client,
            memory_cache=memory_cache,
            top_k_events=args.top_k_events,
            max_edges=args.max_edges,
            max_context_chars=args.max_context_chars,
            answer_workers=args.answer_workers,
            retrieval_only=args.retrieval_only,
        )
        write_jsonl(output_dir / "balanced_records.jsonl", balanced_records)

    answer_status = detect_answer_status(records + balanced_records)
    per_question = per_question_deltas(records, use_answer_metrics=answer_status["answer_metrics_available"])
    balanced_per_question = per_question_deltas(
        balanced_records,
        use_answer_metrics=answer_status["answer_metrics_available"],
    )
    write_jsonl(output_dir / "per_question_deltas.jsonl", per_question)
    if balanced_records:
        write_jsonl(output_dir / "balanced_per_question_deltas.jsonl", balanced_per_question)

    summary = {
        "output_dir": str(output_dir),
        "examples": len(records),
        "balanced_examples": len(balanced_records),
        "elapsed_seconds": round(time.time() - started, 3),
        "answer_status": answer_status,
        "conditions": summarize(records),
        "balanced_conditions": summarize(balanced_records),
        "vs_current": compare_to_baseline(records, BASELINE, answer_status["answer_metrics_available"]),
        "balanced_vs_current": compare_to_baseline(
            balanced_records,
            BASELINE,
            answer_status["answer_metrics_available"],
        ),
        "by_space": summarize_by(records, "space"),
        "balanced_by_space": summarize_by(balanced_records, "space"),
        "classification_counts": classification_counts(per_question),
        "balanced_classification_counts": classification_counts(balanced_per_question),
        "decision": make_decision(records, balanced_records, answer_status),
        "production_fix_map": PRODUCTION_FIX_MAP,
        "rerun_commands": rerun_commands(output_dir, args),
    }
    write_json(output_dir / "summary.json", summary)
    write_text(output_dir / "summary.md", summary_markdown(summary))
    write_text(output_dir / "rerun_commands.sh", "\n".join(summary["rerun_commands"]) + "\n")
    print(f"Wrote iter3 verification to {output_dir}")
    print(json.dumps(summary["decision"], indent=2, sort_keys=True))


def run_sample(
    sample_name: str,
    selected: Sequence[Mapping[str, Any]],
    *,
    method: CausalMemMethod,
    llm_client: CachedOpenAIClient,
    memory_cache: Dict[int, Any],
    top_k_events: int,
    max_edges: int,
    max_context_chars: int | None,
    answer_workers: int,
    retrieval_only: bool,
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
        print(f"  [{sample_name} {idx}/{len(selected)}] episode={episode_index} qa={row.get('qa_index')}", flush=True)
        retrievals = build_retrievals(
            memory,
            question,
            reference_answer=row.get("reference_answer"),
            top_k_events=top_k_events,
            max_edges=max_edges,
            max_context_chars=max_context_chars,
        )
        if retrieval_only:
            conditions = {
                variant: retrieval_only_detail(detail, row.get("reference_answer"))
                for variant, detail in retrievals.items()
            }
        else:
            conditions = evaluate_retrievals(
                retrievals,
                question=question,
                reference_answer=row.get("reference_answer"),
                llm_client=llm_client,
                answer_workers=answer_workers,
            )
        records.append(
            {
                "sample": sample_name,
                "sample_index": idx - 1,
                "episode_index": episode_index,
                "episode_id": row.get("episode_id"),
                "qa_index": row.get("qa_index"),
                "question_uuid": row.get("question_uuid"),
                "question_type": row.get("question_type"),
                "space": row.get("space"),
                "task_type": row.get("task_type"),
                "question": question,
                "reference_answer": row.get("reference_answer"),
                "memory_stats": {
                    "events": len(memory.events),
                    "nodes": len(memory.nodes),
                    "edges": len(memory.edges),
                    "chunks": len(memory.chunks),
                    "state_records": len(memory.state_records),
                },
                "edge_counts": memory.edge_counts(),
                "conditions": conditions,
            }
        )
    return records


def build_retrievals(
    memory: Any,
    question: str,
    *,
    reference_answer: Any,
    top_k_events: int,
    max_edges: int,
    max_context_chars: int | None,
) -> Dict[str, Dict[str, Any]]:
    retrievals: Dict[str, Dict[str, Any]] = {}
    for variant in VARIANTS:
        started = time.perf_counter()
        if variant == "combined_turn_window_max_edges_0":
            retrieved = iter2.retrieve_custom(
                memory,
                question,
                label=variant,
                top_k=top_k_events,
                max_edges=0,
                max_context_chars=max_context_chars,
                requested_turns_fn=iter2.improved_requested_turn_numbers,
                explicit_events_only=True,
                explicit_window=1,
            )
        else:
            retrieved = iter2.retrieve_variant(
                memory,
                question,
                variant,
                top_k_events=top_k_events,
                max_edges=max_edges,
                max_context_chars=max_context_chars,
            )
        retrieved["retrieval_ms"] = round((time.perf_counter() - started) * 1000, 3)
        turn_metrics = iter2.turn_coverage_metrics(memory, retrieved, question, reference_answer)
        retrieved["requested_turn_coverage"] = turn_metrics["requested_turn_coverage"]
        retrieved["reference_turn_coverage"] = turn_metrics["reference_turn_coverage"]
        retrieved["reference_turn_source"] = turn_metrics["reference_turn_source"]
        retrieved["event_turns"] = turn_metrics["retrieved_turns"]
        retrievals[variant] = retrieved
    return retrievals


def evaluate_retrievals(
    retrievals: Mapping[str, Mapping[str, Any]],
    *,
    question: str,
    reference_answer: Any,
    llm_client: CachedOpenAIClient,
    answer_workers: int,
) -> Dict[str, Any]:
    max_workers = max(1, min(answer_workers, len(retrievals)))
    details: Dict[str, Any] = {}
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {
            executor.submit(evaluate_one, question, reference_answer, retrieval, llm_client): variant
            for variant, retrieval in retrievals.items()
        }
        for future in as_completed(futures):
            details[futures[future]] = future.result()
    return {variant: details[variant] for variant in VARIANTS}


def evaluate_one(
    question: str,
    reference_answer: Any,
    retrieval: Mapping[str, Any],
    llm_client: CachedOpenAIClient,
) -> Dict[str, Any]:
    context = str(retrieval.get("context", ""))
    answer = answer_from_context(llm_client, question, context)
    judge = bm25_runner._judge_answer(llm_client, question, reference_answer, answer)
    return detail_payload(retrieval, reference_answer, answer=answer, judge=judge)


def retrieval_only_detail(retrieval: Mapping[str, Any], reference_answer: Any) -> Dict[str, Any]:
    return detail_payload(
        retrieval,
        reference_answer,
        answer="",
        judge={"label": "retrieval_only", "score": 0.0, "rationale": "Answer generation skipped.", "raw": ""},
    )


def detail_payload(
    retrieval: Mapping[str, Any],
    reference_answer: Any,
    *,
    answer: str,
    judge: Mapping[str, Any],
) -> Dict[str, Any]:
    context = str(retrieval.get("context", ""))
    return {
        "context": context,
        "context_length": len(context),
        "context_reference_metrics": reference_metrics(context, reference_answer),
        "answer": answer,
        "answer_reference_metrics": reference_metrics(answer, reference_answer),
        "judge": dict(judge),
        "event_ids": [item.get("id") for item in retrieval.get("events", [])],
        "event_turns": retrieval.get("event_turns", []),
        "node_ids": [item.get("id") for item in retrieval.get("nodes", [])],
        "edge_count": len(retrieval.get("edges", [])),
        "filtered_edge_count": len(retrieval.get("filtered_edges", [])),
        "retrieval_ms": float(retrieval.get("retrieval_ms", 0.0)),
        "context_truncated": bool(retrieval.get("context_truncated", False)),
        "requested_turn_coverage": retrieval.get("requested_turn_coverage"),
        "reference_turn_coverage": retrieval.get("reference_turn_coverage"),
        "reference_turn_source": retrieval.get("reference_turn_source"),
    }


def summarize(records: Sequence[Mapping[str, Any]]) -> Dict[str, Dict[str, Any]]:
    buckets: Dict[str, Dict[str, Any]] = {variant: new_bucket() for variant in VARIANTS}
    for record in records:
        for variant, detail in record.get("conditions", {}).items():
            bucket = buckets.setdefault(variant, new_bucket())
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
            bucket["judge_labels"][str(detail["judge"].get("label", "unknown"))] += 1
            bucket["context_length"].append(int(detail.get("context_length", 0)))
            bucket["edge_count"].append(int(detail.get("edge_count", 0)))
            bucket["filtered_edge_count"].append(int(detail.get("filtered_edge_count", 0)))
            bucket["retrieval_ms"].append(float(detail.get("retrieval_ms", 0.0)))
            bucket["context_truncated"] += 1 if detail.get("context_truncated") else 0
            for key in ("requested_turn_coverage", "reference_turn_coverage"):
                value = detail.get(key)
                if value is not None:
                    bucket[key].append(float(value))
    return {variant: finalize_bucket(buckets[variant]) for variant in VARIANTS if buckets[variant]["examples"]}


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
        "judge_labels": Counter(),
        "context_length": [],
        "edge_count": [],
        "filtered_edge_count": [],
        "retrieval_ms": [],
        "context_truncated": 0,
        "requested_turn_coverage": [],
        "reference_turn_coverage": [],
    }


def finalize_bucket(bucket: Mapping[str, Any]) -> Dict[str, Any]:
    return {
        "examples": int(bucket["examples"]),
        "avg_context_f1": mean(bucket["context_f1"]),
        "avg_context_recall": mean(bucket["context_recall"]),
        "avg_answer_f1": mean(bucket["answer_f1"]),
        "avg_answer_recall": mean(bucket["answer_recall"]),
        "avg_judge_score": mean(bucket["judge_score"]),
        "avg_fact_coverage": mean(bucket["fact_coverage"]),
        "fact_totals": {
            "required": int(bucket["required_facts"]),
            "satisfied": int(bucket["satisfied_facts"]),
            "missing": int(bucket["missing_facts"]),
            "contradictions": int(bucket["contradictions"]),
        },
        "judge_labels": dict(bucket["judge_labels"]),
        "avg_context_length": mean(bucket["context_length"], ndigits=1),
        "avg_edge_count": mean(bucket["edge_count"], ndigits=2),
        "avg_filtered_edge_count": mean(bucket["filtered_edge_count"], ndigits=2),
        "avg_retrieval_ms": mean(bucket["retrieval_ms"], ndigits=3),
        "context_truncated": int(bucket["context_truncated"]),
        "avg_requested_turn_coverage": mean(bucket["requested_turn_coverage"]),
        "avg_reference_turn_coverage": mean(bucket["reference_turn_coverage"]),
    }


def compare_to_baseline(
    records: Sequence[Mapping[str, Any]],
    baseline: str,
    answer_metrics_available: bool,
) -> Dict[str, Dict[str, Any]]:
    metric_path = ("answer_reference_metrics", "f1") if answer_metrics_available else ("context_reference_metrics", "f1")
    totals: Dict[str, Dict[str, Any]] = {}
    for record in records:
        base = record.get("conditions", {}).get(baseline)
        if not base:
            continue
        base_primary = float(base[metric_path[0]].get(metric_path[1], 0.0))
        base_judge = float(base["judge"].get("score", 0.0))
        for variant, detail in record.get("conditions", {}).items():
            if variant == baseline:
                continue
            bucket = totals.setdefault(
                variant,
                {
                    "better": 0,
                    "tie": 0,
                    "worse": 0,
                    "avg_delta_primary": [],
                    "avg_delta_answer_f1": [],
                    "avg_delta_context_f1": [],
                    "avg_delta_judge_score": [],
                    "avg_delta_context_recall": [],
                    "avg_delta_reference_turn_coverage": [],
                },
            )
            primary = float(detail[metric_path[0]].get(metric_path[1], 0.0))
            delta = primary - base_primary
            if delta > 0.0001:
                bucket["better"] += 1
            elif delta < -0.0001:
                bucket["worse"] += 1
            else:
                bucket["tie"] += 1
            bucket["avg_delta_primary"].append(delta)
            bucket["avg_delta_answer_f1"].append(
                float(detail["answer_reference_metrics"].get("f1", 0.0)) - float(base["answer_reference_metrics"].get("f1", 0.0))
            )
            bucket["avg_delta_context_f1"].append(
                float(detail["context_reference_metrics"].get("f1", 0.0)) - float(base["context_reference_metrics"].get("f1", 0.0))
            )
            bucket["avg_delta_judge_score"].append(float(detail["judge"].get("score", 0.0)) - base_judge)
            bucket["avg_delta_context_recall"].append(
                float(detail["context_reference_metrics"].get("recall", 0.0)) - float(base["context_reference_metrics"].get("recall", 0.0))
            )
            bucket["avg_delta_reference_turn_coverage"].append(
                optional_delta(detail.get("reference_turn_coverage"), base.get("reference_turn_coverage"))
            )
    return {
        variant: {
            key: (mean(values) if isinstance(values, list) else values)
            for key, values in bucket.items()
        }
        for variant, bucket in totals.items()
    }


def per_question_deltas(
    records: Sequence[Mapping[str, Any]],
    *,
    use_answer_metrics: bool,
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for record in records:
        base = record["conditions"][BASELINE]
        item: Dict[str, Any] = {
            "sample": record.get("sample"),
            "sample_index": record.get("sample_index"),
            "episode_index": record.get("episode_index"),
            "qa_index": record.get("qa_index"),
            "question_uuid": record.get("question_uuid"),
            "space": record.get("space"),
            "task_type": record.get("task_type"),
            "question_type": record.get("question_type"),
            "question": record.get("question"),
            "baseline": compact_metrics(base),
            "variants": {},
        }
        for variant in VARIANTS:
            if variant == BASELINE:
                continue
            detail = record["conditions"][variant]
            deltas = {
                "delta_context_f1": round(
                    float(detail["context_reference_metrics"].get("f1", 0.0))
                    - float(base["context_reference_metrics"].get("f1", 0.0)),
                    4,
                ),
                "delta_context_recall": round(
                    float(detail["context_reference_metrics"].get("recall", 0.0))
                    - float(base["context_reference_metrics"].get("recall", 0.0)),
                    4,
                ),
                "delta_answer_f1": round(
                    float(detail["answer_reference_metrics"].get("f1", 0.0))
                    - float(base["answer_reference_metrics"].get("f1", 0.0)),
                    4,
                ),
                "delta_judge_score": round(float(detail["judge"].get("score", 0.0)) - float(base["judge"].get("score", 0.0)), 4),
                "delta_reference_turn_coverage": round(optional_delta(detail.get("reference_turn_coverage"), base.get("reference_turn_coverage")), 4),
                "delta_requested_turn_coverage": round(optional_delta(detail.get("requested_turn_coverage"), base.get("requested_turn_coverage")), 4),
                "delta_edges": int(detail.get("edge_count", 0)) - int(base.get("edge_count", 0)),
                "delta_chars": int(detail.get("context_length", 0)) - int(base.get("context_length", 0)),
            }
            item["variants"][variant] = {
                **deltas,
                "metrics": compact_metrics(detail),
                "classification": classify_delta(variant, deltas, use_answer_metrics=use_answer_metrics),
            }
        rows.append(item)
    return rows


def classify_delta(variant: str, deltas: Mapping[str, Any], *, use_answer_metrics: bool) -> str:
    primary = float(deltas["delta_answer_f1"] if use_answer_metrics else deltas["delta_context_f1"])
    if abs(primary) <= 0.0001:
        return "unchanged"
    if primary < 0 and float(deltas["delta_context_recall"]) < -0.0001:
        return "hurt_by_lower_recall"
    if primary > 0 and float(deltas["delta_reference_turn_coverage"]) > 0.0001:
        return "helped_by_turn_coverage"
    if primary > 0 and int(deltas["delta_edges"]) < 0:
        return "helped_by_graph_removal"
    if primary > 0 and variant.startswith("combined") and int(deltas["delta_edges"]) < 0:
        return "helped_by_graph_removal"
    return "other_win" if primary > 0 else "other_loss"


def compact_metrics(detail: Mapping[str, Any]) -> Dict[str, Any]:
    return {
        "context_f1": detail["context_reference_metrics"].get("f1", 0.0),
        "context_recall": detail["context_reference_metrics"].get("recall", 0.0),
        "answer_f1": detail["answer_reference_metrics"].get("f1", 0.0),
        "answer_recall": detail["answer_reference_metrics"].get("recall", 0.0),
        "judge_score": detail["judge"].get("score", 0.0),
        "judge_label": detail["judge"].get("label", "unknown"),
        "reference_turn_coverage": detail.get("reference_turn_coverage"),
        "requested_turn_coverage": detail.get("requested_turn_coverage"),
        "context_recall_metric": detail["context_reference_metrics"].get("recall", 0.0),
        "edges": detail.get("edge_count", 0),
        "chars": detail.get("context_length", 0),
    }


def detect_answer_status(records: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    total = 0
    failures = 0
    judge_failed = 0
    failure_messages: Counter[str] = Counter()
    retrieval_only = 0
    for record in records:
        for detail in record.get("conditions", {}).values():
            total += 1
            answer = str(detail.get("answer", ""))
            label = str(detail.get("judge", {}).get("label", ""))
            if label == "retrieval_only":
                retrieval_only += 1
            if answer.startswith("[answer_generation_failed]"):
                failures += 1
                failure_messages[answer[:300]] += 1
            if label == "judge_failed":
                judge_failed += 1
                rationale = str(detail.get("judge", {}).get("rationale", ""))
                if rationale:
                    failure_messages[rationale[:300]] += 1
    answer_metrics_available = bool(total) and failures == 0 and retrieval_only == 0
    return {
        "total_condition_evaluations": total,
        "answer_generation_failures": failures,
        "judge_failed": judge_failed,
        "retrieval_only": retrieval_only,
        "answer_metrics_available": answer_metrics_available,
        "blocked": bool(failures or retrieval_only),
        "top_failure_messages": [
            {"message": message, "count": count}
            for message, count in failure_messages.most_common(5)
        ],
    }


def make_decision(
    records: Sequence[Mapping[str, Any]],
    balanced_records: Sequence[Mapping[str, Any]],
    answer_status: Mapping[str, Any],
) -> Dict[str, Any]:
    summary = summarize(records)
    comparisons = compare_to_baseline(records, BASELINE, bool(answer_status.get("answer_metrics_available")))
    by_space = summarize_by(records, "space")
    severe_regressions = severe_space_regressions(by_space)
    answer_available = bool(answer_status.get("answer_metrics_available"))
    if answer_available:
        ranked = sorted(
            [variant for variant in VARIANTS if variant != BASELINE],
            key=lambda variant: (
                comparisons.get(variant, {}).get("avg_delta_judge_score", 0.0),
                comparisons.get(variant, {}).get("avg_delta_answer_f1", 0.0),
                comparisons.get(variant, {}).get("better", 0) - comparisons.get(variant, {}).get("worse", 0),
            ),
            reverse=True,
        )
        best = ranked[0] if ranked else None
        best_comp = comparisons.get(best or "", {})
        if best and (
            best_comp.get("avg_delta_judge_score", 0.0) > 0
            or best_comp.get("avg_delta_answer_f1", 0.0) > 0
        ) and not severe_regressions:
            return {
                "primary_basis": "answer_metrics",
                "recommendation": f"implement {best}",
                "confidence": "moderate",
                "rationale": "Answer metrics improved over current baseline without severe per-space regression.",
                "severe_space_regressions": severe_regressions,
            }
        return {
            "primary_basis": "answer_metrics",
            "recommendation": "run another iteration",
            "confidence": "low",
            "rationale": "Answer metrics did not verify a conservative implementation choice.",
            "severe_space_regressions": severe_regressions,
        }

    explicit = summary.get("improved_explicit_turn_window", {})
    max0 = summary.get("max_edges_0", {})
    combined = summary.get("combined_turn_window_max_edges_0", {})
    base = summary.get(BASELINE, {})
    explicit_ok = (
        explicit.get("avg_context_f1", 0.0) > base.get("avg_context_f1", 0.0)
        and explicit.get("avg_reference_turn_coverage", 0.0) >= base.get("avg_reference_turn_coverage", 0.0)
        and not severe_regressions.get("improved_explicit_turn_window")
    )
    max0_ok = (
        max0.get("avg_context_f1", 0.0) >= base.get("avg_context_f1", 0.0)
        and comparisons.get("max_edges_0", {}).get("worse", 0) == 0
        and not severe_regressions.get("max_edges_0")
    )
    combined_ok = (
        combined.get("avg_context_f1", 0.0) >= max(explicit.get("avg_context_f1", 0.0), max0.get("avg_context_f1", 0.0))
        and combined.get("avg_reference_turn_coverage", 0.0) >= base.get("avg_reference_turn_coverage", 0.0)
        and not severe_regressions.get("combined_turn_window_max_edges_0")
    )
    if combined_ok:
        recommendation = "combine explicit parser/window with max_edges=0"
        confidence = "moderate"
    elif explicit_ok and max0_ok:
        recommendation = "implement explicit parser/window and max_edges=0/gating separately; verify answer metrics before combining"
        confidence = "low-moderate"
    elif explicit_ok:
        recommendation = "implement explicit parser/window"
        confidence = "low-moderate"
    elif max0_ok:
        recommendation = "implement max_edges=0/gating"
        confidence = "low-moderate"
    else:
        recommendation = "run another iteration"
        confidence = "low"
    return {
        "primary_basis": "retrieval_only",
        "recommendation": recommendation,
        "confidence": confidence,
        "rationale": "Answer generation was blocked; decision uses retrieval F1, reference-turn coverage, and per-space regression checks.",
        "explicit_ok": explicit_ok,
        "max_edges_0_ok": max0_ok,
        "combined_ok": combined_ok,
        "severe_space_regressions": severe_regressions,
    }


def severe_space_regressions(by_space: Mapping[str, Mapping[str, Any]]) -> Dict[str, List[Dict[str, Any]]]:
    regressions: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for space, conditions in by_space.items():
        base = conditions.get(BASELINE, {})
        base_f1 = float(base.get("avg_context_f1", 0.0))
        base_cov = float(base.get("avg_reference_turn_coverage", 0.0))
        for variant, values in conditions.items():
            if variant == BASELINE:
                continue
            delta_f1 = float(values.get("avg_context_f1", 0.0)) - base_f1
            delta_cov = float(values.get("avg_reference_turn_coverage", 0.0)) - base_cov
            if delta_f1 < -0.01 or delta_cov < -0.1:
                regressions[variant].append(
                    {
                        "space": space,
                        "delta_context_f1": round(delta_f1, 4),
                        "delta_reference_turn_coverage": round(delta_cov, 4),
                    }
                )
    return dict(regressions)


def summarize_by(records: Sequence[Mapping[str, Any]], key: str) -> Dict[str, Dict[str, Any]]:
    grouped: Dict[str, List[Mapping[str, Any]]] = defaultdict(list)
    for record in records:
        grouped[str(record.get(key) or "unknown")].append(record)
    return {group: summarize(rows) for group, rows in sorted(grouped.items())}


def classification_counts(per_question: Sequence[Mapping[str, Any]]) -> Dict[str, Dict[str, int]]:
    counts: Dict[str, Counter[str]] = {variant: Counter() for variant in VARIANTS if variant != BASELINE}
    for row in per_question:
        for variant, detail in row.get("variants", {}).items():
            counts[variant][str(detail.get("classification", "unknown"))] += 1
    return {variant: dict(counter) for variant, counter in counts.items()}


def select_old_filter_questions(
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


def select_old_filter_balanced_questions(
    path: Path,
    *,
    spaces: Sequence[str],
    per_space: int,
    limit: int,
    max_total_tokens: int,
    max_turns: int,
) -> List[Dict[str, Any]]:
    selected_by_space: Dict[str, List[Dict[str, Any]]] = {}
    requested = [str(space) for space in spaces]
    for space in requested:
        selected_by_space[space] = []
    for episode_index, episode in enumerate(read_jsonl(path)):
        if not passes_old_filters(episode, max_total_tokens=max_total_tokens, max_turns=max_turns):
            continue
        space = space_label(episode)
        if space not in selected_by_space or len(selected_by_space[space]) >= per_space:
            continue
        for qa_index, qa in enumerate(iter_questions(episode, None, None)):
            selected_by_space[space].append(selection_row(episode, episode_index, qa, qa_index))
            if len(selected_by_space[space]) >= per_space:
                break
    selected: List[Dict[str, Any]] = []
    for space in requested:
        selected.extend(selected_by_space[space])
    return selected[:limit]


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
    if not first_present(episode, "trajectory", "traj", "traj_text", "trajectory_text", "history"):
        return False
    try:
        if int(episode.get("total_tokens", 0) or 0) > max_total_tokens:
            return False
        if int(episode.get("num_turns", 0) or 0) > max_turns:
            return False
    except (TypeError, ValueError):
        return False
    return True


def space_label(episode: Mapping[str, Any]) -> str:
    return str(episode.get("domain") or episode.get("space_id") or episode.get("benchmark_category") or "unknown")


def rerun_commands(output_dir: Path, args: argparse.Namespace) -> List[str]:
    script = "scripts/diagnostics/iter3_candidate_verification_agent.py"
    common = (
        f"python {script} --output-root results/iter3_candidate_verification_agent "
        f"--limit {args.limit} --max-total-tokens {args.max_total_tokens} --max-turns {args.max_turns} "
        f"--questions-per-episode {args.questions_per_episode} --top-k-events {args.top_k_events} "
        f"--max-edges {args.max_edges} --compression-workers {args.compression_workers} "
        f"--answer-workers {args.answer_workers} --llm-model {args.llm_model}"
    )
    return [
        f"cd {ROOT} && python3 {script} {common_args(args)} --run-id answer_matched24_and_balanced12_$(date -u +%Y%m%dT%H%M%SZ)",
        f"cd {ROOT} && python3 {script} {common_args(args)} --skip-balanced --run-id answer_matched24_only_$(date -u +%Y%m%dT%H%M%SZ)",
        f"cd {ROOT} && python3 {script} {common_args(args)} --retrieval-only --run-id retrieval_only_rerun_$(date -u +%Y%m%dT%H%M%SZ)",
    ]


def common_args(args: argparse.Namespace) -> str:
    return (
        f"--output-root results/iter3_candidate_verification_agent "
        f"--limit {args.limit} --max-total-tokens {args.max_total_tokens} --max-turns {args.max_turns} "
        f"--questions-per-episode {args.questions_per_episode} --top-k-events {args.top_k_events} "
        f"--max-edges {args.max_edges} --compression-workers {args.compression_workers} "
        f"--answer-workers {args.answer_workers} --llm-model {args.llm_model}"
    )


def summary_markdown(summary: Mapping[str, Any]) -> str:
    decision = summary.get("decision", {})
    lines = [
        "# Iter3 Candidate Verification",
        "",
        f"- Output directory: `{summary.get('output_dir')}`",
        f"- Matched old-filter examples: {summary.get('examples', 0)}",
        f"- Balanced old-filter examples: {summary.get('balanced_examples', 0)}",
        f"- Answer metrics available: {summary.get('answer_status', {}).get('answer_metrics_available')}",
        f"- Decision: **{decision.get('recommendation')}** ({decision.get('confidence')})",
        f"- Basis: {decision.get('primary_basis')}. {decision.get('rationale')}",
        "",
        "## Matched 24 Metrics",
        "",
        "| Variant | Judge | Fact Cov | Answer F1 | Context F1 | Context Recall | Ref-turn Cov | Chars | Edges | vs current |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    comparisons = summary.get("vs_current", {})
    for variant, values in summary.get("conditions", {}).items():
        comp = comparisons.get(variant, {})
        vs = "" if not comp else (
            f"+{comp.get('better', 0)}/={comp.get('tie', 0)}/-{comp.get('worse', 0)} "
            f"dPrimary={comp.get('avg_delta_primary', 0.0):.4f} "
            f"dCtxF1={comp.get('avg_delta_context_f1', 0.0):.4f}"
        )
        lines.append(
            f"| {variant} | {values.get('avg_judge_score', 0):.4f} | {values.get('avg_fact_coverage', 0):.4f} | "
            f"{values.get('avg_answer_f1', 0):.4f} | "
            f"{values.get('avg_context_f1', 0):.4f} | {values.get('avg_context_recall', 0):.4f} | "
            f"{values.get('avg_reference_turn_coverage', 0):.4f} | {values.get('avg_context_length', 0):.1f} | "
            f"{values.get('avg_edge_count', 0):.2f} | {vs} |"
        )
    if summary.get("balanced_conditions"):
        lines.extend([
            "",
            "## Balanced 12 Metrics",
            "",
            "| Variant | Judge | Fact Cov | Answer F1 | Context F1 | Context Recall | Ref-turn Cov | Chars | Edges | vs current |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
        ])
        balanced_comparisons = summary.get("balanced_vs_current", {})
        for variant, values in summary.get("balanced_conditions", {}).items():
            comp = balanced_comparisons.get(variant, {})
            vs = "" if not comp else (
                f"+{comp.get('better', 0)}/={comp.get('tie', 0)}/-{comp.get('worse', 0)} "
                f"dPrimary={comp.get('avg_delta_primary', 0.0):.4f} "
                f"dCtxF1={comp.get('avg_delta_context_f1', 0.0):.4f}"
            )
            lines.append(
                f"| {variant} | {values.get('avg_judge_score', 0):.4f} | {values.get('avg_fact_coverage', 0):.4f} | "
                f"{values.get('avg_answer_f1', 0):.4f} | "
                f"{values.get('avg_context_f1', 0):.4f} | {values.get('avg_context_recall', 0):.4f} | "
                f"{values.get('avg_reference_turn_coverage', 0):.4f} | {values.get('avg_context_length', 0):.1f} | "
                f"{values.get('avg_edge_count', 0):.2f} | {vs} |"
            )
    lines.extend([
        "",
        "## Classification Counts",
        "",
        "```json",
        json.dumps(summary.get("classification_counts", {}), indent=2, sort_keys=True),
        "```",
        "",
        "## Rerun Commands",
        "",
        "```bash",
        *summary.get("rerun_commands", []),
        "```",
    ])
    failures = summary.get("answer_status", {}).get("top_failure_messages", [])
    if failures:
        lines.extend(["", "## Failure Messages", "", "```json", json.dumps(failures, indent=2), "```"])
    return "\n".join(lines) + "\n"


def optional_delta(value: Any, baseline: Any) -> float:
    if value is None or baseline is None:
        return 0.0
    return float(value) - float(baseline)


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
