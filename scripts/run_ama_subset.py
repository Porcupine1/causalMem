#!/usr/bin/env python3
"""Run CausalMem retrieval modes over a small AMA-Bench-style JSONL subset."""

from __future__ import annotations

import argparse
from collections import Counter
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, Iterable

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from causalmem.baselines import BASELINE_MODES
from causalmem.amabench import first_present, format_trajectory, iter_questions, read_jsonl
from causalmem.method import CausalMemMethod
from causalmem.retriever import retrieve_details


ANSWER_SYSTEM_PROMPT = """Answer the question using only the provided retrieval context.
If the context is insufficient, say what is missing instead of guessing."""

ANSWER_USER_TEMPLATE = """Question:
{question}

Retrieval context:
{context}

Answer concisely."""

SCORE_STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "for",
    "from",
    "in",
    "is",
    "it",
    "of",
    "on",
    "or",
    "that",
    "the",
    "to",
    "was",
    "were",
    "with",
}

BENCHMARK_CATEGORIES = (
    "TEXT2SQL",
    "SOFTWARE",
    "WEB",
    "GAME",
    "EMBODIED_AI",
    "OPENWORLD_QA",
)

DOMAIN_CATEGORY_ALIASES = {
    "TEXT2SQL": "TEXT2SQL",
    "SOFTWARE": "SOFTWARE",
    "WEB": "WEB",
    "GAME": "GAME",
    "EMBODIED_AI": "EMBODIED_AI",
    "OPENWORLD_QA": "OPENWORLD_QA",
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True, help="AMA-Bench-style JSONL file.")
    parser.add_argument("--output", type=Path, default=Path("results/causalmem_subset.jsonl"))
    parser.add_argument("--limit", type=int, default=10, help="Maximum flattened QA examples to write.")
    parser.add_argument("--episode-start", type=int, default=0, help="Zero-based episode index to start from.")
    parser.add_argument("--episode-limit", type=int, default=None, help="Maximum source episodes to process.")
    parser.add_argument("--questions-per-episode", type=int, default=None, help="Maximum QA pairs per episode.")
    parser.add_argument("--question-type", default=None, help="Optional AMA-Bench QA type filter, e.g. A/B/C/D.")
    parser.add_argument("--domain", default=None, help="Optional raw episode domain filter, e.g. TEXT2SQL or Game.")
    parser.add_argument("--task-type", default=None, help="Optional raw episode task_type filter, e.g. spider2.")
    parser.add_argument(
        "--benchmark-category",
        choices=BENCHMARK_CATEGORIES,
        default=None,
        help="Optional normalized benchmark family filter.",
    )
    parser.add_argument("--config", default=None)
    parser.add_argument("--no-llm", action="store_true")
    parser.add_argument("--compression-workers", type=int, default=1)
    parser.add_argument(
        "--generate-answers",
        action="store_true",
        help="Use the configured LLM to answer each question from each retrieval context.",
    )
    args = parser.parse_args()

    method = CausalMemMethod(
        config_path=args.config,
        use_llm=not args.no_llm,
        compression_workers=args.compression_workers,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)

    written = 0
    processed_episodes = 0
    summary = _new_summary()
    with args.output.open("w", encoding="utf-8") as out:
        for episode_index, episode in enumerate(read_jsonl(args.input)):
            if episode_index < args.episode_start:
                continue
            if args.episode_limit is not None and processed_episodes >= args.episode_limit:
                break
            category = _benchmark_category(episode.get("domain"), episode.get("task_type"))
            if args.domain and str(episode.get("domain", "")).lower() != args.domain.lower():
                continue
            if args.task_type and str(episode.get("task_type", "")).lower() != args.task_type.lower():
                continue
            if args.benchmark_category and category != args.benchmark_category:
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

            task = str(episode.get("task", ""))
            traj_text = format_trajectory(trajectory)
            memory = method.memory_construction(traj_text, task=task)
            processed_episodes += 1

            for qa_index, qa in enumerate(iter_questions(episode, args.questions_per_episode, args.question_type)):
                if written >= args.limit:
                    break
                question = str(qa.get("question", ""))
                if not question:
                    continue
                retrieval_details = {
                    mode: retrieve_details(memory, question, mode=mode)
                    for mode in BASELINE_MODES
                }
                contexts = {mode: details["context"] for mode, details in retrieval_details.items()}
                reference_answer = first_present(qa, "answer", "reference_answer", "gold_answer")
                context_reference_metrics = {
                    mode: _reference_metrics(context, reference_answer)
                    for mode, context in contexts.items()
                }
                answer_texts: Dict[str, str] = {}
                answer_reference_metrics: Dict[str, Dict[str, Any]] = {}
                if args.generate_answers:
                    for mode, context in contexts.items():
                        answer_texts[mode] = _answer_from_context(method.llm_client, question, context)
                        answer_reference_metrics[mode] = _reference_metrics(
                            answer_texts[mode],
                            reference_answer,
                        )
                record = {
                    "index": written,
                    "episode_index": episode_index,
                    "qa_index": qa_index,
                    "episode_id": episode.get("episode_id", episode_index),
                    "question_uuid": qa.get("question_uuid"),
                    "question_type": qa.get("type"),
                    "domain": episode.get("domain"),
                    "task_type": episode.get("task_type"),
                    "benchmark_category": category,
                    "question": question,
                    "reference_answer": reference_answer,
                    "edge_counts": memory.edge_counts(),
                    "proposed_edge_count": memory.metadata.get("proposed_edge_count", len(memory.edges)),
                    "retrieved_context_chars": {mode: len(context) for mode, context in contexts.items()},
                    "retrieval_edge_counts": {
                        mode: len(details["edges"]) for mode, details in retrieval_details.items()
                    },
                    "filtered_edge_counts": {
                        mode: len(details["filtered_edges"]) for mode, details in retrieval_details.items()
                    },
                    "verification_changed_retrieval": _retrieval_signature(
                        retrieval_details["unverified_graph"]
                    )
                    != _retrieval_signature(retrieval_details["verified_graph"]),
                    "context_reference_metrics": context_reference_metrics,
                    "context_recall_winners": _best_modes(context_reference_metrics, "recall"),
                    "context_f1_winners": _best_modes(context_reference_metrics, "f1"),
                    "construction_trace_count": len(memory.construction_trace),
                    "contexts": contexts,
                }
                if args.generate_answers:
                    record["answers"] = answer_texts
                    record["answer_reference_metrics"] = answer_reference_metrics
                    record["answer_recall_winners"] = _best_modes(
                        answer_reference_metrics,
                        "recall",
                    )
                    record["answer_f1_winners"] = _best_modes(
                        answer_reference_metrics,
                        "f1",
                    )
                out.write(json.dumps(record) + "\n")
                _update_summary(summary, record)
                written += 1

            if written >= args.limit:
                break

    print(f"Wrote {written} examples to {args.output}")
    print(json.dumps(_finalize_summary(summary), indent=2, sort_keys=True))


def _retrieval_signature(details: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "events": [event.get("id") for event in details.get("events", [])],
        "edges": [
            (
                edge.get("source"),
                edge.get("target"),
                edge.get("relation"),
                edge.get("confidence"),
            )
            for edge in details.get("edges", [])
        ],
    }


def _answer_from_context(llm_client: Any, question: str, context: str) -> str:
    user_prompt = ANSWER_USER_TEMPLATE.format(question=question, context=context)
    try:
        return llm_client.complete(ANSWER_SYSTEM_PROMPT, user_prompt).strip()
    except Exception as exc:  # pragma: no cover - depends on optional network/API setup.
        return f"[answer_generation_failed] {exc}"


def _reference_metrics(candidate_text: str, reference_answer: Any) -> Dict[str, Any]:
    reference = "" if reference_answer is None else str(reference_answer)
    candidate = "" if candidate_text is None else str(candidate_text)
    reference_terms = Counter(_score_tokens(reference))
    candidate_terms = Counter(_score_tokens(candidate))
    if not reference_terms:
        return {
            "exact_contains": False,
            "matched_reference_tokens": 0,
            "reference_tokens": 0,
            "candidate_tokens": sum(candidate_terms.values()),
            "precision": 0.0,
            "recall": 0.0,
            "f1": 0.0,
        }

    matched = sum((reference_terms & candidate_terms).values())
    reference_count = sum(reference_terms.values())
    candidate_count = sum(candidate_terms.values())
    precision = matched / candidate_count if candidate_count else 0.0
    recall = matched / reference_count if reference_count else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "exact_contains": bool(reference.strip()) and _normalize(reference) in _normalize(candidate),
        "matched_reference_tokens": matched,
        "reference_tokens": reference_count,
        "candidate_tokens": candidate_count,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
    }


def _best_modes(metrics_by_mode: Dict[str, Dict[str, Any]], key: str) -> list[str]:
    if not metrics_by_mode:
        return []
    best = max(float(metrics.get(key, 0.0)) for metrics in metrics_by_mode.values())
    return [
        mode for mode, metrics in metrics_by_mode.items()
        if float(metrics.get(key, 0.0)) == best
    ]


def _new_summary() -> Dict[str, Any]:
    return {
        "examples": 0,
        "verification_changed_retrieval": 0,
        "context_recall_total": {mode: 0.0 for mode in BASELINE_MODES},
        "context_f1_total": {mode: 0.0 for mode in BASELINE_MODES},
        "answer_recall_total": {mode: 0.0 for mode in BASELINE_MODES},
        "answer_f1_total": {mode: 0.0 for mode in BASELINE_MODES},
        "context_recall_wins": {mode: 0 for mode in BASELINE_MODES},
        "context_f1_wins": {mode: 0 for mode in BASELINE_MODES},
        "answer_recall_wins": {mode: 0 for mode in BASELINE_MODES},
        "answer_f1_wins": {mode: 0 for mode in BASELINE_MODES},
        "categories": {},
    }


def _update_summary(summary: Dict[str, Any], record: Dict[str, Any]) -> None:
    _update_summary_bucket(summary, record)
    category = str(record.get("benchmark_category") or "UNKNOWN")
    category_bucket = summary["categories"].setdefault(category, _new_summary_bucket())
    _update_summary_bucket(category_bucket, record)


def _new_summary_bucket() -> Dict[str, Any]:
    return {
        "examples": 0,
        "verification_changed_retrieval": 0,
        "context_recall_total": {mode: 0.0 for mode in BASELINE_MODES},
        "context_f1_total": {mode: 0.0 for mode in BASELINE_MODES},
        "answer_recall_total": {mode: 0.0 for mode in BASELINE_MODES},
        "answer_f1_total": {mode: 0.0 for mode in BASELINE_MODES},
        "context_recall_wins": {mode: 0 for mode in BASELINE_MODES},
        "context_f1_wins": {mode: 0 for mode in BASELINE_MODES},
        "answer_recall_wins": {mode: 0 for mode in BASELINE_MODES},
        "answer_f1_wins": {mode: 0 for mode in BASELINE_MODES},
    }


def _update_summary_bucket(bucket: Dict[str, Any], record: Dict[str, Any]) -> None:
    bucket["examples"] += 1
    if record.get("verification_changed_retrieval"):
        bucket["verification_changed_retrieval"] += 1
    context_metrics = record.get("context_reference_metrics", {})
    answer_metrics = record.get("answer_reference_metrics", {})
    for mode in BASELINE_MODES:
        bucket["context_recall_total"][mode] += float(context_metrics.get(mode, {}).get("recall", 0.0))
        bucket["context_f1_total"][mode] += float(context_metrics.get(mode, {}).get("f1", 0.0))
        bucket["answer_recall_total"][mode] += float(answer_metrics.get(mode, {}).get("recall", 0.0))
        bucket["answer_f1_total"][mode] += float(answer_metrics.get(mode, {}).get("f1", 0.0))
    for mode in record.get("context_recall_winners", []):
        bucket["context_recall_wins"][mode] += 1
    for mode in record.get("context_f1_winners", []):
        bucket["context_f1_wins"][mode] += 1
    for mode in record.get("answer_recall_winners", []):
        bucket["answer_recall_wins"][mode] += 1
    for mode in record.get("answer_f1_winners", []):
        bucket["answer_f1_wins"][mode] += 1


def _finalize_summary(summary: Dict[str, Any]) -> Dict[str, Any]:
    result = _finalize_summary_bucket(summary)
    category_summaries = {
        category: _finalize_summary_bucket(bucket)
        for category, bucket in sorted(summary.get("categories", {}).items())
    }
    result["benchmark_categories"] = category_summaries
    result["leaderboard_context_f1"] = _leaderboard_scores(category_summaries, "context_average_f1")
    result["leaderboard_context_recall"] = _leaderboard_scores(category_summaries, "context_average_recall")
    result["leaderboard_answer_f1"] = _leaderboard_scores(category_summaries, "answer_average_f1")
    result["leaderboard_answer_recall"] = _leaderboard_scores(category_summaries, "answer_average_recall")
    return result


def _finalize_summary_bucket(bucket: Dict[str, Any]) -> Dict[str, Any]:
    examples = max(int(bucket["examples"]), 1)
    return {
        "examples": bucket["examples"],
        "verification_changed_retrieval": bucket["verification_changed_retrieval"],
        "context_average_recall": {
            mode: round(total / examples, 4)
            for mode, total in bucket["context_recall_total"].items()
        },
        "context_average_f1": {
            mode: round(total / examples, 4)
            for mode, total in bucket["context_f1_total"].items()
        },
        "answer_average_recall": {
            mode: round(total / examples, 4)
            for mode, total in bucket["answer_recall_total"].items()
        },
        "answer_average_f1": {
            mode: round(total / examples, 4)
            for mode, total in bucket["answer_f1_total"].items()
        },
        "context_recall_wins": bucket["context_recall_wins"],
        "context_f1_wins": bucket["context_f1_wins"],
        "answer_recall_wins": bucket["answer_recall_wins"],
        "answer_f1_wins": bucket["answer_f1_wins"],
    }


def _leaderboard_scores(category_summaries: Dict[str, Dict[str, Any]], metric_key: str) -> Dict[str, Dict[str, float]]:
    leaderboard = {
        mode: {f"{category}_score": 0.0 for category in BENCHMARK_CATEGORIES}
        for mode in BASELINE_MODES
    }
    for category, category_summary in category_summaries.items():
        if category not in BENCHMARK_CATEGORIES:
            continue
        metric = category_summary.get(metric_key, {})
        for mode in BASELINE_MODES:
            leaderboard[mode][f"{category}_score"] = float(metric.get(mode, 0.0))
    return leaderboard


def _score_tokens(text: str) -> Iterable[str]:
    for token in re.findall(r"[A-Za-z0-9_]+", text.lower()):
        if len(token) > 2 and token not in SCORE_STOPWORDS:
            yield token


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", str(text)).strip().lower()


def _benchmark_category(domain: Any, task_type: Any = None) -> str:
    normalized_domain = _normalize_category_key(domain)
    if normalized_domain in DOMAIN_CATEGORY_ALIASES:
        return DOMAIN_CATEGORY_ALIASES[normalized_domain]

    normalized_task = _normalize_category_key(task_type)
    if normalized_task in {"SPIDER2"}:
        return "TEXT2SQL"
    if normalized_task in {"SWEBENCH"}:
        return "SOFTWARE"
    if normalized_task in {"WEBARENA"}:
        return "WEB"
    if normalized_task in {"ALFWORLD"}:
        return "EMBODIED_AI"
    if normalized_task in {"GAIA_LEVEL1", "GAIA_LEVEL2", "GAIA_LEVEL3"}:
        return "OPENWORLD_QA"
    if normalized_task in {"BABAISAI", "CRAFTER", "MINIHACK", "2048", "CANDY_CRUSH"}:
        return "GAME"
    return normalized_domain or normalized_task or "UNKNOWN"


def _normalize_category_key(value: Any) -> str:
    return re.sub(r"[^A-Z0-9]+", "_", str(value or "").strip().upper()).strip("_")


if __name__ == "__main__":
    main()
