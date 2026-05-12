#!/usr/bin/env python3
"""Compare deterministic and semantic verifier variants on an AMA subset."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import replace
import json
import re
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from causalmem.amabench import first_present, format_trajectory, iter_questions, read_jsonl
from causalmem.chunker import count_tokens
from causalmem.evaluation import reference_metrics
from causalmem.llm_client import DEFAULT_OPENAI_MODEL, CachedOpenAIClient
from causalmem.method import CausalMemMethod
from causalmem.retriever import retrieve_details
from causalmem.schemas import GRAPH_RETRIEVAL_RELATIONS, CausalEdge, CausalMemory
from causalmem.semantic_verifier import SEMANTIC_VERIFIER_NAME, verify_edges_semantically
from causalmem.verifier import CHEAP_VERIFIER_NAME


IMPROVED_VERIFIER_NAME = "deterministic_improved"
REFERENCE_VERIFIER_NAME = SEMANTIC_VERIFIER_NAME


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=ROOT / "data/test/open_end_qa_set.jsonl")
    parser.add_argument("--output-root", type=Path, default=ROOT / "results/verifier_comparison")
    parser.add_argument("--run-id", default="")
    parser.add_argument("--limit", type=int, default=4)
    parser.add_argument("--episode-start", type=int, default=0)
    parser.add_argument("--episode-limit", type=int, default=None)
    parser.add_argument("--questions-per-episode", type=int, default=1)
    parser.add_argument("--max-turns", type=int, default=None)
    parser.add_argument("--max-total-tokens", type=int, default=None)
    parser.add_argument("--top-k-events", type=int, default=5)
    parser.add_argument("--max-edges", type=int, default=8)
    parser.add_argument("--include-medium", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--use-construction-llm", action="store_true")
    parser.add_argument("--construction-model", default=DEFAULT_OPENAI_MODEL)
    parser.add_argument("--semantic-model", default=DEFAULT_OPENAI_MODEL)
    parser.add_argument(
        "--semantic-edge-limit",
        type=int,
        default=0,
        help="Maximum graph-retrieval edges judged by the semantic verifier per episode. Use 0 for all.",
    )
    parser.add_argument(
        "--semantic-reference-run",
        type=Path,
        default=None,
        help="Reuse semantic verifier decisions from an existing verifier_comparison run instead of calling the LLM.",
    )
    parser.add_argument("--no-semantic-llm", action="store_true")
    parser.add_argument(
        "--balanced",
        action="store_true",
        help="Sample QA examples round-robin across benchmark category and question type.",
    )
    parser.add_argument("--per-category", type=int, default=2)
    parser.add_argument("--include-improved", action=argparse.BooleanOptionalAction, default=False)
    args = parser.parse_args()

    run_id = args.run_id or time.strftime("verifier_comparison_%Y%m%dT%H%M%SZ", time.gmtime())
    output_dir = args.output_root / run_id
    output_dir.mkdir(parents=True, exist_ok=False)
    if args.semantic_reference_run is not None:
        _copy_reference_cache(args.semantic_reference_run, output_dir, "construction_openai_cache.jsonl")
    construction_cache_path = output_dir / "construction_openai_cache.jsonl"

    method = CausalMemMethod(
        use_llm=bool(args.use_construction_llm),
        model=args.construction_model,
        cache_path=str(construction_cache_path),
    )
    semantic_client = None if args.no_semantic_llm or args.semantic_reference_run is not None else CachedOpenAIClient(
        model=args.semantic_model,
        cache_path=output_dir / "semantic_openai_cache.jsonl",
    )
    reference_semantic = (
        _reference_semantic_by_episode(args.semantic_reference_run)
        if args.semantic_reference_run is not None
        else {}
    )

    started = time.perf_counter()
    records: List[Dict[str, Any]] = []
    episode_summaries: List[Dict[str, Any]] = []
    selected = _selected_examples(args)
    memory_cache: Dict[int, Dict[str, Any]] = {}

    records_path = output_dir / "records.jsonl"
    with records_path.open("w", encoding="utf-8") as out:
        for row in selected:
            if len(records) >= args.limit:
                break
            episode_index = int(row["episode_index"])
            episode = row["episode"]
            category = str(row["benchmark_category"])

            if episode_index not in memory_cache:
                print(f"[episode {episode_index}] constructing deterministic memory", flush=True)
                construction_started = time.perf_counter()
                memory = method.memory_construction(_episode_trajectory_text(episode), task=str(episode.get("task", "")))
                construction_ms = _elapsed_ms(construction_started)

                semantic_started = time.perf_counter()
                if args.semantic_reference_run is not None:
                    print(f"[episode {episode_index}] loading semantic verifier reference", flush=True)
                    semantic_reference = reference_semantic.get(episode_index)
                    if semantic_reference is None:
                        raise ValueError(
                            f"Semantic reference run {args.semantic_reference_run} has no episode {episode_index}."
                        )
                    semantic_memory = _semantic_memory_from_reference(memory, semantic_reference)
                    semantic_ms = float(semantic_reference.get("semantic_ms", 0.0) or 0.0)
                else:
                    print(f"[episode {episode_index}] running semantic verifier", flush=True)
                    semantic_memory = _semantic_memory(
                        memory,
                        semantic_client=semantic_client,
                        semantic_edge_limit=args.semantic_edge_limit,
                    )
                    semantic_ms = _elapsed_ms(semantic_started)
                improved_memory = _improved_deterministic_memory(memory, semantic_memory) if args.include_improved else None
                edge_reference = _edge_reference_rows(memory, semantic_memory, improved_memory)
                episode_summary = {
                    "episode_index": episode_index,
                    "benchmark_category": category,
                    "construction_ms": construction_ms,
                    "semantic_verification_ms": semantic_ms,
                    "cheap_edge_summary": _edge_summary(memory.edges),
                    "semantic_edge_summary": _edge_summary(semantic_memory.edges),
                    "improved_edge_summary": _edge_summary(improved_memory.edges) if improved_memory else {},
                    "edge_reference_metrics": _edge_reference_metrics(edge_reference),
                    "edge_reference_rows": edge_reference,
                }
                episode_summaries.append(episode_summary)
                memory_cache[episode_index] = {
                    "memory": memory,
                    "semantic_memory": semantic_memory,
                    "improved_memory": improved_memory,
                    "edge_reference": edge_reference,
                    "construction_ms": construction_ms,
                    "semantic_ms": semantic_ms,
                }

            cached = memory_cache[episode_index]
            qa = row["qa"]
            question = str(qa.get("question", ""))
            if not question:
                continue
            reference_answer = first_present(qa, "answer", "reference_answer", "gold_answer")
            record = _evaluate_question(
                index=len(records),
                episode=episode,
                episode_index=episode_index,
                qa=qa,
                qa_index=int(row["qa_index"]),
                question=question,
                reference_answer=reference_answer,
                cheap_memory=cached["memory"],
                semantic_memory=cached["semantic_memory"],
                improved_memory=cached["improved_memory"],
                edge_reference_rows=cached["edge_reference"],
                top_k_events=args.top_k_events,
                max_edges=args.max_edges,
                include_medium=args.include_medium,
                construction_ms=float(cached["construction_ms"]),
                semantic_ms=float(cached["semantic_ms"]),
            )
            out.write(json.dumps(record, sort_keys=True) + "\n")
            out.flush()
            records.append(record)

    summary = _summarize(records, episode_summaries, elapsed_seconds=_elapsed_seconds(started))
    _write_json(output_dir / "summary.json", summary)
    _write_json(output_dir / "run_config.json", _jsonable_config(args, run_id, output_dir))
    _write_text(output_dir / "summary.md", _summary_markdown(summary, output_dir))
    _write_json(output_dir / "episode_summaries.json", {"episodes": episode_summaries})
    _write_json(output_dir / "sample_plan.json", _selection_summary(selected[: len(records)]))
    print(f"Wrote verifier comparison eval to {output_dir}")
    print(json.dumps(summary["conditions"], indent=2, sort_keys=True))


def _semantic_memory(
    memory: CausalMemory,
    *,
    semantic_client: Any | None,
    semantic_edge_limit: int,
) -> CausalMemory:
    candidates = [
        edge for edge in memory.edges
        if edge.relation in GRAPH_RETRIEVAL_RELATIONS
    ]
    if semantic_edge_limit > 0:
        candidates = candidates[:semantic_edge_limit]
    semantic_edges = verify_edges_semantically(
        candidates,
        memory.events,
        memory.raw_trajectory,
        nodes=memory.nodes,
        llm_client=semantic_client,
    )
    semantic_by_key = {_edge_key(edge): edge for edge in semantic_edges}
    return replace(
        memory,
        edges=[
            semantic_by_key[_edge_key(edge)] if _edge_key(edge) in semantic_by_key else _unjudged_semantic_edge(edge)
            for edge in memory.edges
        ],
    )


def _unjudged_semantic_edge(edge: CausalEdge) -> CausalEdge:
    metadata = dict(edge.metadata)
    metadata.update(
        {
            "semantic_verifier": {
                "name": SEMANTIC_VERIFIER_NAME,
                "version": "v1",
                "label": "unjudged",
                "confidence": edge.confidence,
                "score": edge.score,
                "rejected": edge.confidence == "rejected",
                "rejection_reason": "",
                "rationale": "Edge was outside the semantic verifier limit for this run.",
                "cited_evidence": [],
                "evidence_gaps": [],
                "relation_assessment": "",
            },
            "semantic_judged": False,
        }
    )
    return replace(edge, metadata=metadata)


def _semantic_memory_from_reference(
    memory: CausalMemory,
    reference: Mapping[str, Any],
) -> CausalMemory:
    semantic_edges_by_key = {
        tuple(item.get("edge_key", [])): item.get("semantic_edge")
        for item in reference.get("edges", [])
        if isinstance(item, Mapping)
    }
    semantic_edges = []
    for edge in memory.edges:
        semantic_edge = semantic_edges_by_key.get(_edge_key(edge))
        if isinstance(semantic_edge, Mapping):
            semantic_edges.append(CausalEdge.from_dict(semantic_edge))
        else:
            semantic_edges.append(_unjudged_semantic_edge(edge))
    return replace(memory, edges=semantic_edges)


def _reference_semantic_by_episode(path: Path) -> Dict[int, Dict[str, Any]]:
    records_path = path / "records.jsonl"
    if not records_path.exists():
        raise FileNotFoundError(f"Semantic reference records not found: {records_path}")
    references: Dict[int, Dict[str, Any]] = {}
    for record in _read_jsonl(records_path):
        episode_index = int(record.get("episode_index"))
        if episode_index in references:
            continue
        semantic = record.get("conditions", {}).get(SEMANTIC_VERIFIER_NAME, {})
        if not isinstance(semantic, Mapping):
            continue
        edges = []
        for edge in semantic.get("all_edges", []):
            if not isinstance(edge, Mapping):
                continue
            edge_obj = CausalEdge.from_dict(edge)
            edges.append({"edge_key": _edge_key(edge_obj), "semantic_edge": edge})
        references[episode_index] = {
            "semantic_ms": float(semantic.get("verification_ms", 0.0) or 0.0),
            "edges": edges,
        }
    return references


def _copy_reference_cache(reference_run: Path, output_dir: Path, filename: str) -> None:
    source = reference_run / filename
    if source.exists():
        shutil.copy2(source, output_dir / filename)


def _read_jsonl(path: Path) -> Iterable[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            yield json.loads(line)


def _selected_examples(args: argparse.Namespace) -> List[Dict[str, Any]]:
    if args.balanced:
        return _selected_examples_balanced(args)

    selected: List[Dict[str, Any]] = []
    per_category_counts: Counter[str] = Counter()
    processed = 0
    for episode_index, episode in enumerate(read_jsonl(args.input)):
        if episode_index < args.episode_start:
            continue
        trajectory = first_present(episode, "trajectory", "traj", "traj_text", "trajectory_text", "history")
        if not trajectory:
            continue
        if not _episode_within_size_limits(episode, args):
            continue
        category = _episode_category(episode)
        if args.balanced and per_category_counts[category] >= max(int(args.per_category), 1):
            continue
        per_category_counts[category] += 1
        processed += 1
        for qa_index, qa in enumerate(iter_questions(episode, args.questions_per_episode)):
            selected.append(_selection_row(episode, episode_index, category, qa, qa_index))
            if len(selected) >= max(int(args.limit), 1):
                return selected
        if args.episode_limit is not None and processed >= args.episode_limit:
            break
    return selected


def _selected_examples_balanced(args: argparse.Namespace) -> List[Dict[str, Any]]:
    grouped: Dict[tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
    processed = 0
    for episode_index, episode in enumerate(read_jsonl(args.input)):
        if episode_index < args.episode_start:
            continue
        trajectory = first_present(episode, "trajectory", "traj", "traj_text", "trajectory_text", "history")
        if not trajectory:
            continue
        if not _episode_within_size_limits(episode, args):
            continue
        category = _episode_category(episode)
        for qa_index, qa in enumerate(iter_questions(episode, None)):
            question = str(qa.get("question", ""))
            if not question:
                continue
            question_type = str(qa.get("type") or qa.get("question_type") or "unknown")
            grouped[(category, question_type)].append(
                _selection_row(episode, episode_index, category, qa, qa_index)
            )
        processed += 1
        if args.episode_limit is not None and processed >= args.episode_limit:
            break

    selected: List[Dict[str, Any]] = []
    offsets = {key: 0 for key in sorted(grouped)}
    category_counts: Counter[str] = Counter()
    per_category = max(int(args.per_category), 1)
    limit = max(int(args.limit), 1)
    while len(selected) < limit and offsets:
        made_progress = False
        for key in list(offsets):
            rows = grouped[key]
            offset = offsets[key]
            category, _question_type = key
            if offset >= len(rows):
                offsets.pop(key, None)
                continue
            offsets[key] = offset + 1
            if category_counts[category] >= per_category:
                made_progress = True
                continue
            selected.append(dict(rows[offset]))
            category_counts[category] += 1
            made_progress = True
            if len(selected) >= limit:
                break
        if not made_progress:
            break
    return selected


def _selection_row(
    episode: Mapping[str, Any],
    episode_index: int,
    category: str,
    qa: Mapping[str, Any],
    qa_index: int,
) -> Dict[str, Any]:
    return {
        "episode": episode,
        "episode_index": episode_index,
        "episode_id": episode.get("episode_id", episode_index),
        "benchmark_category": category,
        "task_type": episode.get("task_type"),
        "domain": episode.get("domain"),
        "qa": qa,
        "qa_index": qa_index,
        "question_type": qa.get("type") or qa.get("question_type"),
        "question_uuid": qa.get("question_uuid"),
        "question": qa.get("question", ""),
    }


def _episode_within_size_limits(episode: Mapping[str, Any], args: argparse.Namespace) -> bool:
    max_turns = args.max_turns
    max_total_tokens = args.max_total_tokens
    if max_turns is None and max_total_tokens is None:
        return True
    trajectory = first_present(episode, "trajectory", "traj", "traj_text", "trajectory_text", "history")
    if max_turns is not None and _episode_turn_count(trajectory) > int(max_turns):
        return False
    if max_total_tokens is not None and count_tokens(format_trajectory(trajectory)) > int(max_total_tokens):
        return False
    return True


def _episode_turn_count(trajectory: Any) -> int:
    if isinstance(trajectory, list):
        return len(trajectory)
    text = str(trajectory or "")
    matches = re.findall(r"(?m)^Turn\s+\d+", text)
    return len(matches) if matches else 1


def _episode_category(episode: Mapping[str, Any]) -> str:
    return str(
        episode.get("task_type")
        or episode.get("domain")
        or episode.get("category")
        or "uncategorized"
    )


def _episode_trajectory_text(episode: Mapping[str, Any]) -> str:
    trajectory = first_present(episode, "trajectory", "traj", "traj_text", "trajectory_text", "history")
    return format_trajectory(trajectory)


def _improved_deterministic_memory(memory: CausalMemory, semantic_memory: CausalMemory) -> CausalMemory:
    _ = semantic_memory
    return replace(
        memory,
        edges=[
            _deterministic_improved_edge(edge)
            for edge in memory.edges
        ],
    )


def _deterministic_improved_edge(edge: CausalEdge) -> CausalEdge:
    metadata = dict(edge.metadata)
    flags = dict(edge.verifier_flags)
    reason = str(metadata.get("rejection_reason", ""))

    decision = {
        "name": IMPROVED_VERIFIER_NAME,
        "version": str(metadata.get("verifier_version", "")),
        "confidence": edge.confidence,
        "score": int(edge.score),
        "rejected": edge.confidence == "rejected",
        "rejection_reason": reason,
    }
    decisions = []
    if isinstance(metadata.get("verifier_decision"), dict):
        decisions.append(dict(metadata["verifier_decision"]))
    decisions.append(decision)
    metadata.update(
        {
            "verifier_name": IMPROVED_VERIFIER_NAME,
            "verifier_version": str(metadata.get("verifier_version", "")),
            "verifier_decision": decision,
            "verifier_decisions": decisions,
        }
    )
    if edge.confidence == "rejected":
        metadata["rejected_by_verifier"] = IMPROVED_VERIFIER_NAME
        metadata["rejection_reason"] = reason or "improved_rejected"
    else:
        metadata.pop("rejected_by_verifier", None)
        metadata.pop("rejection_reason", None)
    return replace(edge, metadata=metadata, verifier_flags=flags)


def _edge_reference_rows(
    cheap_memory: CausalMemory,
    semantic_memory: CausalMemory,
    improved_memory: CausalMemory | None,
) -> List[Dict[str, Any]]:
    semantic_by_key = {_edge_key(edge): edge for edge in semantic_memory.edges}
    improved_by_key = {_edge_key(edge): edge for edge in (improved_memory.edges if improved_memory else [])}
    rows: List[Dict[str, Any]] = []
    for cheap_edge in cheap_memory.edges:
        semantic_edge = semantic_by_key.get(_edge_key(cheap_edge))
        improved_edge = improved_by_key.get(_edge_key(cheap_edge))
        row = {
            "edge_key": list(_edge_key(cheap_edge)),
            "source": cheap_edge.source,
            "target": cheap_edge.target,
            "relation": cheap_edge.relation,
            "evidence": cheap_edge.evidence,
            "semantic": _edge_decision_payload(semantic_edge),
            CHEAP_VERIFIER_NAME: _edge_decision_payload(cheap_edge),
        }
        if improved_edge is not None:
            row[IMPROVED_VERIFIER_NAME] = _edge_decision_payload(improved_edge)
        row["cheap_agrees_with_semantic_rejection"] = _same_rejection(row[CHEAP_VERIFIER_NAME], row["semantic"])
        if improved_edge is not None:
            row["improved_agrees_with_semantic_rejection"] = _same_rejection(row[IMPROVED_VERIFIER_NAME], row["semantic"])
        rows.append(row)
    return rows


def _edge_decision_payload(edge: CausalEdge | None) -> Dict[str, Any]:
    if edge is None:
        return {
            "confidence": "missing",
            "rejected": False,
            "score": 0,
            "rejection_reason": "missing_edge",
            "verifier_name": "missing",
        }
    decision = edge.metadata.get("verifier_decision")
    semantic = edge.metadata.get("semantic_verifier")
    if isinstance(semantic, dict) and edge.metadata.get("verifier_name") == SEMANTIC_VERIFIER_NAME:
        decision = semantic
    payload: Dict[str, Any] = {
        "confidence": edge.confidence,
        "rejected": edge.confidence == "rejected",
        "score": edge.score,
        "rejection_reason": edge.metadata.get("rejection_reason", ""),
        "verifier_name": edge.metadata.get("verifier_name", ""),
        "flags": edge.verifier_flags,
        "metadata": edge.metadata,
        "judged": bool(edge.metadata.get("semantic_judged", True)),
    }
    if isinstance(decision, dict):
        payload.update(
            {
                "label": decision.get("label"),
                "rationale": decision.get("rationale", ""),
                "cited_evidence": decision.get("cited_evidence", []),
                "evidence_gaps": decision.get("evidence_gaps", []),
                "relation_assessment": decision.get("relation_assessment", ""),
                "decision": decision,
            }
        )
        payload["rejected"] = bool(decision.get("rejected", payload["rejected"]))
        payload["rejection_reason"] = decision.get("rejection_reason", payload["rejection_reason"])
    return payload


def _same_rejection(candidate: Mapping[str, Any], reference: Mapping[str, Any]) -> bool:
    return bool(candidate.get("rejected")) == bool(reference.get("rejected"))


def _edge_reference_metrics(rows: List[Dict[str, Any]], condition: str | None = None) -> Dict[str, Any]:
    conditions = [condition] if condition else [CHEAP_VERIFIER_NAME, IMPROVED_VERIFIER_NAME]
    by_condition: Dict[str, Any] = {}
    for name in conditions:
        if name == SEMANTIC_VERIFIER_NAME:
            continue
        candidates = [row for row in rows if isinstance(row.get(name), dict)]
        if not candidates:
            continue
        by_condition[name] = _condition_reference_metrics(candidates, name)
    if condition:
        return by_condition.get(condition, {})
    return by_condition


def _condition_reference_metrics(rows: List[Dict[str, Any]], condition: str) -> Dict[str, Any]:
    tp = fp = fn = tn = 0
    relation_counts: Dict[str, Counter[str]] = {}
    false_accepts: List[Dict[str, Any]] = []
    false_rejects: List[Dict[str, Any]] = []
    reason_counts: Counter[str] = Counter()
    for row in rows:
        if not bool(row.get("semantic", {}).get("judged", True)):
            continue
        reference_rejected = bool(row.get("semantic", {}).get("rejected"))
        candidate_rejected = bool(row.get(condition, {}).get("rejected"))
        relation = str(row.get("relation", "unknown"))
        relation_bucket = relation_counts.setdefault(relation, Counter())
        reason = str(row.get(condition, {}).get("rejection_reason") or "accepted")
        reason_counts[reason] += 1
        if candidate_rejected and reference_rejected:
            tp += 1
            relation_bucket["true_reject"] += 1
        elif candidate_rejected and not reference_rejected:
            fp += 1
            relation_bucket["false_reject"] += 1
            false_rejects.append(_compact_edge_row(row, condition))
        elif not candidate_rejected and reference_rejected:
            fn += 1
            relation_bucket["false_accept"] += 1
            false_accepts.append(_compact_edge_row(row, condition))
        else:
            tn += 1
            relation_bucket["true_accept"] += 1
    precision = _safe_div(tp, tp + fp)
    recall = _safe_div(tp, tp + fn)
    f1 = _safe_div(2 * precision * recall, precision + recall)
    return {
        "reference": REFERENCE_VERIFIER_NAME,
        "condition": condition,
        "edge_count": len(rows),
        "judged_edge_count": tp + fp + fn + tn,
        "true_reject": tp,
        "false_reject": fp,
        "false_accept": fn,
        "true_accept": tn,
        "rejection_precision": round(precision, 4),
        "rejection_recall": round(recall, 4),
        "rejection_f1": round(f1, 4),
        "false_accept_edges": false_accepts[:20],
        "false_reject_edges": false_rejects[:20],
        "confusion_by_relation": {key: dict(value) for key, value in sorted(relation_counts.items())},
        "rejection_reasons": dict(reason_counts),
    }


def _compact_edge_row(row: Mapping[str, Any], condition: str) -> Dict[str, Any]:
    candidate = row.get(condition, {})
    semantic = row.get("semantic", {})
    return {
        "source": row.get("source"),
        "target": row.get("target"),
        "relation": row.get("relation"),
        "evidence": row.get("evidence"),
        "candidate_confidence": candidate.get("confidence") if isinstance(candidate, Mapping) else None,
        "candidate_reason": candidate.get("rejection_reason") if isinstance(candidate, Mapping) else None,
        "semantic_label": semantic.get("label") if isinstance(semantic, Mapping) else None,
        "semantic_reason": semantic.get("rejection_reason") if isinstance(semantic, Mapping) else None,
        "semantic_rationale": semantic.get("rationale") if isinstance(semantic, Mapping) else None,
        "semantic_evidence_gaps": semantic.get("evidence_gaps") if isinstance(semantic, Mapping) else None,
    }


def _aggregate_edge_reference_metrics(episode_summaries: List[Dict[str, Any]]) -> Dict[str, Any]:
    rows: List[Dict[str, Any]] = []
    for episode in episode_summaries:
        rows.extend(episode.get("edge_reference_rows", []))
    return _edge_reference_metrics(rows)


def _safe_div(numerator: float, denominator: float) -> float:
    return float(numerator) / float(denominator) if denominator else 0.0


def _evaluate_question(
    *,
    index: int,
    episode: Mapping[str, Any],
    episode_index: int,
    qa: Mapping[str, Any],
    qa_index: int,
    question: str,
    reference_answer: Any,
    cheap_memory: CausalMemory,
    semantic_memory: CausalMemory,
    improved_memory: CausalMemory | None,
    edge_reference_rows: List[Dict[str, Any]],
    top_k_events: int,
    max_edges: int,
    include_medium: bool,
    construction_ms: float,
    semantic_ms: float,
) -> Dict[str, Any]:
    conditions: Dict[str, Dict[str, Any]] = {}
    memories: List[tuple[str, CausalMemory, float]] = [(CHEAP_VERIFIER_NAME, cheap_memory, 0.0)]
    if improved_memory is not None:
        memories.append((IMPROVED_VERIFIER_NAME, improved_memory, 0.0))
    memories.append((SEMANTIC_VERIFIER_NAME, semantic_memory, semantic_ms))
    for name, memory, verification_ms in memories:
        started = time.perf_counter()
        details = retrieve_details(
            memory,
            question,
            mode="verified_graph",
            top_k=top_k_events,
            include_medium=include_medium,
            max_edges=max_edges,
        )
        retrieval_ms = _elapsed_ms(started)
        all_edges = [edge.to_dict() for edge in memory.edges]
        all_rejected_edges = [edge.to_dict() for edge in memory.edges if edge.confidence == "rejected"]
        all_accepted_edges = [edge.to_dict() for edge in memory.edges if edge.confidence != "rejected"]
        conditions[name] = {
            "context": details["context"],
            "context_length": details["context_length"],
            "context_reference_metrics": reference_metrics(details["context"], reference_answer),
            "answer_reference_metrics": {},
            "retrieval_ms": retrieval_ms,
            "construction_ms": construction_ms,
            "verification_ms": verification_ms,
            "edge_count": len(details.get("edges", [])),
            "filtered_edge_count": len(details.get("filtered_edges", [])),
            "edges": details.get("edges", []),
            "filtered_edges": details.get("filtered_edges", []),
            "all_edge_count": len(all_edges),
            "all_rejected_edge_count": len(all_rejected_edges),
            "all_edges": all_edges,
            "all_accepted_edges": all_accepted_edges,
            "all_rejected_edges": all_rejected_edges,
            "verifier_edge_summary": _edge_summary(memory.edges),
            "edge_reference_metrics": _edge_reference_metrics(edge_reference_rows, condition=name),
        }
    return {
        "index": index,
        "episode_index": episode_index,
        "episode_id": episode.get("episode_id", episode_index),
        "qa_index": qa_index,
        "question_uuid": qa.get("question_uuid"),
        "question_type": qa.get("type") or qa.get("question_type"),
        "domain": episode.get("domain"),
        "task_type": episode.get("task_type"),
        "question": question,
        "reference_answer": reference_answer,
        "conditions": conditions,
        "edge_reference_rows": edge_reference_rows,
    }


def _selection_summary(selected: List[Dict[str, Any]]) -> Dict[str, Any]:
    return {
        "examples": len(selected),
        "by_category": dict(Counter(str(row.get("benchmark_category") or "unknown") for row in selected)),
        "by_question_type": dict(Counter(str(row.get("question_type") or "unknown") for row in selected)),
        "examples_selected": [
            {
                "episode_index": row.get("episode_index"),
                "episode_id": row.get("episode_id"),
                "qa_index": row.get("qa_index"),
                "benchmark_category": row.get("benchmark_category"),
                "question_type": row.get("question_type"),
                "task_type": row.get("task_type"),
                "question_uuid": row.get("question_uuid"),
                "question": row.get("question"),
            }
            for row in selected
        ],
    }


def _summarize(
    records: List[Dict[str, Any]],
    episode_summaries: List[Dict[str, Any]],
    *,
    elapsed_seconds: float,
) -> Dict[str, Any]:
    buckets: Dict[str, Dict[str, Any]] = {}
    for record in records:
        for condition, detail in record.get("conditions", {}).items():
            bucket = buckets.setdefault(condition, _new_bucket())
            bucket["examples"] += 1
            bucket["context_f1"] += float(detail["context_reference_metrics"].get("f1", 0.0))
            bucket["context_recall"] += float(detail["context_reference_metrics"].get("recall", 0.0))
            bucket["retrieval_ms"] += float(detail.get("retrieval_ms", 0.0))
            bucket["construction_ms"] += float(detail.get("construction_ms", 0.0))
            bucket["verification_ms"] += float(detail.get("verification_ms", 0.0))
            bucket["context_length"] += float(detail.get("context_length", 0.0))
            bucket["edge_count"] += float(detail.get("edge_count", 0.0))
            bucket["filtered_edge_count"] += float(detail.get("filtered_edge_count", 0.0))
            _merge_counter(bucket["confidence_counts"], detail["verifier_edge_summary"].get("confidence_counts", {}))
            _merge_counter(bucket["rejected_by"], detail["verifier_edge_summary"].get("rejected_by", {}))
            _merge_counter(bucket["rejection_reasons"], detail["verifier_edge_summary"].get("rejection_reasons", {}))
            edge_metrics = detail.get("edge_reference_metrics", {})
            if edge_metrics:
                bucket["edge_rejection_precision"] += float(edge_metrics.get("rejection_precision", 0.0))
                bucket["edge_rejection_recall"] += float(edge_metrics.get("rejection_recall", 0.0))
                bucket["edge_rejection_f1"] += float(edge_metrics.get("rejection_f1", 0.0))

    conditions = {
        condition: _finalize_bucket(bucket)
        for condition, bucket in sorted(buckets.items())
    }
    question_type_counts = Counter(
        str(record.get("question_type") or "unknown")
        for record in records
    )
    category_counts = Counter(
        str(record.get("domain") or record.get("task_type") or "unknown")
        for record in records
    )
    return {
        "examples": len(records),
        "episodes": len(episode_summaries),
        "elapsed_seconds": round(elapsed_seconds, 3),
        "question_types": dict(sorted(question_type_counts.items())),
        "categories": dict(sorted(category_counts.items())),
        "conditions": conditions,
        "construction_conditions": _construction_conditions(episode_summaries),
        "edge_reference_metrics": _aggregate_edge_reference_metrics(episode_summaries),
    }


def _new_bucket() -> Dict[str, Any]:
    return {
        "examples": 0,
        "context_f1": 0.0,
        "context_recall": 0.0,
        "retrieval_ms": 0.0,
        "construction_ms": 0.0,
        "verification_ms": 0.0,
        "context_length": 0.0,
        "edge_count": 0.0,
        "filtered_edge_count": 0.0,
        "confidence_counts": Counter(),
        "rejected_by": Counter(),
        "rejection_reasons": Counter(),
        "edge_rejection_precision": 0.0,
        "edge_rejection_recall": 0.0,
        "edge_rejection_f1": 0.0,
    }


def _finalize_bucket(bucket: Dict[str, Any]) -> Dict[str, Any]:
    examples = max(int(bucket["examples"]), 1)
    confidence_counts = dict(bucket["confidence_counts"])
    total_edges = max(sum(int(value) for value in confidence_counts.values()), 1)
    return {
        "examples": int(bucket["examples"]),
        "avg_context_f1": round(bucket["context_f1"] / examples, 4),
        "avg_context_recall": round(bucket["context_recall"] / examples, 4),
        "avg_answer_f1": 0.0,
        "avg_answer_recall": 0.0,
        "avg_retrieval_ms": round(bucket["retrieval_ms"] / examples, 3),
        "avg_construction_ms": round(bucket["construction_ms"] / examples, 3),
        "avg_verification_ms": round(bucket["verification_ms"] / examples, 3),
        "avg_context_length": round(bucket["context_length"] / examples, 1),
        "avg_edge_count": round(bucket["edge_count"] / examples, 2),
        "avg_filtered_edge_count": round(bucket["filtered_edge_count"] / examples, 2),
        "verifier_rejection_rate": round(float(confidence_counts.get("rejected", 0)) / total_edges, 4),
        "confidence_counts": confidence_counts,
        "rejected_by": dict(bucket["rejected_by"]),
        "rejection_reasons": dict(bucket["rejection_reasons"]),
        "edge_rejection_precision": round(bucket["edge_rejection_precision"] / examples, 4),
        "edge_rejection_recall": round(bucket["edge_rejection_recall"] / examples, 4),
        "edge_rejection_f1": round(bucket["edge_rejection_f1"] / examples, 4),
    }


def _construction_conditions(episode_summaries: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    episodes = max(len(episode_summaries), 1)
    construction_ms = sum(float(item.get("construction_ms", 0.0)) for item in episode_summaries)
    semantic_ms = sum(float(item.get("semantic_verification_ms", 0.0)) for item in episode_summaries)
    return {
        CHEAP_VERIFIER_NAME: {
            "episodes": len(episode_summaries),
            "avg_construction_ms": round(construction_ms / episodes, 3),
            "avg_verification_ms": 0.0,
        },
        SEMANTIC_VERIFIER_NAME: {
            "episodes": len(episode_summaries),
            "avg_construction_ms": round(construction_ms / episodes, 3),
            "avg_verification_ms": round(semantic_ms / episodes, 3),
        },
        IMPROVED_VERIFIER_NAME: {
            "episodes": len(episode_summaries),
            "avg_construction_ms": round(construction_ms / episodes, 3),
            "avg_verification_ms": 0.0,
        },
    }


def _edge_summary(edges: Iterable[CausalEdge]) -> Dict[str, Any]:
    confidence_counts: Counter[str] = Counter()
    rejected_by: Counter[str] = Counter()
    rejection_reasons: Counter[str] = Counter()
    for edge in edges:
        confidence_counts[str(edge.confidence)] += 1
        if edge.confidence != "rejected":
            continue
        verifier = str(edge.metadata.get("rejected_by_verifier") or edge.metadata.get("verifier_name") or "unknown")
        reason = str(edge.metadata.get("rejection_reason") or "unspecified")
        rejected_by[verifier] += 1
        rejection_reasons[reason] += 1
    return {
        "confidence_counts": dict(confidence_counts),
        "rejected_by": dict(rejected_by),
        "rejection_reasons": dict(rejection_reasons),
    }


def _merge_counter(target: Counter[str], values: Mapping[str, Any]) -> None:
    for key, value in values.items():
        target[str(key)] += int(value or 0)


def _edge_key(edge: CausalEdge) -> tuple[str, str, str, str]:
    return (edge.source, edge.target, edge.relation, edge.evidence)


def _elapsed_ms(started: float) -> float:
    return round((time.perf_counter() - started) * 1000, 3)


def _elapsed_seconds(started: float) -> float:
    return time.perf_counter() - started


def _write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _jsonable_config(args: argparse.Namespace, run_id: str, output_dir: Path) -> Dict[str, Any]:
    config: Dict[str, Any] = {}
    for key, value in vars(args).items():
        config[key] = str(value) if isinstance(value, Path) else value
    config.update({"run_id": run_id, "output_dir": str(output_dir)})
    return config


def _write_text(path: Path, text: str) -> None:
    path.write_text(text, encoding="utf-8")


def _summary_markdown(summary: Mapping[str, Any], output_dir: Path) -> str:
    lines = [
        "# Verifier Comparison Eval",
        "",
        f"- Output directory: `{output_dir}`",
        f"- Examples: {summary.get('examples', 0)}",
        f"- Episodes: {summary.get('episodes', 0)}",
        f"- Elapsed seconds: {summary.get('elapsed_seconds', 0)}",
        f"- Question types: `{json.dumps(summary.get('question_types', {}), sort_keys=True)}`",
        f"- Categories: `{json.dumps(summary.get('categories', {}), sort_keys=True)}`",
        "",
        "## Conditions",
        "",
        "| Condition | Context F1 | Context Recall | Retrieval ms | Verification ms | Rejection Rate | Edges | Filtered |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for condition, values in summary.get("conditions", {}).items():
        lines.append(
            "| {condition} | {context:.4f} | {recall:.4f} | {retrieval:.3f} | {verify:.3f} | {reject:.4f} | {edges:.2f} | {filtered:.2f} |".format(
                condition=condition,
                context=float(values.get("avg_context_f1", 0.0)),
                recall=float(values.get("avg_context_recall", 0.0)),
                retrieval=float(values.get("avg_retrieval_ms", 0.0)),
                verify=float(values.get("avg_verification_ms", 0.0)),
                reject=float(values.get("verifier_rejection_rate", 0.0)),
                edges=float(values.get("avg_edge_count", 0.0)),
                filtered=float(values.get("avg_filtered_edge_count", 0.0)),
            )
        )
    edge_metrics = summary.get("edge_reference_metrics", {})
    if edge_metrics:
        lines.extend(["", "## Edge Rejection Agreement vs Semantic Verifier", ""])
        for condition, values in edge_metrics.items():
            lines.extend(
                [
                    f"### {condition}",
                    "",
                    f"- Judged edges: {values.get('judged_edge_count', 0)} / {values.get('edge_count', 0)}",
                    f"- Rejection precision: {values.get('rejection_precision', 0)}",
                    f"- Rejection recall: {values.get('rejection_recall', 0)}",
                    f"- Rejection F1: {values.get('rejection_f1', 0)}",
                    f"- False accepts: {values.get('false_accept', 0)}",
                    f"- False rejects: {values.get('false_reject', 0)}",
                    "",
                ]
            )
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
