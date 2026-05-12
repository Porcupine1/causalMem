"""Dataset-level retrieval evaluation helpers."""

from __future__ import annotations

from collections import Counter
import hashlib
import json
import re
import time
from typing import Any, Dict, Iterable, List, Optional

from causalmem.baselines import BASELINE_MODES
from causalmem.llm_client import CachedOpenAIClient
from causalmem.memory_store import MemoryStore
from causalmem.retriever import RetrievalIndex, retrieve_details


ANSWER_SYSTEM_PROMPT = """Answer the question using only the provided retrieval context.
If the context is insufficient, say what is missing instead of guessing."""

ANSWER_USER_TEMPLATE = """Question:
{question}

Retrieval context:
{context}

Answer concisely."""

JUDGE_SYSTEM_PROMPT = """You are grading whether an answer matches a reference answer.
Return only JSON with keys: label, required_facts, satisfied_facts, missing_facts, contradictions, rationale.
label must be one of: correct, partial, incorrect.

First identify the atomic facts required by the reference answer. Then check the candidate answer against those facts.
- correct: all required facts are satisfied and there are no material contradictions.
- partial: at least one required fact is satisfied, but some required facts are missing or underspecified, with no material contradiction.
- incorrect: no required facts are satisfied, or the candidate contains a material contradiction.

Be strict about factual mismatches, but allow equivalent wording. Do not give extra credit for unsupported facts."""

JUDGE_USER_TEMPLATE = """Question:
{question}

Reference answer:
{reference_answer}

Candidate answer:
{candidate_answer}

Grade the candidate against the reference. Be strict about factual mismatches but allow equivalent wording."""

JUDGE_LABEL_SCORES = {
    "correct": 1.0,
    "partial": 0.5,
    "incorrect": 0.0,
}

SCORE_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "in",
    "is", "it", "of", "on", "or", "that", "the", "to", "was", "were", "with",
}


def evaluation_key(settings: Dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(settings, sort_keys=True).encode("utf-8")).hexdigest()


def run_evaluation(
    store: MemoryStore,
    dataset_id: str,
    space_id: Optional[str] = None,
    task_type: Optional[str] = None,
    question_type: Optional[str] = None,
    limit: Optional[int] = None,
    generate_answers: bool = False,
    top_k_events: int = 5,
    include_medium: bool = True,
    max_edges: int = 0,
    max_context_chars: Optional[int] = None,
    llm_client: Optional[Any] = None,
) -> tuple[str, List[Dict[str, Any]]]:
    # The settings hash is the cache contract. It includes filters, retrieval
    # knobs, and the current persisted memory signature.
    settings = {
        "dataset_id": dataset_id,
        "space_id": space_id or "All",
        "task_type": task_type or "All",
        "question_type": question_type or "All",
        "limit": int(limit) if limit else None,
        "generate_answers": bool(generate_answers),
        "top_k_events": int(top_k_events),
        "include_medium": bool(include_medium),
        "max_edges": int(max_edges),
        "max_context_chars": int(max_context_chars) if max_context_chars else None,
        "memory_build_signature": store.build_signature(dataset_id, space_id, task_type),
        "modes": list(BASELINE_MODES),
    }
    key = evaluation_key(settings)
    cached = store.load_evaluation_records(key)
    if cached:
        # Evaluation can be expensive when answer generation is enabled, so an
        # exact settings match returns cached rows.
        return key, cached

    client = llm_client or CachedOpenAIClient()
    records: List[Dict[str, Any]] = []
    memory_cache: Dict[int, Any] = {}
    index_cache: Dict[int, RetrievalIndex] = {}
    for idx, qa in enumerate(
        store.list_qa_pairs(
            dataset_id=dataset_id,
            space_id=space_id,
            task_type=task_type,
            question_type=question_type,
            limit=limit,
        )
    ):
        episode_index = int(qa["episode_index"])
        if episode_index not in memory_cache:
            memory_cache[episode_index] = store.load_memory(dataset_id, episode_index)
            index_cache[episode_index] = RetrievalIndex(memory_cache[episode_index])
        memory = memory_cache[episode_index]
        index = index_cache[episode_index]
        verifier_edge_summary = _verifier_edge_summary(memory)
        question = str(qa.get("question") or "")
        reference_answer = qa.get("answer")
        retrieval_details: Dict[str, Dict[str, Any]] = {}
        retrieval_timings_ms: Dict[str, float] = {}
        for mode in BASELINE_MODES:
            started = time.perf_counter()
            retrieval_details[mode] = retrieve_details(
                memory,
                question,
                mode=mode,
                top_k=top_k_events,
                include_medium=include_medium,
                max_edges=max_edges,
                max_context_chars=max_context_chars,
                index=index,
            )
            retrieval_timings_ms[mode] = round((time.perf_counter() - started) * 1000, 3)
        contexts = {mode: details["context"] for mode, details in retrieval_details.items()}
        context_budget_stats = {
            mode: {
                "budget": details.get("context_budget"),
                "truncated": details.get("context_truncated", False),
            }
            for mode, details in retrieval_details.items()
        }
        context_reference_metrics = {
            mode: reference_metrics(context, reference_answer)
            for mode, context in contexts.items()
        }
        answer_texts: Dict[str, str] = {}
        answer_reference_metrics: Dict[str, Dict[str, Any]] = {}
        if generate_answers:
            # Answer scoring is optional because it requires LLM calls and adds
            # another source of variance beyond retrieval quality.
            for mode, context in contexts.items():
                answer_texts[mode] = answer_from_context(client, question, context)
                answer_reference_metrics[mode] = reference_metrics(answer_texts[mode], reference_answer)

        record = {
            "index": idx,
            "dataset_id": dataset_id,
            "episode_index": qa.get("episode_index"),
            "episode_id": qa.get("episode_id"),
            "qa_index": qa.get("qa_index"),
            "question_uuid": qa.get("question_uuid"),
            "question_type": qa.get("question_type"),
            "benchmark_category": qa.get("space_id"),
            "task_type": qa.get("task_type"),
            "question": question,
            "reference_answer": reference_answer,
            "edge_counts": _json_field(qa.get("edge_counts_json"), {}),
            "verifier_edge_summary": verifier_edge_summary,
            "retrieved_context_chars": {mode: len(context) for mode, context in contexts.items()},
            "retrieval_edge_counts": {mode: len(details["edges"]) for mode, details in retrieval_details.items()},
            "filtered_edge_counts": {mode: len(details["filtered_edges"]) for mode, details in retrieval_details.items()},
            "retrieval_timings_ms": retrieval_timings_ms,
            "context_budget_stats": context_budget_stats,
            "verification_changed_retrieval": retrieval_signature(retrieval_details["unverified_graph"])
            != retrieval_signature(retrieval_details["verified_graph"]),
            "context_reference_metrics": context_reference_metrics,
            "context_recall_winners": best_modes(context_reference_metrics, "recall"),
            "context_f1_winners": best_modes(context_reference_metrics, "f1"),
            "contexts": contexts,
            "retrieval_details": retrieval_details,
        }
        if generate_answers:
            record["answers"] = answer_texts
            record["answer_reference_metrics"] = answer_reference_metrics
            record["answer_recall_winners"] = best_modes(answer_reference_metrics, "recall")
            record["answer_f1_winners"] = best_modes(answer_reference_metrics, "f1")
        records.append(record)

    store.save_evaluation_records(key, records, settings)
    return key, records


def manual_retrieve(
    store: MemoryStore,
    dataset_id: str,
    question: str,
    space_id: Optional[str] = None,
    task_type: Optional[str] = None,
    mode: str = "verified_graph",
    top_k_memories: int = 3,
    top_k_events: int = 5,
    include_medium: bool = True,
    max_edges: int = 0,
    max_context_chars: Optional[int] = None,
    hybrid_weight: float = 0.0,
    embedding_engine: Optional[Any] = None,
    reference_answer: str = "",
    generate_answer: bool = False,
    answer_llm_client: Optional[Any] = None,
    judge_answer: bool = False,
    judge_llm_client: Optional[Any] = None,
) -> Dict[str, Any]:
    answer_client = answer_llm_client or (CachedOpenAIClient() if generate_answer else None)
    judge_client = judge_llm_client or answer_client or (CachedOpenAIClient() if judge_answer else None)
    if hybrid_weight > 0 or embedding_engine is not None:
        # Vector routing remains available to experiment scripts, but the manual
        # debug path intentionally uses deterministic retrieval after the
        # ablation suite found BM25 stronger than vector routing.
        hybrid_weight = 0.0
    candidates = _manual_memory_candidates(
        store,
        dataset_id=dataset_id,
        space_id=space_id,
        task_type=task_type,
        limit=top_k_memories,
    )
    details = []
    for candidate in candidates:
        memory = store.load_memory(dataset_id, int(candidate["episode_index"]))
        index = RetrievalIndex(memory)
        retrieved = retrieve_details(
            memory,
            question,
            mode=mode,
            top_k=top_k_events,
            include_medium=include_medium,
            max_edges=max_edges,
            max_context_chars=max_context_chars,
            index=index,
        )
        detail = dict(candidate)
        detail["retrieval"] = retrieved
        if reference_answer:
            detail["reference_metrics"] = reference_metrics(retrieved["context"], reference_answer)
        if generate_answer and answer_client is not None:
            answer = answer_from_context(answer_client, question, retrieved["context"])
            detail["answer"] = answer
            if reference_answer:
                detail["answer_reference_metrics"] = reference_metrics(answer, reference_answer)
            if judge_answer and reference_answer and judge_client is not None:
                detail["judge"] = judge_answer_against_reference(
                    judge_client,
                    question,
                    reference_answer,
                    answer,
                )
        details.append(detail)
    return {
        "question": question,
        "mode": mode,
        "hits": details,
    }


def _manual_memory_candidates(
    store: MemoryStore,
    *,
    dataset_id: str,
    space_id: Optional[str],
    task_type: Optional[str],
    limit: int,
) -> List[Dict[str, Any]]:
    rows = store.list_qa_pairs(
        dataset_id=dataset_id,
        space_id=space_id,
        task_type=task_type,
        limit=None,
    )
    seen: set[tuple[str, int]] = set()
    candidates: List[Dict[str, Any]] = []
    for row in rows:
        key = (str(row["dataset_id"]), int(row["episode_index"]))
        if key in seen:
            continue
        seen.add(key)
        candidates.append(
            {
                "dataset_id": str(row["dataset_id"]),
                "episode_index": int(row["episode_index"]),
                "episode_id": row.get("episode_id"),
                "space_id": row.get("space_id"),
                "task_type": row.get("task_type"),
                "score": None,
                "matched_item": "deterministic_episode_scan",
                "kind": "episode",
                "text": row.get("question", ""),
            }
        )
        if len(candidates) >= int(limit):
            break
    return candidates


def summarize_records(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    summary = _new_bucket()
    groups: Dict[tuple[str, str, str], Dict[str, Any]] = {}
    for record in records:
        _update_bucket(summary, record)
        key = (
            str(record.get("benchmark_category") or "all"),
            str(record.get("task_type") or ""),
            str(record.get("question_type") or ""),
        )
        _update_bucket(groups.setdefault(key, _new_bucket()), record)

    result = _finalize_bucket(summary)
    result["groups"] = [
        {
            "space": key[0],
            "task_type": key[1],
            "question_type": key[2],
            **_finalize_bucket(bucket),
        }
        for key, bucket in sorted(groups.items())
    ]
    return result


def aggregate_rows(records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return summarize_records(records)["groups"]


def reference_metrics(candidate_text: str, reference_answer: Any) -> Dict[str, Any]:
    # This is a lightweight diagnostic for retrieval experiments, not a semantic
    # benchmark metric: it measures token overlap with the reference answer.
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
    f1 = 2 * precision * recall / (precision + recall) if precision and recall else 0.0
    return {
        "exact_contains": bool(reference and reference.lower() in candidate.lower()),
        "matched_reference_tokens": matched,
        "reference_tokens": reference_count,
        "candidate_tokens": candidate_count,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
    }


def best_modes(metrics: Dict[str, Dict[str, Any]], key: str) -> List[str]:
    scores = {mode: float(values.get(key, 0.0)) for mode, values in metrics.items()}
    if not scores:
        return []
    best = max(scores.values())
    return [mode for mode, score in scores.items() if score == best]


def retrieval_signature(details: Dict[str, Any]) -> Dict[str, Any]:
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


def answer_from_context(llm_client: Any, question: str, context: str) -> str:
    user_prompt = ANSWER_USER_TEMPLATE.format(question=question, context=context)
    try:
        return llm_client.complete(ANSWER_SYSTEM_PROMPT, user_prompt).strip()
    except Exception as exc:  # pragma: no cover - depends on optional network/API setup.
        return f"[answer_generation_failed] {exc}"


def judge_answer_against_reference(
    llm_client: Any,
    question: str,
    reference_answer: Any,
    candidate_answer: str,
) -> Dict[str, Any]:
    prompt = JUDGE_USER_TEMPLATE.format(
        question=question,
        reference_answer="" if reference_answer is None else str(reference_answer),
        candidate_answer=candidate_answer,
    )
    try:
        text = llm_client.complete(JUDGE_SYSTEM_PROMPT, prompt).strip()
        payload = _extract_json_object(text)
        return normalize_judge_payload(payload, raw=text)
    except Exception as exc:  # pragma: no cover - depends on optional network/API setup.
        return {
            "label": "judge_failed",
            "score": 0.0,
            "rationale": str(exc),
            "raw": "",
            "required_facts": [],
            "satisfied_facts": [],
            "missing_facts": [],
            "contradictions": [],
            "fact_coverage": 0.0,
        }


def normalize_judge_payload(payload: Dict[str, Any], *, raw: str = "") -> Dict[str, Any]:
    label = str(payload.get("label", "incorrect")).lower()
    if label not in JUDGE_LABEL_SCORES:
        label = "incorrect"
    required_facts = _string_list(payload.get("required_facts"))
    satisfied_facts = _string_list(payload.get("satisfied_facts"))
    missing_facts = _string_list(payload.get("missing_facts"))
    contradictions = _string_list(payload.get("contradictions"))
    if not missing_facts and required_facts:
        missing_facts = _missing_fact_placeholders(required_facts, satisfied_facts)
    fact_coverage = len(satisfied_facts) / len(required_facts) if required_facts else JUDGE_LABEL_SCORES[label]
    return {
        "label": label,
        "score": JUDGE_LABEL_SCORES[label],
        "rationale": str(payload.get("rationale", "")),
        "required_facts": required_facts,
        "satisfied_facts": satisfied_facts,
        "missing_facts": missing_facts,
        "contradictions": contradictions,
        "fact_coverage": round(min(max(fact_coverage, 0.0), 1.0), 4),
        "raw": raw,
    }


def _string_list(value: Any) -> List[str]:
    if value is None:
        return []
    if isinstance(value, str):
        stripped = value.strip()
        return [stripped] if stripped else []
    if isinstance(value, list):
        return [str(item).strip() for item in value if str(item).strip()]
    return [str(value).strip()] if str(value).strip() else []


def _missing_fact_placeholders(required_facts: List[str], satisfied_facts: List[str]) -> List[str]:
    satisfied = {fact.lower() for fact in satisfied_facts}
    return [fact for fact in required_facts if fact.lower() not in satisfied]


def _extract_json_object(text: str) -> Dict[str, Any]:
    try:
        payload = json.loads(text)
        return payload if isinstance(payload, dict) else {}
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if not match:
            raise
        payload = json.loads(match.group(0))
        return payload if isinstance(payload, dict) else {}


def _new_bucket() -> Dict[str, Any]:
    return {
        "examples": 0,
        "verification_changed_retrieval": 0,
        "context_f1": {mode: 0.0 for mode in BASELINE_MODES},
        "context_recall": {mode: 0.0 for mode in BASELINE_MODES},
        "answer_f1": {mode: 0.0 for mode in BASELINE_MODES},
        "retrieval_ms": {mode: 0.0 for mode in BASELINE_MODES},
        "context_chars": {mode: 0.0 for mode in BASELINE_MODES},
        "retrieved_edges": {mode: 0.0 for mode in BASELINE_MODES},
        "filtered_edges": {mode: 0.0 for mode in BASELINE_MODES},
        "verifier_rejections": 0.0,
        "verifier_edges": 0.0,
        "verified_vs_lexical": {"win": 0, "tie": 0, "loss": 0},
        "verified_vs_unverified": {"win": 0, "tie": 0, "loss": 0},
    }


def _update_bucket(bucket: Dict[str, Any], record: Dict[str, Any]) -> None:
    bucket["examples"] += 1
    if record.get("verification_changed_retrieval"):
        bucket["verification_changed_retrieval"] += 1
    context = record.get("context_reference_metrics", {})
    answer = record.get("answer_reference_metrics", {})
    timings = record.get("retrieval_timings_ms", {})
    context_chars = record.get("retrieved_context_chars", {})
    retrieved_edges = record.get("retrieval_edge_counts", {})
    filtered_edges = record.get("filtered_edge_counts", {})
    for mode in BASELINE_MODES:
        bucket["context_f1"][mode] += float(context.get(mode, {}).get("f1", 0.0))
        bucket["context_recall"][mode] += float(context.get(mode, {}).get("recall", 0.0))
        bucket["answer_f1"][mode] += float(answer.get(mode, {}).get("f1", 0.0))
        bucket["retrieval_ms"][mode] += float(timings.get(mode, 0.0) or 0.0)
        bucket["context_chars"][mode] += float(context_chars.get(mode, 0.0) or 0.0)
        bucket["retrieved_edges"][mode] += float(retrieved_edges.get(mode, 0.0) or 0.0)
        bucket["filtered_edges"][mode] += float(filtered_edges.get(mode, 0.0) or 0.0)
    verifier_summary = record.get("verifier_edge_summary", {})
    if isinstance(verifier_summary, dict):
        confidence_counts = verifier_summary.get("confidence_counts", {})
        if isinstance(confidence_counts, dict):
            bucket["verifier_rejections"] += float(confidence_counts.get("rejected", 0.0) or 0.0)
            bucket["verifier_edges"] += float(sum(float(value or 0.0) for value in confidence_counts.values()))
    _add_comparison(bucket["verified_vs_lexical"], context, "verified_graph", "lexical")
    _add_comparison(bucket["verified_vs_unverified"], context, "verified_graph", "unverified_graph")


def _finalize_bucket(bucket: Dict[str, Any]) -> Dict[str, Any]:
    examples = max(int(bucket["examples"]), 1)
    context_f1 = {mode: round(value / examples, 4) for mode, value in bucket["context_f1"].items()}
    context_recall = {mode: round(value / examples, 4) for mode, value in bucket["context_recall"].items()}
    answer_f1 = {mode: round(value / examples, 4) for mode, value in bucket["answer_f1"].items()}
    retrieval_ms = {mode: round(value / examples, 3) for mode, value in bucket["retrieval_ms"].items()}
    context_chars = {mode: round(value / examples, 1) for mode, value in bucket["context_chars"].items()}
    retrieved_edges = {mode: round(value / examples, 2) for mode, value in bucket["retrieved_edges"].items()}
    filtered_edges = {mode: round(value / examples, 2) for mode, value in bucket["filtered_edges"].items()}
    verifier_edges = max(float(bucket["verifier_edges"]), 1.0)
    return {
        "examples": bucket["examples"],
        "context_f1": context_f1,
        "context_recall": context_recall,
        "answer_f1": answer_f1,
        "retrieval_ms": retrieval_ms,
        "context_chars": context_chars,
        "retrieved_edges": retrieved_edges,
        "filtered_edges": filtered_edges,
        "verifier_rejection_rate": round(float(bucket["verifier_rejections"]) / verifier_edges, 4),
        "best_context_f1": _best_label(context_f1),
        "best_answer_f1": _best_label(answer_f1),
        "verification_changed_pct": round(bucket["verification_changed_retrieval"] / examples, 4),
        "verified_vs_lexical": dict(bucket["verified_vs_lexical"]),
        "verified_vs_unverified": dict(bucket["verified_vs_unverified"]),
    }


def _add_comparison(target: Dict[str, int], metrics: Dict[str, Dict[str, Any]], left: str, right: str) -> None:
    left_score = float(metrics.get(left, {}).get("f1", 0.0))
    right_score = float(metrics.get(right, {}).get("f1", 0.0))
    if left_score > right_score:
        target["win"] += 1
    elif left_score < right_score:
        target["loss"] += 1
    else:
        target["tie"] += 1


def _best_label(scores: Dict[str, float]) -> str:
    if not scores:
        return ""
    best = max(scores.values())
    winners = [mode for mode, score in scores.items() if score == best]
    return ", ".join(winners)


def _score_tokens(text: str) -> Iterable[str]:
    for token in re.findall(r"[A-Za-z0-9_]+", text.lower()):
        if len(token) > 2 and token not in SCORE_STOPWORDS:
            yield token


def _json_field(value: Any, default: Any) -> Any:
    if isinstance(value, str):
        try:
            return json.loads(value)
        except json.JSONDecodeError:
            return default
    return value if value is not None else default


def _verifier_edge_summary(memory: Any) -> Dict[str, Any]:
    confidence_counts: Dict[str, int] = {}
    rejected_by: Dict[str, int] = {}
    rejection_reasons: Dict[str, int] = {}
    for edge in getattr(memory, "edges", []):
        confidence = str(getattr(edge, "confidence", "unscored"))
        confidence_counts[confidence] = confidence_counts.get(confidence, 0) + 1
        if confidence != "rejected":
            continue
        metadata = dict(getattr(edge, "metadata", {}) or {})
        verifier = str(metadata.get("rejected_by_verifier") or metadata.get("verifier_name") or "unknown")
        reason = str(metadata.get("rejection_reason") or "unspecified")
        rejected_by[verifier] = rejected_by.get(verifier, 0) + 1
        rejection_reasons[reason] = rejection_reasons.get(reason, 0) + 1
    return {
        "confidence_counts": confidence_counts,
        "rejected_by": rejected_by,
        "rejection_reasons": rejection_reasons,
    }
