"""Optional semantic verifier baseline for causal-edge comparison.

This module is intentionally separate from the default deterministic verifier:
it provides an expensive upper-bound style checker for experiments without
adding an LLM dependency to normal memory construction.
"""

from __future__ import annotations

import json
import re
from dataclasses import replace
from typing import Any, Dict, Iterable, List, Mapping

from causalmem.schemas import CausalEdge, EventNode, MemoryNode, coerce_edges
from causalmem.verifier import verify_edges


SEMANTIC_VERIFIER_NAME = "semantic_support"
SEMANTIC_VERIFIER_VERSION = "v1"

SEMANTIC_LABEL_SCORES = {
    "supported": 1.0,
    "partially_supported": 0.5,
    "contradicted": 0.0,
    "not_enough_evidence": 0.0,
}

SEMANTIC_SYSTEM_PROMPT = """You verify whether raw trajectory evidence supports a proposed causal-memory edge.
Return only JSON with keys: label, rationale, cited_evidence, evidence_gaps, relation_assessment.
label must be one of: supported, partially_supported, contradicted, not_enough_evidence.

Use supported only when the evidence directly supports the relation, not merely temporal order or keyword overlap.
Use contradicted when the evidence says the proposed relation is false.
Use not_enough_evidence when the evidence is missing, ambiguous, or only shows adjacency.

For rejected labels, write a detailed rationale explaining exactly why the edge should be rejected, what evidence is missing,
and whether the problem is temporal-only evidence, target-only evidence, overbroad evidence, a relation mismatch, or an actual contradiction."""

SEMANTIC_USER_TEMPLATE = """Source node:
{source}

Target node:
{target}

Proposed relation:
{relation}

Candidate evidence:
{evidence}

Nearby raw trace context:
{context}

Question: Does the evidence support the proposed relation from source to target?"""


def verify_edges_semantically(
    edges: Iterable[Mapping[str, object] | CausalEdge],
    events: Iterable[EventNode],
    raw_trace: str,
    nodes: Iterable[MemoryNode] | None = None,
    llm_client: Any | None = None,
    context_radius: int = 1,
) -> List[CausalEdge]:
    """Score edges with a semantic verifier baseline.

    When no client is provided, this returns deterministic-verifier output with
    a semantic decision marked as unavailable. That keeps offline comparison
    code deterministic and dependency-free.
    """

    event_list = list(events)
    node_map = {
        node.id: node
        for node in (nodes if nodes is not None else _event_nodes(event_list))
    }
    if not node_map:
        node_map = {node.id: node for node in _event_nodes(event_list)}
    baseline = verify_edges(coerce_edges(edges), event_list, raw_trace, nodes=node_map.values())
    return [
        verify_edge_semantically(edge, node_map, event_list, raw_trace, llm_client, context_radius)
        for edge in baseline
    ]


def verify_edge_semantically(
    edge: CausalEdge,
    node_map: Mapping[str, MemoryNode],
    events: List[EventNode],
    raw_trace: str,
    llm_client: Any | None,
    context_radius: int = 1,
) -> CausalEdge:
    source = node_map.get(edge.source)
    target = node_map.get(edge.target)
    if source is None or target is None or llm_client is None:
        label = "not_enough_evidence"
        payload = {
            "label": label,
            "rationale": "Semantic verifier unavailable or edge endpoints are missing.",
            "cited_evidence": [],
            "raw": "",
        }
    else:
        prompt = SEMANTIC_USER_TEMPLATE.format(
            source=_node_prompt_text(source),
            target=_node_prompt_text(target),
            relation=edge.relation,
            evidence=edge.evidence,
            context=_nearby_context(source, target, events, raw_trace, context_radius),
        )
        try:
            raw = llm_client.complete(SEMANTIC_SYSTEM_PROMPT, prompt).strip()
            payload = normalize_semantic_payload(_extract_json_object(raw), raw=raw)
            label = str(payload["label"])
        except Exception as exc:  # pragma: no cover - depends on optional LLM setup.
            label = "not_enough_evidence"
            payload = {
                "label": label,
                "rationale": str(exc),
                "cited_evidence": [],
                "raw": "",
            }

    confidence = _confidence_from_semantic_label(label, edge.confidence)
    score = _score_from_semantic_label(label, edge.score)
    metadata = dict(edge.metadata)
    cheap_decision = metadata.get("verifier_decision")
    decisions = []
    if isinstance(cheap_decision, dict):
        decisions.append(dict(cheap_decision))
    semantic_decision = {
        "name": SEMANTIC_VERIFIER_NAME,
        "version": SEMANTIC_VERIFIER_VERSION,
        "label": label,
        "confidence": confidence,
        "score": score,
        "rejected": confidence == "rejected",
        "rejection_reason": _semantic_rejection_reason(label),
        "rationale": str(payload.get("rationale", "")),
        "cited_evidence": list(payload.get("cited_evidence", [])),
        "evidence_gaps": list(payload.get("evidence_gaps", [])),
        "relation_assessment": str(payload.get("relation_assessment", "")),
        "raw": str(payload.get("raw", "")),
    }
    decisions.append(semantic_decision)
    metadata.update(
        {
            "semantic_verifier": semantic_decision,
            "verifier_decisions": decisions,
            "verifier_name": SEMANTIC_VERIFIER_NAME,
            "verifier_version": SEMANTIC_VERIFIER_VERSION,
            "verifier_decision": semantic_decision,
        }
    )
    if confidence == "rejected":
        metadata["rejected_by_verifier"] = SEMANTIC_VERIFIER_NAME
        metadata["rejection_reason"] = semantic_decision["rejection_reason"]
    else:
        metadata.pop("rejected_by_verifier", None)
        metadata.pop("rejection_reason", None)
    return replace(edge, confidence=confidence, score=score, metadata=metadata)


def normalize_semantic_payload(payload: Dict[str, Any], *, raw: str = "") -> Dict[str, Any]:
    label = str(payload.get("label", "not_enough_evidence")).lower().strip()
    if label not in SEMANTIC_LABEL_SCORES:
        label = "not_enough_evidence"
    cited = payload.get("cited_evidence", [])
    if isinstance(cited, str):
        cited_evidence = [cited] if cited.strip() else []
    elif isinstance(cited, list):
        cited_evidence = [str(item).strip() for item in cited if str(item).strip()]
    else:
        cited_evidence = []
    return {
        "label": label,
        "score": SEMANTIC_LABEL_SCORES[label],
        "rationale": str(payload.get("rationale", "")),
        "cited_evidence": cited_evidence,
        "evidence_gaps": _string_list(payload.get("evidence_gaps")),
        "relation_assessment": str(payload.get("relation_assessment", "")),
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


def _confidence_from_semantic_label(label: str, fallback_confidence: str) -> str:
    if label == "supported":
        return "high"
    if label == "partially_supported":
        return "medium" if fallback_confidence in {"high", "medium"} else "low"
    return "rejected"


def _score_from_semantic_label(label: str, fallback_score: int) -> int:
    if label == "supported":
        return max(int(fallback_score), 8)
    if label == "partially_supported":
        return max(min(int(fallback_score), 7), 5)
    return 0


def _semantic_rejection_reason(label: str) -> str:
    if label == "contradicted":
        return "semantic_contradiction"
    if label == "not_enough_evidence":
        return "semantic_not_enough_evidence"
    return ""


def _node_prompt_text(node: MemoryNode) -> str:
    turns = str(node.turn_start) if node.turn_start == node.turn_end else f"{node.turn_start}-{node.turn_end}"
    return f"[{node.id}] type={node.node_type} turns={turns}: {node.text}"


def _nearby_context(
    source: MemoryNode,
    target: MemoryNode,
    events: List[EventNode],
    raw_trace: str,
    radius: int,
) -> str:
    event_turns = [_event_turn(event) for event in events]
    low = min(source.turn_start, target.turn_start) - max(radius, 0)
    high = max(source.turn_end, target.turn_end) + max(radius, 0)
    spans = [
        event.source_span
        for event, turn in zip(events, event_turns)
        if low <= turn <= high and event.source_span
    ]
    return "\n\n".join(spans) if spans else raw_trace


def _event_nodes(events: Iterable[EventNode]) -> List[MemoryNode]:
    nodes: List[MemoryNode] = []
    for event in events:
        turn = _event_turn(event)
        nodes.append(
            MemoryNode(
                id=event.id,
                node_type="event",
                text=event.text,
                turn_start=turn,
                turn_end=turn,
                source_event_ids=[event.id],
                source_text=event.source_span,
                metadata={
                    "turn_index": event.turn_index,
                    "action": event.action,
                    "observation": event.observation,
                },
            )
        )
    return nodes


def _event_turn(event: EventNode) -> int:
    turn_number = event.metadata.get("turn_number")
    return turn_number if isinstance(turn_number, int) else event.turn_index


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
