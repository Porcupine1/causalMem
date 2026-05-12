"""Deterministic verification and confidence scoring for causal edges."""

from __future__ import annotations

import re
from dataclasses import replace
from typing import Dict, Iterable, List, Mapping, Set

from causalmem.schemas import (
    ALLOWED_RELATIONS,
    GRAPH_RETRIEVAL_RELATIONS,
    CausalEdge,
    EventNode,
    MemoryNode,
    coerce_edges,
)


CHEAP_VERIFIER_NAME = "cheap_deterministic"
CHEAP_VERIFIER_VERSION = "v4"


STOPWORDS = {
    "a",
    "an",
    "and",
    "action",
    "agent",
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
    "observation",
    "or",
    "that",
    "the",
    "to",
    "turn",
    "was",
    "were",
    "with",
}

GENERIC_CONTINUITY_TOKENS = {
    "attempt",
    "change",
    "changed",
    "failed",
    "failure",
    "location",
    "move",
    "movement",
    "position",
    "same",
    "state",
    "step",
    "turn",
}


RELATION_CUES = {
    "causes": {
        "because",
        "cause",
        "caused",
        "causes",
        "consequently",
        "due",
        "led",
        "result",
        "resulted",
        "resulting",
        "therefore",
        "triggered",
    },
    "enables": {
        "allow",
        "allowed",
        "allows",
        "enable",
        "enabled",
        "enables",
        "needed",
        "necessary",
        "prerequisite",
        "requires",
        "required",
        "used",
        "using",
    },
    "prevents": {
        "blocked",
        "cannot",
        "failed",
        "impossible",
        "prevent",
        "prevented",
        "prevents",
        "stopped",
    },
    "overrides": {
        "instead",
        "override",
        "overrode",
        "overrides",
        "replaced",
        "superseded",
    },
    "updates": {
        "became",
        "change",
        "changed",
        "now",
        "revised",
        "set",
        "state",
        "updated",
        "updates",
    },
    "undoes": {
        "cancel",
        "cancels",
        "inverse",
        "revert",
        "reverted",
        "reverts",
        "return",
        "returned",
        "undo",
        "undoes",
        "undid",
    },
    "reverts_to": {
        "back",
        "revert",
        "reverted",
        "reverts",
        "return",
        "returned",
        "same",
    },
    "depends_on": {
        "depend",
        "depended",
        "depends",
        "needed",
        "prerequisite",
        "relies",
        "require",
        "required",
        "requires",
    },
    "reveals": {
        "discover",
        "discovered",
        "find",
        "found",
        "indicate",
        "indicated",
        "observe",
        "observed",
        "reveal",
        "revealed",
        "shows",
    },
    "continues": {
        "again",
        "continue",
        "continued",
        "continues",
        "further",
        "repeat",
        "repeated",
        "still",
    },
    "temporal": {
        "after",
        "before",
        "following",
        "later",
        "next",
        "then",
    },
}

DEPENDENCY_CUES = {
    "available",
    "depends",
    "needed",
    "prerequisite",
    "require",
    "required",
    "requires",
}

RESOURCE_CUES = {
    "acquired",
    "available",
    "carrying",
    "found",
    "gave",
    "had",
    "has",
    "obtained",
    "picked",
    "received",
    "took",
    "used",
}

STATE_CUES = {
    "became",
    "changed",
    "closed",
    "empty",
    "full",
    "locked",
    "missing",
    "now",
    "open",
    "present",
    "unlocked",
}

TEMPORAL_ONLY_CUES = RELATION_CUES["temporal"]

ANY_NODE_TYPES = {"event", "state", "state_delta", "pattern"}

# Keep endpoint typing intentionally broad: the verifier should catch obviously
# malformed edge shapes without rejecting valid but domain-specific causal links.
RELATION_ENDPOINT_TYPES = {
    "temporal": ({"event"}, {"event"}),
    "updates": (ANY_NODE_TYPES, {"state", "state_delta"}),
    "undoes": (ANY_NODE_TYPES, {"state", "state_delta", "pattern"}),
    "reverts_to": (ANY_NODE_TYPES, {"state", "state_delta", "pattern"}),
}


def verify_edges(
    edges: Iterable[Mapping[str, object] | CausalEdge],
    events: Iterable[EventNode],
    raw_trace: str,
    nodes: Iterable[MemoryNode] | None = None,
) -> List[CausalEdge]:
    """Verify candidate edges and return scored copies."""

    event_list = list(events)
    node_map = {
        node.id: node
        for node in (nodes if nodes is not None else _event_nodes(event_list))
    }
    if not node_map:
        node_map = {node.id: node for node in _event_nodes(event_list)}
    return [verify_edge(edge, node_map, raw_trace) for edge in coerce_edges(edges)]


def verify_edge(
    edge: CausalEdge,
    node_map: Mapping[str, MemoryNode],
    raw_trace: str,
) -> CausalEdge:
    flags: Dict[str, bool] = {}

    # Hard-fail flags protect graph integrity before softer evidence quality
    # signals are scored.
    flags["valid_ids"] = edge.source in node_map and edge.target in node_map

    flags["same_turn_causal"] = bool(edge.metadata.get("same_turn_causal"))
    flags["pattern_detector"] = edge.metadata.get("proposer") == "pattern_detector"
    flags["pattern_state_match"] = bool(edge.metadata.get("pattern_state_match"))
    flags["not_self_edge"] = flags["valid_ids"] and edge.source != edge.target

    flags["allowed_relation"] = edge.relation in ALLOWED_RELATIONS
    flags["endpoint_type_valid"] = True
    if flags["valid_ids"] and flags["allowed_relation"]:
        flags["endpoint_type_valid"] = _relation_endpoint_types_valid(
            edge,
            node_map[edge.source],
            node_map[edge.target],
        )

    # Invalid ids cannot establish temporal order; leave this false so the edge
    # is rejected by the hard-fail gate.
    flags["temporal_order"] = False
    if flags["valid_ids"]:
        source_node = node_map[edge.source]
        target_node = node_map[edge.target]
        if flags["pattern_detector"]:
            flags["temporal_order"] = _pattern_temporal_order(source_node, target_node)
        else:
            flags["temporal_order"] = _node_order_key(source_node) < _node_order_key(target_node)

    evidence_flags = _evidence_support_flags(edge, node_map, raw_trace)
    flags.update(evidence_flags)
    flags["evidence_in_trace"] = any(evidence_flags.values()) or (
        flags["pattern_detector"]
        and flags["pattern_state_match"]
        and bool(edge.evidence.strip())
    )
    flags["evidence_overlaps_source"] = False
    flags["evidence_overlaps_target"] = False
    flags["evidence_covers_source_event"] = False
    flags["evidence_covers_target_event"] = False
    flags["endpoint_window_evidence"] = False
    flags["source_target_bridge"] = False
    flags["relation_cue_support"] = False
    flags["dependency_support"] = False
    flags["state_support"] = False
    flags["resource_support"] = False
    flags["relation_specific_support"] = False
    flags["weak_lexical_only"] = False
    flags["unsupported_relation_evidence"] = False
    flags["target_only_evidence"] = False
    flags["adjacent_events"] = False
    flags["temporal_only"] = False
    flags["overbroad_evidence"] = False
    flags["overbroad_without_bridge"] = False
    flags["adjacent_relation_without_support"] = False
    flags["temporal_relation"] = edge.relation == "temporal"
    flags["continues_same_entity"] = False
    flags["continues_same_table_or_resource"] = False
    flags["continues_same_spatial_thread"] = False
    flags["continues_explicit_cue"] = False
    flags["continues_weak_topic_only"] = False
    flags["identifier_match"] = True
    flags["identifier_conflict"] = False
    flags["update_source_turn_plausible"] = True
    flags["accepted_by_verifier"] = False
    if flags["valid_ids"] and edge.relation == "updates":
        flags.update(_update_consistency_flags(edge, node_map))

    if _hard_fail(flags):
        return _finalize_edge(edge, "rejected", 0, flags, _rejection_reason(flags))

    score = 0
    if flags["valid_ids"] and edge.evidence:
        evidence_tokens = _content_tokens(edge.evidence)
        source_tokens = _node_tokens(node_map[edge.source])
        target_tokens = _node_tokens(node_map[edge.target])
        relation_tokens = RELATION_CUES.get(edge.relation, set())
        covered_events = _covered_event_ids(edge.evidence, node_map)
        endpoint_events = _endpoint_event_ids(edge, node_map)

        # Evidence earns credit for tying together both endpoint events, relation
        # language, and shared resource/state terms. It is penalized when it only
        # describes the target or quotes too much unrelated trace text.
        flags["evidence_overlaps_source"] = bool(evidence_tokens & source_tokens)
        flags["evidence_overlaps_target"] = bool(evidence_tokens & target_tokens)
        source_event_ids = _node_event_ids(node_map[edge.source])
        target_event_ids = _node_event_ids(node_map[edge.target])
        flags["evidence_covers_source_event"] = bool(covered_events & source_event_ids)
        flags["evidence_covers_target_event"] = bool(covered_events & target_event_ids)
        flags["endpoint_window_evidence"] = not covered_events or covered_events <= endpoint_events
        shared_tokens = (source_tokens & target_tokens) - TEMPORAL_ONLY_CUES
        flags["source_target_bridge"] = bool(evidence_tokens & shared_tokens)
        flags["relation_cue_support"] = bool(evidence_tokens & relation_tokens)
        flags["dependency_support"] = bool(evidence_tokens & DEPENDENCY_CUES)
        flags["state_support"] = bool(evidence_tokens & STATE_CUES)
        flags["resource_support"] = bool(evidence_tokens & RESOURCE_CUES)
        flags["target_only_evidence"] = (
            flags["evidence_overlaps_target"] and not flags["evidence_overlaps_source"]
        )
        flags["adjacent_events"] = (
            abs(node_map[edge.target].turn_start - node_map[edge.source].turn_start) == 1
        )
        flags["overbroad_evidence"] = bool(covered_events - endpoint_events)
        flags["temporal_only"] = (
            edge.relation == "temporal"
            or (
                bool(evidence_tokens & TEMPORAL_ONLY_CUES)
                and not flags["relation_cue_support"]
                and not flags["dependency_support"]
                and not flags["state_support"]
                and not flags["resource_support"]
            )
        )
        if edge.relation == "continues":
            flags.update(_continues_support_flags(edge, node_map))
        if edge.relation == "updates":
            flags.update(_update_consistency_flags(edge, node_map))
        flags["relation_specific_support"] = _relation_specific_support(edge, flags, node_map)
        flags["weak_lexical_only"] = (
            flags["evidence_overlaps_source"]
            and flags["evidence_overlaps_target"]
            and not flags["relation_specific_support"]
        )
        flags["overbroad_without_bridge"] = (
            flags["overbroad_evidence"] and not flags["source_target_bridge"]
        )
        flags["adjacent_relation_without_support"] = (
            flags["adjacent_events"]
            and edge.relation in {"causes", "enables", "depends_on"}
            and not flags["relation_cue_support"]
            and not flags["dependency_support"]
            and not flags["state_support"]
            and not flags["resource_support"]
        )
        flags["unsupported_relation_evidence"] = (
            edge.relation in GRAPH_RETRIEVAL_RELATIONS
            and not flags["relation_specific_support"]
        )

    # The score is deliberately explainable: each adjustment maps to one flag
    # that the workbench can display next to the edge.
    if flags["pattern_detector"] and flags["pattern_state_match"]:
        score += 8
    if flags["evidence_overlaps_source"]:
        score += 2
    if flags["evidence_overlaps_target"]:
        score += 2
    if flags["source_target_bridge"]:
        score += 2
    if flags["relation_cue_support"]:
        score += 2
    if flags["dependency_support"]:
        score += 1
    if flags["state_support"]:
        score += 1
    if flags["resource_support"]:
        score += 1
    if flags["continues_weak_topic_only"]:
        score -= 2
    if flags["identifier_conflict"]:
        score -= 5
    if not flags["update_source_turn_plausible"]:
        score -= 5
    if flags["target_only_evidence"]:
        score -= 2
    if flags["adjacent_events"] and not flags["relation_cue_support"]:
        score -= 1
    if flags["overbroad_evidence"]:
        score -= 1
    if flags["temporal_only"]:
        score -= 3
    if flags["unsupported_relation_evidence"]:
        score -= 4

    score = max(score, 0)

    # Temporal-only or target-only evidence stays weak even when token overlap is
    # high, because those snippets often describe sequence rather than causality.
    confidence = _confidence_from_score(score, flags)
    flags["accepted_by_verifier"] = confidence != "rejected"
    return _finalize_edge(edge, confidence, score, flags, _rejection_reason(flags, confidence))


def _hard_fail(flags: Mapping[str, bool]) -> bool:
    return (
        not flags.get("valid_ids")
        or not flags.get("not_self_edge")
        or not flags.get("allowed_relation")
        or not flags.get("endpoint_type_valid")
        or not flags.get("temporal_order")
        or not flags.get("evidence_in_trace")
    )


def _confidence_from_score(score: int, flags: Mapping[str, bool]) -> str:
    if _hard_fail(flags):
        return "rejected"
    if flags.get("temporal_relation"):
        return "rejected"
    if flags.get("target_only_evidence"):
        return "rejected"
    if flags.get("overbroad_without_bridge"):
        return "rejected"
    if flags.get("adjacent_relation_without_support"):
        return "rejected"
    if flags.get("identifier_conflict"):
        return "rejected"
    if not flags.get("update_source_turn_plausible", True):
        return "rejected"
    if flags.get("unsupported_relation_evidence"):
        return "rejected"
    if flags.get("temporal_only"):
        return "rejected"
    if score >= 8:
        return "high"
    if score >= 5:
        return "medium"
    if score >= 2:
        return "low"
    return "rejected"


def _finalize_edge(
    edge: CausalEdge,
    confidence: str,
    score: int,
    flags: Mapping[str, bool],
    rejection_reason: str = "",
) -> CausalEdge:
    metadata = dict(edge.metadata)
    decision = {
        "name": CHEAP_VERIFIER_NAME,
        "version": CHEAP_VERIFIER_VERSION,
        "confidence": confidence,
        "score": int(score),
        "rejected": confidence == "rejected",
        "rejection_reason": rejection_reason if confidence == "rejected" else "",
    }
    metadata.update(
        {
            "verifier_name": CHEAP_VERIFIER_NAME,
            "verifier_version": CHEAP_VERIFIER_VERSION,
            "verifier_decision": decision,
        }
    )
    if confidence == "rejected":
        metadata["rejected_by_verifier"] = CHEAP_VERIFIER_NAME
        metadata["rejection_reason"] = rejection_reason
    else:
        metadata.pop("rejected_by_verifier", None)
        metadata.pop("rejection_reason", None)
    return replace(
        edge,
        confidence=confidence,
        score=score,
        verifier_flags=dict(flags),
        metadata=metadata,
    )


def _rejection_reason(flags: Mapping[str, bool], confidence: str = "rejected") -> str:
    if confidence != "rejected":
        return ""
    if flags.get("identifier_conflict"):
        return "identifier_mismatch"
    if not flags.get("update_source_turn_plausible", True):
        return "update_source_turn_mismatch"
    hard_reasons = _hard_fail_reasons(flags)
    if hard_reasons:
        return "hard_gate:" + ",".join(hard_reasons)
    if flags.get("temporal_relation"):
        return "temporal_relation_not_retrieval_evidence"
    if flags.get("target_only_evidence"):
        return "target_only_evidence"
    if flags.get("overbroad_without_bridge"):
        return "overbroad_without_bridge"
    if flags.get("adjacent_relation_without_support"):
        return "adjacent_relation_without_support"
    if flags.get("unsupported_relation_evidence"):
        return "unsupported_relation_evidence"
    if flags.get("weak_lexical_only"):
        return "weak_lexical_only"
    if flags.get("temporal_only"):
        return "temporal_only_evidence"
    return "insufficient_score"


def _hard_fail_reasons(flags: Mapping[str, bool]) -> List[str]:
    reasons: List[str] = []
    for key in (
        "valid_ids",
        "not_self_edge",
        "allowed_relation",
        "endpoint_type_valid",
        "temporal_order",
        "evidence_in_trace",
    ):
        if not flags.get(key):
            reasons.append(key)
    return reasons


def _relation_specific_support(
    edge: CausalEdge,
    flags: Mapping[str, bool],
    node_map: Mapping[str, MemoryNode],
) -> bool:
    if flags.get("pattern_detector") and flags.get("pattern_state_match"):
        return True
    if edge.relation == "temporal":
        return True

    source = node_map.get(edge.source)
    target = node_map.get(edge.target)
    source_target_evidence = flags.get("evidence_overlaps_source") and flags.get("evidence_overlaps_target")
    domain_support = (
        flags.get("source_target_bridge")
        or flags.get("dependency_support")
        or flags.get("state_support")
        or flags.get("resource_support")
    )
    relation_or_domain = flags.get("relation_cue_support") or domain_support

    if edge.relation == "causes":
        return bool(
            source_target_evidence
            and flags.get("source_target_bridge")
            and flags.get("relation_cue_support")
        )
    if edge.relation == "enables":
        return bool(source_target_evidence and flags.get("source_target_bridge") and relation_or_domain)
    if edge.relation == "depends_on":
        return bool(
            source_target_evidence
            and flags.get("source_target_bridge")
            and (flags.get("relation_cue_support") or flags.get("dependency_support"))
        )
    if edge.relation == "prevents":
        return bool(source_target_evidence and flags.get("relation_cue_support") and domain_support)
    if edge.relation in {"updates", "overrides"}:
        return bool(
            source_target_evidence
            and (
                flags.get("relation_cue_support")
                or flags.get("state_support")
                or (target is not None and target.node_type in {"state", "state_delta"})
            )
        )
    if edge.relation in {"undoes", "reverts_to"}:
        return bool(
            source_target_evidence
            and (
                flags.get("relation_cue_support")
                or flags.get("state_support")
                or flags.get("source_target_bridge")
            )
        )
    if edge.relation == "reveals":
        return bool(source_target_evidence and (flags.get("relation_cue_support") or domain_support))
    if edge.relation == "continues":
        return bool(
            source_target_evidence
            and not flags.get("continues_weak_topic_only")
            and (
                flags.get("continues_explicit_cue")
                or flags.get("continues_same_entity")
                or flags.get("continues_same_table_or_resource")
                or flags.get("continues_same_spatial_thread")
            )
        )
    return bool(source_target_evidence and relation_or_domain)


def _relation_endpoint_types_valid(
    edge: CausalEdge,
    source: MemoryNode,
    target: MemoryNode,
) -> bool:
    allowed = RELATION_ENDPOINT_TYPES.get(edge.relation)
    if allowed is None:
        return True
    source_types, target_types = allowed
    return source.node_type in source_types and target.node_type in target_types


def _evidence_support_flags(
    edge: CausalEdge,
    node_map: Mapping[str, MemoryNode],
    raw_trace: str,
) -> Dict[str, bool]:
    flags = {
        "evidence_exact_in_trace": False,
        "evidence_supported_by_event_spans": False,
        "evidence_supported_by_source_events": False,
    }
    if not edge.evidence.strip():
        return flags

    flags["evidence_exact_in_trace"] = _contains_normalized(raw_trace, edge.evidence)
    covered_events = _covered_event_ids(edge.evidence, node_map)
    endpoint_events = _endpoint_event_ids(edge, node_map)
    flags["evidence_supported_by_event_spans"] = bool(
        covered_events
        and covered_events <= endpoint_events
        and all(_node_source_span_in_trace(node_map.get(event_id), raw_trace) for event_id in covered_events)
    )

    source = node_map.get(edge.source)
    target = node_map.get(edge.target)
    source_event_ids = _edge_declared_source_event_ids(edge, source, target)
    endpoint_tokens = set()
    if source is not None:
        endpoint_tokens |= _node_tokens(source)
    if target is not None:
        endpoint_tokens |= _node_tokens(target)
    evidence_tokens = _content_tokens(edge.evidence)
    flags["evidence_supported_by_source_events"] = bool(
        source_event_ids
        and source_event_ids <= set(node_map)
        and _has_structured_endpoint(source, target)
        and evidence_tokens & endpoint_tokens
        and all(
            _node_source_span_in_trace(node_map.get(event_id), raw_trace)
            for event_id in source_event_ids
        )
    )
    return flags


def _node_source_span_in_trace(node: MemoryNode | None, raw_trace: str) -> bool:
    if node is None or not node.source_text:
        return False
    return _contains_normalized(raw_trace, node.source_text)


def _edge_declared_source_event_ids(
    edge: CausalEdge,
    source: MemoryNode | None,
    target: MemoryNode | None,
) -> Set[str]:
    ids: Set[str] = set()
    metadata_ids = edge.metadata.get("source_event_ids")
    if isinstance(metadata_ids, list):
        ids.update(str(item) for item in metadata_ids if str(item).strip())
    if source is not None and source.node_type != "event":
        ids.update(source.source_event_ids)
    if target is not None and target.node_type != "event":
        ids.update(target.source_event_ids)
    return ids


def _has_structured_endpoint(source: MemoryNode | None, target: MemoryNode | None) -> bool:
    return bool(
        (source is not None and source.node_type != "event")
        or (target is not None and target.node_type != "event")
    )


def _continues_support_flags(
    edge: CausalEdge,
    node_map: Mapping[str, MemoryNode],
) -> Dict[str, bool]:
    source = node_map.get(edge.source)
    target = node_map.get(edge.target)
    same_entity = bool(
        source is not None
        and target is not None
        and set(source.entity_refs)
        and set(source.entity_refs) & set(target.entity_refs)
    )
    same_resource = bool(
        source is not None
        and target is not None
        and _resource_identifiers(source) & _resource_identifiers(target)
    )
    same_spatial = bool(
        source is not None
        and target is not None
        and _spatial_identifiers(source) & _spatial_identifiers(target)
    )
    explicit_cue = bool(_content_tokens(edge.evidence) & RELATION_CUES["continues"])
    supported_thread = same_entity or same_resource or same_spatial or explicit_cue
    weak_topic = not supported_thread
    if source is not None and target is not None:
        shared_tokens = (_node_tokens(source) & _node_tokens(target)) - GENERIC_CONTINUITY_TOKENS
        weak_topic = weak_topic and not shared_tokens
    return {
        "continues_same_entity": same_entity,
        "continues_same_table_or_resource": same_resource,
        "continues_same_spatial_thread": same_spatial,
        "continues_explicit_cue": explicit_cue,
        "continues_weak_topic_only": weak_topic,
    }


def _update_consistency_flags(
    edge: CausalEdge,
    node_map: Mapping[str, MemoryNode],
) -> Dict[str, bool]:
    source = node_map.get(edge.source)
    target = node_map.get(edge.target)
    source_ids = _source_action_identifiers(source, edge.evidence)
    target_ids = _target_identifiers(target)
    conflict = bool(source_ids and target_ids and source_ids.isdisjoint(target_ids))
    plausible = _update_source_turn_plausible(source, target, node_map)
    return {
        "identifier_match": not conflict,
        "identifier_conflict": conflict,
        "update_source_turn_plausible": plausible,
    }


def _source_action_identifiers(node: MemoryNode | None, evidence: str = "") -> Set[str]:
    if node is None:
        return set()
    text = " ".join(
        str(part)
        for part in (
            node.metadata.get("action", ""),
            node.text,
            evidence,
        )
        if part
    )
    ids = set(re.findall(r"(?:click|select|open|link)\s+\[(\d+)\]", text, flags=re.IGNORECASE))
    ids.update(re.findall(r"where\s+\[(\d+)\]", text, flags=re.IGNORECASE))
    return ids


def _target_identifiers(node: MemoryNode | None) -> Set[str]:
    if node is None:
        return set()
    text = " ".join(
        str(part)
        for part in (
            node.text,
            " ".join(node.entity_refs),
            node.metadata.get("entity", ""),
            node.metadata.get("target_delta_id", ""),
        )
        if part
    )
    ids = set(re.findall(r"candidate_product_(\d+)", text, flags=re.IGNORECASE))
    ids.update(re.findall(r"\bproduct[_\s-]*(\d+)\b", text, flags=re.IGNORECASE))
    ids.update(re.findall(r"\blink[_\s-]*(\d+)\b", text, flags=re.IGNORECASE))
    ids.update(re.findall(r"\[(\d+)\]", text))
    return ids


def _update_source_turn_plausible(
    source: MemoryNode | None,
    target: MemoryNode | None,
    node_map: Mapping[str, MemoryNode],
) -> bool:
    if source is None or target is None or target.node_type != "state_delta":
        return True
    allowed_turns = _target_effect_turns(target, node_map)
    if not allowed_turns:
        return True
    return bool({source.turn_start, source.turn_end} & allowed_turns)


def _target_effect_turns(target: MemoryNode, node_map: Mapping[str, MemoryNode]) -> Set[int]:
    turns: Set[int] = set()
    for key in ("event_turn", "effect_turn"):
        turn = _safe_int(target.metadata.get(key))
        if turn is not None:
            turns.add(turn)
    for key in ("source_turns", "turns"):
        value = target.metadata.get(key)
        if isinstance(value, list):
            turns.update(turn for turn in (_safe_int(item) for item in value) if turn is not None)
        else:
            turn = _safe_int(value)
            if turn is not None:
                turns.add(turn)
    for event_id in target.source_event_ids:
        event_node = node_map.get(event_id)
        if event_node is not None:
            turns.update({event_node.turn_start, event_node.turn_end})
    return turns


def _resource_identifiers(node: MemoryNode) -> Set[str]:
    text = _identifier_text(node)
    identifiers = set(re.findall(r"\b[A-Z][A-Z0-9_]{2,}(?:\.[A-Z][A-Z0-9_]{2,})*\b", text))
    identifiers.update(re.findall(r"\b[A-Za-z0-9_]+__[A-Za-z0-9_]+(?:\.[A-Za-z0-9_]+)+\b", text))
    identifiers.update(_normalize_identifier(ref) for ref in node.entity_refs if _normalize_identifier(ref))
    return {identifier.lower() for identifier in identifiers if identifier}


def _spatial_identifiers(node: MemoryNode) -> Set[str]:
    text = _identifier_text(node).lower()
    identifiers = set(re.findall(r"\bstairs[_\s-]+(?:up|down)\b", text))
    identifiers.update(re.findall(r"\b[a-z]+_\(\d+,\d+\)", text))
    identifiers.update(re.findall(r"\(x\s*=\s*\d+\s*,\s*y\s*=\s*\d+\)", text))
    return {_normalize_identifier(identifier) for identifier in identifiers if identifier}


def _identifier_text(node: MemoryNode) -> str:
    return " ".join(
        str(part)
        for part in (
            node.text,
            node.source_text,
            " ".join(node.entity_refs),
            " ".join(str(value) for value in node.metadata.values() if value),
        )
        if part
    )


def _normalize_identifier(value: object) -> str:
    return re.sub(r"[^a-zA-Z0-9_]+", "_", str(value or "").strip()).strip("_").lower()


def _safe_int(value: object) -> int | None:
    try:
        if value is None or value == "":
            return None
        return int(value)
    except (TypeError, ValueError):
        return None


def _contains_normalized(haystack: str, needle: str) -> bool:
    return _normalize(needle) in _normalize(haystack)


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def _content_tokens(text: str) -> Set[str]:
    tokens = set(re.findall(r"[a-zA-Z0-9_]+", text.lower()))
    return {token for token in tokens if len(token) > 2 and token not in STOPWORDS}


def _node_tokens(node: MemoryNode) -> Set[str]:
    metadata_text = " ".join(str(value) for value in node.metadata.values() if value)
    return _content_tokens(
        " ".join(
            [
                node.text,
                node.source_text,
                " ".join(node.entity_refs),
                metadata_text,
            ]
        )
    )


def _covered_event_ids(evidence: str, node_map: Mapping[str, MemoryNode]) -> Set[str]:
    # Quoted source spans are a conservative signal that evidence covers a whole
    # event; partial token overlap is handled separately by the scorer.
    normalized_evidence = _normalize(evidence)
    covered: Set[str] = set()
    for node_id, node in node_map.items():
        if node.node_type != "event":
            continue
        if node.source_text and _normalize(node.source_text) in normalized_evidence:
            covered.add(node_id)
    return covered


def _endpoint_event_ids(edge: CausalEdge, node_map: Mapping[str, MemoryNode]) -> Set[str]:
    ids: Set[str] = set()
    for node_id in (edge.source, edge.target):
        node = node_map.get(node_id)
        if node is None:
            continue
        if node.node_type == "event":
            ids.add(node.id)
        ids.update(node.source_event_ids)
    return ids


def _node_event_ids(node: MemoryNode) -> Set[str]:
    ids = set(node.source_event_ids)
    if node.node_type == "event":
        ids.add(node.id)
    return ids


def _event_nodes(events: Iterable[EventNode]) -> List[MemoryNode]:
    nodes: List[MemoryNode] = []
    for event in events:
        turn_number = event.metadata.get("turn_number")
        turn = turn_number if isinstance(turn_number, int) else event.turn_index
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


def _node_order_key(node: MemoryNode) -> tuple[int, int]:
    return (node.turn_start, _node_phase(node))


def _pattern_temporal_order(source_node: MemoryNode, target_node: MemoryNode) -> bool:
    if source_node.id == target_node.id:
        return False
    if target_node.node_type == "pattern":
        return source_node.turn_start <= target_node.turn_end
    if source_node.node_type == "pattern":
        return source_node.turn_start <= target_node.turn_end
    return _node_order_key(source_node) < _node_order_key(target_node)


def _node_phase(node: MemoryNode) -> int:
    if node.node_type == "event":
        return 0
    if node.node_type in {"state_delta", "state"}:
        return 1
    return 2
