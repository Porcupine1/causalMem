"""Deterministic higher-order pattern detection for memory construction."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Dict, List

from causalmem.schemas import CausalEdge, MemoryNode


@dataclass(frozen=True)
class _DeltaState:
    node: MemoryNode
    entity: str
    before: str
    after: str
    before_label: str
    after_label: str


def detect_delta_patterns(
    delta_nodes: List[MemoryNode],
    start_index: int = 1,
) -> tuple[List[MemoryNode], List[CausalEdge]]:
    """Detect inverse/reversion patterns from typed state-delta nodes."""

    states = _state_deltas(delta_nodes)
    by_entity: Dict[str, List[_DeltaState]] = {}
    for state in states:
        by_entity.setdefault(state.entity, []).append(state)

    pattern_nodes: List[MemoryNode] = []
    pattern_edges: List[CausalEdge] = []
    seen: set[tuple[str, str, str, str, str]] = set()

    for entity, entity_states in sorted(by_entity.items()):
        ordered = sorted(
            _preferred_states(entity_states),
            key=lambda state: (_effective_turn(state.node), state.node.turn_start, state.node.id),
        )
        for previous, current in zip(ordered, ordered[1:]):
            if not _is_inverse_transition(previous, current):
                continue
            previous_turn = _effective_turn(previous.node)
            current_turn = _effective_turn(current.node)
            key = (
                entity,
                str(previous_turn),
                str(current_turn),
                previous.before,
                previous.after,
            )
            if key in seen:
                continue
            seen.add(key)

            pattern_id = f"p{start_index + len(pattern_nodes)}"
            source_event_ids = _ordered_unique(
                previous.node.source_event_ids + current.node.source_event_ids
            )
            evidence = _join_unique_blocks([previous.node.source_text, current.node.source_text])
            text = _pattern_text(entity, previous, current)
            pattern_nodes.append(
                MemoryNode(
                    id=pattern_id,
                    node_type="pattern",
                    text=text,
                    turn_start=min(previous_turn, current_turn),
                    turn_end=max(previous_turn, current_turn),
                    source_event_ids=source_event_ids,
                    entity_refs=[entity],
                    source_text=evidence,
                    metadata={
                        "proposer": "pattern_detector",
                        "pattern_type": "inverse_reversion",
                        "entity": entity,
                        "previous_delta_id": previous.node.id,
                        "current_delta_id": current.node.id,
                        "start_state": previous.before_label,
                        "intermediate_state": previous.after_label,
                        "final_state": current.after_label,
                        "source_turns": [previous_turn, current_turn],
                    },
                )
            )
            pattern_edges.append(
                CausalEdge(
                    source=previous.node.id,
                    target=pattern_id,
                    relation="reverts_to",
                    evidence=evidence,
                    rationale=(
                        f"{previous.node.id} provides the state that "
                        f"{current.node.id} later reverts back to."
                    ),
                    metadata={
                        "proposer": "pattern_detector",
                        "pattern_type": "inverse_reversion",
                        "pattern_state_match": True,
                        "entity": entity,
                        "previous_delta_id": previous.node.id,
                        "current_delta_id": current.node.id,
                        "start_state": previous.before_label,
                        "intermediate_state": previous.after_label,
                        "final_state": current.after_label,
                        "source_event_ids": source_event_ids,
                    },
                )
            )
            pattern_edges.append(
                CausalEdge(
                    source=current.node.id,
                    target=pattern_id,
                    relation="undoes",
                    evidence=evidence,
                    rationale=text,
                    metadata={
                        "proposer": "pattern_detector",
                        "pattern_type": "inverse_reversion",
                        "pattern_state_match": True,
                        "entity": entity,
                        "previous_delta_id": previous.node.id,
                        "current_delta_id": current.node.id,
                        "start_state": previous.before_label,
                        "intermediate_state": previous.after_label,
                        "final_state": current.after_label,
                        "source_event_ids": source_event_ids,
                    },
                )
            )

    return pattern_nodes, pattern_edges


def _state_deltas(delta_nodes: List[MemoryNode]) -> List[_DeltaState]:
    states: List[_DeltaState] = []
    for node in delta_nodes:
        if node.node_type != "state_delta":
            continue
        before_label = str(node.metadata.get("before", "")).strip()
        after_label = str(node.metadata.get("after", "")).strip()
        before = _normalize_state(before_label)
        after = _normalize_state(after_label)
        if not before or not after or before == after:
            continue
        entity = _entity_key(node)
        if not entity:
            continue
        states.append(
            _DeltaState(
                node=node,
                entity=entity,
                before=before,
                after=after,
                before_label=before_label,
                after_label=after_label,
            )
        )
    return states


def _preferred_states(states: List[_DeltaState]) -> List[_DeltaState]:
    """Prefer same-turn causal deltas when both extractor shapes are present."""

    converted = [
        state
        for state in states
        if state.node.metadata.get("converted_from_self_edge")
    ]
    return converted or states


def _is_inverse_transition(previous: _DeltaState, current: _DeltaState) -> bool:
    if previous.node.id == current.node.id:
        return False
    previous_turn = _effective_turn(previous.node)
    current_turn = _effective_turn(current.node)
    if current_turn < previous_turn:
        return False
    if current_turn - previous_turn > 3:
        return False
    return previous.before == current.after and previous.after == current.before


def _pattern_text(entity: str, previous: _DeltaState, current: _DeltaState) -> str:
    previous_cause = str(previous.node.metadata.get("cause", "")).strip()
    current_cause = str(current.node.metadata.get("cause", "")).strip()
    previous_label = previous_cause or f"turn {_effective_turn(previous.node)}"
    current_label = current_cause or f"turn {_effective_turn(current.node)}"
    return (
        f"{current_label} undoes {previous_label}: {entity} returns from "
        f"{previous.after_label} to {previous.before_label}, indicating no net "
        "progress for that state."
    )


def _effective_turn(node: MemoryNode) -> int:
    for key in ("effect_turn", "event_turn", "cause_turn"):
        value = _safe_int(node.metadata.get(key))
        if value is not None:
            return value
    source_turns = node.metadata.get("source_turns")
    if isinstance(source_turns, list):
        turns = [_safe_int(value) for value in source_turns]
        valid_turns = [turn for turn in turns if turn is not None]
        if valid_turns:
            return max(valid_turns)
    return node.turn_end


def _entity_key(node: MemoryNode) -> str:
    refs = [ref for ref in node.entity_refs if str(ref).strip()]
    if refs:
        return _normalize_entity(refs[0])
    entity = node.metadata.get("entity")
    if entity:
        return _normalize_entity(entity)
    return ""


def _normalize_entity(value: Any) -> str:
    return " ".join(str(value or "").lower().split())


def _normalize_state(value: Any) -> str:
    text = str(value or "").lower()
    text = re.sub(r"\([^)]*turn[^)]*\)", " ", text)
    text = text.replace("steps", "step")
    text = text.replace("'", "")
    text = text.replace('"', "")
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return " ".join(text.split())


def _safe_int(value: Any) -> int | None:
    try:
        if value is None or value == "":
            return None
        return int(value)
    except (TypeError, ValueError):
        return None


def _ordered_unique(values: List[str]) -> List[str]:
    seen: set[str] = set()
    unique: List[str] = []
    for value in values:
        if value in seen:
            continue
        seen.add(value)
        unique.append(value)
    return unique


def _join_unique_blocks(blocks: List[str]) -> str:
    return "\n\n".join(block for block in _ordered_unique([block.strip() for block in blocks]) if block)
