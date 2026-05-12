"""Event and candidate-edge extraction."""

from __future__ import annotations

import json
import re
from typing import Any, Dict, Iterable, List, Mapping, Optional, Tuple

from causalmem.chunker import count_tokens
from causalmem.prompts import CAUSAL_PROMPT_TEMPLATE
from causalmem.llm_client import LLMUnavailable
from causalmem.parser import split_trajectory
from causalmem.schemas import ALLOWED_RELATIONS, CausalEdge, EventNode

DEFAULT_MAX_LLM_TRAJECTORY_TOKENS = 200_000
DEFAULT_MAX_LLM_PREVIOUS_STATE_TOKENS = 20_000


SYSTEM_PROMPT = """You are the memory construction component for CausalMem.
CausalMem differs from a standard causal-graph memory system: causal edges are not trusted as facts. They are proposed as evidence-backed hypotheses that a deterministic verifier will score, filter, and display.

Follow the user's AMA-Agent-style construction prompt and preserve the requested output markers:
- **CAUSAL_GRAPH**
- **STATE_DELTAS**
- **STATE_MEMORY**

Only propose causal relationships supported by concrete trajectory evidence. Avoid generic temporal edges, vague correlations, and unsupported causal guesses."""


def extract_memory_parts(
    traj_text: str,
    task: str = "",
    llm_client: Optional[Any] = None,
    use_llm: bool = True,
    max_llm_trajectory_tokens: int = DEFAULT_MAX_LLM_TRAJECTORY_TOKENS,
    max_llm_previous_state_tokens: int = DEFAULT_MAX_LLM_PREVIOUS_STATE_TOKENS,
) -> Tuple[str, List[EventNode], List[CausalEdge], Dict[str, Any]]:
    """Return state summary, canonical events, candidate edges, and metadata."""

    events = split_trajectory(traj_text)
    if use_llm and llm_client is not None:
        try:
            state_summary, edges, metadata = _extract_with_llm(
                traj_text=traj_text,
                task=task,
                events=events,
                llm_client=llm_client,
                previous_state_text="",
                max_trajectory_tokens=max_llm_trajectory_tokens,
                max_previous_state_tokens=max_llm_previous_state_tokens,
            )
            return state_summary, events, edges, metadata
        except (LLMUnavailable, ValueError, json.JSONDecodeError) as exc:
            state_summary, edges = _extract_heuristically(task, events)
            return state_summary, events, edges, {
                "extractor": "heuristic_fallback",
                "llm_error": str(exc),
            }
        except Exception as exc:
            if not _is_token_limit_error(exc):
                raise
            state_summary, edges = _extract_heuristically(task, events)
            return state_summary, events, edges, {
                "extractor": "heuristic_fallback",
                "llm_error": str(exc),
                "fallback_reason": "token_limit",
            }

    state_summary, edges = _extract_heuristically(task, events)
    return state_summary, events, edges, {"extractor": "heuristic"}


def extract_candidate_edges(
    traj_text: str,
    task: str,
    events: List[EventNode],
    llm_client: Optional[Any] = None,
    use_llm: bool = True,
    previous_state_text: str = "",
    max_llm_trajectory_tokens: int = DEFAULT_MAX_LLM_TRAJECTORY_TOKENS,
    max_llm_previous_state_tokens: int = DEFAULT_MAX_LLM_PREVIOUS_STATE_TOKENS,
) -> Tuple[str, List[CausalEdge], Dict[str, Any]]:
    """Extract causal candidate edges for already parsed events."""

    # The extractor is only a proposer. Downstream verification decides whether
    # these edges become high-confidence retrieval evidence.
    if use_llm and llm_client is not None:
        try:
            return _extract_with_llm(
                traj_text=traj_text,
                task=task,
                events=events,
                llm_client=llm_client,
                previous_state_text=previous_state_text,
                max_trajectory_tokens=max_llm_trajectory_tokens,
                max_previous_state_tokens=max_llm_previous_state_tokens,
            )
        except (LLMUnavailable, ValueError, json.JSONDecodeError) as exc:
            state_summary, edges = _extract_heuristically(task, events)
            return state_summary, edges, {
                "extractor": "heuristic_fallback",
                "llm_error": str(exc),
            }
        except Exception as exc:
            if not _is_token_limit_error(exc):
                raise
            state_summary, edges = _extract_heuristically(task, events)
            return state_summary, edges, {
                "extractor": "heuristic_fallback",
                "llm_error": str(exc),
                "fallback_reason": "token_limit",
            }

    state_summary, edges = _extract_heuristically(task, events)
    return state_summary, edges, {"extractor": "heuristic"}


def extract_temporal_edges(
    events: List[EventNode],
    existing_edges: Iterable[CausalEdge] = (),
) -> List[CausalEdge]:
    """Create adjacent temporal-order edges not already represented."""

    existing_pairs = {
        (edge.source, edge.target)
        for edge in existing_edges
        if edge.source and edge.target
    }
    temporal_edges: List[CausalEdge] = []
    for source, target in zip(events, events[1:]):
        # Avoid duplicating an adjacent pair that was already proposed as a
        # stronger causal/dependency relation.
        if (source.id, target.id) in existing_pairs:
            continue
        source_time = _event_exact_time(source)
        target_time = _event_exact_time(target)
        temporal_kind = "exact" if source_time is not None or target_time is not None else "relative"
        temporal_edges.append(
            CausalEdge(
                source=source.id,
                target=target.id,
                relation="temporal",
                evidence=_edge_evidence(source, target),
                rationale="Adjacent trajectory order.",
                metadata={
                    "proposer": "temporal_extractor",
                    "temporal_kind": temporal_kind,
                    "source_turn": _event_turn(source),
                    "target_turn": _event_turn(target),
                    "source_time": source_time,
                    "target_time": target_time,
                },
            )
        )
    return temporal_edges


def _extract_with_llm(
    traj_text: str,
    task: str,
    events: List[EventNode],
    llm_client: Any,
    previous_state_text: str = "",
    max_trajectory_tokens: int = DEFAULT_MAX_LLM_TRAJECTORY_TOKENS,
    max_previous_state_tokens: int = DEFAULT_MAX_LLM_PREVIOUS_STATE_TOKENS,
) -> Tuple[str, List[CausalEdge], Dict[str, Any]]:
    trajectory_text, trajectory_metadata = _limited_trajectory_text(
        traj_text,
        events,
        max_trajectory_tokens,
    )
    previous_state_text, previous_state_metadata = _limited_text(
        previous_state_text,
        max_previous_state_tokens,
    )
    user_prompt = CAUSAL_PROMPT_TEMPLATE.format(
        task=task,
        trajectory_text=trajectory_text,
        previous_state_text=previous_state_text,
    )
    raw = llm_client.complete(SYSTEM_PROMPT, user_prompt)
    state_summary = _extract_state_memory(raw)
    delta_items = _extract_state_deltas(raw)
    graph_error = ""
    try:
        edge_items = _extract_ama_causal_graph(raw)
    except (ValueError, json.JSONDecodeError) as exc:
        # State memory and state deltas are useful construction artifacts even
        # when the causal graph section is malformed.
        edge_items = []
        graph_error = str(exc)
    edges = [_coerce_ama_edge(item, events) for item in edge_items if isinstance(item, Mapping)]
    metadata: Dict[str, Any] = {
        "extractor": "llm_ama_causal",
        "prompt_style": "ama_causal",
        "raw_edge_count": len(edge_items),
        "raw_delta_count": len(delta_items),
        "state_delta_items": delta_items,
        "llm_raw_output": raw,
        **trajectory_metadata,
        **previous_state_metadata,
    }
    if graph_error:
        metadata["causal_graph_error"] = graph_error
        metadata["causal_graph_salvaged"] = bool(state_summary or delta_items)
    return state_summary, edges, metadata


def _limited_trajectory_text(
    traj_text: str,
    events: List[EventNode],
    max_tokens: int,
) -> Tuple[str, Dict[str, Any]]:
    original_tokens = count_tokens(traj_text)
    if max_tokens <= 0 or original_tokens <= max_tokens:
        return traj_text, {
            "llm_trajectory_tokens": original_tokens,
            "llm_trajectory_token_limit": max_tokens,
            "llm_trajectory_limited": False,
            "llm_trajectory_events": len(events),
        }

    parts: List[str] = []
    total_tokens = 0
    for event in events:
        event_text = event.source_span
        event_tokens = count_tokens(event_text)
        if parts and total_tokens + event_tokens > max_tokens:
            break
        if not parts and event_tokens > max_tokens:
            limited = _truncate_to_token_budget(event_text, max_tokens)
            return limited, {
                "llm_trajectory_tokens": count_tokens(limited),
                "llm_trajectory_original_tokens": original_tokens,
                "llm_trajectory_token_limit": max_tokens,
                "llm_trajectory_limited": True,
                "llm_trajectory_events": 1,
                "llm_trajectory_original_events": len(events),
            }
        parts.append(event_text)
        total_tokens += event_tokens

    limited_text = "\n\n".join(parts)
    return limited_text, {
        "llm_trajectory_tokens": count_tokens(limited_text),
        "llm_trajectory_original_tokens": original_tokens,
        "llm_trajectory_token_limit": max_tokens,
        "llm_trajectory_limited": True,
        "llm_trajectory_events": len(parts),
        "llm_trajectory_original_events": len(events),
    }


def _limited_text(text: str, max_tokens: int) -> Tuple[str, Dict[str, Any]]:
    original_tokens = count_tokens(text)
    if max_tokens <= 0 or original_tokens <= max_tokens:
        return text, {
            "llm_previous_state_tokens": original_tokens,
            "llm_previous_state_token_limit": max_tokens,
            "llm_previous_state_limited": False,
        }
    limited = _truncate_to_token_budget(text, max_tokens)
    return limited, {
        "llm_previous_state_tokens": count_tokens(limited),
        "llm_previous_state_original_tokens": original_tokens,
        "llm_previous_state_token_limit": max_tokens,
        "llm_previous_state_limited": True,
    }


def _truncate_to_token_budget(text: str, max_tokens: int) -> str:
    if max_tokens <= 0:
        return ""
    token_count = count_tokens(text)
    if token_count <= max_tokens:
        return text
    cut = max(1, int(len(text) * max_tokens / max(token_count, 1) * 0.95))
    truncated = text[:cut].rstrip()
    while count_tokens(truncated) > max_tokens and cut > 1:
        cut = max(1, int(cut * 0.9))
        truncated = text[:cut].rstrip()
    return truncated


def _is_token_limit_error(exc: Exception) -> bool:
    text = str(exc).lower()
    return (
        "max_tokens_per_request" in text
        or "maximum context length" in text
        or "requested" in text
        and "tokens" in text
        and "max" in text
    )


def _extract_heuristically(task: str, events: List[EventNode]) -> Tuple[str, List[CausalEdge]]:
    summary = task.strip() or _summarize_events(events)
    edges: List[CausalEdge] = []
    # No-LLM mode favors simple recall. The verifier will downgrade most plain
    # temporal guesses, but tests and local debugging still get a usable graph.
    for source, target in zip(events, events[1:]):
        relation = _guess_relation(source, target)
        evidence = target.source_span.strip()
        metadata = {"proposer": "heuristic"}
        if relation == "temporal":
            source_time = _event_exact_time(source)
            target_time = _event_exact_time(target)
            metadata.update(
                {
                    "temporal_kind": "exact"
                    if source_time is not None or target_time is not None
                    else "relative",
                    "source_turn": _event_turn(source),
                    "target_turn": _event_turn(target),
                    "source_time": source_time,
                    "target_time": target_time,
                }
            )
        edges.append(
            CausalEdge(
                source=source.id,
                target=target.id,
                relation=relation,
                evidence=evidence,
                rationale="Heuristic adjacent-event dependency.",
                metadata=metadata,
            )
        )
    return summary, edges


def _guess_relation(source: EventNode, target: EventNode) -> str:
    target_text = target.text.lower()
    if any(word in target_text for word in ["unlock", "craft", "build", "open", "enable"]):
        return "enables"
    if any(word in target_text for word in ["instead", "now", "updated", "override", "no longer"]):
        return "overrides"
    return "temporal"


def _summarize_events(events: Iterable[EventNode]) -> str:
    event_list = list(events)
    if not event_list:
        return ""
    first = event_list[0].text
    last = event_list[-1].text
    if first == last:
        return first[:300]
    return f"{first[:150]} ... {last[:150]}"


def _coerce_llm_edge(item: Mapping[str, Any]) -> CausalEdge:
    relation = str(item.get("relation", "")).strip().lower()
    if relation not in ALLOWED_RELATIONS:
        relation = relation.replace("-", "_").replace(" ", "_")
    return CausalEdge(
        source=str(item.get("source", "")).strip(),
        target=str(item.get("target", "")).strip(),
        relation=relation,
        evidence=str(item.get("evidence", "")).strip(),
        rationale=str(item.get("rationale", "")).strip(),
        metadata={"proposer": "llm"},
    )


def _coerce_ama_edge(item: Mapping[str, Any], events: List[EventNode]) -> CausalEdge:
    # AMA-style prompts return turn numbers, so resolve them back to the
    # canonical EventNode ids used by schemas, retrieval, and graph export.
    cause_turn = _safe_int(item.get("cause_turn"))
    effect_turn = _safe_int(item.get("effect_turn"))
    source_event = _event_for_turn(events, cause_turn)
    target_event = _event_for_turn(events, effect_turn)

    source_id = source_event.id if source_event else ""
    target_id = target_event.id if target_event else ""
    same_turn = bool(source_id and source_id == target_id and cause_turn == effect_turn)
    relation = "updates" if same_turn else "causes"
    evidence = _edge_evidence(source_event, target_event)
    cause = str(item.get("cause", "")).strip()
    effect = str(item.get("effect", "")).strip()
    rationale = f"Cause: {cause} | Effect: {effect}".strip()

    return CausalEdge(
        source=source_id,
        target=target_id,
        relation=relation,
        evidence=evidence,
        rationale=rationale,
        metadata={
            "proposer": "llm_ama_causal",
            "same_turn_causal": same_turn,
            "cause_turn": cause_turn,
            "effect_turn": effect_turn,
            "entities": item.get("entities", []),
            "cause": cause,
            "effect": effect,
            "turn_resolution_failed": source_event is None or target_event is None,
        },
    )


def _extract_ama_causal_graph(raw: str) -> List[Dict[str, Any]]:
    section = _marker_section(raw, "**CAUSAL_GRAPH**", stop_marker="**STATE_DELTAS**")
    if not section:
        section = _marker_section(raw, "**CAUSAL_GRAPH**", stop_marker="**STATE_MEMORY**")
    if not section:
        raise ValueError("Causal prompt response missing **CAUSAL_GRAPH** marker")
    match = re.search(r"\[.*\]", section, flags=re.DOTALL)
    if not match:
        raise ValueError("Causal graph marker did not contain a JSON array")
    payload = json.loads(match.group(0))
    if not isinstance(payload, list):
        raise ValueError("Causal graph must be a JSON array")
    return payload


def _extract_state_deltas(raw: str) -> List[Dict[str, Any]]:
    section = _marker_section(raw, "**STATE_DELTAS**", stop_marker="**STATE_MEMORY**")
    if not section:
        return []
    match = re.search(r"\[.*\]", section, flags=re.DOTALL)
    if not match:
        return []
    try:
        payload = json.loads(match.group(0))
    except json.JSONDecodeError:
        return []
    if not isinstance(payload, list):
        return []
    return [dict(item) for item in payload if isinstance(item, Mapping)]


def _extract_state_memory(raw: str) -> str:
    section = _marker_section(raw, "**STATE_MEMORY**")
    if section:
        return section.strip()
    return ""


def _marker_section(raw: str, marker: str, stop_marker: str | None = None) -> str:
    upper = raw.upper()
    marker_upper = marker.upper()
    start = upper.find(marker_upper)
    if start < 0:
        return ""
    start += len(marker)
    if stop_marker:
        stop = upper.find(stop_marker.upper(), start)
        if stop >= 0:
            return raw[start:stop].strip()
    return raw[start:].strip()


def _event_for_turn(events: List[EventNode], turn: int | None) -> EventNode | None:
    if turn is None:
        return None
    for event in events:
        if event.metadata.get("turn_number", event.turn_index) == turn:
            return event
    for event in events:
        if event.turn_index == turn:
            return event
    return None


def _edge_evidence(source_event: EventNode | None, target_event: EventNode | None) -> str:
    # Include both endpoint spans when available because the verifier checks
    # whether evidence overlaps source and target event tokens.
    if source_event is None and target_event is None:
        return ""
    if source_event is target_event or target_event is None:
        return source_event.source_span if source_event else ""
    if source_event is None:
        return target_event.source_span
    return f"{source_event.source_span}\n\n{target_event.source_span}"


def _event_turn(event: EventNode) -> int:
    turn_number = event.metadata.get("turn_number")
    if isinstance(turn_number, int):
        return turn_number
    return event.turn_index


def _event_exact_time(event: EventNode) -> str | None:
    for key in ("time", "timestamp", "date", "datetime"):
        value = event.metadata.get(key)
        if value:
            return str(value)
    turn_number = event.metadata.get("turn_number")
    if isinstance(turn_number, int):
        return str(turn_number)
    match = re.search(
        r"\b(?:\d{4}-\d{2}-\d{2}(?:[ T]\d{2}:\d{2}(?::\d{2})?)?|\d{1,2}:\d{2}(?:\s?[AP]M)?)\b",
        event.source_span,
        flags=re.IGNORECASE,
    )
    return match.group(0) if match else None


def _safe_int(value: Any) -> int | None:
    try:
        if value is None or value == "":
            return None
        return int(value)
    except (TypeError, ValueError):
        return None


def _parse_json_object(raw: str) -> Dict[str, Any]:
    text = raw.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?", "", text).strip()
        text = re.sub(r"```$", "", text).strip()
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, flags=re.DOTALL)
        if not match:
            raise
        payload = json.loads(match.group(0))
    if not isinstance(payload, dict):
        raise ValueError("LLM extraction must return a JSON object")
    return payload
