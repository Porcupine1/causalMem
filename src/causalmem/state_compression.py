"""Chunk-level state compression for memory construction."""

from __future__ import annotations

import json
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Dict, Iterable, List, Tuple

from causalmem.prompts import COMPRESS_PROMPT_TEMPLATE
from causalmem.llm_client import LLMUnavailable
from causalmem.schemas import StateRecord, TrajectoryChunk


COMPRESS_SYSTEM_PROMPT = """You compress trajectory chunks into structured state memory.
Return concise, objective state. Preserve exact values, locations, errors, dates, names,and turn references.
Place the state after the **STATE_MEMORY** marker."""


def compress_chunks(
    chunks: List[TrajectoryChunk],
    task: str,
    llm_client: Any = None,
    use_llm: bool = True,
    max_workers: int = 1,
) -> Tuple[str, List[TrajectoryChunk], List[StateRecord], Dict[str, Any]]:
    """Compress each trajectory chunk and parse structured state records."""

    worker_count = max(1, int(max_workers or 1))
    metadata: Dict[str, Any] = {
        "compression": "llm" if use_llm and llm_client is not None else "heuristic",
        "chunk_count": len(chunks),
        "compression_workers": worker_count,
        "compression_parallel": bool(use_llm and llm_client is not None and worker_count > 1),
    }
    errors: List[str] = []
    raw_outputs: List[Dict[str, str]] = []
    previous_state = ""
    state_records: List[StateRecord] = []

    if use_llm and llm_client is not None and worker_count > 1 and len(chunks) > 1:
        results: Dict[str, Tuple[str, str]] = {}
        with ThreadPoolExecutor(max_workers=worker_count) as executor:
            future_map = {
                executor.submit(
                    _compress_chunk_with_llm,
                    chunk=chunk,
                    task=task,
                    previous_state="",
                    llm_client=llm_client,
                ): chunk
                for chunk in chunks
            }
            for future in as_completed(future_map):
                chunk = future_map[future]
                try:
                    compressed_state, raw_output = future.result()
                    results[chunk.id] = (compressed_state, raw_output)
                except (LLMUnavailable, ValueError, json.JSONDecodeError) as exc:
                    errors.append(f"{chunk.id}: {exc}")
                    results[chunk.id] = (_heuristic_chunk_state(chunk), "")

        for chunk in chunks:
            compressed_state, raw_output = results.get(chunk.id, (_heuristic_chunk_state(chunk), ""))
            chunk.compressed_state = compressed_state
            if raw_output:
                raw_outputs.append({"chunk_id": chunk.id, "raw_output": raw_output})
            records = parse_state_records(compressed_state, chunk, start_index=len(state_records) + 1)
            state_records.extend(records)
    else:
        for chunk in chunks:
            compressed_state = ""
            # Give each LLM call recent compressed state so summaries can carry
            # entity/location continuity across chunk boundaries.
            if use_llm and llm_client is not None:
                try:
                    compressed_state, raw_output = _compress_chunk_with_llm(
                        chunk=chunk,
                        task=task,
                        previous_state=previous_state,
                        llm_client=llm_client,
                    )
                    raw_outputs.append({"chunk_id": chunk.id, "raw_output": raw_output})
                except (LLMUnavailable, ValueError, json.JSONDecodeError) as exc:
                    errors.append(f"{chunk.id}: {exc}")
                    compressed_state = _heuristic_chunk_state(chunk)
            else:
                compressed_state = _heuristic_chunk_state(chunk)

            chunk.compressed_state = compressed_state
            # Parse while chunk-local turn bounds are available; fallback records
            # still make every chunk searchable and inspectable.
            records = parse_state_records(compressed_state, chunk, start_index=len(state_records) + 1)
            state_records.extend(records)
            previous_state = _format_previous_state(chunks[: chunk.index + 1])

    if errors:
        metadata["compression"] = "heuristic_fallback"
        metadata["compression_errors"] = errors
    if raw_outputs:
        metadata["compression_raw_outputs"] = raw_outputs

    return _state_summary(chunks), chunks, state_records, metadata


def parse_state_records(
    state_text: str,
    chunk: TrajectoryChunk,
    start_index: int = 1,
) -> List[StateRecord]:
    """Parse JSON-style or text state memory into typed records."""

    # Accept several common LLM output shapes and normalize all of them into the
    # one StateRecord shape used by storage, display, and embeddings.
    payload = _parse_json_payload(state_text)
    records: List[StateRecord] = []
    if isinstance(payload, dict):
        records.extend(_records_from_obj_state(payload, chunk, start_index))
        if not records:
            records.extend(_records_from_mapping(payload, chunk, start_index))
    elif isinstance(payload, list):
        records.extend(_records_from_list(payload, chunk, start_index))

    if records:
        return records

    # Keep an unstructured record when parsing fails so the memory does not lose
    # the chunk's content.
    compact_state = _compact(state_text or chunk.text)
    return [
        StateRecord(
            id=f"s{start_index}",
            chunk_id=chunk.id,
            entity="chunk",
            state=compact_state,
            turn_start=chunk.turn_start,
            turn_end=chunk.turn_end,
            source_text=state_text,
            metadata={"parser": "text_fallback"},
        )
    ]


def _compress_chunk_with_llm(
    chunk: TrajectoryChunk,
    task: str,
    previous_state: str,
    llm_client: Any,
) -> Tuple[str, str]:
    user_prompt = COMPRESS_PROMPT_TEMPLATE.format(
        task=task,
        trajectory_text=chunk.text,
        previous_state_text=previous_state,
    )
    raw = llm_client.complete(COMPRESS_SYSTEM_PROMPT, user_prompt)
    state = _marker_section(raw, "**STATE_MEMORY**")
    return state or raw.strip(), raw


def _records_from_obj_state(
    payload: Dict[str, Any],
    chunk: TrajectoryChunk,
    start_index: int,
) -> List[StateRecord]:
    obj_state = payload.get("obj_state")
    if not isinstance(obj_state, dict):
        return []

    records: List[StateRecord] = []
    for entity, items in obj_state.items():
        item_list = items if isinstance(items, list) else [items]
        for item in item_list:
            record = _record_from_item(
                item=item,
                entity=str(entity),
                chunk=chunk,
                record_id=f"s{start_index + len(records)}",
                parser="obj_state_json",
            )
            records.append(record)
    return records


def _records_from_mapping(
    payload: Dict[str, Any],
    chunk: TrajectoryChunk,
    start_index: int,
) -> List[StateRecord]:
    if _looks_like_state_item(payload):
        return [
            _record_from_item(
                item=payload,
                entity=str(payload.get("entity", payload.get("object", "state"))),
                chunk=chunk,
                record_id=f"s{start_index}",
                parser="state_json",
            )
        ]

    records: List[StateRecord] = []
    for key, value in payload.items():
        if key in {"objects", "entities"}:
            continue
        if isinstance(value, (dict, list)):
            nested = value if isinstance(value, list) else [value]
            for item in nested:
                records.append(
                    _record_from_item(
                        item=item,
                        entity=str(key),
                        chunk=chunk,
                        record_id=f"s{start_index + len(records)}",
                        parser="mapping_json",
                    )
                )
        elif isinstance(value, str):
            records.append(
                StateRecord(
                    id=f"s{start_index + len(records)}",
                    chunk_id=chunk.id,
                    entity=str(key),
                    state=value,
                    turn_start=chunk.turn_start,
                    turn_end=chunk.turn_end,
                    source_text=json.dumps(payload, sort_keys=True),
                    metadata={"parser": "mapping_json"},
                )
            )
    return records


def _records_from_list(
    payload: List[Any],
    chunk: TrajectoryChunk,
    start_index: int,
) -> List[StateRecord]:
    records: List[StateRecord] = []
    for item in payload:
        records.append(
            _record_from_item(
                item=item,
                entity=_item_entity(item),
                chunk=chunk,
                record_id=f"s{start_index + len(records)}",
                parser="list_json",
            )
        )
    return records


def _record_from_item(
    item: Any,
    entity: str,
    chunk: TrajectoryChunk,
    record_id: str,
    parser: str,
) -> StateRecord:
    if isinstance(item, dict):
        state = str(
            item.get("state")
            or item.get("description")
            or item.get("value")
            or item.get("text")
            or item
        )
        turn = _safe_int(item.get("t", item.get("turn", item.get("turn_index"))))
        exact_time = _exact_time(item)
        metadata = {
            "parser": parser,
            "action": item.get("action", ""),
            "raw": item,
        }
    else:
        state = str(item)
        turn = None
        exact_time = None
        metadata = {"parser": parser}

    return StateRecord(
        id=record_id,
        chunk_id=chunk.id,
        entity=entity or "state",
        state=state,
        turn_start=turn if turn is not None else chunk.turn_start,
        turn_end=turn if turn is not None else chunk.turn_end,
        source_text=chunk.compressed_state,
        exact_time=exact_time,
        metadata=metadata,
    )


def _format_previous_state(chunks: Iterable[TrajectoryChunk]) -> str:
    states = [chunk.compressed_state for chunk in chunks if chunk.compressed_state]
    if not states:
        return ""
    return "Previous compressed state:\n" + "\n\n".join(states[-3:])


def _state_summary(chunks: List[TrajectoryChunk]) -> str:
    states = [chunk.compressed_state.strip() for chunk in chunks if chunk.compressed_state.strip()]
    return "\n\n".join(states)


def _heuristic_chunk_state(chunk: TrajectoryChunk) -> str:
    return _compact(chunk.text)


def _parse_json_payload(state_text: str) -> Any:
    text = state_text.strip()
    if not text:
        return None
    # LLM responses often wrap JSON in fenced blocks or brief prose; recover the
    # first object/list when the full text is not valid JSON.
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?", "", text).strip()
        text = re.sub(r"```$", "", text).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"(\{.*\}|\[.*\])", text, flags=re.DOTALL)
        if not match:
            return None
        try:
            return json.loads(match.group(0))
        except json.JSONDecodeError:
            return None


def _marker_section(raw: str, marker: str) -> str:
    upper = raw.upper()
    marker_upper = marker.upper()
    start = upper.find(marker_upper)
    if start < 0:
        return ""
    return raw[start + len(marker) :].strip()


def _looks_like_state_item(payload: Dict[str, Any]) -> bool:
    return any(key in payload for key in ("state", "description", "value", "text"))


def _item_entity(item: Any) -> str:
    if isinstance(item, dict):
        return str(item.get("entity", item.get("object", item.get("name", "state"))))
    return "state"


def _exact_time(item: Dict[str, Any]) -> str | None:
    for key in ("exact_time", "time", "timestamp", "date", "datetime"):
        value = item.get(key)
        if value:
            return str(value)
    return None


def _safe_int(value: Any) -> int | None:
    try:
        if value is None or value == "":
            return None
        return int(value)
    except (TypeError, ValueError):
        return None


def _compact(text: str, limit: int = 1000) -> str:
    compacted = re.sub(r"\s+", " ", text).strip()
    if len(compacted) <= limit:
        return compacted
    return compacted[: limit - 3].rstrip() + "..."
