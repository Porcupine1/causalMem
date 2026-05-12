"""Chunk parsed trajectory events for memory construction."""

from __future__ import annotations

import re
from typing import List

from causalmem.schemas import EventNode, TrajectoryChunk


TOKEN_RE = re.compile(r"[A-Za-z0-9_]+|[^\sA-Za-z0-9_]", re.UNICODE)


def chunk_events(
    events: List[EventNode],
    chunk_size: int = 800,
    chunk_overlap: int = 80,
) -> List[TrajectoryChunk]:
    """Group ordered events into approximate token-budget chunks.

    Chunks preserve whole parsed events whenever possible so downstream displays
    can keep event ids and turn ranges attached to each compressed state.
    """

    if not events:
        return []

    size = max(1, int(chunk_size))
    # Keep overlap smaller than the chunk budget so the main loop always makes
    # forward progress, even with tiny chunk sizes.
    overlap = max(0, min(int(chunk_overlap), size - 1))
    event_token_counts = [count_tokens(event.source_span) for event in events]

    chunks: List[TrajectoryChunk] = []
    start = 0
    while start < len(events):
        end, token_count = _chunk_end(start, event_token_counts, size)
        chunk_events = events[start:end]
        if not chunk_events:
            break
        chunks.append(_make_chunk(len(chunks), chunk_events, size, overlap, token_count))
        if end >= len(events):
            break
        next_start = _overlap_start(start, end, event_token_counts, overlap)
        start = next_start if next_start > start else end

    return chunks


def count_tokens(text: str) -> int:
    """Return the lightweight token count used by construction chunking."""

    return len(TOKEN_RE.findall(text))


def _chunk_end(start: int, token_counts: List[int], chunk_size: int) -> tuple[int, int]:
    # Always include at least one event, even if that single source span exceeds
    # the requested token budget.
    end = start
    total = 0
    while end < len(token_counts):
        next_count = token_counts[end]
        if end > start and total + next_count > chunk_size:
            break
        total += next_count
        end += 1
    return end, total


def _overlap_start(
    start: int,
    end: int,
    token_counts: List[int],
    chunk_overlap: int,
) -> int:
    if chunk_overlap <= 0:
        return end

    # Walk backward through whole events until the overlap budget is filled.
    total = 0
    overlap_start = end
    for idx in range(end - 1, start - 1, -1):
        next_total = total + token_counts[idx]
        if total > 0 and next_total > chunk_overlap:
            break
        total = next_total
        overlap_start = idx
    return overlap_start


def _make_chunk(
    index: int,
    events: List[EventNode],
    chunk_size: int,
    chunk_overlap: int,
    token_count: int,
) -> TrajectoryChunk:
    return TrajectoryChunk(
        id=f"c{index + 1}",
        index=index,
        event_ids=[event.id for event in events],
        turn_start=_event_turn(events[0]),
        turn_end=_event_turn(events[-1]),
        text="\n\n".join(event.source_span for event in events),
        metadata={
            "chunk_size": chunk_size,
            "chunk_overlap": chunk_overlap,
            "chunk_size_unit": "tokens",
            "token_count": token_count,
            "event_count": len(events),
        },
    )


def _event_turn(event: EventNode) -> int:
    turn_number = event.metadata.get("turn_number")
    if isinstance(turn_number, int):
        return turn_number
    return event.turn_index
