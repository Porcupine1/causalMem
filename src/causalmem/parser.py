"""Trajectory parsing for CausalMem V0."""

from __future__ import annotations

import re
from typing import List

from causalmem.schemas import EventNode


TURN_RE = re.compile(
    r"^\s*(?:Turn|Step|Timestep|Time step)\s*[:#-]?\s*(\d+)?\b",
    re.IGNORECASE,
)
ACTION_RE = re.compile(r"^\s*(?:Action|Act)\s*:\s*(.+)$", re.IGNORECASE)
OBS_RE = re.compile(r"^\s*(?:Observation|Obs|Result)\s*:\s*(.+)$", re.IGNORECASE)


def split_trajectory(traj_text: str) -> List[EventNode]:
    """Split trajectory text into ordered event nodes.

    traces often use "Turn N" or "Step N" markers. If those markers
    are absent, this falls back to paragraph chunks, then a single full-trace
    event as a final fallback.
    """

    text = traj_text.strip()
    if not text:
        return []

    chunks = _split_by_turn_markers(text)
    if len(chunks) <= 1:
        paragraph_chunks = [chunk.strip() for chunk in re.split(r"\n\s*\n", text) if chunk.strip()]
        if len(paragraph_chunks) > 1:
            chunks = paragraph_chunks
    if not chunks:
        chunks = [text]

    events = []
    for idx, chunk in enumerate(chunks):
        action = _first_match(ACTION_RE, chunk)
        observation = _first_match(OBS_RE, chunk)
        turn_number = _turn_number(chunk)
        event = EventNode(
            id=f"e{idx + 1}",
            turn_index=idx,
            text=_compact(chunk),
            source_span=chunk,
            action=action,
            observation=observation,
            metadata={"turn_number": turn_number} if turn_number is not None else {},
        )
        events.append(event)
    return events


def _split_by_turn_markers(text: str) -> List[str]:
    lines = text.splitlines()
    chunks: List[List[str]] = []
    current: List[str] = []

    for line in lines:
        if TURN_RE.match(line) and current:
            chunks.append(current)
            current = []
        current.append(line)
    if current:
        chunks.append(current)

    return ["\n".join(chunk).strip() for chunk in chunks if "\n".join(chunk).strip()]


def _first_match(pattern: re.Pattern[str], text: str) -> str:
    for line in text.splitlines():
        match = pattern.match(line)
        if match:
            return match.group(1).strip()
    return ""


def _turn_number(text: str) -> int | None:
    first_line = text.splitlines()[0] if text.splitlines() else ""
    match = TURN_RE.match(first_line)
    if not match or match.group(1) is None:
        return None
    return int(match.group(1))


def _compact(text: str, limit: int = 1000) -> str:
    compacted = re.sub(r"\s+", " ", text).strip()
    if len(compacted) <= limit:
        return compacted
    return compacted[: limit - 3].rstrip() + "..."
