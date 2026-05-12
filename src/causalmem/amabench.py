"""Helpers for working with the official AMA-Bench JSONL format."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Iterable, Optional


def read_jsonl(path: Path) -> Iterable[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def load_episode(path: Path, episode_index: int) -> Dict[str, Any]:
    for idx, episode in enumerate(read_jsonl(path)):
        if idx == episode_index:
            return episode
    raise IndexError(f"Episode index out of range: {episode_index}")


def format_trajectory(trajectory: Any) -> str:
    if isinstance(trajectory, str):
        return trajectory
    if not isinstance(trajectory, list):
        return str(trajectory)

    turns = []
    for idx, turn in enumerate(trajectory):
        if isinstance(turn, dict):
            turn_idx = turn.get("turn_idx", idx)
            action = turn.get("action", "")
            observation = turn.get("observation", "")
            turns.append(
                "\n".join(
                    [
                        f"Turn {turn_idx}",
                        f"Action: {action}",
                        f"Observation: {observation}",
                    ]
                )
            )
        else:
            turns.append(f"Turn {idx}\nObservation: {turn}")
    return "\n\n".join(turns)


def iter_questions(
    episode: Dict[str, Any],
    questions_per_episode: Optional[int] = None,
    question_type: Optional[str] = None,
) -> Iterable[Dict[str, Any]]:
    qa_pairs = episode.get("qa_pairs")
    if isinstance(qa_pairs, list):
        emitted = 0
        for qa in qa_pairs:
            if questions_per_episode is not None and emitted >= questions_per_episode:
                break
            if not isinstance(qa, dict):
                continue
            if question_type and str(qa.get("type", "")).upper() != question_type.upper():
                continue
            emitted += 1
            yield qa
        return

    question = first_present(episode, "question", "query", "qa_question")
    if question:
        yield {
            "question": question,
            "answer": first_present(episode, "answer", "reference_answer", "gold_answer"),
            "type": episode.get("type"),
            "question_uuid": episode.get("question_uuid"),
        }


def first_present(example: Dict[str, Any], *keys: str) -> Optional[Any]:
    for key in keys:
        value = example.get(key)
        if value:
            return value
    return None

