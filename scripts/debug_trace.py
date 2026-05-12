#!/usr/bin/env python3
"""Inspect CausalMem construction and retrieval for one trace."""

from __future__ import annotations

import argparse
import io
import json
import sys
from contextlib import redirect_stdout
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from causalmem.amabench import format_trajectory, iter_questions, load_episode
from causalmem.llm_client import DEFAULT_OPENAI_MODEL
from causalmem.method import CausalMemMethod
from causalmem.retriever import retrieve_context


SAMPLE_TRACE = """Turn 1
Action: pick up key
Observation: The agent picked up the brass key.

Turn 2
Action: inspect door
Observation: The locked door requires the brass key.

Turn 3
Action: unlock door
Observation: The agent used the brass key and unlocked the door.
"""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--trace-file", type=Path)
    parser.add_argument("--data-file", type=Path, help="AMA-Bench-style JSONL file to load an episode from.")
    parser.add_argument("--episode-index", type=int, default=0, help="Zero-based row index for --data-file.")
    parser.add_argument("--question-index", type=int, default=0, help="Zero-based QA pair index for --data-file.")
    parser.add_argument("--question", default=None)
    parser.add_argument("--task", default="")
    parser.add_argument("--mode", default="verified_graph", choices=["lexical", "unverified_graph", "verified_graph"])
    parser.add_argument("--model", default=None)
    parser.add_argument("--config", default=None)
    parser.add_argument("--no-llm", action="store_true")
    parser.add_argument("--compression-workers", type=int, default=1)
    parser.add_argument("--verbose-construction", action="store_true")
    parser.add_argument(
        "--verbose-output-file",
        type=Path,
        help="Write the complete construction and retrieval transcript to this file.",
    )
    args = parser.parse_args()

    trace, task, question = _load_debug_example(args)
    args.task = task
    args.question = question
    if args.verbose_output_file:
        buffer = io.StringIO()
        with redirect_stdout(buffer):
            _run_trace(args, trace)
        _write_transcript(args.verbose_output_file, buffer.getvalue())
        print(f"Wrote verbose output to {args.verbose_output_file.resolve()}")
        return

    _run_trace(args, trace)


def _load_debug_example(args: argparse.Namespace) -> tuple[str, str, str]:
    if args.data_file:
        episode = load_episode(args.data_file, args.episode_index)
        trace = format_trajectory(episode.get("trajectory", ""))
        task = args.task or str(episode.get("task", ""))
        question = args.question or _episode_question(episode, args.question_index)
        return trace, task, question

    trace = args.trace_file.read_text(encoding="utf-8") if args.trace_file else SAMPLE_TRACE
    task = args.task
    question = args.question or "Why was the agent able to unlock the door?"
    return trace, task, question


def _episode_question(episode: dict, question_index: int) -> str:
    questions = list(iter_questions(episode))
    if not questions:
        return "What happened in this trajectory?"
    if question_index < 0 or question_index >= len(questions):
        raise IndexError(f"Question index out of range: {question_index}")
    return str(questions[question_index].get("question", "What happened in this trajectory?"))


def _run_trace(args: argparse.Namespace, trace: str) -> None:
    method = CausalMemMethod(
        config_path=args.config,
        model=args.model or DEFAULT_OPENAI_MODEL,
        use_llm=not args.no_llm,
        retrieval_mode=args.mode,
        compression_workers=args.compression_workers,
        verbose=args.verbose_construction,
    )
    memory = method.memory_construction(trace, task=args.task)

    if not args.verbose_construction:
        print("== Memory summary ==")
        print(json.dumps(memory.to_dict(), indent=2))
    print("\n== Retrieved context ==")
    print(retrieve_context(memory, args.question, mode=args.mode))


def _write_transcript(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
