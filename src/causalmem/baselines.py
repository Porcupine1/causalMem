"""Baseline retrieval helpers."""

from __future__ import annotations

from typing import Dict

from causalmem.retriever import RetrievalIndex, retrieve_context
from causalmem.schemas import CausalMemory


BASELINE_MODES = ("lexical", "unverified_graph", "verified_graph")


def run_retrieval_modes(
    memory: CausalMemory,
    question: str,
    top_k: int = 5,
    include_medium: bool = True,
) -> Dict[str, str]:
    index = RetrievalIndex(memory)
    return {
        mode: retrieve_context(
            memory,
            question,
            mode=mode,
            top_k=top_k,
            include_medium=include_medium,
            index=index,
        )
        for mode in BASELINE_MODES
    }

