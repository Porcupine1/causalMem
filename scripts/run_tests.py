#!/usr/bin/env python3
"""Dependency-free fallback test runner for this small repo."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

TEST_MODULES = [
    "tests.test_chunker",
    "tests.test_parser",
    "tests.test_state_compression",
    "tests.test_llm_client",
    "tests.test_verifier",
    "tests.test_retriever",
    "tests.test_patterns",
    "tests.test_method",
    "tests.test_graph_export",
    "tests.test_adversarial_retrieval_modes",
    "tests.test_dataset_memory_store",
    "tests.test_workbench_results",
    "tests.test_ama_subset_runner",
]


def main() -> None:
    count = 0
    for name in TEST_MODULES:
        module = importlib.import_module(name)
        for attr, fn in sorted(vars(module).items()):
            if attr.startswith("test_") and callable(fn):
                fn()
                print(f"PASS {name}.{attr}")
                count += 1
    print(f"Executed {count} tests")


if __name__ == "__main__":
    main()
