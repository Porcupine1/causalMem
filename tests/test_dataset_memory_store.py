import json
import sqlite3
from pathlib import Path
import tempfile

from causalmem.dataset_processor import build_config_hash, matching_episode_count, process_dataset_batch
from causalmem.dataset_registry import discover_datasets, inspect_dataset
from causalmem.embedding_engine import HashEmbeddingEngine
from causalmem.evaluation import (
    judge_answer_against_reference,
    manual_retrieve,
    run_evaluation,
    summarize_records,
)
from causalmem.memory_store import MemoryStore


class _FakeLLMClient:
    def __init__(self, response: str) -> None:
        self.response = response
        self.calls = []

    def complete(self, system_prompt: str, user_prompt: str) -> str:
        self.calls.append((system_prompt, user_prompt))
        return self.response


class _FailingLLMClient:
    def complete(self, system_prompt: str, user_prompt: str) -> str:
        raise RuntimeError("judge unavailable")


def _write_dataset(path: Path) -> None:
    episodes = [
        {
            "episode_id": "game-1",
            "domain": "Game",
            "task_type": "babaisai",
            "task": "Open the door",
            "trajectory": [
                {"turn_idx": 1, "action": "pick up key", "observation": "The agent picked up the key."},
                {"turn_idx": 2, "action": "unlock door", "observation": "The key unlocked the door."},
            ],
            "qa_pairs": [
                {
                    "question": "Why could the agent unlock the door?",
                    "answer": "The agent picked up the key before unlocking the door.",
                    "type": "A",
                    "question_uuid": "q-game",
                }
            ],
        },
        {
            "episode_id": "sql-1",
            "domain": "TEXT2SQL",
            "task_type": "spider2",
            "task": "Find row",
            "trajectory": [
                {"turn_idx": 1, "action": "inspect schema", "observation": "The users table has an id column."},
                {"turn_idx": 2, "action": "write query", "observation": "The query selected users by id."},
            ],
            "qa_pairs": [
                {
                    "question": "Why did the query use id?",
                    "answer": "The schema showed that the users table has an id column.",
                    "type": "B",
                    "question_uuid": "q-sql",
                }
            ],
        },
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(item) for item in episodes), encoding="utf-8")


def test_dataset_registry_discovers_builtin_and_local_jsonl():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        data_path = root / "data" / "custom.jsonl"
        _write_dataset(data_path)

        datasets = discover_datasets(root)
        local = next(dataset for dataset in datasets if dataset.display_name == "custom.jsonl")

        assert any(dataset.id == "amabench_open_end_qa" for dataset in datasets)
        assert local.exists
        assert local.row_count == 2
        assert local.has_qa
        assert local.spaces == ["GAME", "TEXT2SQL"]
        assert local.question_types == ["A", "B"]


def test_memory_store_migrates_legacy_ui_schema():
    with tempfile.TemporaryDirectory() as tmp:
        db_path = Path(tmp) / "memories.sqlite"
        conn = sqlite3.connect(db_path)
        conn.executescript(
            """
            CREATE TABLE datasets (
              dataset_id TEXT PRIMARY KEY,
              display_name TEXT NOT NULL,
              path TEXT NOT NULL,
              download_url TEXT,
              row_count INTEGER NOT NULL DEFAULT 0,
              has_qa INTEGER NOT NULL DEFAULT 0,
              dataset_hash TEXT,
              metadata_json TEXT NOT NULL DEFAULT '{}',
              updated_at REAL NOT NULL
            );

            CREATE TABLE episodes (
              dataset_id TEXT NOT NULL,
              episode_index INTEGER NOT NULL,
              episode_id TEXT NOT NULL,
              space_id TEXT NOT NULL,
              category TEXT NOT NULL,
              task_type TEXT NOT NULL DEFAULT '',
              task TEXT NOT NULL DEFAULT '',
              build_config_hash TEXT NOT NULL DEFAULT '',
              memory_json TEXT NOT NULL DEFAULT '',
              edge_counts_json TEXT NOT NULL DEFAULT '{}',
              embedding_model TEXT NOT NULL DEFAULT '',
              embedding_count INTEGER NOT NULL DEFAULT 0,
              processed_at REAL NOT NULL,
              error TEXT,
              PRIMARY KEY (dataset_id, episode_index)
            );
            """
        )
        conn.close()

        store = MemoryStore(db_path)
        store.register_dataset(
            {
                "dataset_id": "custom",
                "display_name": "Custom",
                "path": "data/custom.jsonl",
                "row_count": 0,
                "metadata": {},
            }
        )
        dataset_columns = {row["name"] for row in store.conn.execute("PRAGMA table_info(datasets)")}

        assert "updated_at" not in dataset_columns
        assert store.processing_status("custom", 0)["status"] == "No rows"


def test_memory_store_processes_resumes_and_evaluates_dataset():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        data_path = root / "data" / "custom.jsonl"
        _write_dataset(data_path)
        dataset = inspect_dataset("custom", "Custom", data_path)
        store = MemoryStore(root / "memories.sqlite")
        engine = HashEmbeddingEngine(dimensions=32)

        first = process_dataset_batch(
            store,
            dataset,
            batch_size=1,
            use_llm=False,
            embedding_engine=engine,
        )
        second = process_dataset_batch(
            store,
            dataset,
            batch_size=5,
            use_llm=False,
            embedding_engine=engine,
        )
        third = process_dataset_batch(
            store,
            dataset,
            batch_size=5,
            use_llm=False,
            embedding_engine=engine,
        )

        assert first["processed"] == 1
        assert second["processed"] == 1
        assert third["processed"] == 0
        assert third["skipped"] == 2
        assert matching_episode_count(dataset, "GAME") == 1
        assert store.processing_status("custom", 2)["processed"] == 2
        game_status = store.processing_status("custom", 1, space_id="GAME")
        assert game_status["status"] == "Complete"
        assert game_status["processed"] == 1
        assert store.list_spaces("custom") == ["GAME", "TEXT2SQL"]
        assert store.list_question_types("custom", "GAME") == ["A"]

        eval_key, records = run_evaluation(
            store,
            "custom",
            space_id="GAME",
            limit=10,
            generate_answers=False,
        )
        cached = store.load_evaluation_records(eval_key)
        summary = summarize_records(records)

        assert len(records) == 1
        assert cached[0]["question_uuid"] == "q-game"
        assert summary["examples"] == 1
        assert "verified_graph" in summary["context_f1"]

        debug = manual_retrieve(
            store,
            "custom",
            "unlock door key",
            space_id="GAME",
            embedding_engine=engine,
        )
        assert debug["hits"]
        assert debug["hits"][0]["episode_id"] == "game-1"
        assert debug["hits"][0]["kind"] == "episode"
        assert debug["hits"][0]["matched_item"] == "deterministic_episode_scan"

        answer_client = _FakeLLMClient("The agent picked up the key before unlocking the door.")
        judge_client = _FakeLLMClient('{"label":"correct","score":1.0,"rationale":"Matches the reference."}')
        debug_with_answer = manual_retrieve(
            store,
            "custom",
            "unlock door key",
            space_id="GAME",
            embedding_engine=engine,
            reference_answer="The agent picked up the key before unlocking the door.",
            generate_answer=True,
            answer_llm_client=answer_client,
            judge_answer=True,
            judge_llm_client=judge_client,
        )

        answered_hit = debug_with_answer["hits"][0]
        assert answered_hit["answer"] == "The agent picked up the key before unlocking the door."
        assert answered_hit["answer_reference_metrics"]["f1"] == 1.0
        assert answered_hit["judge"]["label"] == "correct"
        assert answered_hit["judge"]["score"] == 1.0
        assert answer_client.calls
        assert judge_client.calls


def test_judge_answer_against_reference_parses_json_and_handles_failures():
    judge = judge_answer_against_reference(
        _FakeLLMClient(
            '```json\n'
            '{"label":"partial","score":0.9,'
            '"required_facts":["The agent picked up the key","The key unlocked the door"],'
            '"satisfied_facts":["The agent picked up the key"],'
            '"missing_facts":["The key unlocked the door"],'
            '"contradictions":[],'
            '"rationale":"Close but incomplete."}'
            "\n```"
        ),
        "Why?",
        "The reference.",
        "The candidate.",
    )

    assert judge["label"] == "partial"
    assert judge["score"] == 0.5
    assert judge["fact_coverage"] == 0.5
    assert judge["required_facts"] == ["The agent picked up the key", "The key unlocked the door"]
    assert judge["satisfied_facts"] == ["The agent picked up the key"]
    assert judge["missing_facts"] == ["The key unlocked the door"]
    assert judge["contradictions"] == []
    assert "Close" in judge["rationale"]

    failed = judge_answer_against_reference(
        _FailingLLMClient(),
        "Why?",
        "The reference.",
        "The candidate.",
    )
    assert failed["label"] == "judge_failed"
    assert failed["score"] == 0.0
    assert failed["fact_coverage"] == 0.0
    assert "judge unavailable" in failed["rationale"]


def test_build_config_hash_tracks_compression_workers():
    sequential = build_config_hash(use_llm=True, compression_workers=1)
    parallel = build_config_hash(use_llm=True, compression_workers=4)

    assert sequential != parallel
