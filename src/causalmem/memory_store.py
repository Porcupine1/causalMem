"""SQLite-backed memory store for dataset processing and evaluation."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

from causalmem.embedding_engine import cosine_similarity
from causalmem.schemas import CausalMemory


class MemoryStore:
    """Persist constructed memories, QA rows, embeddings, and evaluation caches."""

    _EXPECTED_COLUMNS = {
        "datasets": {
            "dataset_id",
            "display_name",
            "path",
            "download_url",
            "row_count",
            "has_qa",
            "dataset_hash",
            "metadata_json",
        },
        "episodes": {
            "dataset_id",
            "episode_index",
            "episode_id",
            "space_id",
            "task_type",
            "task",
            "build_config_hash",
            "memory_json",
            "edge_counts_json",
            "error",
        },
        "qa_pairs": {
            "dataset_id",
            "episode_index",
            "qa_index",
            "episode_id",
            "question_uuid",
            "question_type",
            "question",
            "answer",
        },
        "embeddings": {
            "dataset_id",
            "episode_index",
            "embedding_id",
            "kind",
            "text",
            "vector_json",
            "metadata_json",
            "embedding_model",
        },
        "evaluations": {"eval_key", "settings_json", "records_json"},
    }

    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(self.path, timeout=60.0)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.execute("PRAGMA busy_timeout=60000")
        self._init_schema()

    def register_dataset(self, record: Dict[str, Any]) -> None:
        self.conn.execute(
            """
            INSERT INTO datasets(dataset_id, display_name, path, download_url, row_count, has_qa, dataset_hash, metadata_json)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(dataset_id) DO UPDATE SET
              display_name=excluded.display_name,
              path=excluded.path,
              download_url=excluded.download_url,
              row_count=excluded.row_count,
              has_qa=excluded.has_qa,
              dataset_hash=excluded.dataset_hash,
              metadata_json=excluded.metadata_json
            """,
            (
                str(record.get("dataset_id", "")),
                str(record.get("display_name", "")),
                str(record.get("path", "")),
                str(record.get("download_url") or ""),
                int(record.get("row_count", 0) or 0),
                1 if record.get("has_qa") else 0,
                str(record.get("dataset_hash", "")),
                json.dumps(record.get("metadata", {}), sort_keys=True),
            ),
        )
        self.conn.commit()

    def has_processed(self, dataset_id: str, episode_index: int, build_config_hash: str) -> bool:
        row = self.conn.execute(
            """
            SELECT 1 FROM episodes
            WHERE dataset_id=? AND episode_index=? AND build_config_hash=? AND memory_json != ''
            """,
            (dataset_id, int(episode_index), build_config_hash),
        ).fetchone()
        return row is not None

    def save_memory(
        self,
        dataset_id: str,
        episode_index: int,
        episode: Dict[str, Any],
        memory: CausalMemory,
        qa_pairs: Iterable[Dict[str, Any]],
        space_id: str,
        build_config_hash: str,
        embedding_model: str,
    ) -> None:
        episode_id = str(episode.get("episode_id", episode_index))
        edge_counts = memory.edge_counts()
        memory_json = json.dumps(memory.to_dict(), sort_keys=True)
        self.conn.execute(
            """
            INSERT INTO episodes(
              dataset_id, episode_index, episode_id, space_id, task_type, task,
              build_config_hash, memory_json, edge_counts_json, error
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, '')
            ON CONFLICT(dataset_id, episode_index) DO UPDATE SET
              episode_id=excluded.episode_id,
              space_id=excluded.space_id,
              task_type=excluded.task_type,
              task=excluded.task,
              build_config_hash=excluded.build_config_hash,
              memory_json=excluded.memory_json,
              edge_counts_json=excluded.edge_counts_json,
              error=''
            """,
            (
                dataset_id,
                int(episode_index),
                episode_id,
                str(space_id or ""),
                str(episode.get("task_type") or ""),
                str(episode.get("task") or memory.task or ""),
                build_config_hash,
                memory_json,
                json.dumps(edge_counts, sort_keys=True),
            ),
        )
        self.conn.execute(
            "DELETE FROM qa_pairs WHERE dataset_id=? AND episode_index=?",
            (dataset_id, int(episode_index)),
        )
        for qa_index, qa in enumerate(qa_pairs):
            self.conn.execute(
                """
                INSERT INTO qa_pairs(
                  dataset_id, episode_index, qa_index, episode_id, question_uuid,
                  question_type, question, answer
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    dataset_id,
                    int(episode_index),
                    qa_index,
                    episode_id,
                    str(qa.get("question_uuid") or ""),
                    str(qa.get("type") or qa.get("question_type") or ""),
                    str(qa.get("question") or ""),
                    str(qa.get("answer") or qa.get("reference_answer") or qa.get("gold_answer") or ""),
                ),
            )

        self.conn.execute(
            "DELETE FROM embeddings WHERE dataset_id=? AND episode_index=?",
            (dataset_id, int(episode_index)),
        )
        for emb in memory.embeddings:
            self.conn.execute(
                """
                INSERT INTO embeddings(
                  dataset_id, episode_index, embedding_id, kind, text, vector_json,
                  metadata_json, embedding_model
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    dataset_id,
                    int(episode_index),
                    emb.id,
                    emb.kind,
                    emb.text,
                    json.dumps(emb.vector),
                    json.dumps(emb.metadata, sort_keys=True),
                    embedding_model,
                ),
            )
        self.conn.commit()

    def save_episode_error(
        self,
        dataset_id: str,
        episode_index: int,
        episode: Dict[str, Any],
        space_id: str,
        error: str,
    ) -> None:
        self.conn.execute(
            """
            INSERT INTO episodes(
              dataset_id, episode_index, episode_id, space_id, task_type, task,
              build_config_hash, memory_json, edge_counts_json, error
            )
            VALUES (?, ?, ?, ?, ?, ?, '', '', '{}', ?)
            ON CONFLICT(dataset_id, episode_index) DO UPDATE SET
              episode_id=excluded.episode_id,
              space_id=excluded.space_id,
              task_type=excluded.task_type,
              task=excluded.task,
              error=excluded.error
            """,
            (
                dataset_id,
                int(episode_index),
                str(episode.get("episode_id", episode_index)),
                str(space_id or ""),
                str(episode.get("task_type") or ""),
                str(episode.get("task") or ""),
                str(error),
            ),
        )
        self.conn.commit()

    def processing_status(
        self,
        dataset_id: str,
        total: Optional[int] = None,
        space_id: Optional[str] = None,
        task_type: Optional[str] = None,
    ) -> Dict[str, Any]:
        clauses = ["dataset_id=?"]
        params: List[Any] = [dataset_id]
        if space_id and space_id != "All":
            clauses.append("space_id=?")
            params.append(space_id)
        if task_type and task_type != "All":
            clauses.append("task_type=?")
            params.append(task_type)
        where = " AND ".join(clauses)
        processed = self.conn.execute(
            f"SELECT COUNT(*) AS count FROM episodes WHERE {where} AND memory_json != ''",
            params,
        ).fetchone()["count"]
        errors = self.conn.execute(
            f"SELECT COUNT(*) AS count FROM episodes WHERE {where} AND error != ''",
            params,
        ).fetchone()["count"]
        total_value = int(total or 0)
        remaining = max(total_value - int(processed) - int(errors), 0) if total_value else 0
        last_error = self.conn.execute(
            f"""
            SELECT episode_index, episode_id, error FROM episodes
            WHERE {where} AND error != ''
            ORDER BY episode_index DESC
            LIMIT 1
            """,
            params,
        ).fetchone()
        return {
            "status": self._status_label(int(processed), int(errors), remaining, total_value),
            "processed": int(processed),
            "errors": int(errors),
            "total": total_value,
            "remaining": remaining,
            "last_error": dict(last_error) if last_error else None,
        }

    def list_spaces(self, dataset_id: str) -> List[str]:
        rows = self.conn.execute(
            """
            SELECT DISTINCT space_id FROM episodes
            WHERE dataset_id=? AND memory_json != '' AND space_id != ''
            ORDER BY space_id
            """,
            (dataset_id,),
        ).fetchall()
        return [str(row["space_id"]) for row in rows]

    def list_task_types(self, dataset_id: str, space_id: Optional[str] = None) -> List[str]:
        clauses = ["dataset_id=?", "memory_json != ''", "task_type != ''"]
        params: List[Any] = [dataset_id]
        if space_id and space_id != "All":
            clauses.append("space_id=?")
            params.append(space_id)
        rows = self.conn.execute(
            f"SELECT DISTINCT task_type FROM episodes WHERE {' AND '.join(clauses)} ORDER BY task_type",
            params,
        ).fetchall()
        return [str(row["task_type"]) for row in rows]

    def list_question_types(
        self,
        dataset_id: str,
        space_id: Optional[str] = None,
        task_type: Optional[str] = None,
    ) -> List[str]:
        clauses = ["q.dataset_id=?", "e.memory_json != ''", "q.question_type != ''"]
        params: List[Any] = [dataset_id]
        if space_id and space_id != "All":
            clauses.append("e.space_id=?")
            params.append(space_id)
        if task_type and task_type != "All":
            clauses.append("e.task_type=?")
            params.append(task_type)
        rows = self.conn.execute(
            f"""
            SELECT DISTINCT q.question_type
            FROM qa_pairs q
            JOIN episodes e ON e.dataset_id=q.dataset_id AND e.episode_index=q.episode_index
            WHERE {' AND '.join(clauses)}
            ORDER BY q.question_type
            """,
            params,
        ).fetchall()
        return [str(row["question_type"]) for row in rows]

    def build_signature(
        self,
        dataset_id: str,
        space_id: Optional[str] = None,
        task_type: Optional[str] = None,
    ) -> str:
        clauses = ["dataset_id=?", "memory_json != ''"]
        params: List[Any] = [dataset_id]
        if space_id and space_id != "All":
            clauses.append("space_id=?")
            params.append(space_id)
        if task_type and task_type != "All":
            clauses.append("task_type=?")
            params.append(task_type)
        rows = self.conn.execute(
            f"""
            SELECT episode_index, build_config_hash, edge_counts_json
            FROM episodes
            WHERE {' AND '.join(clauses)}
            ORDER BY episode_index
            """,
            params,
        ).fetchall()
        payload = [
            {
                "episode_index": row["episode_index"],
                "build_config_hash": row["build_config_hash"],
                "edge_counts_json": row["edge_counts_json"],
            }
            for row in rows
        ]
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()

    def list_qa_pairs(
        self,
        dataset_id: str,
        space_id: Optional[str] = None,
        task_type: Optional[str] = None,
        question_type: Optional[str] = None,
        limit: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        clauses = ["q.dataset_id=?", "e.memory_json != ''"]
        params: List[Any] = [dataset_id]
        if space_id and space_id != "All":
            clauses.append("e.space_id=?")
            params.append(space_id)
        if task_type and task_type != "All":
            clauses.append("e.task_type=?")
            params.append(task_type)
        if question_type and question_type != "All":
            clauses.append("q.question_type=?")
            params.append(question_type)
        sql = f"""
            SELECT q.*, e.space_id, e.task_type, e.edge_counts_json
            FROM qa_pairs q
            JOIN episodes e ON e.dataset_id=q.dataset_id AND e.episode_index=q.episode_index
            WHERE {' AND '.join(clauses)}
            ORDER BY q.episode_index, q.qa_index
        """
        if limit:
            sql += " LIMIT ?"
            params.append(int(limit))
        return [dict(row) for row in self.conn.execute(sql, params).fetchall()]

    def load_memory(self, dataset_id: str, episode_index: int) -> CausalMemory:
        row = self.conn.execute(
            "SELECT memory_json FROM episodes WHERE dataset_id=? AND episode_index=?",
            (dataset_id, int(episode_index)),
        ).fetchone()
        if row is None or not row["memory_json"]:
            raise KeyError(f"No memory for {dataset_id}:{episode_index}")
        return CausalMemory.from_dict(json.loads(row["memory_json"]))

    def query_embeddings(
        self,
        dataset_id: str,
        query_vector: List[float],
        space_id: Optional[str] = None,
        task_type: Optional[str] = None,
        limit: int = 3,
    ) -> List[Dict[str, Any]]:
        clauses = ["emb.dataset_id=?"]
        params: List[Any] = [dataset_id]
        if space_id and space_id != "All":
            clauses.append("e.space_id=?")
            params.append(space_id)
        if task_type and task_type != "All":
            clauses.append("e.task_type=?")
            params.append(task_type)
        rows = self.conn.execute(
            f"""
            SELECT emb.*, e.episode_id, e.space_id, e.task_type
            FROM embeddings emb
            JOIN episodes e ON e.dataset_id=emb.dataset_id AND e.episode_index=emb.episode_index
            WHERE {' AND '.join(clauses)}
            """,
            params,
        ).fetchall()
        best_by_episode: Dict[tuple[str, int], Dict[str, Any]] = {}
        for row in rows:
            vector = json.loads(row["vector_json"])
            score = cosine_similarity(query_vector, vector)
            key = (row["dataset_id"], int(row["episode_index"]))
            current = best_by_episode.get(key)
            if current is None or score > current["score"]:
                best_by_episode[key] = {
                    "dataset_id": row["dataset_id"],
                    "episode_index": int(row["episode_index"]),
                    "episode_id": row["episode_id"],
                    "space_id": row["space_id"],
                    "task_type": row["task_type"],
                    "embedding_id": row["embedding_id"],
                    "kind": row["kind"],
                    "text": row["text"],
                    "score": score,
                }
        hits = sorted(best_by_episode.values(), key=lambda item: item["score"], reverse=True)
        return hits[: int(limit)]

    def load_evaluation_records(self, eval_key: str) -> List[Dict[str, Any]]:
        row = self.conn.execute(
            "SELECT records_json FROM evaluations WHERE eval_key=?",
            (eval_key,),
        ).fetchone()
        if row is None:
            return []
        return json.loads(row["records_json"])

    def save_evaluation_records(
        self,
        eval_key: str,
        records: List[Dict[str, Any]],
        settings: Dict[str, Any],
    ) -> None:
        self.conn.execute(
            """
            INSERT INTO evaluations(eval_key, settings_json, records_json)
            VALUES (?, ?, ?)
            ON CONFLICT(eval_key) DO UPDATE SET
              settings_json=excluded.settings_json,
              records_json=excluded.records_json
            """,
            (
                eval_key,
                json.dumps(settings, sort_keys=True),
                json.dumps(records, sort_keys=True),
            ),
        )
        self.conn.commit()

    def _init_schema(self) -> None:
        legacy_tables = self._archive_incompatible_tables()
        self.conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS datasets (
              dataset_id TEXT PRIMARY KEY,
              display_name TEXT NOT NULL DEFAULT '',
              path TEXT NOT NULL DEFAULT '',
              download_url TEXT NOT NULL DEFAULT '',
              row_count INTEGER NOT NULL DEFAULT 0,
              has_qa INTEGER NOT NULL DEFAULT 0,
              dataset_hash TEXT NOT NULL DEFAULT '',
              metadata_json TEXT NOT NULL DEFAULT '{}'
            );

            CREATE TABLE IF NOT EXISTS episodes (
              dataset_id TEXT NOT NULL,
              episode_index INTEGER NOT NULL,
              episode_id TEXT NOT NULL DEFAULT '',
              space_id TEXT NOT NULL DEFAULT '',
              task_type TEXT NOT NULL DEFAULT '',
              task TEXT NOT NULL DEFAULT '',
              build_config_hash TEXT NOT NULL DEFAULT '',
              memory_json TEXT NOT NULL DEFAULT '',
              edge_counts_json TEXT NOT NULL DEFAULT '{}',
              error TEXT NOT NULL DEFAULT '',
              PRIMARY KEY(dataset_id, episode_index)
            );

            CREATE TABLE IF NOT EXISTS qa_pairs (
              dataset_id TEXT NOT NULL,
              episode_index INTEGER NOT NULL,
              qa_index INTEGER NOT NULL,
              episode_id TEXT NOT NULL DEFAULT '',
              question_uuid TEXT NOT NULL DEFAULT '',
              question_type TEXT NOT NULL DEFAULT '',
              question TEXT NOT NULL DEFAULT '',
              answer TEXT NOT NULL DEFAULT '',
              PRIMARY KEY(dataset_id, episode_index, qa_index)
            );

            CREATE TABLE IF NOT EXISTS embeddings (
              dataset_id TEXT NOT NULL,
              episode_index INTEGER NOT NULL,
              embedding_id TEXT NOT NULL,
              kind TEXT NOT NULL DEFAULT '',
              text TEXT NOT NULL DEFAULT '',
              vector_json TEXT NOT NULL DEFAULT '[]',
              metadata_json TEXT NOT NULL DEFAULT '{}',
              embedding_model TEXT NOT NULL DEFAULT '',
              PRIMARY KEY(dataset_id, episode_index, embedding_id)
            );

            CREATE TABLE IF NOT EXISTS evaluations (
              eval_key TEXT PRIMARY KEY,
              settings_json TEXT NOT NULL DEFAULT '{}',
              records_json TEXT NOT NULL DEFAULT '[]'
            );

            CREATE INDEX IF NOT EXISTS idx_episodes_dataset_space ON episodes(dataset_id, space_id, task_type);
            CREATE INDEX IF NOT EXISTS idx_qa_dataset_episode ON qa_pairs(dataset_id, episode_index);
            CREATE INDEX IF NOT EXISTS idx_embeddings_dataset_episode ON embeddings(dataset_id, episode_index);
            """
        )
        self._copy_legacy_tables(legacy_tables)
        self.conn.commit()

    @staticmethod
    def _status_label(processed: int, errors: int, remaining: int, total: int) -> str:
        if total <= 0:
            return "No rows"
        if processed == 0 and errors == 0:
            return "Downloaded"
        if remaining == 0 and errors == 0:
            return "Complete"
        if remaining == 0:
            return "Complete with errors"
        return "In progress"

    def _archive_incompatible_tables(self) -> Dict[str, str]:
        legacy_tables: Dict[str, str] = {}
        for table, expected_columns in self._EXPECTED_COLUMNS.items():
            columns = self._table_info(table)
            if not columns or not self._needs_table_migration(columns, expected_columns):
                continue
            legacy_name = self._available_legacy_table_name(table)
            self.conn.execute(f"ALTER TABLE {table} RENAME TO {legacy_name}")
            legacy_tables[table] = legacy_name
        return legacy_tables

    def _copy_legacy_tables(self, legacy_tables: Dict[str, str]) -> None:
        datasets = legacy_tables.get("datasets")
        if datasets:
            self.conn.execute(
                f"""
                INSERT OR IGNORE INTO datasets(
                  dataset_id, display_name, path, download_url, row_count,
                  has_qa, dataset_hash, metadata_json
                )
                SELECT
                  dataset_id,
                  COALESCE(display_name, ''),
                  COALESCE(path, ''),
                  COALESCE(download_url, ''),
                  COALESCE(row_count, 0),
                  COALESCE(has_qa, 0),
                  COALESCE(dataset_hash, ''),
                  COALESCE(metadata_json, '{{}}')
                FROM {datasets}
                """
            )

        episodes = legacy_tables.get("episodes")
        if episodes:
            self.conn.execute(
                f"""
                INSERT OR IGNORE INTO episodes(
                  dataset_id, episode_index, episode_id, space_id, task_type, task,
                  build_config_hash, memory_json, edge_counts_json, error
                )
                SELECT
                  dataset_id,
                  episode_index,
                  COALESCE(episode_id, ''),
                  COALESCE(space_id, ''),
                  COALESCE(task_type, ''),
                  COALESCE(task, ''),
                  COALESCE(build_config_hash, ''),
                  COALESCE(memory_json, ''),
                  COALESCE(edge_counts_json, '{{}}'),
                  COALESCE(error, '')
                FROM {episodes}
                """
            )

        qa_pairs = legacy_tables.get("qa_pairs")
        if qa_pairs:
            self.conn.execute(
                f"""
                INSERT OR IGNORE INTO qa_pairs(
                  dataset_id, episode_index, qa_index, episode_id, question_uuid,
                  question_type, question, answer
                )
                SELECT
                  q.dataset_id,
                  q.episode_index,
                  q.qa_index,
                  COALESCE(e.episode_id, ''),
                  COALESCE(q.question_uuid, ''),
                  COALESCE(q.question_type, ''),
                  COALESCE(q.question, ''),
                  COALESCE(q.answer, '')
                FROM {qa_pairs} q
                LEFT JOIN episodes e
                  ON e.dataset_id=q.dataset_id AND e.episode_index=q.episode_index
                """
            )

        embeddings = legacy_tables.get("embeddings")
        if embeddings:
            self.conn.execute(
                f"""
                INSERT OR IGNORE INTO embeddings(
                  dataset_id, episode_index, embedding_id, kind, text, vector_json,
                  metadata_json, embedding_model
                )
                SELECT
                  dataset_id,
                  episode_index,
                  embedding_id,
                  COALESCE(kind, ''),
                  COALESCE(text, ''),
                  COALESCE(vector_json, '[]'),
                  COALESCE(metadata_json, '{{}}'),
                  ''
                FROM {embeddings}
                """
            )

    def _table_info(self, table: str) -> List[sqlite3.Row]:
        return list(self.conn.execute(f"PRAGMA table_info({table})").fetchall())

    def _needs_table_migration(self, columns: List[sqlite3.Row], expected_columns: set[str]) -> bool:
        actual_columns = {str(column["name"]) for column in columns}
        if not expected_columns.issubset(actual_columns):
            return True
        for column in columns:
            name = str(column["name"])
            has_blocking_default = column["dflt_value"] is None
            if name not in expected_columns and int(column["notnull"]) and has_blocking_default:
                return True
        return False

    def _available_legacy_table_name(self, table: str) -> str:
        suffix = 1
        while True:
            candidate = f"{table}_legacy_{suffix}"
            exists = self.conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?",
                (candidate,),
            ).fetchone()
            if exists is None:
                return candidate
            suffix += 1
