"""Resumable dataset memory construction and persistence."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional
from urllib.request import urlretrieve

from causalmem.amabench import first_present, format_trajectory, iter_questions
from causalmem.dataset_registry import DatasetInfo, dataset_space, inspect_dataset, iter_dataset_rows
from causalmem.embedding_engine import DEFAULT_EMBEDDING_MODEL, OpenAIEmbeddingEngine
from causalmem.llm_client import DEFAULT_OPENAI_MODEL
from causalmem.memory_store import MemoryStore
from causalmem.method import CausalMemMethod


ProgressCallback = Callable[[Dict[str, Any]], None]


def download_dataset(dataset: DatasetInfo) -> DatasetInfo:
    if not dataset.download_url:
        raise ValueError(f"Dataset {dataset.display_name} does not have a download URL.")
    dataset.path.parent.mkdir(parents=True, exist_ok=True)
    urlretrieve(dataset.download_url, dataset.path)
    return inspect_dataset(dataset.id, dataset.display_name, dataset.path, dataset.download_url)


def build_config_hash(
    use_llm: bool = True,
    model: str = DEFAULT_OPENAI_MODEL,
    embedding_model: str = DEFAULT_EMBEDDING_MODEL,
    chunk_size: int = 800,
    chunk_overlap: int = 80,
    compression_workers: int = 1,
) -> str:
    # Rebuild detection tracks construction settings, not UI filters such as
    # dataset space or batch size.
    payload = {
        "use_llm": bool(use_llm),
        "model": model,
        "embedding_model": embedding_model,
        "chunk_size": int(chunk_size),
        "chunk_overlap": int(chunk_overlap),
        "compression_workers": int(compression_workers),
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()


def matching_episode_count(
    dataset: DatasetInfo,
    space_id: Optional[str] = None,
    task_type: Optional[str] = None,
) -> int:
    if not dataset.exists:
        return 0
    return sum(1 for _, episode in _matching_episodes(dataset, space_id, task_type))


def process_dataset_batch(
    store: MemoryStore,
    dataset: DatasetInfo,
    batch_size: Optional[int] = 5,
    space_id: Optional[str] = None,
    task_type: Optional[str] = None,
    rebuild: bool = False,
    use_llm: bool = True,
    model: str = DEFAULT_OPENAI_MODEL,
    embedding_model: str = DEFAULT_EMBEDDING_MODEL,
    chunk_size: int = 800,
    chunk_overlap: int = 80,
    compression_workers: int = 1,
    embedding_engine: Optional[Any] = None,
    progress_callback: Optional[ProgressCallback] = None,
) -> Dict[str, Any]:
    """Process the next matching batch and persist each memory after construction."""

    if not dataset.exists:
        raise FileNotFoundError(dataset.path)
    store.register_dataset(dataset.to_record())
    config_hash = build_config_hash(
        use_llm,
        model,
        embedding_model,
        chunk_size,
        chunk_overlap,
        compression_workers,
    )
    engine = embedding_engine or OpenAIEmbeddingEngine(model=embedding_model)
    method = CausalMemMethod(
        use_llm=use_llm,
        model=model,
        embedding_engine=engine,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        compression_workers=compression_workers,
    )
    total_matching = matching_episode_count(dataset, space_id, task_type)
    processed = 0
    skipped = 0
    errors = 0
    limit = batch_size if batch_size and batch_size > 0 else None

    # File order makes batch processing predictable and resumable.
    for episode_index, episode in _matching_episodes(dataset, space_id, task_type):
        current_space = dataset_space(episode)
        if not rebuild and store.has_processed(dataset.id, episode_index, config_hash):
            # has_processed includes the build hash, so changing model/chunk
            # settings automatically schedules a fresh construction.
            skipped += 1
            continue
        if limit is not None and processed >= limit:
            break

        progress = {
            "episode_index": episode_index,
            "episode_id": episode.get("episode_id", episode_index),
            "space_id": current_space,
            "task_type": episode.get("task_type", ""),
            "processed_in_batch": processed,
            "total_matching": total_matching,
        }
        if progress_callback:
            progress_callback({**progress, "status": "started"})
        try:
            trajectory = first_present(
                episode,
                "trajectory",
                "traj",
                "traj_text",
                "trajectory_text",
                "history",
            )
            if not trajectory:
                raise ValueError("episode has no trajectory field")
            memory = method.memory_construction(
                format_trajectory(trajectory),
                task=str(episode.get("task", "")),
            )
            qas = list(iter_questions(episode))
            store.save_memory(
                dataset_id=dataset.id,
                episode_index=episode_index,
                episode=episode,
                memory=memory,
                qa_pairs=qas,
                space_id=current_space,
                build_config_hash=config_hash,
                embedding_model=embedding_model,
            )
            processed += 1
            if progress_callback:
                progress_callback(
                    {
                        **progress,
                        "status": "saved",
                        "edge_counts": memory.edge_counts(),
                        "embedding_count": len(memory.embeddings),
                    }
                )
        except Exception as exc:
            errors += 1
            # Persist failures as episode rows so the UI can show progress and a
            # later batch can resume after the bad record.
            store.save_episode_error(dataset.id, episode_index, episode, current_space, str(exc))
            if progress_callback:
                progress_callback({**progress, "status": "error", "error": str(exc)})
            processed += 1

    return {
        "dataset_id": dataset.id,
        "processed": processed,
        "skipped": skipped,
        "errors": errors,
        "total_matching": total_matching,
        "build_config_hash": config_hash,
    }


def _matching_episodes(
    dataset: DatasetInfo,
    space_id: Optional[str] = None,
    task_type: Optional[str] = None,
) -> Iterable[tuple[int, Dict[str, Any]]]:
    for episode_index, episode in iter_dataset_rows(dataset.path):
        current_space = dataset_space(episode)
        if space_id and space_id != "All" and current_space != space_id:
            continue
        if task_type and task_type != "All" and str(episode.get("task_type") or "") != task_type:
            continue
        yield episode_index, episode
