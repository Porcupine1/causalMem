"""Dataset discovery and metadata helpers for the workbench."""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

from causalmem.amabench import iter_questions


BENCHMARK_CATEGORIES = (
    "TEXT2SQL",
    "SOFTWARE",
    "WEB",
    "GAME",
    "EMBODIED_AI",
    "OPENWORLD_QA",
)

AMA_BENCH_URL = "https://huggingface.co/datasets/AMA-bench/AMA-bench/resolve/main/test/open_end_qa_set.jsonl"


@dataclass(frozen=True)
class DatasetInfo:
    """Metadata for a local or registered remote dataset."""

    id: str
    display_name: str
    path: Path
    download_url: Optional[str] = None
    exists: bool = False
    row_count: int = 0
    has_qa: bool = False
    spaces: List[str] = field(default_factory=list)
    task_types: List[str] = field(default_factory=list)
    question_types: List[str] = field(default_factory=list)
    dataset_hash: str = ""

    @property
    def status(self) -> str:
        return "Downloaded" if self.exists else "Not downloaded"

    def to_record(self) -> Dict[str, Any]:
        return {
            "dataset_id": self.id,
            "display_name": self.display_name,
            "path": str(self.path),
            "download_url": self.download_url,
            "row_count": self.row_count,
            "has_qa": self.has_qa,
            "dataset_hash": self.dataset_hash,
            "metadata": {
                "spaces": list(self.spaces),
                "task_types": list(self.task_types),
                "question_types": list(self.question_types),
            },
        }


def discover_datasets(root: Path | str = ".") -> List[DatasetInfo]:
    """Return built-in datasets plus discovered local JSONL files."""

    root = Path(root)
    data_root = root / "data"
    builtin_path = data_root / "test" / "open_end_qa_set.jsonl"
    datasets = [
        inspect_dataset(
            dataset_id="amabench_open_end_qa",
            display_name="AMA-Bench Open End QA",
            path=builtin_path,
            download_url=AMA_BENCH_URL,
        )
    ]
    seen_paths = {builtin_path.resolve()}
    for path in sorted(data_root.rglob("*.jsonl")) if data_root.exists() else []:
        resolved = path.resolve()
        if resolved in seen_paths:
            continue
        seen_paths.add(resolved)
        datasets.append(
            inspect_dataset(
                dataset_id=f"local_{_stable_id(path)}",
                display_name=path.name,
                path=path,
                download_url=None,
            )
        )
    return datasets


def inspect_dataset(
    dataset_id: str,
    display_name: str,
    path: Path,
    download_url: Optional[str] = None,
) -> DatasetInfo:
    if not path.exists():
        return DatasetInfo(
            id=dataset_id,
            display_name=display_name,
            path=path,
            download_url=download_url,
            exists=False,
        )

    row_count = 0
    has_qa = False
    spaces: set[str] = set()
    task_types: set[str] = set()
    question_types: set[str] = set()
    hash_obj = hashlib.sha256()
    with path.open("rb") as f:
        for raw_line in f:
            if not raw_line.strip():
                continue
            hash_obj.update(raw_line)
            row_count += 1
            try:
                episode = json.loads(raw_line)
            except json.JSONDecodeError:
                continue
            spaces.add(dataset_space(episode))
            task_type = episode.get("task_type")
            if task_type:
                task_types.add(str(task_type))
            questions = list(iter_questions(episode))
            if questions:
                has_qa = True
            for qa in questions:
                qtype = qa.get("type")
                if qtype:
                    question_types.add(str(qtype))

    return DatasetInfo(
        id=dataset_id,
        display_name=display_name,
        path=path,
        download_url=download_url,
        exists=True,
        row_count=row_count,
        has_qa=has_qa,
        spaces=sorted(spaces or {"all"}),
        task_types=sorted(task_types),
        question_types=sorted(question_types),
        dataset_hash=hash_obj.hexdigest(),
    )


def dataset_space(episode: Dict[str, Any]) -> str:
    category = benchmark_category(episode.get("domain"), episode.get("task_type"))
    return category if category in BENCHMARK_CATEGORIES else "all"


def benchmark_category(domain: Any, task_type: Any = None) -> str:
    normalized_domain = _normalize_category_key(domain)
    if normalized_domain in BENCHMARK_CATEGORIES:
        return normalized_domain

    normalized_task = _normalize_category_key(task_type)
    if normalized_task == "SPIDER2":
        return "TEXT2SQL"
    if normalized_task == "SWEBENCH":
        return "SOFTWARE"
    if normalized_task == "WEBARENA":
        return "WEB"
    if normalized_task == "ALFWORLD":
        return "EMBODIED_AI"
    if normalized_task in {"GAIA_LEVEL1", "GAIA_LEVEL2", "GAIA_LEVEL3"}:
        return "OPENWORLD_QA"
    if normalized_task in {"BABAISAI", "CRAFTER", "MINIHACK", "2048", "CANDY_CRUSH"}:
        return "GAME"
    return normalized_domain or normalized_task or "UNKNOWN"


def iter_dataset_rows(path: Path) -> Iterable[tuple[int, Dict[str, Any]]]:
    with path.open("r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            if line.strip():
                yield idx, json.loads(line)


def _normalize_category_key(value: Any) -> str:
    return re.sub(r"[^A-Z0-9]+", "_", str(value or "").strip().upper()).strip("_")


def _stable_id(path: Path) -> str:
    return hashlib.sha256(str(path).encode("utf-8")).hexdigest()[:12]
