"""JSON-compatible schemas for CausalMem."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, Iterable, List, Mapping, Optional


ALLOWED_RELATIONS = {
    "causes",
    "enables",
    "prevents",
    "overrides",
    "updates",
    "undoes",
    "reverts_to",
    "depends_on",
    "reveals",
    "continues",
    "temporal",
}

GRAPH_RETRIEVAL_RELATIONS = {
    "causes",
    "enables",
    "prevents",
    "overrides",
    "updates",
    "undoes",
    "reverts_to",
    "depends_on",
    "reveals",
    "continues",
}

CONFIDENCE_ORDER = {
    "rejected": 0,
    "low": 1,
    "medium": 2,
    "high": 3,
}


@dataclass
class ConstructionTraceEntry:
    """Read-only record of how a memory object was constructed."""

    step_index: int
    phase: str
    action: str
    object_type: str
    object_id: str
    status: str
    message: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ConstructionTraceEntry":
        return cls(
            step_index=int(data.get("step_index", 0)),
            phase=str(data.get("phase", "")),
            action=str(data.get("action", "")),
            object_type=str(data.get("object_type", "")),
            object_id=str(data.get("object_id", "")),
            status=str(data.get("status", "")),
            message=str(data.get("message", "")),
            metadata=dict(data.get("metadata", {}) or {}),
        )

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class EventNode:
    """One ordered event or turn from an agent trajectory."""

    id: str
    turn_index: int
    text: str
    source_span: str
    action: str = ""
    observation: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "EventNode":
        return cls(
            id=str(data.get("id", "")),
            turn_index=int(data.get("turn_index", 0)),
            text=str(data.get("text", "")),
            source_span=str(data.get("source_span", data.get("text", ""))),
            action=str(data.get("action", "")),
            observation=str(data.get("observation", "")),
            metadata=dict(data.get("metadata", {}) or {}),
        )

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class MemoryNode:
    """A typed graph node used by retrieval and graph export."""

    id: str
    node_type: str
    text: str
    turn_start: int
    turn_end: int
    source_event_ids: List[str] = field(default_factory=list)
    entity_refs: List[str] = field(default_factory=list)
    source_text: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "MemoryNode":
        return cls(
            id=str(data.get("id", "")),
            node_type=str(data.get("node_type", "")),
            text=str(data.get("text", "")),
            turn_start=int(data.get("turn_start", 0)),
            turn_end=int(data.get("turn_end", data.get("turn_start", 0))),
            source_event_ids=[str(item) for item in data.get("source_event_ids", [])],
            entity_refs=[str(item) for item in data.get("entity_refs", [])],
            source_text=str(data.get("source_text", "")),
            metadata=dict(data.get("metadata", {}) or {}),
        )

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class CausalEdge:
    """A proposed relationship between two memory nodes."""

    source: str
    target: str
    relation: str
    evidence: str
    confidence: str = "unscored"
    score: int = 0
    verifier_flags: Dict[str, bool] = field(default_factory=dict)
    rationale: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "CausalEdge":
        return cls(
            source=str(data.get("source", "")),
            target=str(data.get("target", "")),
            relation=str(data.get("relation", "")),
            evidence=str(data.get("evidence", "")),
            confidence=str(data.get("confidence", "unscored")),
            score=int(data.get("score", 0) or 0),
            verifier_flags=dict(data.get("verifier_flags", {}) or {}),
            rationale=str(data.get("rationale", "")),
            metadata=dict(data.get("metadata", {}) or {}),
        )

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class TrajectoryChunk:
    """A configurable group of ordered trajectory events."""

    id: str
    index: int
    event_ids: List[str]
    turn_start: int
    turn_end: int
    text: str
    compressed_state: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "TrajectoryChunk":
        return cls(
            id=str(data.get("id", "")),
            index=int(data.get("index", 0)),
            event_ids=[str(item) for item in data.get("event_ids", [])],
            turn_start=int(data.get("turn_start", 0)),
            turn_end=int(data.get("turn_end", 0)),
            text=str(data.get("text", "")),
            compressed_state=str(data.get("compressed_state", "")),
            metadata=dict(data.get("metadata", {}) or {}),
        )

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class StateRecord:
    """Structured state extracted from a compressed trajectory chunk."""

    id: str
    chunk_id: str
    entity: str
    state: str
    turn_start: int
    turn_end: int
    source_text: str = ""
    exact_time: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "StateRecord":
        exact_time = data.get("exact_time")
        return cls(
            id=str(data.get("id", "")),
            chunk_id=str(data.get("chunk_id", "")),
            entity=str(data.get("entity", "")),
            state=str(data.get("state", "")),
            turn_start=int(data.get("turn_start", 0)),
            turn_end=int(data.get("turn_end", 0)),
            source_text=str(data.get("source_text", "")),
            exact_time=str(exact_time) if exact_time is not None else None,
            metadata=dict(data.get("metadata", {}) or {}),
        )

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class EmbeddingRecord:
    """Embedding vector and source text produced during construction."""

    id: str
    kind: str
    text: str
    vector: List[float]
    metadata: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "EmbeddingRecord":
        return cls(
            id=str(data.get("id", "")),
            kind=str(data.get("kind", "")),
            text=str(data.get("text", "")),
            vector=[float(value) for value in data.get("vector", [])],
            metadata=dict(data.get("metadata", {}) or {}),
        )

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class CausalMemory:
    """Constructed memory object used by construction and retrieval."""

    task: str
    state_summary: str
    events: List[EventNode]
    edges: List[CausalEdge]
    raw_trajectory: str
    metadata: Dict[str, Any] = field(default_factory=dict)
    construction_trace: List[ConstructionTraceEntry] = field(default_factory=list)
    chunks: List[TrajectoryChunk] = field(default_factory=list)
    state_records: List[StateRecord] = field(default_factory=list)
    embeddings: List[EmbeddingRecord] = field(default_factory=list)
    nodes: List[MemoryNode] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.nodes:
            self.nodes = derive_memory_nodes(self.events, self.state_records, self.chunks)

    @property
    def event_map(self) -> Dict[str, EventNode]:
        return {event.id: event for event in self.events}

    @property
    def node_map(self) -> Dict[str, MemoryNode]:
        return {node.id: node for node in self.nodes}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "CausalMemory":
        return cls(
            task=str(data.get("task", "")),
            state_summary=str(data.get("state_summary", "")),
            events=[EventNode.from_dict(item) for item in data.get("events", [])],
            edges=[CausalEdge.from_dict(item) for item in data.get("edges", [])],
            raw_trajectory=str(data.get("raw_trajectory", "")),
            metadata=dict(data.get("metadata", {}) or {}),
            construction_trace=[
                ConstructionTraceEntry.from_dict(item)
                for item in data.get("construction_trace", [])
            ],
            chunks=[TrajectoryChunk.from_dict(item) for item in data.get("chunks", [])],
            state_records=[
                StateRecord.from_dict(item) for item in data.get("state_records", [])
            ],
            embeddings=[
                EmbeddingRecord.from_dict(item) for item in data.get("embeddings", [])
            ],
            nodes=[MemoryNode.from_dict(item) for item in data.get("nodes", [])],
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "task": self.task,
            "state_summary": self.state_summary,
            "events": [event.to_dict() for event in self.events],
            "edges": [edge.to_dict() for edge in self.edges],
            "raw_trajectory": self.raw_trajectory,
            "metadata": dict(self.metadata),
            "construction_trace": [entry.to_dict() for entry in self.construction_trace],
            "chunks": [chunk.to_dict() for chunk in self.chunks],
            "state_records": [record.to_dict() for record in self.state_records],
            "embeddings": [record.to_dict() for record in self.embeddings],
            "nodes": [node.to_dict() for node in self.nodes],
        }

    def edge_counts(self) -> Dict[str, int]:
        counts = {"high": 0, "medium": 0, "low": 0, "rejected": 0, "unscored": 0}
        for edge in self.edges:
            counts[edge.confidence] = counts.get(edge.confidence, 0) + 1
        return counts


def coerce_memory(memory: "CausalMemory | Mapping[str, Any]") -> CausalMemory:
    if isinstance(memory, CausalMemory):
        return memory
    if hasattr(memory, "to_dict"):
        return CausalMemory.from_dict(memory.to_dict())
    return CausalMemory.from_dict(memory)


def coerce_edges(items: Iterable[Mapping[str, Any] | CausalEdge]) -> List[CausalEdge]:
    edges = []
    for item in items:
        edges.append(item if isinstance(item, CausalEdge) else CausalEdge.from_dict(item))
    return edges


def derive_memory_nodes(
    events: Iterable[EventNode],
    state_records: Iterable[StateRecord] = (),
    chunks: Iterable[TrajectoryChunk] = (),
) -> List[MemoryNode]:
    """Build typed graph nodes from legacy event/state fields."""

    chunk_event_ids = {chunk.id: list(chunk.event_ids) for chunk in chunks}
    nodes = [_node_from_event(event) for event in events]
    nodes.extend(_node_from_state_record(record, chunk_event_ids) for record in state_records)
    return nodes


def _node_from_event(event: EventNode) -> MemoryNode:
    turn_number = event.metadata.get("turn_number")
    turn = turn_number if isinstance(turn_number, int) else event.turn_index
    return MemoryNode(
        id=event.id,
        node_type="event",
        text=event.text,
        turn_start=turn,
        turn_end=turn,
        source_event_ids=[event.id],
        source_text=event.source_span,
        metadata={
            "turn_index": event.turn_index,
            "action": event.action,
            "observation": event.observation,
        },
    )


def _node_from_state_record(
    record: StateRecord,
    chunk_event_ids: Mapping[str, List[str]] | None = None,
) -> MemoryNode:
    source_event_ids = record.metadata.get("source_event_ids", [])
    if not isinstance(source_event_ids, list):
        source_event_ids = []
    if not source_event_ids and chunk_event_ids:
        source_event_ids = chunk_event_ids.get(record.chunk_id, [])
    return MemoryNode(
        id=record.id,
        node_type="state",
        text=f"{record.entity}: {record.state}".strip(),
        turn_start=record.turn_start,
        turn_end=record.turn_end,
        source_event_ids=[str(item) for item in source_event_ids],
        entity_refs=[record.entity] if record.entity else [],
        source_text=record.source_text,
        metadata={
            "chunk_id": record.chunk_id,
            "exact_time": record.exact_time,
            **dict(record.metadata),
        },
    )
