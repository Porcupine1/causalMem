"""Embedding construction helpers."""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

from causalmem.schemas import (
    CONFIDENCE_ORDER,
    GRAPH_RETRIEVAL_RELATIONS,
    CausalEdge,
    EmbeddingRecord,
    MemoryNode,
    StateRecord,
    TrajectoryChunk,
)


def build_embedding_records(
    embedding_engine: Any,
    chunks: List[TrajectoryChunk],
    state_records: List[StateRecord],
    edges: List[CausalEdge],
    nodes: List[MemoryNode] | None = None,
) -> Tuple[List[EmbeddingRecord], Dict[str, Any]]:
    """Embed chunk, state, and edge texts with a pluggable engine."""

    if embedding_engine is None:
        return [], {"embedding_status": "skipped", "embedding_count": 0}

    items = _embedding_items(chunks, state_records, edges, nodes or [])
    if not items:
        return [], {"embedding_status": "built", "embedding_count": 0}

    texts = [item["text"] for item in items]
    vectors = embedding_engine.embed(texts)
    if len(vectors) != len(items):
        raise ValueError(
            f"Embedding engine returned {len(vectors)} vectors for {len(items)} texts."
        )

    records = [
        EmbeddingRecord(
            id=str(item["id"]),
            kind=str(item["kind"]),
            text=str(item["text"]),
            vector=[float(value) for value in vector],
            metadata=dict(item["metadata"]),
        )
        for item, vector in zip(items, vectors)
    ]
    return records, {"embedding_status": "built", "embedding_count": len(records)}


def _embedding_items(
    chunks: List[TrajectoryChunk],
    state_records: List[StateRecord],
    edges: List[CausalEdge],
    nodes: List[MemoryNode],
) -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    for chunk in chunks:
        text = chunk.compressed_state or chunk.text
        if not text.strip():
            continue
        items.append(
            {
                "id": f"emb_{chunk.id}",
                "kind": "chunk",
                "text": text,
                "metadata": {"chunk_id": chunk.id, "event_ids": list(chunk.event_ids)},
            }
        )

    for record in state_records:
        text = f"{record.entity}: {record.state}".strip()
        if not text:
            continue
        items.append(
            {
                "id": f"emb_{record.id}",
                "kind": "state",
                "text": text,
                "metadata": {
                    "state_id": record.id,
                    "chunk_id": record.chunk_id,
                    "entity": record.entity,
                },
            }
        )

    for node in nodes:
        if node.node_type not in {"state_delta", "hypothesis", "pattern"}:
            continue
        text = node.text.strip()
        if not text:
            continue
        items.append(
            {
                "id": f"emb_{node.id}",
                "kind": node.node_type,
                "text": text,
                "metadata": {
                    "node_id": node.id,
                    "node_type": node.node_type,
                    "turn_start": node.turn_start,
                    "turn_end": node.turn_end,
                    "source_event_ids": list(node.source_event_ids),
                    "entity_refs": list(node.entity_refs),
                },
            }
        )

    for idx, edge in enumerate(edges, start=1):
        if not _should_embed_edge(edge):
            continue
        text = " ".join(part for part in [edge.rationale, edge.evidence] if part).strip()
        if not text:
            continue
        items.append(
            {
                "id": f"emb_edge_{idx}",
                "kind": "edge",
                "text": text,
                "metadata": {
                    "source": edge.source,
                    "target": edge.target,
                    "relation": edge.relation,
                    "confidence": edge.confidence,
                },
            }
        )
    return items


def _should_embed_edge(edge: CausalEdge) -> bool:
    return (
        edge.relation in GRAPH_RETRIEVAL_RELATIONS
        and CONFIDENCE_ORDER.get(edge.confidence, 0) >= CONFIDENCE_ORDER["medium"]
    )
