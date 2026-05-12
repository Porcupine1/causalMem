"""Lexical and verified-graph retrieval."""

from __future__ import annotations

import math
import re
from collections import deque
from dataclasses import dataclass
from typing import Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Set

from causalmem.embedding_engine import cosine_similarity
from causalmem.schemas import (
    CONFIDENCE_ORDER,
    GRAPH_RETRIEVAL_RELATIONS,
    CausalEdge,
    CausalMemory,
    EventNode,
    MemoryNode,
    coerce_memory,
)

_RELATION_PRIORITY = {
    "undoes": 7,
    "reverts_to": 7,
    "causes": 6,
    "enables": 6,
    "depends_on": 5,
    "prevents": 4,
    "overrides": 3,
    "updates": 2,
}


@dataclass(frozen=True)
class _EdgeCandidate:
    edge: CausalEdge
    distance: int
    proximity: int
    lexical_anchor_score: float
    embedding_score: float = 0.0
    direction: str = "ancestor"


@dataclass(frozen=True)
class _QueryIntent:
    direction: str = "ancestor"
    relation_boosts: Mapping[str, int] | None = None
    node_type_boosts: Mapping[str, float] | None = None


@dataclass(frozen=True)
class _SeedItem:
    id: str
    kind: str
    text: str
    seed_node_ids: tuple[str, ...]
    source_event_ids: tuple[str, ...]
    turn_start: int
    turn_end: int
    metadata: Mapping[str, object] | None = None


@dataclass
class RetrievalIndex:
    """Reusable per-memory structures needed by query-time retrieval."""

    memory: CausalMemory

    def __post_init__(self) -> None:
        self.node_map: Dict[str, MemoryNode] = self.memory.node_map
        self.node_docs: Dict[str, List[str]] = {
            node.id: _tokens(_node_rank_text(node))
            for node in self.memory.nodes
        }
        self.node_df: Dict[str, int] = {}
        for doc in self.node_docs.values():
            for token in set(doc):
                self.node_df[token] = self.node_df.get(token, 0) + 1
        self.avg_node_doc_len = sum(len(doc) for doc in self.node_docs.values()) / max(len(self.node_docs), 1)
        self.seed_items = _compact_seed_items(self.memory)
        self.seed_docs: Dict[str, List[str]] = {
            item.id: _tokens(f"{item.kind} {item.text}")
            for item in self.seed_items
        }
        self.seed_df: Dict[str, int] = {}
        for doc in self.seed_docs.values():
            for token in set(doc):
                self.seed_df[token] = self.seed_df.get(token, 0) + 1
        self.avg_seed_doc_len = sum(len(doc) for doc in self.seed_docs.values()) / max(len(self.seed_docs), 1)
        self.incoming_edges = _incoming_edges(self.memory.edges)
        self.outgoing_edges = _outgoing_edges(self.memory.edges)

    def rank_nodes(
        self,
        question: str,
        query_vector: Optional[Sequence[float]] = None,
        hybrid_weight: float = 0.0,
        intent: Optional[_QueryIntent] = None,
    ) -> List[tuple[float, MemoryNode]]:
        if not (query_vector and hybrid_weight > 0):
            return self.rank_seed_nodes(question, intent=intent)

        query_terms = _tokens(question)
        embedding_scores = self.embedding_scores(query_vector)[0] if query_vector and hybrid_weight > 0 else {}
        node_type_boosts = intent.node_type_boosts if intent and intent.node_type_boosts else {}
        scores: List[tuple[float, MemoryNode]] = []
        for node in self.memory.nodes:
            doc = self.node_docs.get(node.id, [])
            lexical = (
                _bm25_score(query_terms, doc, self.node_df, len(self.node_docs), self.avg_node_doc_len)
                if query_terms
                else 0.0
            )
            semantic = embedding_scores.get(node.id, 0.0)
            type_boost = node_type_boosts.get(node.node_type, 0.0) if lexical > 0 or semantic > 0 else 0.0
            score = lexical + (hybrid_weight * semantic) + type_boost
            scores.append((score, node))
        scores.sort(key=lambda item: (item[0], -item[1].turn_start), reverse=True)
        ranked = [(score, node) for score, node in scores if score > 0]
        if not ranked:
            ranked = [(0.0, node) for node in self.memory.nodes]
        return ranked

    def rank_seed_nodes(
        self,
        question: str,
        intent: Optional[_QueryIntent] = None,
    ) -> List[tuple[float, MemoryNode]]:
        query_terms = _tokens(question)
        node_type_boosts = intent.node_type_boosts if intent and intent.node_type_boosts else {}
        scored_items: List[tuple[float, _SeedItem]] = []
        if query_terms:
            for item in self.seed_items:
                doc = self.seed_docs.get(item.id, [])
                lexical = _bm25_score(query_terms, doc, self.seed_df, len(self.seed_docs), self.avg_seed_doc_len)
                if lexical > 0:
                    scored_items.append((lexical, item))
            scored_items.sort(key=lambda pair: (pair[0], -pair[1].turn_start), reverse=True)
        else:
            scored_items = [(0.0, item) for item in self.seed_items]

        node_scores: Dict[str, float] = {}
        for score, item in scored_items:
            for node_id in item.seed_node_ids + item.source_event_ids:
                node = self.node_map.get(node_id)
                if node is None:
                    continue
                type_boost = node_type_boosts.get(node.node_type, 0.0) if score > 0 else 0.0
                node_scores[node_id] = max(node_scores.get(node_id, -1.0), score + type_boost)

        ranked = [
            (score, node)
            for node_id, score in node_scores.items()
            if (node := self.node_map.get(node_id)) is not None
        ]
        ranked.sort(key=lambda item: (item[0], -item[1].turn_start), reverse=True)
        if not ranked:
            ranked = [(0.0, node) for node in self.memory.nodes]
        return ranked

    def embedding_scores(
        self,
        query_vector: Optional[Sequence[float]],
    ) -> tuple[Dict[str, float], Dict[tuple[str, str, str, str], float]]:
        node_scores: Dict[str, float] = {}
        edge_scores: Dict[tuple[str, str, str, str], float] = {}
        if not query_vector:
            return node_scores, edge_scores
        query = [float(value) for value in query_vector]
        for record in self.memory.embeddings:
            score = cosine_similarity(query, record.vector)
            metadata = record.metadata
            node_id = metadata.get("node_id")
            if isinstance(node_id, str) and node_id in self.node_map:
                node_scores[node_id] = max(node_scores.get(node_id, -1.0), score)
                continue
            source = metadata.get("source")
            target = metadata.get("target")
            relation = metadata.get("relation")
            confidence = metadata.get("confidence")
            if all(isinstance(value, str) for value in (source, target, relation, confidence)):
                key = (str(source), str(target), str(relation), str(confidence))
                edge_scores[key] = max(edge_scores.get(key, -1.0), score)
        return node_scores, edge_scores


def retrieve_context(
    memory: CausalMemory,
    question: str,
    mode: str = "verified_graph",
    top_k: int = 5,
    include_medium: bool = True,
    max_edges: int = 8,
    max_context_chars: Optional[int] = None,
    query_vector: Optional[Sequence[float]] = None,
    hybrid_weight: float = 0.0,
    index: Optional[RetrievalIndex] = None,
) -> str:
    """Retrieve context with lexical, unverified graph, or verified graph mode."""

    return retrieve_details(
        memory,
        question,
        mode=mode,
        top_k=top_k,
        include_medium=include_medium,
        max_edges=max_edges,
        max_context_chars=max_context_chars,
        query_vector=query_vector,
        hybrid_weight=hybrid_weight,
        index=index,
    )["context"]


def retrieve_details(
    memory: CausalMemory,
    question: str,
    mode: str = "verified_graph",
    top_k: int = 5,
    include_medium: bool = True,
    max_edges: int = 8,
    max_context_chars: Optional[int] = None,
    query_vector: Optional[Sequence[float]] = None,
    hybrid_weight: float = 0.0,
    index: Optional[RetrievalIndex] = None,
) -> Dict[str, object]:
    """Return machine-readable retrieval details for UI and diagnostics."""

    if index is None:
        memory = coerce_memory(memory)
        index = RetrievalIndex(memory)
    else:
        # Treat the supplied index as canonical so callers can build it once
        # per memory and safely reuse its precomputed BM25 and graph structures.
        memory = index.memory
    intent = _query_intent(question)
    ranked_node_scores = _rank_node_scores(
        question,
        memory.nodes,
        index=index,
        query_vector=query_vector,
        hybrid_weight=hybrid_weight,
        intent=intent,
    )
    explicit_nodes = _nodes_for_question_turns(question, memory.nodes)
    selected_limit = max(top_k, len(explicit_nodes))
    selected_nodes = _merge_node_lists(
        explicit_nodes,
        [node for _, node in ranked_node_scores],
        limit=selected_limit,
    )
    selected_ids: Set[str] = {node.id for node in selected_nodes}
    lexical_scores = {node.id: score for score, node in ranked_node_scores}

    selected_edges: List[CausalEdge] = []
    filtered_edges: List[CausalEdge] = []
    if mode == "lexical":
        # Lexical mode intentionally stops at ranked events; it is the baseline
        # that graph expansion modes are compared against.
        pass
    elif mode == "unverified_graph":
        selected_edges = _expand_edges_unverified(
            memory,
            selected_ids,
            lexical_scores=lexical_scores,
            max_edges=max_edges,
            index=index,
            intent=intent,
            query_vector=query_vector,
            hybrid_weight=hybrid_weight,
        )
    elif mode == "verified_graph":
        selected_edges, filtered_edges = _expand_edges_verified(
            memory,
            selected_ids,
            lexical_scores=lexical_scores,
            include_medium=include_medium,
            max_edges=max_edges,
            index=index,
            intent=intent,
            query_vector=query_vector,
            hybrid_weight=hybrid_weight,
        )
    else:
        raise ValueError(f"Unknown retrieval mode: {mode}")

    for edge in selected_edges:
        selected_ids.add(edge.source)
        selected_ids.add(edge.target)

    node_map = index.node_map
    selected_event_ids = {
        node_id for node_id in selected_ids
        if node_map.get(node_id) and node_map[node_id].node_type == "event"
    }
    for node_id in selected_ids:
        node = node_map.get(node_id)
        if node is not None:
            selected_event_ids.update(node.source_event_ids)

    ordered_events = [event for event in memory.events if event.id in selected_event_ids]
    ordered_nodes = [
        node for node in memory.nodes
        if node.id in selected_ids and node.node_type != "event"
    ]
    context = format_context(
        memory,
        ordered_events,
        ordered_nodes,
        selected_edges,
        mode,
        max_context_chars=max_context_chars,
    )
    return {
        "mode": mode,
        "question": question,
        "context": context,
        "context_length": len(context),
        "events": [event.to_dict() for event in ordered_events],
        "nodes": [node.to_dict() for node in ordered_nodes],
        "edges": [edge.to_dict() for edge in selected_edges],
        "filtered_edges": [edge.to_dict() for edge in filtered_edges],
        "context_budget": max_context_chars,
        "context_truncated": "[context truncated" in context,
        "hybrid_weight": hybrid_weight,
    }


def rank_events(question: str, events: Sequence[EventNode], top_k: int = 5) -> List[EventNode]:
    explicit_events = _events_for_question_turns(question, events)
    return _merge_event_lists(
        explicit_events,
        [event for _, event in _rank_event_scores(question, events)],
        limit=max(top_k, len(explicit_events)),
    )


def _rank_event_scores(question: str, events: Sequence[EventNode]) -> List[tuple[float, EventNode]]:
    if not events:
        return []

    query_terms = _tokens(question)
    if not query_terms:
        return [(0.0, event) for event in events]

    docs = [_tokens(event.text + " " + event.action + " " + event.observation) for event in events]
    df: Dict[str, int] = {}
    for doc in docs:
        for token in set(doc):
            df[token] = df.get(token, 0) + 1

    avgdl = sum(len(doc) for doc in docs) / max(len(docs), 1)
    scores = []
    for event, doc in zip(events, docs):
        score = _bm25_score(query_terms, doc, df, len(docs), avgdl)
        scores.append((score, event))

    scores.sort(key=lambda item: (item[0], -item[1].turn_index), reverse=True)
    ranked = [(score, event) for score, event in scores if score > 0]
    if not ranked:
        ranked = [(0.0, event) for event in events]
    return ranked


def _rank_node_scores(
    question: str,
    nodes: Sequence[MemoryNode],
    index: Optional[RetrievalIndex] = None,
    query_vector: Optional[Sequence[float]] = None,
    hybrid_weight: float = 0.0,
    intent: Optional[_QueryIntent] = None,
) -> List[tuple[float, MemoryNode]]:
    if not nodes:
        return []
    if index is not None:
        return index.rank_nodes(
            question,
            query_vector=query_vector,
            hybrid_weight=hybrid_weight,
            intent=intent,
        )

    query_terms = _tokens(question)
    if not query_terms:
        return [(0.0, node) for node in nodes]

    docs = [_tokens(_node_rank_text(node)) for node in nodes]
    df: Dict[str, int] = {}
    for doc in docs:
        for token in set(doc):
            df[token] = df.get(token, 0) + 1

    avgdl = sum(len(doc) for doc in docs) / max(len(docs), 1)
    scores = []
    for node, doc in zip(nodes, docs):
        score = _bm25_score(query_terms, doc, df, len(docs), avgdl)
        scores.append((score, node))

    scores.sort(key=lambda item: (item[0], -item[1].turn_start), reverse=True)
    ranked = [(score, node) for score, node in scores if score > 0]
    if not ranked:
        ranked = [(0.0, node) for node in nodes]
    return ranked


def _node_rank_text(node: MemoryNode) -> str:
    return " ".join(
        [
            node.node_type,
            node.text,
            node.source_text,
            " ".join(node.entity_refs),
        ]
    )


def _compact_seed_items(memory: CausalMemory) -> List[_SeedItem]:
    items: List[_SeedItem] = []
    items.extend(_state_seed_items(memory))
    for node in memory.nodes:
        if node.node_type == "state_delta":
            items.append(_seed_item_from_node(f"delta_{node.id}", "state_delta", node, _delta_seed_text(node)))
        elif node.node_type == "pattern":
            items.append(_seed_item_from_node(f"pattern_{node.id}", "pattern", node, node.text))
    items.extend(_trusted_edge_seed_items(memory))
    items.extend(_event_preview_seed_items(memory))
    if items:
        return [item for item in items if item.text.strip()]
    return [
        _seed_item_from_node(f"fallback_{node.id}", node.node_type, node, _node_rank_text(node))
        for node in memory.nodes
        if _node_rank_text(node).strip()
    ]


def _state_seed_items(memory: CausalMemory) -> List[_SeedItem]:
    node_map = memory.node_map
    items: List[_SeedItem] = []
    for record in memory.state_records:
        node = node_map.get(record.id)
        source_event_ids = tuple(node.source_event_ids if node else record.metadata.get("source_event_ids", []))
        items.append(
            _SeedItem(
                id=f"state_{record.id}",
                kind="state",
                text=f"{record.entity}: {record.state}".strip(),
                seed_node_ids=(record.id,) if record.id in node_map else (),
                source_event_ids=tuple(str(event_id) for event_id in source_event_ids),
                turn_start=record.turn_start,
                turn_end=record.turn_end,
                metadata={"state_id": record.id, "chunk_id": record.chunk_id},
            )
        )
    return items


def _event_preview_seed_items(memory: CausalMemory) -> List[_SeedItem]:
    return [
        _SeedItem(
            id=f"event_{event.id}",
            kind="event",
            text=(
                f"turn={_event_turn_number(event)} action={event.action}. "
                f"observation={_clip(event.observation or event.text, 260)}"
            ),
            seed_node_ids=(event.id,),
            source_event_ids=(event.id,),
            turn_start=_event_turn_number(event),
            turn_end=_event_turn_number(event),
            metadata={"event_id": event.id},
        )
        for event in memory.events
    ]


def _trusted_edge_seed_items(memory: CausalMemory) -> List[_SeedItem]:
    node_map = memory.node_map
    items: List[_SeedItem] = []
    for idx, edge in enumerate(memory.edges, start=1):
        if edge.relation not in GRAPH_RETRIEVAL_RELATIONS or CONFIDENCE_ORDER.get(edge.confidence, 0) < CONFIDENCE_ORDER["medium"]:
            continue
        source = node_map.get(edge.source)
        target = node_map.get(edge.target)
        source_event_ids: List[str] = []
        for node in (source, target):
            if node is not None:
                source_event_ids.extend(node.source_event_ids)
        source_text = _clip(source.text if source else edge.source, 180)
        target_text = _clip(target.text if target else edge.target, 180)
        turn_start = min(_node_turn(source), _node_turn(target))
        turn_end = max(_node_turn_end(source), _node_turn_end(target))
        items.append(
            _SeedItem(
                id=f"edge_{idx}",
                kind="edge",
                text=" ".join(
                    part
                    for part in (
                        f"relation={edge.relation} confidence={edge.confidence}",
                        f"{source_text} -> {target_text}",
                        edge.rationale,
                    )
                    if part
                ).strip(),
                seed_node_ids=tuple(node_id for node_id in (edge.source, edge.target) if node_id in node_map),
                source_event_ids=tuple(dict.fromkeys(source_event_ids)),
                turn_start=turn_start,
                turn_end=turn_end,
                metadata={"source": edge.source, "target": edge.target, "relation": edge.relation},
            )
        )
    return items


def _seed_item_from_node(item_id: str, kind: str, node: MemoryNode, text: str) -> _SeedItem:
    return _SeedItem(
        id=item_id,
        kind=kind,
        text=text.strip(),
        seed_node_ids=(node.id,),
        source_event_ids=tuple(node.source_event_ids),
        turn_start=node.turn_start,
        turn_end=node.turn_end,
        metadata={"node_id": node.id, "entity_refs": list(node.entity_refs)},
    )


def _delta_seed_text(node: MemoryNode) -> str:
    metadata = dict(node.metadata or {})
    parts = [
        f"entity={' '.join(node.entity_refs)}" if node.entity_refs else "",
        f"before={metadata.get('before')}" if metadata.get("before") else "",
        f"after={metadata.get('after')}" if metadata.get("after") else "",
        node.text,
    ]
    return " ".join(part for part in parts if part).strip()


def _node_turn(node: MemoryNode | None) -> int:
    return node.turn_start if node is not None else 0


def _node_turn_end(node: MemoryNode | None) -> int:
    return node.turn_end if node is not None else 0


def _clip(text: str, max_chars: int) -> str:
    value = " ".join(str(text).split())
    if len(value) <= max_chars:
        return value
    return value[:max_chars].rstrip() + "..."


def format_context(
    memory: CausalMemory,
    events: Sequence[EventNode],
    nodes: Sequence[MemoryNode],
    edges: Sequence[CausalEdge],
    mode: str,
    max_context_chars: Optional[int] = None,
) -> str:
    lines = [f"Retrieval mode: {mode}"]
    lines.extend(["", "Retrieved events:"])
    seen_texts: Set[str] = set()
    for event in events:
        lines.append(f"[{event.id}] turn={event.turn_index}: {event.text}")
        seen_texts.add(_normalize_text(event.text))

    if nodes:
        lines.extend(["", "Retrieved memory nodes:"])
        for node in nodes:
            turn_label = (
                str(node.turn_start)
                if node.turn_start == node.turn_end
                else f"{node.turn_start}-{node.turn_end}"
            )
            lines.append(f"[{node.id}] type={node.node_type} turn={turn_label}: {node.text}")
            seen_texts.add(_normalize_text(node.text))

    if edges:
        lines.extend(["", "Retrieved edges:"])
        for edge in edges:
            lines.append(
                f"[{edge.source} -> {edge.target}] relation={edge.relation} "
                f"confidence={edge.confidence} score={edge.score}"
            )
            evidence_key = _normalize_text(edge.evidence)
            if edge.evidence and evidence_key not in seen_texts:
                lines.append(f"Evidence: {edge.evidence}")
                seen_texts.add(evidence_key)

    state_summary = _state_summary_excerpt(memory.state_summary)
    if state_summary:
        lines.extend(["", "State summary excerpt:", state_summary])

    return _trim_context("\n".join(lines).strip(), max_context_chars)


def _expand_edges_verified(
    memory: CausalMemory,
    selected_ids: Set[str],
    lexical_scores: Mapping[str, float],
    include_medium: bool,
    max_edges: int,
    index: Optional[RetrievalIndex] = None,
    intent: Optional[_QueryIntent] = None,
    query_vector: Optional[Sequence[float]] = None,
    hybrid_weight: float = 0.0,
) -> tuple[List[CausalEdge], List[CausalEdge]]:
    # Verified mode gates graph traversal by both semantic relation and
    # confidence, then returns rejected/low-confidence causal edges separately
    # for diagnostics.
    if max_edges <= 0:
        return [], []
    min_conf = "medium" if include_medium else "high"
    min_value = CONFIDENCE_ORDER[min_conf]
    index = index or RetrievalIndex(coerce_memory(memory))
    intent = intent or _query_intent("")
    node_ids = set(index.node_map)
    candidates, filtered = _collect_graph_edge_candidates(
        index,
        selected_ids,
        lexical_scores=lexical_scores,
        node_ids=node_ids,
        include_edge=lambda edge: (
            edge.relation in GRAPH_RETRIEVAL_RELATIONS
            and edge.source in node_ids
            and edge.target in node_ids
            and CONFIDENCE_ORDER.get(edge.confidence, 0) >= min_value
        ),
        collect_filtered=True,
        intent=intent,
        query_vector=query_vector,
        hybrid_weight=hybrid_weight,
    )
    candidates.sort(key=lambda candidate: _edge_candidate_sort_key(candidate, intent), reverse=True)
    return [candidate.edge for candidate in candidates[:max_edges]], filtered


def _expand_edges_unverified(
    memory: CausalMemory,
    selected_ids: Set[str],
    lexical_scores: Mapping[str, float],
    max_edges: int,
    index: Optional[RetrievalIndex] = None,
    intent: Optional[_QueryIntent] = None,
    query_vector: Optional[Sequence[float]] = None,
    hybrid_weight: float = 0.0,
) -> List[CausalEdge]:
    if max_edges <= 0:
        return []
    index = index or RetrievalIndex(coerce_memory(memory))
    intent = intent or _query_intent("")
    node_ids = set(index.node_map)
    candidates, _ = _collect_graph_edge_candidates(
        index,
        selected_ids,
        lexical_scores=lexical_scores,
        node_ids=node_ids,
        include_edge=lambda edge: (
            edge.relation in GRAPH_RETRIEVAL_RELATIONS
            and edge.source in node_ids
            and edge.target in node_ids
        ),
        collect_filtered=False,
        intent=intent,
        query_vector=query_vector,
        hybrid_weight=hybrid_weight,
    )
    candidates.sort(key=lambda candidate: _edge_candidate_sort_key(candidate, intent), reverse=True)
    return [candidate.edge for candidate in candidates[:max_edges]]


def _collect_graph_edge_candidates(
    index: RetrievalIndex,
    selected_ids: Set[str],
    lexical_scores: Mapping[str, float],
    node_ids: Set[str],
    include_edge: Callable[[CausalEdge], bool],
    collect_filtered: bool,
    intent: _QueryIntent,
    query_vector: Optional[Sequence[float]] = None,
    hybrid_weight: float = 0.0,
) -> tuple[List[_EdgeCandidate], List[CausalEdge]]:
    # Walk from lexical hits through query-appropriate graph directions so the
    # context can include causes, effects, or state changes without rebuilding
    # graph adjacency for every traversal.
    node_map = index.node_map
    frontier = deque(selected_ids)
    distances = {event_id: 0 for event_id in selected_ids}
    seen_edges: Set[tuple[str, str, str, str]] = set()
    filtered_edges: Set[tuple[str, str, str, str]] = set()
    edge_embedding_scores = index.embedding_scores(query_vector)[1] if query_vector and hybrid_weight > 0 else {}
    candidates: List[_EdgeCandidate] = []
    filtered: List[CausalEdge] = []

    while frontier:
        anchor_id = frontier.popleft()
        target_distance = distances[anchor_id]
        for edge, next_id, direction in _candidate_edges_for_direction(index, anchor_id, intent.direction):
            edge_key = _edge_key(edge)
            if edge_key in seen_edges:
                continue
            seen_edges.add(edge_key)

            if not include_edge(edge):
                if collect_filtered and edge.relation in GRAPH_RETRIEVAL_RELATIONS and edge_key not in filtered_edges:
                    # Surface graph-relevant edges that verification excluded
                    # without letting them contaminate the returned context.
                    filtered.append(edge)
                    filtered_edges.add(edge_key)
                continue

            source_node = node_map.get(edge.source)
            target_node = node_map.get(edge.target)
            if source_node is None or target_node is None:
                continue
            next_distance = target_distance + 1
            proximity = abs(target_node.turn_start - source_node.turn_start)
            embedding_key = (edge.source, edge.target, edge.relation, edge.confidence)
            candidates.append(
                _EdgeCandidate(
                    edge=edge,
                    distance=next_distance,
                    proximity=proximity,
                    lexical_anchor_score=lexical_scores.get(anchor_id, 0.0),
                    embedding_score=edge_embedding_scores.get(embedding_key, 0.0),
                    direction=direction,
                )
            )

            if next_id in node_ids and (next_id not in distances or next_distance < distances[next_id]):
                distances[next_id] = next_distance
                frontier.append(next_id)

    return candidates, filtered


def _candidate_edges_for_direction(
    index: RetrievalIndex,
    node_id: str,
    direction: str,
) -> List[tuple[CausalEdge, str, str]]:
    candidates: List[tuple[CausalEdge, str, str]] = []
    if direction in {"ancestor", "both"}:
        candidates.extend((edge, edge.source, "ancestor") for edge in index.incoming_edges.get(node_id, []))
    if direction in {"descendant", "both"}:
        candidates.extend((edge, edge.target, "descendant") for edge in index.outgoing_edges.get(node_id, []))
    return candidates


def _incoming_edges(edges: Iterable[CausalEdge]) -> Dict[str, List[CausalEdge]]:
    incoming: Dict[str, List[CausalEdge]] = {}
    for edge in edges:
        incoming.setdefault(edge.target, []).append(edge)
    return incoming


def _outgoing_edges(edges: Iterable[CausalEdge]) -> Dict[str, List[CausalEdge]]:
    outgoing: Dict[str, List[CausalEdge]] = {}
    for edge in edges:
        outgoing.setdefault(edge.source, []).append(edge)
    return outgoing


def _edge_key(edge: CausalEdge) -> tuple[str, str, str, str]:
    return (edge.source, edge.target, edge.relation, edge.evidence)


def _edge_candidate_sort_key(candidate: _EdgeCandidate, intent: Optional[_QueryIntent] = None) -> tuple[int, int, int, float, float, int, int]:
    edge = candidate.edge
    # Prefer causally useful relations, stronger verifier confidence, edges
    # anchored to highly ranked lexical targets, and shorter graph/turn distance.
    return (
        _relation_priority(edge.relation, intent),
        CONFIDENCE_ORDER.get(edge.confidence, 0),
        edge.score,
        candidate.lexical_anchor_score,
        candidate.embedding_score,
        -candidate.distance,
        -candidate.proximity,
    )


def _relation_priority(relation: str, intent: Optional[_QueryIntent] = None) -> int:
    boost = 0
    if intent and intent.relation_boosts:
        boost = int(intent.relation_boosts.get(relation, 0))
    return _RELATION_PRIORITY.get(relation, 0) + boost


def _query_intent(question: str) -> _QueryIntent:
    text = question.lower()
    relation_boosts: Dict[str, int] = {}
    node_type_boosts: Dict[str, float] = {}
    direction = "ancestor"

    if re.search(r"\b(after|afterward|later|next|result|effect|outcome|lead(?:s|ing)? to|what happened)\b", text):
        direction = "descendant"
        relation_boosts.update({"causes": 2, "enables": 1, "updates": 1, "continues": 1})

    if re.search(r"\b(why|because|cause|caused|reason|enable|enabled|prerequisite|depend|needed)\b", text):
        direction = "ancestor"
        relation_boosts.update({"causes": 3, "enables": 2, "depends_on": 2, "reveals": 1})

    if re.search(r"\b(change|changed|state|update|updated|moved|became|turned|revert|undo|progress)\b", text):
        direction = "both" if direction != "ancestor" else "ancestor"
        relation_boosts.update({"updates": 3, "overrides": 2, "reverts_to": 2, "undoes": 2})
        node_type_boosts.update({"state_delta": 0.15, "pattern": 0.1})

    return _QueryIntent(
        direction=direction,
        relation_boosts=relation_boosts,
        node_type_boosts=node_type_boosts,
    )


def _bm25_score(query_terms: List[str], doc_terms: List[str], df: Dict[str, int], n_docs: int, avgdl: float) -> float:
    if not doc_terms:
        return 0.0
    k1 = 1.5
    b = 0.75
    doc_len = len(doc_terms)
    term_counts: Dict[str, int] = {}
    for token in doc_terms:
        term_counts[token] = term_counts.get(token, 0) + 1

    score = 0.0
    for token in query_terms:
        freq = term_counts.get(token, 0)
        if freq == 0:
            continue
        idf = math.log(1 + (n_docs - df.get(token, 0) + 0.5) / (df.get(token, 0) + 0.5))
        denom = freq + k1 * (1 - b + b * doc_len / max(avgdl, 1e-9))
        score += idf * (freq * (k1 + 1)) / denom
    return score


def _tokens(text: str) -> List[str]:
    return [token for token in re.findall(r"[a-zA-Z0-9_]+", text.lower()) if len(token) > 1]


def _normalize_text(text: str) -> str:
    return " ".join(str(text).split()).lower()


def _trim_context(context: str, max_context_chars: Optional[int]) -> str:
    if max_context_chars is None or max_context_chars <= 0 or len(context) <= max_context_chars:
        return context
    marker = "\n[context truncated to fit retrieval budget]"
    budget = max(max_context_chars - len(marker), 0)
    return context[:budget].rstrip() + marker


def _state_summary_excerpt(state_summary: str, max_chars: int = 1200) -> str:
    summary = state_summary.strip()
    if len(summary) <= max_chars:
        return summary
    return summary[:max_chars].rstrip() + "\n[truncated]"


def _events_for_question_turns(question: str, events: Sequence[EventNode]) -> List[EventNode]:
    requested = _requested_turn_numbers(question)
    if not requested:
        return []
    return [
        event for event in events
        if _event_turn_number(event) in requested
    ]


def _nodes_for_question_turns(question: str, nodes: Sequence[MemoryNode]) -> List[MemoryNode]:
    requested = _requested_turn_numbers(question)
    if not requested:
        return []
    event_turns = _turn_window(requested, radius=1)
    return [
        node for node in nodes
        if (
            node.node_type == "event"
            and any(turn in event_turns for turn in range(node.turn_start, node.turn_end + 1))
        )
        or (
            node.node_type != "event"
            and any(turn in requested for turn in range(node.turn_start, node.turn_end + 1))
        )
    ]


def _requested_turn_numbers(question: str) -> Set[int]:
    text = (
        question.replace("\u2013", "-")
        .replace("\u2014", "-")
        .replace("\u2212", "-")
    )
    requested: Set[int] = set()
    # Explicit turn references are treated as hard anchors before BM25 scoring;
    # users often debug memories by asking about a known step range.
    for start, end in re.findall(
        r"\b(?:step|turn)s?\s+(\d+)\s*(?:to|through|-)\s*(?:step|turn)?\s*(\d+)\b",
        text,
        flags=re.IGNORECASE,
    ):
        left = int(start)
        right = int(end)
        low, high = sorted((left, right))
        requested.update(range(low, high + 1))

    for start, end in re.findall(
        r"\b(?:from|between)\s+(?:steps?|turns?)?\s*(\d+)\s*(?:to|through|and|-)\s*(?:steps?|turns?)?\s*(\d+)\b",
        text,
        flags=re.IGNORECASE,
    ):
        left = int(start)
        right = int(end)
        low, high = sorted((left, right))
        requested.update(range(low, high + 1))

    for body in re.findall(
        r"\b(?:steps?|turns?)\s+((?:\d+\s*(?:,|and|&)?\s*){2,})",
        text,
        flags=re.IGNORECASE,
    ):
        for value in re.findall(r"\d+", body):
            requested.add(int(value))

    for value in re.findall(r"\b(?:step|turn)\s+(\d+)\b", text, flags=re.IGNORECASE):
        requested.add(int(value))
    return requested


def _turn_window(requested: Set[int], radius: int = 1) -> Set[int]:
    window: Set[int] = set()
    for turn in requested:
        window.update(range(max(1, turn - radius), turn + radius + 1))
    return window


def _event_turn_number(event: EventNode) -> int:
    turn_number = event.metadata.get("turn_number")
    if isinstance(turn_number, int):
        return turn_number
    return event.turn_index


def _merge_event_lists(
    priority: Sequence[EventNode],
    ranked: Sequence[EventNode],
    limit: int,
) -> List[EventNode]:
    merged: List[EventNode] = []
    seen: Set[str] = set()
    for event in list(priority) + list(ranked):
        if event.id in seen:
            continue
        merged.append(event)
        seen.add(event.id)
        if len(merged) >= limit:
            break
    return merged


def _merge_node_lists(
    priority: Sequence[MemoryNode],
    ranked: Sequence[MemoryNode],
    limit: int,
) -> List[MemoryNode]:
    merged: List[MemoryNode] = []
    seen: Set[str] = set()
    for node in list(priority) + list(ranked):
        if node.id in seen:
            continue
        merged.append(node)
        seen.add(node.id)
        if len(merged) >= limit:
            break
    return merged
