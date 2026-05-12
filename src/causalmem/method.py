"""CausalMem method implementation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Mapping, Optional

from causalmem.chunker import chunk_events
from causalmem.embeddings import build_embedding_records
from causalmem.extractor import (
    DEFAULT_MAX_LLM_PREVIOUS_STATE_TOKENS,
    DEFAULT_MAX_LLM_TRAJECTORY_TOKENS,
    extract_candidate_edges,
    extract_temporal_edges,
)
from causalmem.embedding_engine import OpenAIEmbeddingEngine
from causalmem.llm_client import AMAQueryClientAdapter, CachedOpenAIClient, DEFAULT_OPENAI_MODEL
from causalmem.parser import split_trajectory
from causalmem.patterns import detect_delta_patterns
from causalmem.retriever import RetrievalIndex, retrieve_context
from causalmem.schemas import CausalEdge, CausalMemory, ConstructionTraceEntry, MemoryNode, coerce_memory
from causalmem.state_compression import compress_chunks
from causalmem.verifier import verify_edges


class CausalMemMethod:
    """AMA-Bench-compatible CausalMem V0 method."""

    def __init__(
        self,
        config_path: Optional[str] = None,
        client: Optional[Any] = None,
        embedding_engine: Optional[Any] = None,
        embedding_model: Optional[str] = None,
        llm_client: Optional[Any] = None,
        model: str = DEFAULT_OPENAI_MODEL,
        cache_path: str = ".cache/causalmem/openai_cache.jsonl",
        use_llm: bool = True,
        retrieval_mode: str = "verified_graph",
        top_k: int = 5,
        include_medium: bool = True,
        chunk_size: int = 800,
        chunk_overlap: int = 80,
        compression_workers: int = 1,
        max_llm_trajectory_tokens: int = DEFAULT_MAX_LLM_TRAJECTORY_TOKENS,
        max_llm_previous_state_tokens: int = DEFAULT_MAX_LLM_PREVIOUS_STATE_TOKENS,
        api_key: Optional[str] = None,
        verbose: bool = False,
    ) -> None:
        config = _load_config(config_path)
        self.model = str(config.get("model", model))
        self.cache_path = str(config.get("cache_path", cache_path))
        self.use_llm = bool(config.get("use_llm", use_llm))
        self.retrieval_mode = str(config.get("retrieval_mode", retrieval_mode))
        self.top_k = int(config.get("top_k", top_k))
        self.include_medium = bool(config.get("include_medium", include_medium))
        self.chunk_size = int(config.get("chunk_size", chunk_size))
        self.chunk_overlap = int(config.get("chunk_overlap", chunk_overlap))
        self.compression_workers = max(1, int(config.get("compression_workers", compression_workers)))
        self.max_llm_trajectory_tokens = int(config.get("max_llm_trajectory_tokens", max_llm_trajectory_tokens))
        self.max_llm_previous_state_tokens = int(config.get("max_llm_previous_state_tokens", max_llm_previous_state_tokens))
        self.verbose = bool(config.get("verbose", verbose))
        configured_embedding_model = config.get("embedding_model", embedding_model)
        self.embedding_model = str(configured_embedding_model) if configured_embedding_model else ""
        if embedding_engine is not None:
            self.embedding_engine = embedding_engine
            if not self.embedding_model and getattr(embedding_engine, "model", None):
                self.embedding_model = str(getattr(embedding_engine, "model"))
        elif self.embedding_model:
            self.embedding_engine = OpenAIEmbeddingEngine(model=self.embedding_model, api_key=api_key)
        else:
            self.embedding_engine = None

        if llm_client is not None:
            self.llm_client = llm_client
        elif client is not None:
            self.llm_client = AMAQueryClientAdapter(client)
        else:
            self.llm_client = CachedOpenAIClient(
                model=self.model,
                cache_path=self.cache_path,
                api_key=api_key,
            )

    def memory_construction(
        self,
        traj_text: str,
        task: str = "",
        verbose: Optional[bool] = None,
    ) -> CausalMemory:
        log_enabled = self.verbose if verbose is None else bool(verbose)
        if log_enabled:
            _print_construction_stage(
                "start",
                "Memory construction",
                {
                    "task": _preview(task) or "(none)",
                    "trajectory_chars": len(traj_text),
                    "use_llm": self.use_llm,
                    "model": self.model,
                    "embedding_model": self.embedding_model or "(none)",
                    "chunk_size": self.chunk_size,
                    "chunk_overlap": self.chunk_overlap,
                    "compression_workers": self.compression_workers,
                },
            )
            _print_text_block("Input trajectory", traj_text)

        # Construction is intentionally staged so every intermediate artifact can
        # be logged, persisted, and inspected in the workbench.
        events = split_trajectory(traj_text)
        if log_enabled:
            _print_construction_stage(
                "1/8",
                "Parsed trajectory into events",
                {"events": len(events)},
                rows=_event_log_rows(events),
                total_rows=len(events),
            )
            _print_json_block("Parsed events", events)

        chunks = chunk_events(
            events,
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
        )
        if log_enabled:
            _print_construction_stage(
                "2/8",
                "Chunked events",
                {"chunks": len(chunks)},
                rows=_chunk_log_rows(chunks),
                total_rows=len(chunks),
            )
            _print_json_block("Trajectory chunks", chunks)

        # Compression produces both a human-readable state summary and typed
        # StateRecord rows. The summary feeds retrieval context, while the rows
        # make chunk-local state searchable and inspectable.
        state_summary, chunks, state_records, compression_metadata = compress_chunks(
            chunks=chunks,
            task=task,
            llm_client=self.llm_client,
            use_llm=self.use_llm,
            max_workers=self.compression_workers,
        )
        if log_enabled:
            _print_construction_stage(
                "3/8",
                "Compressed chunks into state memory",
                {
                    "compression": compression_metadata.get("compression", "unknown"),
                    "state_records": len(state_records),
                    "state_summary_chars": len(state_summary),
                },
                rows=_state_record_log_rows(state_records),
                total_rows=len(state_records),
            )
            _print_raw_llm_outputs(
                "Raw compression LLM output",
                compression_metadata.get("compression_raw_outputs"),
            )
            _print_text_block("State summary", state_summary)
            _print_json_block("State records", state_records)

        causal_state_summary, causal_edges, extraction_metadata = extract_candidate_edges(
            traj_text=traj_text,
            task=task,
            events=events,
            llm_client=self.llm_client,
            use_llm=self.use_llm,
            previous_state_text=_previous_state_text(state_summary),
            max_llm_trajectory_tokens=self.max_llm_trajectory_tokens,
            max_llm_previous_state_tokens=self.max_llm_previous_state_tokens,
        )
        if not state_summary:
            state_summary = causal_state_summary

        direct_delta_nodes = _state_delta_items_to_nodes(
            extraction_metadata.get("state_delta_items", []),
            events,
        )
        direct_delta_edges = _edges_for_delta_nodes(direct_delta_nodes)
        causal_edges, generated_delta_nodes = _materialize_same_turn_delta_edges(
            causal_edges,
            events,
            start_index=len(direct_delta_nodes) + 1,
        )
        causal_edges = direct_delta_edges + causal_edges
        delta_nodes, delta_id_map = _merge_delta_nodes(direct_delta_nodes + generated_delta_nodes)
        causal_edges = _dedupe_edges(_remap_edge_node_ids(causal_edges, delta_id_map))
        delta_continuity_edges = _link_delta_continuity_edges(delta_nodes)
        pattern_nodes, pattern_edges = detect_delta_patterns(delta_nodes)
        nodes = _build_memory_nodes(events, state_records, chunks, delta_nodes + pattern_nodes)
        if log_enabled:
            _print_construction_stage(
                "4/8",
                "Extracted candidate causal edges",
                {
                    "extractor": extraction_metadata.get("extractor", "unknown"),
                    "raw_edge_count": extraction_metadata.get("raw_edge_count", len(causal_edges)),
                    "raw_delta_count": extraction_metadata.get("raw_delta_count", 0),
                    "candidate_edges": len(causal_edges),
                    "state_delta_nodes": len(delta_nodes),
                    "merged_state_delta_nodes": len(direct_delta_nodes) + len(generated_delta_nodes) - len(delta_nodes),
                    "delta_continuity_edges": len(delta_continuity_edges),
                    "pattern_nodes": len(pattern_nodes),
                    "pattern_edges": len(pattern_edges),
                    "state_summary_chars": len(causal_state_summary),
                },
                rows=_edge_log_rows(causal_edges),
                total_rows=len(causal_edges),
            )
            _print_text_block(
                "Raw causal extraction LLM output",
                str(extraction_metadata.get("llm_raw_output", "")),
            )
            _print_text_block("Causal extraction state memory", causal_state_summary)
            _print_json_block("State delta nodes", delta_nodes)
            _print_json_block("Pattern nodes", pattern_nodes)
            _print_json_block("Pattern edges", pattern_edges)
            _print_json_block("Candidate causal edges", causal_edges)

        # Temporal edges preserve ordering information for diagnostics, but the
        # verifier usually keeps them low-confidence so they do not masquerade as
        # causal evidence.
        temporal_edges = extract_temporal_edges(events, existing_edges=causal_edges)
        if log_enabled:
            _print_construction_stage(
                "5/8",
                "Added temporal edges",
                {"temporal_edges": len(temporal_edges)},
                rows=_edge_log_rows(temporal_edges),
                total_rows=len(temporal_edges),
            )
            _print_json_block("Temporal edges", temporal_edges)

        proposed_edges = causal_edges + delta_continuity_edges + pattern_edges + temporal_edges
        if log_enabled:
            _print_construction_stage(
                "6/8",
                "Prepared proposed edge set",
                {
                    "proposed_edges": len(proposed_edges),
                    "relation_counts": _format_counts(_relation_counts(proposed_edges)),
                },
            )
            _print_json_block("Proposed edge set", proposed_edges)

        # This is the trust boundary: LLM and heuristic outputs are only
        # proposals until deterministic verification assigns scores and flags.
        verified_edges = verify_edges(proposed_edges, events, traj_text, nodes=nodes)
        if log_enabled:
            _print_construction_stage(
                "7/8",
                "Verified proposed edges",
                {
                    "verified_edges": len(verified_edges),
                    "confidence_counts": _format_counts(_edge_counts(verified_edges)),
                },
                rows=_edge_log_rows(verified_edges, include_verifier=True),
                total_rows=len(verified_edges),
            )
            _print_json_block("Verified edges", verified_edges)

        # Embeddings support cross-episode memory search in the store; graph
        # retrieval within one memory remains deterministic and does not require
        # vectors.
        embeddings, embedding_metadata = build_embedding_records(
            self.embedding_engine,
            chunks,
            state_records,
            verified_edges,
            nodes=nodes,
        )
        if log_enabled:
            _print_construction_stage(
                "8/8",
                "Built embedding records",
                {
                    "embedding_status": embedding_metadata.get("embedding_status", "unknown"),
                    "embeddings": len(embeddings),
                    "embedding_kinds": _format_counts(_kind_counts(embeddings)),
                },
            )
            _print_json_block("Embedding records", embeddings)

        construction_trace = _build_construction_trace(
            events,
            proposed_edges,
            verified_edges,
            chunks=chunks,
            state_records=state_records,
            nodes=nodes,
            embeddings=embeddings,
        )
        metadata: Dict[str, Any] = {}
        metadata.update(compression_metadata)
        metadata.update(extraction_metadata)
        metadata.update(embedding_metadata)
        metadata.update(
            {
                "model": self.model,
                "embedding_model": self.embedding_model,
                "chunk_size": self.chunk_size,
                "chunk_overlap": self.chunk_overlap,
                "max_llm_trajectory_tokens": self.max_llm_trajectory_tokens,
                "max_llm_previous_state_tokens": self.max_llm_previous_state_tokens,
                "proposed_edge_count": len(proposed_edges),
                "candidate_edge_count": len(causal_edges),
                "node_count": len(nodes),
                "state_delta_count": len(delta_nodes),
                "pattern_node_count": len(pattern_nodes),
                "pattern_edge_count": len(pattern_edges),
                "causal_edge_count": len(
                    [edge for edge in proposed_edges if edge.relation != "temporal"]
                ),
                "temporal_edge_count": len(
                    [edge for edge in proposed_edges if edge.relation == "temporal"]
                ),
                "verified_edge_counts": _edge_counts(verified_edges),
            }
        )
        memory = CausalMemory(
            task=task,
            state_summary=state_summary,
            events=events,
            edges=verified_edges,
            raw_trajectory=traj_text,
            metadata=metadata,
            construction_trace=construction_trace,
            chunks=chunks,
            state_records=state_records,
            embeddings=embeddings,
            nodes=nodes,
        )
        if log_enabled:
            _print_construction_stage(
                "done",
                "CausalMemory ready",
                {
                    "events": len(memory.events),
                    "nodes": len(memory.nodes),
                    "chunks": len(memory.chunks),
                    "state_records": len(memory.state_records),
                    "edges": len(memory.edges),
                    "edge_confidences": _format_counts(memory.edge_counts()),
                    "construction_trace_entries": len(memory.construction_trace),
                },
            )
            _print_json_block("Construction trace", memory.construction_trace)
            _print_json_block("Final CausalMemory", memory)
        return memory

    def memory_retrieve(
        self,
        memory: CausalMemory | Mapping[str, Any],
        question: str,
        index: Optional[RetrievalIndex] = None,
    ) -> str:
        return retrieve_context(
            coerce_memory(memory),
            question,
            mode=self.retrieval_mode,
            top_k=self.top_k,
            include_medium=self.include_medium,
            index=index,
        )


def memory_construction(
    traj_text: str,
    task: str = "",
    verbose: bool = False,
) -> CausalMemory:
    """Convenience function using default method settings."""

    return CausalMemMethod(verbose=verbose).memory_construction(traj_text, task)


def memory_retrieve(
    memory: CausalMemory | Mapping[str, Any],
    question: str,
    index: Optional[RetrievalIndex] = None,
) -> str:
    """Convenience function using default method settings."""

    return CausalMemMethod().memory_retrieve(memory, question, index=index)


def _build_memory_nodes(
    events: list[Any],
    state_records: list[Any],
    chunks: list[Any],
    delta_nodes: list[MemoryNode],
) -> list[MemoryNode]:
    nodes: list[MemoryNode] = []
    chunk_event_ids = {chunk.id: list(chunk.event_ids) for chunk in chunks}
    for event in events:
        turn = _event_turn_number(event)
        nodes.append(
            MemoryNode(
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
        )

    for record in state_records:
        source_event_ids = record.metadata.get("source_event_ids", [])
        if not isinstance(source_event_ids, list):
            source_event_ids = []
        if not source_event_ids:
            source_event_ids = chunk_event_ids.get(record.chunk_id, [])
        nodes.append(
            MemoryNode(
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
        )

    nodes.extend(delta_nodes)
    return nodes


def _state_delta_items_to_nodes(
    items: Any,
    events: list[Any],
    start_index: int = 1,
) -> list[MemoryNode]:
    if not isinstance(items, list):
        return []

    event_by_turn = {_event_turn_number(event): event for event in events}
    nodes: list[MemoryNode] = []
    for item in items:
        if not isinstance(item, Mapping):
            continue
        source_turns = _delta_source_turns(item)
        source_events = [event_by_turn[turn] for turn in source_turns if turn in event_by_turn]
        if not source_events:
            continue

        source_turn_values = [_event_turn_number(event) for event in source_events]
        evidence_turn_start = min(source_turn_values)
        evidence_turn_end = max(source_turn_values)
        effect_turn = _delta_effect_turn(item, evidence_turn_end)
        entity = str(item.get("entity", item.get("object", item.get("name", "state")))).strip()
        delta_text = str(
            item.get("delta")
            or item.get("change")
            or item.get("effect")
            or item.get("after")
            or ""
        ).strip()
        before = str(item.get("before", "")).strip()
        after = str(item.get("after", "")).strip()
        if not delta_text and (before or after):
            delta_text = f"{before} -> {after}".strip()
        if entity and entity.lower() not in delta_text.lower():
            node_text = f"{entity}: {delta_text}".strip(": ")
        else:
            node_text = delta_text or entity or "state changed"

        evidence_events = sorted(source_events, key=_event_turn_number)
        effect_event = event_by_turn.get(effect_turn)
        ordered_source_events = _ordered_unique_events(
            ([effect_event] if effect_event is not None else []) + evidence_events
        )
        source_text = "\n\n".join(event.source_span for event in evidence_events if event.source_span)
        nodes.append(
            MemoryNode(
                id=f"d{start_index + len(nodes)}",
                node_type="state_delta",
                text=node_text,
                turn_start=effect_turn,
                turn_end=effect_turn,
                source_event_ids=[event.id for event in ordered_source_events],
                entity_refs=[entity] if entity else [],
                source_text=source_text,
                metadata={
                    "proposer": "llm_state_delta",
                    "event_turn": effect_turn,
                    "evidence_turn_start": evidence_turn_start,
                    "evidence_turn_end": evidence_turn_end,
                    "change_type": str(item.get("change_type", "")).strip(),
                    "before": before,
                    "after": after,
                    "evidence": str(item.get("evidence", "")).strip(),
                    "source_turns": source_turns,
                    "raw": dict(item),
                },
            )
        )
    return nodes


def _edges_for_delta_nodes(delta_nodes: list[MemoryNode]) -> list[CausalEdge]:
    edges: list[CausalEdge] = []
    for node in delta_nodes:
        if not node.source_event_ids:
            continue
        source_event_id = node.source_event_ids[0]
        edges.append(
            CausalEdge(
                source=source_event_id,
                target=node.id,
                relation="updates",
                evidence=node.source_text,
                rationale=f"Event at turn {node.turn_start} produced state delta: {node.text}",
                metadata={
                    "proposer": "llm_state_delta",
                    "target_node_type": "state_delta",
                    "target_delta_id": node.id,
                    "source_event_ids": list(node.source_event_ids),
                    "source_turns": list(node.metadata.get("source_turns", [])),
                    "change_type": node.metadata.get("change_type", ""),
                },
            )
        )
    return edges


def _materialize_same_turn_delta_edges(
    edges: list[CausalEdge],
    events: list[Any],
    start_index: int = 1,
) -> tuple[list[CausalEdge], list[MemoryNode]]:
    event_map = {event.id: event for event in events}
    converted_edges: list[CausalEdge] = []
    delta_nodes: list[MemoryNode] = []

    for edge in edges:
        if not _is_same_turn_self_edge(edge, event_map):
            converted_edges.append(edge)
            continue

        event = event_map[edge.source]
        delta_id = f"d{start_index + len(delta_nodes)}"
        metadata = dict(edge.metadata)
        effect = str(metadata.get("effect") or "").strip()
        cause = str(metadata.get("cause") or "").strip()
        entities = metadata.get("entities", [])
        if not isinstance(entities, list):
            entities = []
        delta_text = effect or edge.rationale or _preview(edge.evidence, 240)
        turn = _event_turn_number(event)
        delta_nodes.append(
            MemoryNode(
                id=delta_id,
                node_type="state_delta",
                text=delta_text,
                turn_start=turn,
                turn_end=turn,
                source_event_ids=[event.id],
                entity_refs=[str(entity) for entity in entities],
                source_text=edge.evidence or event.source_span,
                metadata={
                    "proposer": metadata.get("proposer", ""),
                    "cause": cause,
                    "effect": effect,
                    "cause_turn": metadata.get("cause_turn"),
                    "effect_turn": metadata.get("effect_turn"),
                    "original_source": edge.source,
                    "original_target": edge.target,
                    "converted_from_self_edge": True,
                },
            )
        )

        edge_metadata = dict(metadata)
        edge_metadata.update(
            {
                "target_node_type": "state_delta",
                "target_delta_id": delta_id,
                "original_target": edge.target,
                "converted_from_self_edge": True,
            }
        )
        converted_edges.append(
            CausalEdge(
                source=edge.source,
                target=delta_id,
                relation=edge.relation,
                evidence=edge.evidence,
                confidence=edge.confidence,
                score=edge.score,
                verifier_flags=dict(edge.verifier_flags),
                rationale=edge.rationale,
                metadata=edge_metadata,
            )
        )

    return converted_edges, delta_nodes


def _merge_delta_nodes(delta_nodes: list[MemoryNode]) -> tuple[list[MemoryNode], dict[str, str]]:
    merged: list[MemoryNode] = []
    by_key: dict[tuple[str, int, int, str], MemoryNode] = {}
    id_map: dict[str, str] = {}

    for node in delta_nodes:
        key = _delta_merge_key(node)
        existing = by_key.get(key)
        if existing is None:
            by_key[key] = node
            merged.append(node)
            id_map[node.id] = node.id
            continue

        id_map[node.id] = existing.id
        existing.source_event_ids = _ordered_unique(existing.source_event_ids + node.source_event_ids)
        existing.entity_refs = _ordered_unique(existing.entity_refs + node.entity_refs)
        existing.source_text = _join_unique_blocks([existing.source_text, node.source_text])
        existing.metadata = {
            **dict(existing.metadata),
            "merged_node_ids": _ordered_unique(
                list(existing.metadata.get("merged_node_ids", [])) + [node.id]
            ),
        }

    return merged, id_map


def _remap_edge_node_ids(edges: list[CausalEdge], id_map: Mapping[str, str]) -> list[CausalEdge]:
    remapped: list[CausalEdge] = []
    for edge in edges:
        source = id_map.get(edge.source, edge.source)
        target = id_map.get(edge.target, edge.target)
        if source == edge.source and target == edge.target:
            remapped.append(edge)
            continue
        metadata = dict(edge.metadata)
        metadata.update(
            {
                "remapped_source": edge.source,
                "remapped_target": edge.target,
            }
        )
        if metadata.get("target_delta_id") == edge.target:
            metadata["target_delta_id"] = target
        remapped.append(
            CausalEdge(
                source=source,
                target=target,
                relation=edge.relation,
                evidence=edge.evidence,
                confidence=edge.confidence,
                score=edge.score,
                verifier_flags=dict(edge.verifier_flags),
                rationale=edge.rationale,
                metadata=metadata,
            )
        )
    return remapped


def _dedupe_edges(edges: list[CausalEdge]) -> list[CausalEdge]:
    deduped: list[CausalEdge] = []
    seen: set[tuple[str, str, str]] = set()
    for edge in edges:
        key = (edge.source, edge.target, edge.relation)
        if key in seen:
            continue
        seen.add(key)
        deduped.append(edge)
    return deduped


def _is_same_turn_self_edge(edge: CausalEdge, event_map: Mapping[str, Any]) -> bool:
    return (
        bool(edge.metadata.get("same_turn_causal"))
        and edge.source == edge.target
        and edge.source in event_map
    )


def _delta_source_turns(item: Mapping[str, Any]) -> list[int]:
    turns: list[int] = []
    for key in ("event_turn", "turn", "effect_turn", "cause_turn"):
        turn = _safe_int(item.get(key))
        if turn:
            turns.append(turn)

    for key in ("source_turns", "turns"):
        value = item.get(key)
        if isinstance(value, list):
            turns.extend(turn for turn in (_safe_int(value_item) for value_item in value) if turn)
        else:
            turn = _safe_int(value)
            if turn:
                turns.append(turn)

    return _ordered_unique([turn for turn in turns if turn > 0])


def _delta_effect_turn(item: Mapping[str, Any], fallback: int) -> int:
    for key in ("event_turn", "turn", "effect_turn"):
        turn = _safe_int(item.get(key))
        if turn and turn > 0:
            return turn
    return fallback


def _delta_merge_key(node: MemoryNode) -> tuple[str, int, int, str]:
    entities = "|".join(sorted(_normalize_entity(entity) for entity in node.entity_refs if entity))
    return (
        entities or "state",
        node.turn_start,
        node.turn_end,
        _normalize_delta_text(node.text),
    )


def _normalize_delta_text(value: Any) -> str:
    return " ".join(str(value or "").lower().split())


def _link_delta_continuity_edges(delta_nodes: list[MemoryNode]) -> list[CausalEdge]:
    by_entity: Dict[str, list[MemoryNode]] = {}
    for node in delta_nodes:
        entity_refs = node.entity_refs or ["state"]
        for entity in entity_refs:
            normalized = _normalize_entity(entity)
            if normalized:
                by_entity.setdefault(normalized, []).append(node)

    edges: list[CausalEdge] = []
    seen_pairs: set[tuple[str, str]] = set()
    for entity, nodes in by_entity.items():
        ordered = sorted(nodes, key=lambda node: (node.turn_start, node.id))
        previous: MemoryNode | None = None
        for node in ordered:
            if previous is None:
                previous = node
                continue
            if node.turn_start <= previous.turn_start:
                previous = node
                continue
            pair = (previous.id, node.id)
            if pair in seen_pairs:
                previous = node
                continue
            seen_pairs.add(pair)
            evidence = "\n\n".join(
                text for text in [previous.source_text, node.source_text]
                if text.strip()
            )
            edges.append(
                CausalEdge(
                    source=previous.id,
                    target=node.id,
                    relation="continues",
                    evidence=evidence,
                    rationale=f"State changes for {entity} continue across ordered turns.",
                    metadata={
                        "proposer": "delta_linker",
                        "entity": entity,
                        "source_turn": previous.turn_start,
                        "target_turn": node.turn_start,
                    },
                )
            )
            previous = node
    return edges


def _normalize_entity(value: Any) -> str:
    return " ".join(str(value or "").lower().split())


def _ordered_unique(values: list[Any]) -> list[Any]:
    seen: set[Any] = set()
    unique: list[Any] = []
    for value in values:
        if value in seen:
            continue
        seen.add(value)
        unique.append(value)
    return unique


def _ordered_unique_events(events: list[Any]) -> list[Any]:
    seen: set[str] = set()
    unique: list[Any] = []
    for event in events:
        event_id = getattr(event, "id", "")
        if not event_id or event_id in seen:
            continue
        seen.add(event_id)
        unique.append(event)
    return unique


def _join_unique_blocks(blocks: list[str]) -> str:
    return "\n\n".join(block for block in _ordered_unique([block.strip() for block in blocks]) if block)


def _safe_int(value: Any) -> int | None:
    try:
        if value is None or value == "":
            return None
        return int(value)
    except (TypeError, ValueError):
        return None


def _event_turn_number(event: Any) -> int:
    turn_number = event.metadata.get("turn_number")
    if isinstance(turn_number, int):
        return turn_number
    return event.turn_index


def _edge_counts(edges: list[Any]) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    for edge in edges:
        counts[edge.confidence] = counts.get(edge.confidence, 0) + 1
    return counts


def _relation_counts(edges: list[Any]) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    for edge in edges:
        counts[edge.relation] = counts.get(edge.relation, 0) + 1
    return counts


def _kind_counts(records: list[Any]) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    for record in records:
        counts[record.kind] = counts.get(record.kind, 0) + 1
    return counts


def _previous_state_text(state_summary: str) -> str:
    if not state_summary.strip():
        return ""
    return f"Compressed state memory:\n{state_summary}"


def _build_construction_trace(
    events: list[Any],
    proposed_edges: list[Any],
    verified_edges: list[Any],
    chunks: list[Any] | None = None,
    state_records: list[Any] | None = None,
    nodes: list[Any] | None = None,
    embeddings: list[Any] | None = None,
) -> list[ConstructionTraceEntry]:
    """Build an append-only audit trail of construction artifacts."""

    trace: list[ConstructionTraceEntry] = []

    def add(phase: str, action: str, object_type: str, object_id: str, status: str, message: str = "", metadata: Optional[Dict[str, Any]] = None) -> None:
        trace.append(
            ConstructionTraceEntry(
                step_index=len(trace) + 1,
                phase=phase,
                action=action,
                object_type=object_type,
                object_id=object_id,
                status=status,
                message=message,
                metadata=metadata or {},
            )
        )

    for event in events:
        add(
            phase="parser",
            action="event_created",
            object_type="event",
            object_id=event.id,
            status="created",
            message=event.text,
            metadata={"turn_index": event.turn_index},
        )

    for chunk in chunks or []:
        add(
            phase="chunker",
            action="chunk_created",
            object_type="chunk",
            object_id=chunk.id,
            status="created",
            message=chunk.compressed_state,
            metadata={
                "event_ids": list(chunk.event_ids),
                "turn_start": chunk.turn_start,
                "turn_end": chunk.turn_end,
            },
        )

    for record in state_records or []:
        add(
            phase="compressor",
            action="state_record_created",
            object_type="state",
            object_id=record.id,
            status="created",
            message=record.state,
            metadata={
                "chunk_id": record.chunk_id,
                "entity": record.entity,
                "turn_start": record.turn_start,
                "turn_end": record.turn_end,
                "exact_time": record.exact_time,
            },
        )

    for node in nodes or []:
        if getattr(node, "node_type", "") not in {"state_delta", "hypothesis", "pattern"}:
            continue
        add(
            phase="extractor",
            action="node_created",
            object_type=node.node_type,
            object_id=node.id,
            status="created",
            message=node.text,
            metadata={
                "turn_start": node.turn_start,
                "turn_end": node.turn_end,
                "source_event_ids": list(node.source_event_ids),
                "entity_refs": list(node.entity_refs),
            },
        )

    # Keep proposed and verified edges as separate trace entries so the UI can
    # show what changed at the verifier boundary.
    for idx, edge in enumerate(proposed_edges, start=1):
        edge_id = _edge_id(edge, idx)
        add(
            phase="extractor",
            action="edge_proposed",
            object_type="edge",
            object_id=edge_id,
            status="proposed",
            message=edge.rationale,
            metadata={
                "source": edge.source,
                "target": edge.target,
                "relation": edge.relation,
                "evidence": edge.evidence,
                "proposer": edge.metadata.get("proposer", ""),
                "edge_metadata": dict(edge.metadata),
            },
        )

    for idx, edge in enumerate(verified_edges, start=1):
        rejected = edge.confidence == "rejected"
        add(
            phase="verifier",
            action="edge_rejected" if rejected else "edge_verified",
            object_type="edge",
            object_id=_edge_id(edge, idx),
            status=edge.confidence,
            message=f"confidence={edge.confidence}, score={edge.score}",
            metadata={
                "source": edge.source,
                "target": edge.target,
                "relation": edge.relation,
                "score": edge.score,
                "confidence": edge.confidence,
                "verifier_flags": dict(edge.verifier_flags),
            },
        )

    for record in embeddings or []:
        add(
            phase="embedder",
            action="embedding_created",
            object_type="embedding",
            object_id=record.id,
            status="created",
            message=record.kind,
            metadata={
                "kind": record.kind,
                "dimension": len(record.vector),
            },
        )

    return trace


def _edge_id(edge: Any, idx: int) -> str:
    return f"edge_{idx}:{edge.source}->{edge.target}:{edge.relation}"


def _print_text_block(title: str, text: str) -> None:
    print(f"\n--- {title} ---")
    if text:
        print(_display_text(text))
    else:
        print("(none)")


def _print_raw_llm_outputs(title: str, outputs: Any) -> None:
    print(f"\n--- {title} ---")
    if not outputs:
        print("(none)")
        return
    if isinstance(outputs, list):
        for idx, item in enumerate(outputs, start=1):
            if isinstance(item, Mapping):
                label = item.get("chunk_id", f"output_{idx}")
                raw = str(item.get("raw_output", ""))
            else:
                label = f"output_{idx}"
                raw = str(item)
            print(f"[{label}]")
            print(_display_text(raw) if raw else "(empty)")
        return
    print(_display_text(str(outputs)))


def _print_json_block(title: str, value: Any) -> None:
    print(f"\n--- {title} ---")
    print(_format_readable(_jsonable(value)))


def _jsonable(value: Any) -> Any:
    if hasattr(value, "to_dict"):
        return value.to_dict()
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    return value


def _format_readable(value: Any, indent: int = 0) -> str:
    """Render nested data as stable, YAML-like text for verbose logs."""

    pad = " " * indent
    if isinstance(value, Mapping):
        if not value:
            return f"{pad}{{}}"
        lines: list[str] = []
        for key, item in value.items():
            label = str(key)
            if _is_inline_value(item):
                lines.append(f"{pad}{label}: {_format_inline_value(item)}")
            else:
                lines.append(f"{pad}{label}:")
                lines.append(_format_readable(item, indent + 2))
        return "\n".join(lines)

    if isinstance(value, (list, tuple)):
        if not value:
            return f"{pad}[]"
        lines = []
        child_pad = " " * (indent + 2)
        for item in value:
            if _is_inline_value(item):
                lines.append(f"{pad}- {_format_inline_value(item)}")
                continue

            rendered_lines = _format_readable(item, indent + 2).splitlines()
            first = rendered_lines[0]
            if first.startswith(child_pad):
                first = first[len(child_pad):]
            else:
                first = first.lstrip()
            lines.append(f"{pad}- {first}")
            for line in rendered_lines[1:]:
                if line.startswith(child_pad):
                    lines.append(f"{pad}  {line[len(child_pad):]}")
                else:
                    lines.append(f"{pad}  {line.lstrip()}")
        return "\n".join(lines)

    if isinstance(value, str):
        return _format_multiline_string(value, indent)

    return f"{pad}{_format_inline_value(value)}"


def _is_inline_value(value: Any) -> bool:
    if hasattr(value, "to_dict"):
        return False
    if isinstance(value, Mapping):
        return False
    if isinstance(value, (list, tuple)):
        return False
    if isinstance(value, str):
        return "\n" not in _display_text(value)
    return True


def _format_inline_value(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if value is None:
        return "(none)"
    if isinstance(value, str):
        text = _display_text(value)
        return text if text else '""'
    return str(value)


def _format_multiline_string(value: str, indent: int = 0) -> str:
    pad = " " * indent
    text = _display_text(value).rstrip("\n")
    if not text:
        return f"{pad}\"\""
    lines = [f"{pad}|-"]
    lines.extend(f"{pad}  {line}" for line in text.splitlines())
    return "\n".join(lines)


def _display_text(value: str) -> str:
    return str(value).replace("\\r\\n", "\n").replace("\\n", "\n")


def _print_construction_stage(
    stage: str,
    title: str,
    fields: Mapping[str, Any],
    rows: list[str] | None = None,
    total_rows: int | None = None,
) -> None:
    print(f"\n[CausalMem construction] {stage} {title}")
    if fields:
        width = max(len(str(key)) for key in fields)
        for key, value in fields.items():
            print(f"  {key:<{width}} : {_format_log_value(value)}")
    for row in rows or []:
        print(f"  - {row}")
    if rows is not None and total_rows is not None and total_rows > len(rows):
        print(f"  - ... {total_rows - len(rows)} more")


def _event_log_rows(events: list[Any], limit: int = 5) -> list[str]:
    rows: list[str] = []
    for event in events[:limit]:
        turn = event.metadata.get("turn_number", event.turn_index)
        text = event.observation or event.text
        rows.append(
            f"{event.id}: turn={turn} action={_preview(event.action) or '(none)'} "
            f"observation={_preview(text, 120)}"
        )
    return rows


def _chunk_log_rows(chunks: list[Any], limit: int = 5) -> list[str]:
    rows: list[str] = []
    for chunk in chunks[:limit]:
        rows.append(
            f"{chunk.id}: turns={chunk.turn_start}-{chunk.turn_end} "
            f"events={','.join(chunk.event_ids)} text={_preview(chunk.text, 120)}"
        )
    return rows


def _state_record_log_rows(records: list[Any], limit: int = 5) -> list[str]:
    rows: list[str] = []
    for record in records[:limit]:
        rows.append(
            f"{record.id}: chunk={record.chunk_id} entity={record.entity} "
            f"turns={record.turn_start}-{record.turn_end} state={_preview(record.state, 120)}"
        )
    return rows


def _edge_log_rows(
    edges: list[Any],
    limit: int = 5,
    include_verifier: bool = False,
) -> list[str]:
    rows: list[str] = []
    for edge in edges[:limit]:
        row = (
            f"{edge.source or '?'} -> {edge.target or '?'} "
            f"relation={edge.relation} confidence={edge.confidence} score={edge.score} "
            f"rationale={_preview(edge.rationale, 90)}"
        )
        if include_verifier and edge.verifier_flags:
            true_flags = [key for key, value in edge.verifier_flags.items() if value]
            if true_flags:
                row += f" flags={','.join(true_flags[:8])}"
                if len(true_flags) > 8:
                    row += ",..."
        rows.append(row)
    return rows


def _preview(value: Any, limit: int = 80) -> str:
    text = " ".join(str(value or "").split())
    if len(text) <= limit:
        return text
    return text[: max(limit - 3, 0)].rstrip() + "..."


def _format_counts(counts: Mapping[str, int]) -> str:
    if not counts:
        return "(none)"
    preferred = ["high", "medium", "low", "rejected", "unscored", "temporal"]
    keys = [key for key in preferred if key in counts]
    keys.extend(sorted(key for key in counts if key not in keys))
    return ", ".join(f"{key}={counts[key]}" for key in keys)


def _format_log_value(value: Any) -> str:
    if isinstance(value, bool):
        return "yes" if value else "no"
    if value is None:
        return "(none)"
    return str(value)


def _load_config(config_path: Optional[str]) -> Dict[str, Any]:
    if not config_path:
        return {}
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(config_path)
    text = path.read_text(encoding="utf-8")
    if path.suffix == ".json":
        return json.loads(text)
    if path.suffix in {".yaml", ".yml"}:
        try:
            import yaml
        except ImportError as exc:
            raise RuntimeError("Install PyYAML with `pip install -e .[config]`.") from exc
        return yaml.safe_load(text) or {}
    return {}
