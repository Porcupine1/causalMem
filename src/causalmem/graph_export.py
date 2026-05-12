"""Read-only graph export helpers for the CausalMem workbench."""

from __future__ import annotations

import html
from typing import Any, Dict, Iterable, List, Optional, Set

from causalmem.schemas import GRAPH_RETRIEVAL_RELATIONS, CausalEdge, CausalMemory, coerce_memory


CONFIDENCE_COLORS = {
    "high": "#1f9d55",
    "medium": "#d97706",
    "low": "#6b7280",
    "rejected": "#dc2626",
    "unscored": "#64748b",
}


def export_graph(
    memory: CausalMemory,
    hide_rejected: bool = True,
    verified_only: bool = False,
    confidences: Optional[Iterable[str]] = None,
    relation_types: Optional[Iterable[str]] = None,
    include_temporal: bool = False,
) -> Dict[str, Any]:
    """Export memory as node/edge dictionaries suitable for UI rendering."""

    memory = coerce_memory(memory)
    confidence_filter = set(confidences or [])
    relation_filter = set(relation_types or [])
    allowed_relations = set(GRAPH_RETRIEVAL_RELATIONS)
    if include_temporal:
        allowed_relations.add("temporal")

    edges = []
    for idx, edge in enumerate(memory.edges, start=1):
        if edge.relation not in allowed_relations:
            continue
        if hide_rejected and edge.confidence == "rejected":
            continue
        if verified_only and edge.confidence not in {"high", "medium"}:
            continue
        if confidence_filter and edge.confidence not in confidence_filter:
            continue
        if relation_filter and edge.relation not in relation_filter:
            continue
        edges.append(_edge_to_graph(edge, idx))

    visible_node_ids = {event.id for event in memory.events}
    for edge in edges:
        visible_node_ids.add(edge["source"])
        visible_node_ids.add(edge["target"])
    nodes = [
        {
            "id": node.id,
            "label": node.id,
            "node_type": node.node_type,
            "turn_start": node.turn_start,
            "turn_end": node.turn_end,
            "text": node.text,
            "source_event_ids": list(node.source_event_ids),
            "entity_refs": list(node.entity_refs),
        }
        for node in memory.nodes
        if node.id in visible_node_ids
    ]

    return {
        "nodes": nodes,
        "edges": edges,
        "summary": {
            "node_count": len(nodes),
            "edge_count": len(edges),
            "all_edge_count": len(memory.edges),
            "edge_counts": memory.edge_counts(),
        },
    }


def to_dot(graph: Dict[str, Any]) -> str:
    """Render exported graph as DOT for Streamlit's graphviz chart."""

    lines = [
        "digraph CausalMem {",
        "  rankdir=LR;",
        '  graph [bgcolor="transparent"];',
        '  node [shape=box, style="rounded,filled", fillcolor="#f8fafc", color="#cbd5e1", fontname="Helvetica"];',
        '  edge [fontname="Helvetica", fontsize=10];',
    ]
    for node in graph["nodes"]:
        turn_label = (
            str(node["turn_start"])
            if node["turn_start"] == node["turn_end"]
            else f"{node['turn_start']}-{node['turn_end']}"
        )
        label = f"{node['id']}\\n{node.get('node_type', 'node')}\\nturn {turn_label}"
        lines.append(f'  "{_esc(node["id"])}" [label="{_esc(label)}"];')
    for edge in graph["edges"]:
        style = "dashed" if edge["confidence"] == "rejected" else "solid"
        label = f"{edge['relation']}\\n{edge['confidence']}:{edge['score']}"
        lines.append(
            f'  "{_esc(edge["source"])}" -> "{_esc(edge["target"])}" '
            f'[label="{_esc(label)}", color="{edge["color"]}", fontcolor="{edge["color"]}", style="{style}"];'
        )
    lines.append("}")
    return "\n".join(lines)


def edge_table_rows(memory: CausalMemory) -> List[Dict[str, Any]]:
    """Flatten edges for display and tests."""

    memory = coerce_memory(memory)
    return [
        {
            "source": edge.source,
            "target": edge.target,
            "relation": edge.relation,
            "confidence": edge.confidence,
            "score": edge.score,
            "evidence": edge.evidence,
            "rationale": edge.rationale,
            **{f"flag_{key}": value for key, value in edge.verifier_flags.items()},
        }
        for edge in memory.edges
    ]


def event_table_rows(memory: CausalMemory) -> List[Dict[str, Any]]:
    memory = coerce_memory(memory)
    return [
        {
            "id": event.id,
            "turn_index": event.turn_index,
            "action": event.action,
            "observation": event.observation,
            "text": event.text,
        }
        for event in memory.events
    ]


def trace_table_rows(memory: CausalMemory) -> List[Dict[str, Any]]:
    memory = coerce_memory(memory)
    return [entry.to_dict() for entry in memory.construction_trace]


def _edge_to_graph(edge: CausalEdge, idx: int) -> Dict[str, Any]:
    return {
        "id": f"edge_{idx}",
        "source": edge.source,
        "target": edge.target,
        "relation": edge.relation,
        "confidence": edge.confidence,
        "score": edge.score,
        "evidence": edge.evidence,
        "rationale": edge.rationale,
        "verifier_flags": dict(edge.verifier_flags),
        "color": CONFIDENCE_COLORS.get(edge.confidence, CONFIDENCE_COLORS["unscored"]),
    }


def _esc(value: str) -> str:
    return html.escape(str(value), quote=True)
