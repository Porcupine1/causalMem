from causalmem.embeddings import build_embedding_records
from causalmem.parser import split_trajectory
from causalmem.patterns import detect_delta_patterns
from causalmem.retriever import retrieve_details
from causalmem.schemas import CausalEdge, CausalMemory, MemoryNode, derive_memory_nodes
from causalmem.verifier import verify_edges


TRACE = """Turn 1
Action: down
Observation: Baba moved from row A to row B.

Turn 2
Action: up
Observation: Baba moved from row B back to row A.
"""


def _delta(
    node_id: str,
    turn: int,
    before: str,
    after: str,
    source_event_id: str,
    source_text: str,
    cause: str,
) -> MemoryNode:
    return MemoryNode(
        id=node_id,
        node_type="state_delta",
        text=f"baba: {before} -> {after}",
        turn_start=turn,
        turn_end=turn,
        source_event_ids=[source_event_id],
        entity_refs=["baba"],
        source_text=source_text,
        metadata={
            "proposer": "llm_ama_causal",
            "converted_from_self_edge": True,
            "before": before,
            "after": after,
            "cause": cause,
        },
    )


def test_detect_delta_patterns_creates_inverse_reversion_node_and_edge():
    events = split_trajectory(TRACE)
    deltas = [
        _delta("d1", 1, "row A", "row B", "e1", events[0].source_span, "Turn 1 action: down"),
        _delta("d2", 2, "row B", "row A", "e2", events[1].source_span, "Turn 2 action: up"),
    ]

    pattern_nodes, pattern_edges = detect_delta_patterns(deltas)

    assert len(pattern_nodes) == 1
    assert len(pattern_edges) == 2
    assert pattern_nodes[0].node_type == "pattern"
    assert "undoes" in pattern_nodes[0].text
    assert "no net progress" in pattern_nodes[0].text
    assert pattern_nodes[0].source_event_ids == ["e1", "e2"]
    assert {
        (edge.source, edge.target, edge.relation)
        for edge in pattern_edges
    } == {
        ("d1", pattern_nodes[0].id, "reverts_to"),
        ("d2", pattern_nodes[0].id, "undoes"),
    }


def test_verified_retrieval_surfaces_inverse_reversion_pattern():
    events = split_trajectory(TRACE)
    deltas = [
        _delta("d1", 1, "row A", "row B", "e1", events[0].source_span, "Turn 1 action: down"),
        _delta("d2", 2, "row B", "row A", "e2", events[1].source_span, "Turn 2 action: up"),
    ]
    pattern_nodes, pattern_edges = detect_delta_patterns(deltas)
    nodes = derive_memory_nodes(events) + deltas + pattern_nodes
    edges = verify_edges(pattern_edges, events, TRACE, nodes=nodes)
    memory = CausalMemory(
        task="Track movement",
        state_summary="",
        events=events,
        edges=edges,
        raw_trajectory=TRACE,
        nodes=nodes,
    )

    details = retrieve_details(
        memory,
        "In steps 1 to 2, what inverse action caused no progress?",
        mode="verified_graph",
        top_k=1,
        max_edges=4,
    )

    assert any(node["node_type"] == "pattern" for node in details["nodes"])
    assert any(edge["relation"] == "undoes" for edge in details["edges"])
    assert any(edge["relation"] == "reverts_to" for edge in details["edges"])
    assert details["edges"][0]["confidence"] == "high"
    assert "no net progress" in details["context"]


class FakeEmbeddingEngine:
    def embed(self, texts):
        return [[float(idx)] for idx, _ in enumerate(texts)]


def test_edge_embeddings_exclude_rejected_and_low_confidence_edges():
    edges = [
        CausalEdge("e1", "e2", "updates", "trusted", confidence="medium", rationale="trusted"),
        CausalEdge("e2", "e3", "temporal", "low", confidence="low", rationale="low"),
        CausalEdge("e3", "e4", "causes", "rejected", confidence="rejected", rationale="rejected"),
    ]

    records, metadata = build_embedding_records(FakeEmbeddingEngine(), [], [], edges)

    assert metadata["embedding_count"] == 1
    assert len(records) == 1
    assert records[0].kind == "edge"
    assert records[0].metadata["confidence"] == "medium"
