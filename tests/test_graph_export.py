from causalmem.graph_export import export_graph, edge_table_rows, event_table_rows, to_dot
from causalmem.method import CausalMemMethod
from causalmem.parser import split_trajectory
from causalmem.schemas import CausalEdge, CausalMemory, MemoryNode


TRACE = """Turn 1
Action: collect wood
Observation: Inventory changed: wood 0 -> 3.

Turn 2
Action: craft workbench
Observation: The agent used wood to craft a workbench.
"""


def test_graph_export_includes_all_events():
    memory = CausalMemMethod(use_llm=False).memory_construction(TRACE)

    graph = export_graph(memory)

    assert graph["summary"]["node_count"] == 2
    assert {node["id"] for node in graph["nodes"]} == {"e1", "e2"}
    assert graph["summary"]["edge_count"] == 1
    assert "e1" in to_dot(graph)


def test_memory_round_trips_with_construction_trace():
    memory = CausalMemMethod(use_llm=False).memory_construction(TRACE)

    restored = CausalMemory.from_dict(memory.to_dict())

    assert len(restored.events) == len(memory.events)
    assert len(restored.edges) == len(memory.edges)
    assert len(restored.construction_trace) == len(memory.construction_trace)
    assert any(entry.action == "event_created" for entry in restored.construction_trace)
    assert any(entry.action == "edge_verified" for entry in restored.construction_trace)


def test_table_helpers_match_memory_state():
    memory = CausalMemMethod(use_llm=False).memory_construction(TRACE)

    assert len(event_table_rows(memory)) == len(memory.events)
    assert len(edge_table_rows(memory)) == len(memory.edges)
    assert memory.edge_counts()["high"] == 1


def test_graph_export_filters_confidence():
    memory = CausalMemMethod(use_llm=False).memory_construction(TRACE)

    graph = export_graph(memory, confidences=["rejected"])

    assert graph["summary"]["node_count"] == 2
    assert graph["summary"]["edge_count"] == 0


def test_graph_export_includes_connected_state_delta_nodes():
    events = split_trajectory(
        """Turn 1
Action: down
Observation: The wall rule changed position and moved downward.
"""
    )
    memory = CausalMemory(
        task="Move wall rule",
        state_summary="",
        events=events,
        edges=[
            CausalEdge(
                source="e1",
                target="d1",
                relation="updates",
                evidence=events[0].source_span,
                confidence="medium",
                score=6,
            )
        ],
        raw_trajectory=events[0].source_span,
        nodes=[
            MemoryNode(
                id="e1",
                node_type="event",
                text=events[0].text,
                turn_start=1,
                turn_end=1,
                source_event_ids=["e1"],
                source_text=events[0].source_span,
            ),
            MemoryNode(
                id="d1",
                node_type="state_delta",
                text="The wall rule moved downward.",
                turn_start=1,
                turn_end=1,
                source_event_ids=["e1"],
                entity_refs=["rule wall"],
                source_text=events[0].source_span,
            ),
        ],
    )

    graph = export_graph(memory)

    assert {node["id"] for node in graph["nodes"]} == {"e1", "d1"}
    assert next(node for node in graph["nodes"] if node["id"] == "d1")["node_type"] == "state_delta"
