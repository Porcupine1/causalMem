from causalmem.graph_export import export_graph
from causalmem.method import CausalMemMethod
from causalmem.schemas import CausalEdge, CausalMemory
from streamlit_app import (
    _aggregate_rows,
    _chunk_rows,
    _edge_hover_title,
    _embedding_model_selector,
    _event_hover_title,
    _experiment_condition_rows,
    _experiment_search_roots,
    _final_graph_elements,
    _verifier_graph_elements,
)

from scripts.run_verifier_comparison_eval import (
    _edge_reference_metrics,
    _edge_reference_rows,
    _improved_deterministic_memory,
    _unjudged_semantic_edge,
)


class _SelectboxRecorder:
    def __init__(self, selected):
        self.selected = selected
        self.calls = []

    def selectbox(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        return self.selected


def test_aggregate_rows_flattens_result_metrics():
    rows = _aggregate_rows(
        [
            {
                "episode_id": "demo",
                "edge_counts": {"high": 2, "rejected": 1},
                "retrieved_context_chars": {"lexical": 10, "verified_graph": 20},
                "proposed_edge_count": 3,
                "verification_changed_retrieval": True,
            }
        ]
    )

    assert rows[0]["episode_id"] == "demo"
    assert rows[0]["edges_high"] == 2
    assert rows[0]["chars_verified_graph"] == 20
    assert rows[0]["verification_changed_retrieval"] is True


def _memory():
    trace = """Turn 1
Action: collect wood
Observation: Inventory changed: wood 0 -> 3.

Turn 2
Action: craft workbench
Observation: The agent used wood to craft a workbench.
"""
    return CausalMemMethod(use_llm=False, chunk_size=20, chunk_overlap=8).memory_construction(trace)


def test_final_graph_elements_include_event_and_edge_hover_titles():
    memory = _memory()
    graph = _final_graph_elements(memory, export_graph(memory, include_temporal=True))
    chunk_rows = _chunk_rows(memory)

    node_ids = {node["id"] for node in graph["nodes"]}
    edge = graph["edges"][0]
    e1 = next(node for node in graph["nodes"] if node["id"] == "e1")
    assert {"e1", "e2"} <= node_ids
    assert "collect wood" in e1["title"]
    assert "Inventory changed" in e1["title"]
    assert edge["source"] == "e1"
    assert edge["target"] == "e2"
    assert edge["label"].startswith("enables")
    assert "Heuristic adjacent-event dependency" in edge["title"]
    assert "evidence_overlaps_target=True" in edge["title"]
    assert "craft workbench" in edge["title"]
    assert chunk_rows[0]["tokens"] <= 20


def test_final_graph_elements_respect_export_filters():
    memory = _memory()
    no_edges_graph = export_graph(memory, relation_types=["causes"], include_temporal=True)
    filtered = _final_graph_elements(memory, no_edges_graph)

    assert {node["id"] for node in filtered["nodes"]} == {"e1", "e2"}
    assert filtered["edges"] == []


def test_hover_title_helpers_are_plain_data_transformers():
    memory = _memory()
    event = memory.events[0]
    edge = memory.edges[0]

    node_title = _event_hover_title(event, {"id": event.id})
    edge_title = _edge_hover_title(edge, memory.event_map)

    assert "source span" in node_title
    assert "collect wood" in node_title
    assert "verifier flags" in edge_title
    assert "source event" in edge_title
    assert "<div" not in node_title
    assert "<strong" not in node_title
    assert "<br" not in edge_title


def test_experiment_search_roots_include_verifier_comparison():
    roots = _experiment_search_roots()

    assert any(str(root).endswith("results/verifier_comparison") for root in roots)


def test_verifier_condition_rows_include_runtime_and_rejection_fields():
    rows = _experiment_condition_rows(
        {
            "conditions": {
                "cheap_deterministic": {
                    "avg_context_f1": 0.1,
                    "avg_context_recall": 0.2,
                    "avg_retrieval_ms": 10,
                    "avg_verification_ms": 0,
                    "avg_construction_ms": 100,
                    "verifier_rejection_rate": 0.25,
                    "avg_edge_count": 2,
                    "avg_filtered_edge_count": 1,
                    "confidence_counts": {"high": 1, "rejected": 1},
                    "rejected_by": {"cheap_deterministic": 1},
                    "rejection_reasons": {"hard_gate:evidence_in_trace": 1},
                },
                "semantic_support": {
                    "avg_context_f1": 0.15,
                    "avg_context_recall": 0.2,
                    "avg_retrieval_ms": 8,
                    "avg_verification_ms": 50,
                    "avg_construction_ms": 100,
                    "verifier_rejection_rate": 0.5,
                    "avg_edge_count": 1,
                    "avg_filtered_edge_count": 2,
                    "confidence_counts": {"high": 1, "rejected": 2},
                    "rejected_by": {"semantic_support": 2},
                    "rejection_reasons": {"semantic_not_enough_evidence": 2},
                },
            }
        }
    )

    semantic = next(row for row in rows if row["verifier"] == "Semantic Support")
    assert semantic["delta_context_f1"] == 0.05
    assert semantic["verification_ms"] == 50
    assert semantic["rejection_rate"] == 0.5
    assert "semantic_not_enough_evidence=2" in semantic["rejection_reasons"]


def test_verifier_graph_elements_render_rejected_edges():
    elements = _verifier_graph_elements(
        [
            {
                "source": "e1",
                "target": "e2",
                "relation": "causes",
                "confidence": "high",
                "score": 8,
                "evidence": "supported evidence",
                "metadata": {"verifier_name": "cheap_deterministic"},
            }
        ],
        [
            {
                "source": "e3",
                "target": "e4",
                "relation": "enables",
                "confidence": "rejected",
                "score": 0,
                "evidence": "missing evidence",
                "metadata": {
                    "verifier_name": "semantic_support",
                    "rejected_by_verifier": "semantic_support",
                    "rejection_reason": "semantic_not_enough_evidence",
                },
            }
        ],
    )

    assert {node["id"] for node in elements["nodes"]} == {"e1", "e2", "e3", "e4"}
    rejected = next(edge for edge in elements["edges"] if edge["source"] == "e3")
    assert rejected["dashes"] is True
    assert rejected["color"] == "#dc2626"
    assert "semantic_not_enough_evidence" in rejected["title"]


def test_verifier_graph_elements_include_semantic_rationale():
    elements = _verifier_graph_elements(
        [],
        [
            {
                "source": "e1",
                "target": "e2",
                "relation": "causes",
                "confidence": "rejected",
                "score": 0,
                "evidence": "temporal-only evidence",
                "metadata": {
                    "verifier_name": "semantic_support",
                    "rejection_reason": "semantic_not_enough_evidence",
                    "verifier_decision": {
                        "name": "semantic_support",
                        "rejected": True,
                        "rationale": "The evidence only shows that e1 happened before e2.",
                        "evidence_gaps": ["No mechanism connects the events."],
                    },
                },
            }
        ],
    )

    rejected = elements["edges"][0]
    assert "The evidence only shows" in rejected["title"]
    assert "No mechanism connects" in rejected["title"]


def test_embedding_model_selector_uses_independent_key():
    container = _SelectboxRecorder("text-embedding-3-large")

    selected = _embedding_model_selector(container, key="experiment_embedding_model")

    assert selected == "text-embedding-3-large"
    assert container.calls[0][0][0] == "Embedding model"
    assert container.calls[0][1]["key"] == "experiment_embedding_model"


def test_edge_reference_metrics_ignore_unjudged_semantic_edges():
    memory = _memory()
    cheap_edges = [
        CausalEdge(
            source="e1",
            target="e2",
            relation="enables",
            evidence="wood enabled crafting",
            confidence="medium",
            score=5,
            metadata={"verifier_name": "cheap_deterministic"},
        ),
        CausalEdge(
            source="e1",
            target="e2",
            relation="causes",
            evidence="unjudged",
            confidence="rejected",
            score=0,
            metadata={"verifier_name": "cheap_deterministic", "rejection_reason": "unsupported_relation_evidence"},
        ),
    ]
    cheap_memory = CausalMemory(
        task=memory.task,
        state_summary=memory.state_summary,
        events=memory.events,
        edges=cheap_edges,
        raw_trajectory=memory.raw_trajectory,
        nodes=memory.nodes,
    )
    semantic_edges = [
        CausalEdge(
            source="e1",
            target="e2",
            relation="enables",
            evidence="wood enabled crafting",
            confidence="rejected",
            score=0,
            metadata={
                "verifier_name": "semantic_support",
                "rejection_reason": "semantic_not_enough_evidence",
                "semantic_verifier": {
                    "label": "not_enough_evidence",
                    "rejected": True,
                    "rejection_reason": "semantic_not_enough_evidence",
                    "rationale": "Missing direct support.",
                },
            },
        ),
        _unjudged_semantic_edge(cheap_edges[1]),
    ]
    semantic_memory = CausalMemory(
        task=memory.task,
        state_summary=memory.state_summary,
        events=memory.events,
        edges=semantic_edges,
        raw_trajectory=memory.raw_trajectory,
        nodes=memory.nodes,
    )
    improved_memory = _improved_deterministic_memory(cheap_memory, semantic_memory)

    rows = _edge_reference_rows(cheap_memory, semantic_memory, improved_memory)
    metrics = _edge_reference_metrics(rows, condition="cheap_deterministic")

    assert metrics["edge_count"] == 2
    assert metrics["judged_edge_count"] == 1
    assert metrics["false_accept"] == 1
