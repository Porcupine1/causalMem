from causalmem.parser import split_trajectory
from causalmem.schemas import CausalEdge, MemoryNode
from causalmem.semantic_verifier import verify_edges_semantically
from causalmem.verifier import verify_edges


TRACE = """Turn 1
Action: pick up key
Observation: The agent picked up the brass key.

Turn 2
Action: inspect door
Observation: The locked door requires the brass key.

Turn 3
Action: unlock door
Observation: The agent used the brass key and unlocked the door.
"""


def test_verifier_assigns_high_confidence_for_supported_edge():
    events = split_trajectory(TRACE)
    edge = CausalEdge(
        source="e1",
        target="e3",
        relation="enables",
        evidence=TRACE,
    )

    verified = verify_edges([edge], events, TRACE)[0]

    assert verified.confidence == "high"
    assert verified.verifier_flags["valid_ids"]
    assert verified.verifier_flags["temporal_order"]
    assert verified.verifier_flags["evidence_in_trace"]


def test_verifier_rejects_invalid_event_ids():
    events = split_trajectory(TRACE)
    edge = CausalEdge(
        source="missing",
        target="e3",
        relation="enables",
        evidence="The agent used the brass key and unlocked the door.",
    )

    verified = verify_edges([edge], events, TRACE)[0]

    assert verified.confidence == "rejected"
    assert not verified.verifier_flags["valid_ids"]


def test_verifier_rejects_reversed_temporal_order():
    events = split_trajectory(TRACE)
    edge = CausalEdge(
        source="e3",
        target="e1",
        relation="causes",
        evidence=TRACE,
    )

    verified = verify_edges([edge], events, TRACE)[0]

    assert verified.confidence == "rejected"
    assert not verified.verifier_flags["temporal_order"]


def test_verifier_rejects_marked_same_turn_causal_self_edge():
    events = split_trajectory(TRACE)
    edge = CausalEdge(
        source="e1",
        target="e1",
        relation="updates",
        evidence=events[0].source_span,
        metadata={"same_turn_causal": True},
    )

    verified = verify_edges([edge], events, TRACE)[0]

    assert verified.confidence == "rejected"
    assert verified.verifier_flags["same_turn_causal"]
    assert not verified.verifier_flags["not_self_edge"]


def test_verifier_keeps_adjacent_temporal_evidence_low():
    events = split_trajectory(TRACE)
    evidence = "\n\n".join([events[0].source_span, events[1].source_span])
    edge = CausalEdge(
        source="e1",
        target="e2",
        relation="temporal",
        evidence=evidence,
    )

    verified = verify_edges([edge], events, TRACE)[0]

    assert verified.confidence == "rejected"
    assert verified.verifier_flags["adjacent_events"]
    assert verified.verifier_flags["temporal_only"]
    assert verified.metadata["rejection_reason"] == "temporal_relation_not_retrieval_evidence"


def test_verifier_penalizes_target_only_evidence():
    trace = """Turn 1
Action: collect key
Observation: The agent picked up the brass key.

Turn 2
Action: wait
Observation: The room is quiet.

Turn 3
Action: open door
Observation: The door opened.
"""
    events = split_trajectory(trace)
    edge = CausalEdge(
        source="e1",
        target="e3",
        relation="causes",
        evidence=events[2].source_span,
    )

    verified = verify_edges([edge], events, trace)[0]

    assert verified.confidence == "rejected"
    assert verified.verifier_flags["target_only_evidence"]
    assert not verified.verifier_flags["evidence_overlaps_source"]


def test_verifier_rejects_evidence_not_in_trace():
    events = split_trajectory(TRACE)
    edge = CausalEdge(
        source="e1",
        target="e3",
        relation="enables",
        evidence="An external note says the key may unlock the door.",
    )

    verified = verify_edges([edge], events, TRACE)[0]

    assert verified.confidence == "rejected"
    assert not verified.verifier_flags["evidence_in_trace"]


def test_verifier_assigns_high_confidence_for_cued_dependency_edge():
    events = split_trajectory(TRACE)
    edge = CausalEdge(
        source="e1",
        target="e3",
        relation="enables",
        evidence=TRACE,
    )

    verified = verify_edges([edge], events, TRACE)[0]

    assert verified.confidence == "high"
    assert verified.verifier_flags["source_target_bridge"]
    assert verified.verifier_flags["relation_cue_support"]
    assert verified.verifier_flags["resource_support"]


def test_verifier_does_not_make_false_whole_trace_edge_high():
    trace = """Turn 1
Action: collect wood
Observation: Inventory changed: wood 0 -> 3.

Turn 2
Action: walk north
Observation: The agent sees a lake.

Turn 3
Action: craft workbench
Observation: The agent used wood to craft a workbench.
"""
    events = split_trajectory(trace)
    edge = CausalEdge(
        source="e2",
        target="e3",
        relation="enables",
        evidence=trace,
    )

    verified = verify_edges([edge], events, trace)[0]

    assert verified.confidence != "high"
    assert verified.verifier_flags["overbroad_evidence"]
    assert not verified.verifier_flags["source_target_bridge"]


def test_verifier_rejects_weak_lexical_only_causal_edge():
    trace = """Turn 1
Action: inspect alarm
Observation: The old note mentioned the vault door and a brass key.

Turn 2
Action: unlock door
Observation: The agent used the brass key and unlocked the vault door.
"""
    events = split_trajectory(trace)
    edge = CausalEdge(
        source="e1",
        target="e2",
        relation="causes",
        evidence=trace,
    )

    verified = verify_edges([edge], events, trace)[0]

    assert verified.confidence == "rejected"
    assert verified.verifier_flags["weak_lexical_only"]
    assert verified.metadata["rejected_by_verifier"] == "cheap_deterministic"
    assert verified.metadata["rejection_reason"] == "unsupported_relation_evidence"


def test_verifier_rejects_adjacency_only_causal_claim():
    trace = """Turn 1
Action: walk north
Observation: The agent entered a hallway.

Turn 2
Action: look
Observation: The agent saw a painting.
"""
    events = split_trajectory(trace)
    edge = CausalEdge(
        source="e1",
        target="e2",
        relation="causes",
        evidence=trace,
    )

    verified = verify_edges([edge], events, trace)[0]

    assert verified.confidence == "rejected"
    assert verified.verifier_flags["adjacent_relation_without_support"]
    assert verified.metadata["rejection_reason"] == "adjacent_relation_without_support"


def test_verifier_rejects_invalid_endpoint_type_for_updates():
    events = split_trajectory(TRACE)
    edge = CausalEdge(
        source="e1",
        target="e3",
        relation="updates",
        evidence=TRACE,
    )

    verified = verify_edges([edge], events, TRACE)[0]

    assert verified.confidence == "rejected"
    assert not verified.verifier_flags["endpoint_type_valid"]
    assert verified.metadata["rejection_reason"] == "hard_gate:endpoint_type_valid"


def test_verifier_accepts_state_delta_evidence_through_source_events():
    trace = """Turn 1
Action: open inventory
Observation: Inventory showed apple count 0.

Turn 2
Action: pick up apple
Observation: Inventory changed: apple count 0 -> 1.
"""
    events = split_trajectory(trace)
    event_nodes = [
        MemoryNode(
            id=event.id,
            node_type="event",
            text=event.text,
            turn_start=event.metadata.get("turn_number", event.turn_index),
            turn_end=event.metadata.get("turn_number", event.turn_index),
            source_event_ids=[event.id],
            source_text=event.source_span,
            metadata={"action": event.action, "observation": event.observation},
        )
        for event in events
    ]
    state_delta = MemoryNode(
        id="delta_inventory_apple",
        node_type="state_delta",
        text="apple count became 1",
        turn_start=2,
        turn_end=2,
        source_event_ids=["e2"],
        entity_refs=["inventory", "apple"],
        metadata={"event_turn": 2},
    )
    edge = CausalEdge(
        source="e2",
        target="delta_inventory_apple",
        relation="updates",
        evidence="The inventory state became apple count 1 after picking up the apple.",
        metadata={"source_event_ids": ["e2"]},
    )

    verified = verify_edges([edge], events, trace, nodes=[*event_nodes, state_delta])[0]

    assert verified.confidence in {"low", "medium", "high"}
    assert verified.verifier_flags["evidence_supported_by_source_events"]
    assert not verified.verifier_flags["evidence_exact_in_trace"]


def test_verifier_rejects_continues_for_weak_adjacent_state_overlap():
    trace = """Turn 1
Action: move north
Observation: Position changed after movement failed near the wall.

Turn 2
Action: wait
Observation: State changed and the turn failed at a different location.
"""
    events = split_trajectory(trace)
    edge = CausalEdge(
        source="e1",
        target="e2",
        relation="continues",
        evidence=trace,
    )

    verified = verify_edges([edge], events, trace)[0]

    assert verified.confidence == "rejected"
    assert verified.verifier_flags["continues_weak_topic_only"]
    assert verified.metadata["rejection_reason"] == "unsupported_relation_evidence"


def test_verifier_accepts_continues_for_same_table_resource():
    trace = """Turn 1
Action: inspect table PRICE_TABLE_Q2
Observation: PRICE_TABLE_Q2 row A was visible.

Turn 2
Action: inspect table PRICE_TABLE_Q2 again
Observation: PRICE_TABLE_Q2 row B was visible.
"""
    events = split_trajectory(trace)
    edge = CausalEdge(
        source="e1",
        target="e2",
        relation="continues",
        evidence=trace,
    )

    verified = verify_edges([edge], events, trace)[0]

    assert verified.confidence in {"low", "medium", "high"}
    assert verified.verifier_flags["continues_same_table_or_resource"]
    assert not verified.verifier_flags["continues_weak_topic_only"]


def test_verifier_rejects_updates_on_identifier_mismatch():
    trace = """Turn 1
Action: click [4853]
Observation: Product page opened for candidate_product_4853.

Turn 2
Action: record product
Observation: Candidate product state was captured.
"""
    events = split_trajectory(trace)
    event_nodes = [
        MemoryNode(
            id=event.id,
            node_type="event",
            text=event.text,
            turn_start=event.metadata.get("turn_number", event.turn_index),
            turn_end=event.metadata.get("turn_number", event.turn_index),
            source_event_ids=[event.id],
            source_text=event.source_span,
            metadata={"action": event.action, "observation": event.observation},
        )
        for event in events
    ]
    target = MemoryNode(
        id="state_product_4840",
        node_type="state_delta",
        text="candidate_product_4840 became selected",
        turn_start=1,
        turn_end=1,
        source_event_ids=["e1"],
        entity_refs=["candidate_product_4840"],
        metadata={"event_turn": 1},
    )
    edge = CausalEdge(
        source="e1",
        target="state_product_4840",
        relation="updates",
        evidence=events[0].source_span,
    )

    verified = verify_edges([edge], events, trace, nodes=[*event_nodes, target])[0]

    assert verified.confidence == "rejected"
    assert verified.verifier_flags["identifier_conflict"]
    assert verified.metadata["rejection_reason"] == "identifier_mismatch"


def test_verifier_rejects_updates_when_source_turn_implausible():
    trace = """Turn 1
Action: pick up key
Observation: Inventory changed: key acquired.

Turn 2
Action: inspect room
Observation: The room was quiet.

Turn 3
Action: open door
Observation: The door opened.
"""
    events = split_trajectory(trace)
    event_nodes = [
        MemoryNode(
            id=event.id,
            node_type="event",
            text=event.text,
            turn_start=event.metadata.get("turn_number", event.turn_index),
            turn_end=event.metadata.get("turn_number", event.turn_index),
            source_event_ids=[event.id],
            source_text=event.source_span,
            metadata={"action": event.action, "observation": event.observation},
        )
        for event in events
    ]
    target = MemoryNode(
        id="delta_key",
        node_type="state_delta",
        text="key became acquired",
        turn_start=1,
        turn_end=1,
        source_event_ids=["e1"],
        entity_refs=["key"],
        metadata={"event_turn": 1},
    )
    edge = CausalEdge(
        source="e3",
        target="delta_key",
        relation="updates",
        evidence=events[2].source_span,
    )

    verified = verify_edges([edge], events, trace, nodes=[*event_nodes, target])[0]

    assert verified.confidence == "rejected"
    assert not verified.verifier_flags["update_source_turn_plausible"]
    assert verified.metadata["rejection_reason"] == "update_source_turn_mismatch"


def test_verifier_records_rejection_attribution_for_hard_failures():
    events = split_trajectory(TRACE)
    edge = CausalEdge(
        source="e3",
        target="e1",
        relation="causes",
        evidence=TRACE,
    )

    verified = verify_edges([edge], events, TRACE)[0]

    assert verified.confidence == "rejected"
    assert verified.metadata["verifier_name"] == "cheap_deterministic"
    assert verified.metadata["verifier_decision"]["rejected"]
    assert verified.metadata["rejection_reason"] == "hard_gate:temporal_order"


class FakeSemanticClient:
    def __init__(self, response):
        self.response = response

    def complete(self, system_prompt, user_prompt):
        self.system_prompt = system_prompt
        self.user_prompt = user_prompt
        return self.response


def test_semantic_verifier_records_baseline_decision_and_disagreement():
    events = split_trajectory(TRACE)
    edge = CausalEdge(
        source="e1",
        target="e3",
        relation="enables",
        evidence=TRACE,
    )
    client = FakeSemanticClient(
        '{"label":"not_enough_evidence","rationale":"The evidence is too broad.","cited_evidence":[]}'
    )

    verified = verify_edges_semantically([edge], events, TRACE, llm_client=client)[0]

    assert verified.confidence == "rejected"
    assert verified.metadata["verifier_name"] == "semantic_support"
    assert verified.metadata["semantic_verifier"]["label"] == "not_enough_evidence"
    assert verified.metadata["rejection_reason"] == "semantic_not_enough_evidence"
    assert [decision["name"] for decision in verified.metadata["verifier_decisions"]] == [
        "cheap_deterministic",
        "semantic_support",
    ]
