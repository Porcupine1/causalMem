from causalmem.retriever import retrieve_details
from causalmem.schemas import CausalEdge, CausalMemory, EventNode


QUESTION = "Why did the turbine trip into protected shutdown?"


def test_verified_graph_recovers_causal_evidence_when_lexical_hits_distractors():
    memory = _industrial_incident_memory()

    lexical = retrieve_details(memory, QUESTION, mode="lexical", top_k=2)
    unverified = retrieve_details(memory, QUESTION, mode="unverified_graph", top_k=2)
    verified = retrieve_details(memory, QUESTION, mode="verified_graph", top_k=2)

    lexical_event_ids = [event["id"] for event in lexical["events"]]
    assert lexical_event_ids == ["e4", "e5"]
    assert "e3" not in lexical_event_ids
    assert lexical["edges"] == []

    unverified_edges = {(edge["source"], edge["target"]) for edge in unverified["edges"]}
    assert ("e2", "e4") in unverified_edges
    assert ("e3", "e4") in unverified_edges

    verified_edges = {(edge["source"], edge["target"]) for edge in verified["edges"]}
    assert verified_edges == {("e3", "e4")}
    assert verified["edges"][0]["confidence"] == "high"
    assert "coolant pump P-17 cavitated" in verified["edges"][0]["evidence"]
    assert "historian repeated old turbine trip alarm banners" not in verified["context"]
    assert {edge["source"] for edge in verified["filtered_edges"]} == {"e2"}


def _industrial_incident_memory() -> CausalMemory:
    events = [
        _event(
            "e1",
            1,
            "At 09:00, maintenance opened the bypass valve for a calibration "
            "drill; the action was logged as unrelated to production flow.",
        ),
        _event(
            "e2",
            2,
            "At 09:03, the historian repeated old turbine trip alarm banners "
            "from last week during a dashboard replay; no live equipment state changed.",
        ),
        _event(
            "e3",
            3,
            "At 09:04, coolant pump P-17 cavitated after the suction strainer "
            "clogged, and outlet pressure fell below the protection threshold.",
        ),
        _event(
            "e4",
            4,
            "At 09:05, the protection controller tripped the turbine and logged "
            "a protected shutdown because coolant pressure stayed below threshold.",
        ),
        _event(
            "e5",
            5,
            "At 09:06, the incident channel copied turbine trip, turbine trip, "
            "protected shutdown, and alarm keywords into a communications note for operators.",
        ),
    ]
    raw_trajectory = "\n\n".join(event.source_span for event in events)
    return CausalMemory(
        task="Diagnose the protected turbine shutdown from a noisy operator trace.",
        state_summary=(
            "A dashboard replay and copied incident note contain turbine-trip "
            "keywords, but the live causal chain is pump cavitation lowering "
            "coolant pressure before the controller trip."
        ),
        events=events,
        edges=[
            CausalEdge(
                source="e2",
                target="e4",
                relation="causes",
                evidence=(
                    "At 09:03, the historian repeated old turbine trip alarm "
                    "banners from last week during a dashboard replay; no live "
                    "equipment state changed."
                ),
                confidence="rejected",
                score=4,
                rationale="Rejected distractor: lexical alarm overlap without live state change.",
                verifier_flags={
                    "valid_ids": True,
                    "temporal_order": True,
                    "evidence_in_trace": True,
                    "evidence_overlaps_target": False,
                },
            ),
            CausalEdge(
                source="e3",
                target="e4",
                relation="causes",
                evidence=(
                    "At 09:04, coolant pump P-17 cavitated after the suction "
                    "strainer clogged, and outlet pressure fell below the "
                    "protection threshold.\n\nAt 09:05, the protection controller "
                    "tripped the turbine and logged a protected shutdown because "
                    "coolant pressure stayed below threshold."
                ),
                confidence="high",
                score=8,
                rationale="Pump cavitation lowered coolant pressure, enabling the protection trip.",
                verifier_flags={
                    "valid_ids": True,
                    "temporal_order": True,
                    "evidence_in_trace": True,
                    "evidence_overlaps_source": True,
                    "evidence_overlaps_target": True,
                },
            ),
        ],
        raw_trajectory=raw_trajectory,
        metadata={"fixture": "adversarial_industrial_incident"},
    )


def _event(event_id: str, turn_index: int, text: str) -> EventNode:
    return EventNode(
        id=event_id,
        turn_index=turn_index,
        text=text,
        source_span=f"Turn {turn_index}\nObservation: {text}",
        observation=text,
    )
