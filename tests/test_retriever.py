from causalmem.retriever import RetrievalIndex, _requested_turn_numbers, retrieve_context, retrieve_details
from causalmem.parser import split_trajectory
from causalmem.schemas import CausalEdge, CausalMemory, EmbeddingRecord, EventNode, MemoryNode, StateRecord
from causalmem.verifier import verify_edges


TRACE = """Turn 1
Action: collect wood
Observation: Inventory changed: wood 0 -> 3.

Turn 2
Action: walk north
Observation: The agent sees a lake.

Turn 3
Action: craft workbench
Observation: The agent used wood to craft a workbench.
"""


def _memory():
    events = split_trajectory(TRACE)
    edges = verify_edges(
        [
            CausalEdge(
                source="e1",
                target="e3",
                relation="enables",
                evidence=TRACE,
            ),
            CausalEdge(
                source="e2",
                target="e3",
                relation="causes",
                evidence="not present in trace",
            ),
        ],
        events,
        TRACE,
    )
    return CausalMemory(
        task="Craft tools",
        state_summary="The agent needs resources for crafting.",
        events=events,
        edges=edges,
        raw_trajectory=TRACE,
    )


def _multi_hop_memory():
    events = split_trajectory(
        """Turn 1
Action: mine ore
Observation: The agent collected iron ore for later crafting.

Turn 2
Action: build furnace
Observation: The furnace was built with stone.

Turn 3
Action: smelt iron key
Observation: The ore was smelted in the furnace into an iron key.

Turn 4
Action: dance near fountain
Observation: The fountain splashed, but inventory and doors did not change.

Turn 5
Action: unlock vault
Observation: The agent used the iron key to unlock the vault door.
"""
    )
    return CausalMemory(
        task="Unlock the vault",
        state_summary="The agent has a causal chain from ore to furnace to key to vault access.",
        events=events,
        edges=[
            CausalEdge(
                source="e1",
                target="e2",
                relation="enables",
                evidence="Ore gathering supplied material planning for furnace use.",
                confidence="high",
                score=8,
            ),
            CausalEdge(
                source="e2",
                target="e3",
                relation="depends_on",
                evidence="Smelting the key depended on having built the furnace.",
                confidence="medium",
                score=6,
            ),
            CausalEdge(
                source="e3",
                target="e5",
                relation="causes",
                evidence="The iron key was used to unlock the vault door.",
                confidence="high",
                score=8,
            ),
            CausalEdge(
                source="e4",
                target="e5",
                relation="causes",
                evidence="The fountain dance unlocked the vault.",
                confidence="rejected",
                score=2,
            ),
            CausalEdge(
                source="e4",
                target="e3",
                relation="enables",
                evidence="The fountain made the key.",
                confidence="low",
                score=4,
            ),
        ],
        raw_trajectory="",
    )


def test_verified_retrieval_excludes_rejected_edge_source():
    context = retrieve_context(
        _memory(),
        "Why could the agent craft a workbench?",
        mode="verified_graph",
        top_k=1,
    )

    assert "collect wood" in context
    assert "[e2]" not in context
    assert "confidence=high" in context


def test_unverified_retrieval_includes_all_graph_parents():
    context = retrieve_context(
        _memory(),
        "Why could the agent craft a workbench?",
        mode="unverified_graph",
        top_k=1,
    )

    assert "collect wood" in context
    assert "walk north" in context


def test_retrieve_details_reports_filtered_edges():
    details = retrieve_details(
        _memory(),
        "Why could the agent craft a workbench?",
        mode="verified_graph",
        top_k=1,
    )

    assert details["context_length"] == len(details["context"])
    assert len(details["edges"]) == 1
    assert len(details["filtered_edges"]) == 1
    assert details["filtered_edges"][0]["source"] == "e2"


def test_verified_graph_expands_supported_causal_ancestors_for_why_question():
    context = retrieve_context(
        _multi_hop_memory(),
        "Why could the agent unlock the vault door?",
        mode="verified_graph",
        top_k=1,
        max_edges=8,
    )

    assert "unlock vault" in context
    assert "smelt iron key" in context
    assert "build furnace" in context
    assert "mine ore" in context
    assert "dance near fountain" not in context
    assert "State summary excerpt:" in context
    assert "ore to furnace to key to vault access" in context


def test_verified_graph_filters_noisy_parents_but_unverified_baseline_keeps_them():
    verified = retrieve_details(
        _multi_hop_memory(),
        "How did the agent unlock the vault door?",
        mode="verified_graph",
        top_k=1,
        max_edges=8,
    )
    unverified = retrieve_details(
        _multi_hop_memory(),
        "How did the agent unlock the vault door?",
        mode="unverified_graph",
        top_k=1,
        max_edges=8,
    )

    verified_sources = {edge["source"] for edge in verified["edges"]}
    unverified_sources = {edge["source"] for edge in unverified["edges"]}
    filtered_sources = {edge["source"] for edge in verified["filtered_edges"]}

    assert {"e1", "e2", "e3"} <= verified_sources
    assert "e4" not in verified_sources
    assert "e4" in filtered_sources
    assert "e4" in unverified_sources
    assert "dance near fountain" in unverified["context"]


def test_verified_graph_can_require_high_confidence_chain():
    details = retrieve_details(
        _multi_hop_memory(),
        "Why could the agent unlock the vault door?",
        mode="verified_graph",
        top_k=1,
        include_medium=False,
        max_edges=8,
    )

    edge_pairs = {(edge["source"], edge["target"]) for edge in details["edges"]}
    filtered_pairs = {(edge["source"], edge["target"]) for edge in details["filtered_edges"]}

    assert ("e3", "e5") in edge_pairs
    assert ("e2", "e3") in filtered_pairs
    assert ("e1", "e2") not in edge_pairs


def test_requested_turn_parser_handles_ranges_lists_and_unicode_dashes():
    assert _requested_turn_numbers("between steps 25 and 29") == {25, 26, 27, 28, 29}
    assert _requested_turn_numbers("between 25-29") == {25, 26, 27, 28, 29}
    assert _requested_turn_numbers("steps 47 and 48") == {47, 48}
    assert _requested_turn_numbers("turns 3, 5 and 7") == {3, 5, 7}
    assert _requested_turn_numbers("steps 2\u20134") == {2, 3, 4}
    assert _requested_turn_numbers("steps 2 to 4") == {2, 3, 4}


def test_ranker_honors_explicit_turn_range_before_lexical_matches():
    events = split_trajectory(
        """Turn 1
Action: inspect alarm
Observation: turbine trip protected shutdown alarm appears in an old note.

Turn 2
Action: down
Observation: pushing rule wall downward opens space.

Turn 3
Action: down
Observation: pushing rule wall downward clears the stop row.

Turn 4
Action: down
Observation: pushing rule wall downward creates a vertical path.
"""
    )
    memory = CausalMemory(
        task="Track grid movement",
        state_summary="",
        events=events,
        edges=[],
        raw_trajectory="",
    )

    details = retrieve_details(
        memory,
        "In steps 2 to 4, what was pushed down?",
        mode="lexical",
        top_k=2,
    )

    event_ids = [event["id"] for event in details["events"]]
    assert event_ids[:4] == ["e1", "e2", "e3", "e4"]
    assert {"e2", "e3", "e4"} <= set(event_ids)


def test_explicit_turn_window_prioritizes_neighboring_events_only():
    events = split_trajectory(
        """Turn 1
Action: scan
Observation: The agent checked the old room.

Turn 2
Action: wait
Observation: Nearby setup context happened before the change.

Turn 3
Action: push lever
Observation: The lever moved and the light turned blue.

Turn 4
Action: inspect panel
Observation: The panel showed the new blue-light state.

Turn 5
Action: continue
Observation: Nearby follow-up context confirmed the transition.
"""
    )
    nodes = [
        MemoryNode(
            id=event.id,
            node_type="event",
            text=event.text,
            turn_start=event.metadata["turn_number"],
            turn_end=event.metadata["turn_number"],
            source_event_ids=[event.id],
            source_text=event.source_span,
        )
        for event in events
    ]
    nodes.extend(
        [
            MemoryNode(
                id="n2",
                node_type="state_delta",
                text="Unrelated state note near the requested transition.",
                turn_start=2,
                turn_end=2,
                source_event_ids=["e2"],
                source_text=events[1].source_span,
            ),
            MemoryNode(
                id="n5",
                node_type="state_delta",
                text="Another unrelated state note after the requested transition.",
                turn_start=5,
                turn_end=5,
                source_event_ids=["e5"],
                source_text=events[4].source_span,
            ),
        ]
    )
    memory = CausalMemory(
        task="Track transition",
        state_summary="",
        events=events,
        nodes=nodes,
        edges=[],
        raw_trajectory="",
    )

    details = retrieve_details(
        memory,
        "Between steps 3 and 4, what changed?",
        mode="lexical",
        top_k=1,
    )

    assert [event["id"] for event in details["events"]] == ["e2", "e3", "e4", "e5"]
    assert [node["id"] for node in details["nodes"]] == []


def test_max_edges_zero_skips_graph_expansion_and_filtered_edges():
    details = retrieve_details(
        _multi_hop_memory(),
        "How did the agent unlock the vault door?",
        mode="verified_graph",
        top_k=1,
        max_edges=0,
    )

    assert details["edges"] == []
    assert details["filtered_edges"] == []
    assert [event["id"] for event in details["events"]] == ["e5"]
    assert "smelt iron key" not in details["context"]
    assert "dance near fountain" not in details["context"]


def test_retrieval_surfaces_state_delta_nodes_and_source_events():
    events = split_trajectory(
        """Turn 1
Action: down
Observation: The wall rule changed position and moved downward.
"""
    )
    nodes = [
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
    ]
    memory = CausalMemory(
        task="Move wall rule",
        state_summary="",
        events=events,
        nodes=nodes,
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
    )

    details = retrieve_details(memory, "What moved downward?", mode="verified_graph", top_k=1)

    assert details["events"][0]["id"] == "e1"
    assert details["nodes"][0]["id"] == "d1"
    assert "Retrieved memory nodes:" in details["context"]
    assert "[e1 -> d1]" in details["context"]


def test_retrieval_index_precomputes_bm25_and_graph_adjacency():
    memory = _multi_hop_memory()
    index = RetrievalIndex(memory)

    assert "e5" in index.node_map
    assert "vault" in index.node_docs["e5"]
    assert index.node_df["vault"] >= 1
    assert [edge.source for edge in index.incoming_edges["e5"]] == ["e3", "e4"]
    assert [edge.target for edge in index.outgoing_edges["e3"]] == ["e5"]
    assert any(item.kind == "event" for item in index.seed_items)


def test_retrieve_details_reuses_supplied_retrieval_index():
    memory = _multi_hop_memory()
    index = RetrievalIndex(memory)

    details = retrieve_details(
        CausalMemory(task="empty", state_summary="", events=[], edges=[], raw_trajectory=""),
        "Why could the agent unlock the vault door?",
        mode="verified_graph",
        top_k=1,
        max_edges=8,
        index=index,
    )

    assert [event["id"] for event in details["events"]] == ["e1", "e2", "e3", "e5"]
    assert {edge["source"] for edge in details["edges"]} >= {"e1", "e2", "e3"}
    assert "unlock vault" in details["context"]


def test_retrieve_context_accepts_supplied_retrieval_index():
    memory = _multi_hop_memory()
    index = RetrievalIndex(memory)

    context = retrieve_context(
        memory,
        "Why could the agent unlock the vault door?",
        mode="verified_graph",
        top_k=1,
        max_edges=8,
        index=index,
    )

    assert "mine ore" in context
    assert "unlock vault" in context


def test_compact_seed_index_hydrates_state_and_source_events():
    events = split_trajectory(
        """Turn 1
Action: inspect schema
Observation: The users table includes the id column.

Turn 2
Action: write SQL
Observation: The query selected rows by id.
"""
    )
    memory = CausalMemory(
        task="Find user row",
        state_summary="",
        events=events,
        edges=[],
        raw_trajectory="\n\n".join(event.source_span for event in events),
        state_records=[
            StateRecord(
                id="s1",
                chunk_id="c1",
                entity="users table",
                state="has id column",
                turn_start=1,
                turn_end=1,
                metadata={"source_event_ids": ["e1"]},
            )
        ],
    )

    details = retrieve_details(memory, "Which table had the id column?", mode="lexical", top_k=2)

    assert [event["id"] for event in details["events"]] == ["e1"]
    assert [node["id"] for node in details["nodes"]] == ["s1"]
    assert "users table: has id column" in details["context"]


def test_context_budget_trims_long_context_deterministically():
    unbudgeted = retrieve_details(
        _multi_hop_memory(),
        "Why could the agent unlock the vault door?",
        mode="verified_graph",
        top_k=1,
        max_edges=8,
    )
    details = retrieve_details(
        _multi_hop_memory(),
        "Why could the agent unlock the vault door?",
        mode="verified_graph",
        top_k=1,
        max_edges=8,
        max_context_chars=180,
    )

    assert unbudgeted["context_truncated"] is False
    assert unbudgeted["context_length"] > 180
    assert details["context_truncated"] is True
    assert details["context_length"] <= 180
    assert details["context"].endswith("[context truncated to fit retrieval budget]")


def test_result_question_expands_descendant_edges():
    memory = _effect_memory()

    details = retrieve_details(
        memory,
        "What happened after pressing the button?",
        mode="verified_graph",
        top_k=1,
        max_edges=4,
    )

    assert [edge["source"] for edge in details["edges"]] == ["e1"]
    assert [event["id"] for event in details["events"]] == ["e1", "e2"]
    assert "door opened" in details["context"]


def test_hybrid_scoring_can_rank_nodes_from_embeddings():
    memory = CausalMemory(
        task="Pick semantic event",
        state_summary="",
        events=[
            EventNode(id="e1", turn_index=1, text="unrelated alpha", source_span="Turn 1\nObservation: unrelated alpha"),
            EventNode(id="e2", turn_index=2, text="unrelated beta", source_span="Turn 2\nObservation: unrelated beta"),
        ],
        edges=[],
        raw_trajectory="",
        embeddings=[
            EmbeddingRecord(
                id="emb_e1",
                kind="event",
                text="unrelated alpha",
                vector=[0.0, 1.0],
                metadata={"node_id": "e1"},
            ),
            EmbeddingRecord(
                id="emb_e2",
                kind="event",
                text="unrelated beta",
                vector=[1.0, 0.0],
                metadata={"node_id": "e2"},
            ),
        ],
    )

    details = retrieve_details(
        memory,
        "semantic query",
        mode="lexical",
        top_k=1,
        query_vector=[1.0, 0.0],
        hybrid_weight=2.0,
    )

    assert [event["id"] for event in details["events"]] == ["e2"]


def _effect_memory() -> CausalMemory:
    events = [
        EventNode(
            id="e1",
            turn_index=1,
            text="The agent pressed the button.",
            source_span="Turn 1\nObservation: The agent pressed the button.",
            observation="The agent pressed the button.",
        ),
        EventNode(
            id="e2",
            turn_index=2,
            text="The door opened.",
            source_span="Turn 2\nObservation: The door opened.",
            observation="The door opened.",
        ),
    ]
    return CausalMemory(
        task="Open the door",
        state_summary="",
        events=events,
        edges=[
            CausalEdge(
                source="e1",
                target="e2",
                relation="causes",
                evidence="The button press caused the door opened effect.",
                confidence="high",
                score=8,
            )
        ],
        raw_trajectory="\n\n".join(event.source_span for event in events),
    )
