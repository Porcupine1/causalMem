import io
from contextlib import redirect_stdout

from causalmem.method import CausalMemMethod
from causalmem.retriever import RetrievalIndex
from causalmem.schemas import CausalMemory


def test_method_constructs_memory_without_llm():
    trace = """Turn 1
Action: pick up key
Observation: The agent picked up the key.

Turn 2
Action: unlock door
Observation: The door was unlocked.
"""
    method = CausalMemMethod(use_llm=False)

    memory = method.memory_construction(trace, task="Open the door")
    context = method.memory_retrieve(memory, "Why was the door unlocked?")

    assert isinstance(memory, CausalMemory)
    assert len(memory.events) == 2
    assert memory.metadata["extractor"] == "heuristic"
    assert "Retrieved events" in context


def test_method_memory_retrieve_accepts_reused_retrieval_index():
    trace = """Turn 1
Action: pick up key
Observation: The agent picked up the key.

Turn 2
Action: unlock door
Observation: The door was unlocked.
"""
    method = CausalMemMethod(use_llm=False)
    memory = method.memory_construction(trace, task="Open the door")
    index = RetrievalIndex(memory)

    context = method.memory_retrieve(memory, "Why was the door unlocked?", index=index)

    assert "pick up key" in context
    assert "unlock door" in context


class FakeAMALLM:
    def complete(self, system_prompt: str, user_prompt: str) -> str:
        if "compress trajectory chunks" in system_prompt:
            assert "Trajectory Chunk" in user_prompt
            return """**STATE_MEMORY**
The key was picked up before the door was unlocked.
"""

        assert "CausalMem differs" in system_prompt
        assert "evidence-backed hypothesis" in user_prompt
        assert "CAUSAL_GRAPH" in user_prompt
        assert "Compressed state memory" in user_prompt
        return """**CAUSAL_GRAPH**
[
  {
    "cause": "The agent picked up the key",
    "effect": "The agent unlocked the door",
    "cause_turn": 1,
    "effect_turn": 2,
    "entities": ["key", "door"]
  }
]

**STATE_MEMORY**
The key was picked up before the door was unlocked.
"""


class RecordingLimitedLLM(FakeAMALLM):
    def __init__(self):
        self.causal_prompt = ""

    def complete(self, system_prompt: str, user_prompt: str) -> str:
        if "compress trajectory chunks" in system_prompt:
            return """**STATE_MEMORY**
Compact state.
"""
        self.causal_prompt = user_prompt
        return """**CAUSAL_GRAPH**
[]

**STATE_MEMORY**
Limited extraction.
"""


def test_method_uses_ama_causal_prompt_output():
    trace = """Turn 1
Action: pick up key
Observation: The agent picked up the key.

Turn 2
Action: unlock door
Observation: The door was unlocked.
"""
    method = CausalMemMethod(use_llm=True, llm_client=FakeAMALLM())

    memory = method.memory_construction(trace, task="Open the door")

    assert memory.metadata["extractor"] == "llm_ama_causal"
    assert memory.metadata["prompt_style"] == "ama_causal"
    assert "**STATE_MEMORY**" in memory.metadata["compression_raw_outputs"][0]["raw_output"]
    assert "**CAUSAL_GRAPH**" in memory.metadata["llm_raw_output"]
    assert memory.state_summary == "The key was picked up before the door was unlocked."
    assert len(memory.chunks) == 1
    assert len(memory.state_records) == 1
    assert len(memory.edges) == 1
    assert memory.edges[0].source == "e1"
    assert memory.edges[0].target == "e2"
    assert memory.edges[0].relation == "causes"


def test_method_limits_oversized_causal_extraction_prompt():
    trace = "\n\n".join(
        f"""Turn {idx}
Action: inspect item {idx}
Observation: {"state changed " * 16}"""
        for idx in range(1, 8)
    )
    llm = RecordingLimitedLLM()
    method = CausalMemMethod(
        use_llm=True,
        llm_client=llm,
        chunk_size=80,
        chunk_overlap=0,
        max_llm_trajectory_tokens=90,
        max_llm_previous_state_tokens=5,
    )

    memory = method.memory_construction(trace, task="Inspect items")

    assert memory.metadata["llm_trajectory_limited"]
    assert memory.metadata["llm_trajectory_tokens"] <= 90
    assert memory.metadata["llm_previous_state_limited"]
    assert "Turn 7" not in llm.causal_prompt


def test_verbose_construction_prints_full_llm_outputs():
    trace = """Turn 1
Action: pick up key
Observation: The agent picked up the key.

Turn 2
Action: unlock door
Observation: The door was unlocked.
"""
    method = CausalMemMethod(use_llm=True, llm_client=FakeAMALLM(), verbose=True)

    buffer = io.StringIO()
    with redirect_stdout(buffer):
        method.memory_construction(trace, task="Open the door")

    output = buffer.getvalue()
    assert "--- Raw compression LLM output ---" in output
    assert "--- Raw causal extraction LLM output ---" in output
    assert "**CAUSAL_GRAPH**" in output
    assert "The key was picked up before the door was unlocked." in output
    assert "--- Final CausalMemory ---" in output
    assert "\\nAction:" not in output
    assert "Turn 1\nAction: pick up key" in output


class FakeInvalidTurnLLM(FakeAMALLM):
    def complete(self, system_prompt: str, user_prompt: str) -> str:
        if "compress trajectory chunks" in system_prompt:
            return """**STATE_MEMORY**
The key appears in the trace.
"""
        return """**CAUSAL_GRAPH**
[
  {
    "cause": "A nonexistent turn created the key",
    "effect": "The door was unlocked",
    "cause_turn": 99,
    "effect_turn": 2,
    "entities": ["key", "door"]
  }
]

**STATE_MEMORY**
The key appears in the trace.
"""


class FakeSameTurnLLM(FakeAMALLM):
    def complete(self, system_prompt: str, user_prompt: str) -> str:
        if "compress trajectory chunks" in system_prompt:
            return """**STATE_MEMORY**
The wall rule moved after the down action.
"""
        return """**CAUSAL_GRAPH**
[
  {
    "cause": "The agent moved down",
    "effect": "The wall rule moved downward",
    "cause_turn": 1,
    "effect_turn": 1,
    "entities": ["rule wall"]
  }
]

**STATE_MEMORY**
The wall rule moved downward after the action.
"""


class FakeRepeatedSameEntityLLM(FakeAMALLM):
    def complete(self, system_prompt: str, user_prompt: str) -> str:
        if "compress trajectory chunks" in system_prompt:
            return """**STATE_MEMORY**
The wall rule moved over two turns.
"""
        return """**CAUSAL_GRAPH**
[
  {
    "cause": "The agent moved down",
    "effect": "The wall rule moved downward once",
    "cause_turn": 1,
    "effect_turn": 1,
    "entities": ["rule wall"]
  },
  {
    "cause": "The agent moved down again",
    "effect": "The wall rule moved downward again",
    "cause_turn": 2,
    "effect_turn": 2,
    "entities": ["rule wall"]
  }
]

**STATE_MEMORY**
The wall rule moved downward across two turns.
"""


class FakeStateDeltaLLM(FakeAMALLM):
    def complete(self, system_prompt: str, user_prompt: str) -> str:
        if "compress trajectory chunks" in system_prompt:
            return """**STATE_MEMORY**
The wall rule moved after the down action.
"""
        return """**CAUSAL_GRAPH**
[]

**STATE_DELTAS**
[
  {
    "turn": 1,
    "event_turn": 1,
    "entity": "rule wall",
    "change_type": "moved",
    "before": "upper row",
    "after": "lower row",
    "delta": "rule wall moved from the upper row to the lower row",
    "evidence": "The wall rule changed position and moved downward.",
    "source_turns": [1]
  }
]

**STATE_MEMORY**
The wall rule moved downward after the action.
"""


class FakeMalformedGraphWithDeltaLLM(FakeAMALLM):
    def complete(self, system_prompt: str, user_prompt: str) -> str:
        if "compress trajectory chunks" in system_prompt:
            return """**STATE_MEMORY**
The agent moved back to the starting row.
"""
        return """**CAUSAL_GRAPH**
[
  {"cause": "broken"

**STATE_DELTAS**
[
  {
    "turn": 2,
    "event_turn": 2,
    "entity": "baba",
    "change_type": "moved",
    "before": "row B",
    "after": "row A",
    "delta": "baba returned to row A",
    "evidence": "Baba moved from row B back to row A.",
    "source_turns": [1, 2]
  }
]

**STATE_MEMORY**
The malformed graph should not discard state deltas.
"""


class FakeMultiTurnDeltaLLM(FakeAMALLM):
    def complete(self, system_prompt: str, user_prompt: str) -> str:
        if "compress trajectory chunks" in system_prompt:
            return """**STATE_MEMORY**
Baba moved from row B back to row A.
"""
        return """**CAUSAL_GRAPH**
[]

**STATE_DELTAS**
[
  {
    "turn": 2,
    "event_turn": 2,
    "entity": "baba",
    "change_type": "moved",
    "before": "row B",
    "after": "row A",
    "delta": "baba returned to row A",
    "evidence": "Baba moved from row B back to row A.",
    "source_turns": [1, 2]
  }
]

**STATE_MEMORY**
Baba moved from row B back to row A.
"""


def test_method_materializes_same_turn_llm_edge_as_delta_node():
    trace = """Turn 1
Action: down
Observation: The wall rule changed position and moved downward.
"""
    method = CausalMemMethod(use_llm=True, llm_client=FakeSameTurnLLM())

    memory = method.memory_construction(trace, task="Move a rule block")

    delta_nodes = [node for node in memory.nodes if node.node_type == "state_delta"]
    assert len(delta_nodes) == 1
    assert delta_nodes[0].source_event_ids == ["e1"]
    assert "wall rule moved downward" in delta_nodes[0].text
    assert all(edge.source != edge.target for edge in memory.edges)
    assert memory.edges[0].source == "e1"
    assert memory.edges[0].target == delta_nodes[0].id
    assert memory.edges[0].metadata["converted_from_self_edge"]
    assert memory.edges[0].confidence != "rejected"


def test_method_verifies_multi_turn_state_delta_at_effect_turn():
    trace = """Turn 1
Action: down
Observation: Baba moved from row A to row B.

Turn 2
Action: up
Observation: Baba moved from row B back to row A.
"""
    method = CausalMemMethod(use_llm=True, llm_client=FakeMultiTurnDeltaLLM())

    memory = method.memory_construction(trace, task="Track movement")

    delta_nodes = [node for node in memory.nodes if node.node_type == "state_delta"]
    assert len(delta_nodes) == 1
    assert delta_nodes[0].turn_start == 2
    assert delta_nodes[0].metadata["evidence_turn_start"] == 1
    assert delta_nodes[0].metadata["evidence_turn_end"] == 2

    delta_edges = [edge for edge in memory.edges if edge.target == delta_nodes[0].id]
    assert len(delta_edges) == 1
    assert delta_edges[0].source == "e2"
    assert delta_edges[0].confidence != "rejected"


def test_method_salvages_state_deltas_when_llm_graph_is_malformed():
    trace = """Turn 1
Action: down
Observation: Baba moved from row A to row B.

Turn 2
Action: up
Observation: Baba moved from row B back to row A.
"""
    method = CausalMemMethod(use_llm=True, llm_client=FakeMalformedGraphWithDeltaLLM())

    memory = method.memory_construction(trace, task="Track movement")

    assert memory.metadata["extractor"] == "llm_ama_causal"
    assert memory.metadata["causal_graph_error"]
    assert memory.metadata["causal_graph_salvaged"]
    assert [node for node in memory.nodes if node.node_type == "state_delta"]


def test_method_uses_llm_state_deltas_as_typed_nodes():
    trace = """Turn 1
Action: down
Observation: The wall rule changed position and moved downward.
"""
    method = CausalMemMethod(use_llm=True, llm_client=FakeStateDeltaLLM())

    memory = method.memory_construction(trace, task="Move a rule block")

    delta_nodes = [node for node in memory.nodes if node.node_type == "state_delta"]
    assert len(delta_nodes) == 1
    assert delta_nodes[0].metadata["proposer"] == "llm_state_delta"
    assert delta_nodes[0].source_event_ids == ["e1"]
    assert "rule wall moved" in delta_nodes[0].text

    delta_edges = [edge for edge in memory.edges if edge.target == delta_nodes[0].id]
    assert len(delta_edges) == 1
    assert delta_edges[0].source == "e1"
    assert delta_edges[0].relation == "updates"
    assert delta_edges[0].confidence != "rejected"


def test_method_links_repeated_delta_nodes_with_continues_edges():
    trace = """Turn 1
Action: down
Observation: The wall rule changed position and moved downward.

Turn 2
Action: down
Observation: The wall rule changed position and moved downward again.
"""
    method = CausalMemMethod(use_llm=True, llm_client=FakeRepeatedSameEntityLLM())

    memory = method.memory_construction(trace, task="Move a rule block")

    delta_ids = {node.id for node in memory.nodes if node.node_type == "state_delta"}
    continues_edges = [edge for edge in memory.edges if edge.relation == "continues"]
    assert len(delta_ids) == 2
    assert len(continues_edges) == 1
    assert continues_edges[0].source in delta_ids
    assert continues_edges[0].target in delta_ids
    assert continues_edges[0].confidence != "rejected"


def test_method_rejects_llm_edges_with_unresolved_turns():
    trace = """Turn 1
Action: pick up key
Observation: The agent picked up the key.

Turn 2
Action: unlock door
Observation: The door was unlocked.
"""
    method = CausalMemMethod(use_llm=True, llm_client=FakeInvalidTurnLLM())

    memory = method.memory_construction(trace, task="Open the door")

    failed = [
        edge for edge in memory.edges
        if edge.metadata.get("turn_resolution_failed")
    ]
    assert failed
    assert failed[0].confidence == "rejected"
    assert failed[0].source == ""


class FakeEmbeddingEngine:
    def __init__(self):
        self.model = "fake-embedding-model"
        self.texts = []

    def embed(self, texts):
        self.texts = list(texts)
        return [[float(idx), float(len(text))] for idx, text in enumerate(texts)]


def test_method_chunks_state_and_embeddings_without_llm():
    trace = """Turn 1
Action: collect wood
Observation: Inventory changed: wood 0 -> 3.

Turn 2
Action: inspect recipe
Observation: A workbench requires wood.

Turn 3
Action: craft workbench
Observation: The agent used wood to craft a workbench.
"""
    embedding_engine = FakeEmbeddingEngine()
    method = CausalMemMethod(
        use_llm=False,
        embedding_engine=embedding_engine,
        chunk_size=20,
        chunk_overlap=8,
    )

    memory = method.memory_construction(trace, task="Craft a workbench")

    assert [chunk.event_ids for chunk in memory.chunks] == [["e1"], ["e2"], ["e3"]]
    assert all(chunk.metadata["chunk_size_unit"] == "tokens" for chunk in memory.chunks)
    assert len(memory.state_records) == len(memory.chunks)
    assert memory.metadata["embedding_status"] == "built"
    assert len(memory.embeddings) == len(embedding_engine.texts)
    assert any(record.kind == "chunk" for record in memory.embeddings)
    assert any(record.kind == "state" for record in memory.embeddings)
    assert memory.metadata["embedding_model"] == "fake-embedding-model"


def test_method_builds_openai_embedding_engine_from_model(monkeypatch):
    created = []

    class FakeOpenAIEmbeddingEngine:
        def __init__(self, model, api_key=None):
            self.model = model
            self.api_key = api_key
            self.texts = []
            created.append(self)

        def embed(self, texts):
            self.texts = list(texts)
            return [[float(idx)] for idx, _ in enumerate(self.texts)]

    monkeypatch.setattr(
        "causalmem.method.OpenAIEmbeddingEngine",
        FakeOpenAIEmbeddingEngine,
    )
    method = CausalMemMethod(
        use_llm=False,
        embedding_model="text-embedding-3-large",
    )

    memory = method.memory_construction("Turn 1\nAction: look\nObservation: The agent looked.")

    assert created[0].model == "text-embedding-3-large"
    assert memory.metadata["embedding_model"] == "text-embedding-3-large"
    assert memory.metadata["embedding_status"] == "built"
    assert memory.embeddings


def test_method_adds_temporal_edge_metadata_when_pair_is_not_already_causal():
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

    memory = CausalMemMethod(use_llm=False).memory_construction(trace)

    temporal_edges = [edge for edge in memory.edges if edge.relation == "temporal"]
    assert temporal_edges
    assert temporal_edges[0].metadata["temporal_kind"] == "exact"
    assert temporal_edges[0].metadata["source_turn"] == 1
    assert temporal_edges[0].metadata["target_turn"] == 2
