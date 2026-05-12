from causalmem.chunker import chunk_events
from causalmem.parser import split_trajectory
from causalmem.state_compression import compress_chunks, parse_state_records


def test_parse_state_records_reads_obj_state_json():
    events = split_trajectory(
        """Turn 1
Action: collect wood
Observation: Inventory changed: wood 0 -> 3.
"""
    )
    chunk = chunk_events(events)[0]
    chunk.compressed_state = """{
  "objects": ["wood"],
  "obj_state": {
    "wood": [
      {"t": 1, "action": "collect wood", "state": "wood count is 3", "time": "09:30"}
    ]
  }
}"""

    records = parse_state_records(chunk.compressed_state, chunk)

    assert len(records) == 1
    assert records[0].entity == "wood"
    assert records[0].state == "wood count is 3"
    assert records[0].turn_start == 1
    assert records[0].exact_time == "09:30"


class FakeCompressionLLM:
    def complete(self, system_prompt: str, user_prompt: str) -> str:
        assert "compress trajectory chunks" in system_prompt
        assert "Trajectory Chunk" in user_prompt
        return """**STATE_MEMORY**
{"obj_state": {"agent": [{"t": 1, "state": "chunk observed"}]}}
"""


def test_compress_chunks_can_run_llm_chunks_in_parallel_ordered_by_chunk():
    events = split_trajectory(
        """Turn 1
Action: look
Observation: The agent saw a key.

Turn 2
Action: take key
Observation: The agent picked up the key.
"""
    )
    chunks = chunk_events(events, chunk_size=1, chunk_overlap=0)

    _, compressed_chunks, records, metadata = compress_chunks(
        chunks,
        task="Collect the key",
        llm_client=FakeCompressionLLM(),
        use_llm=True,
        max_workers=2,
    )

    assert len(compressed_chunks) == 2
    assert len(records) == 2
    assert metadata["compression_parallel"] is True
    assert metadata["compression_workers"] == 2
    assert [
        item["chunk_id"] for item in metadata["compression_raw_outputs"]
    ] == [chunk.id for chunk in chunks]
