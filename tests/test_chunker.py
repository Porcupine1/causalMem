from causalmem.chunker import chunk_events, count_tokens
from causalmem.parser import split_trajectory


TRACE = """Turn 1
Action: one
Observation: first.

Turn 2
Action: two
Observation: second.

Turn 3
Action: three
Observation: third.

Turn 4
Action: four
Observation: fourth.

Turn 5
Action: five
Observation: fifth.
"""


def test_chunk_events_uses_token_budget_and_overlap():
    events = split_trajectory(TRACE)

    chunks = chunk_events(events, chunk_size=20, chunk_overlap=10)

    assert [chunk.event_ids for chunk in chunks] == [
        ["e1", "e2"],
        ["e2", "e3"],
        ["e3", "e4"],
        ["e4", "e5"],
    ]
    assert chunks[0].turn_start == 1
    assert chunks[0].turn_end == 2
    assert chunks[0].metadata["chunk_size_unit"] == "tokens"
    assert chunks[0].metadata["token_count"] <= 20


def test_chunk_events_clamps_overlap_to_avoid_stalling():
    events = split_trajectory(TRACE)

    chunks = chunk_events(events, chunk_size=10, chunk_overlap=50)

    assert [chunk.event_ids for chunk in chunks] == [
        ["e1"],
        ["e2"],
        ["e3"],
        ["e4"],
        ["e5"],
    ]
    assert chunks[0].metadata["chunk_overlap"] == 9


def test_count_tokens_matches_chunker_tokenization():
    assert count_tokens("Action: collect wood.") == 5
