from causalmem.parser import split_trajectory


def test_split_trajectory_turns():
    trace = """Turn 1
Action: pick up key
Observation: The agent picked up the brass key.

Turn 2
Action: unlock door
Observation: The door is now unlocked.
"""
    events = split_trajectory(trace)

    assert [event.id for event in events] == ["e1", "e2"]
    assert events[0].turn_index == 0
    assert events[0].action == "pick up key"
    assert "brass key" in events[0].observation


def test_split_trajectory_paragraph_fallback():
    trace = "The agent finds a key.\n\nThe agent opens a door."
    events = split_trajectory(trace)

    assert len(events) == 2
    assert events[1].id == "e2"

