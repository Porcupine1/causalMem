"""Prompt templates mirrored from the public AMA-Bench AMA-Agent code.

Source: https://github.com/AMA-Bench/AMA-Bench/blob/main/src/method/ama_core/prompt.py
"""

COMPRESS_PROMPT_TEMPLATE = """You are analyzing a trajectory chunk to extract structured state information.

Task: {task}

Trajectory Chunk:
{trajectory_text}

{previous_state_text}

Your task is to extract and organize key state information from the trajectory.
You can use any format that works best (JSON, structured text, bullet points, etc.).

For example:
Example JSON format:
{{
  "objects": ["obj_1", "obj_2", "obj_3"],
  "obj_state": {{
    "obj_1": [
      {{"t": 1, "action":"", "state": "exact description"}},
      {{"t": 5, "action":"", "state": "exact description"}}
    ]
  }}
}}

Key requirements:
1. Identify ALL relevant objects/entities/locations mentioned
2. Track their state changes at specific turns with EXACT details
3. Include precise values, locations, and concrete actions
4. Record exact error messages or feedback when relevant
5. List events chronologically for each object

After your analysis, output your state memory after the marker:

**STATE_MEMORY**
[Your state memory content here]
"""


CAUSAL_PROMPT_TEMPLATE = """You are analyzing a trajectory to extract causal relationships between events and state changes.

This project is CausalMem, not a plain causal-graph memory system. Treat every causal relationship as an evidence-backed hypothesis that will be verified later. Do not treat temporal proximity alone as causality.

CausalMem-specific requirements:
1. Prefer precise action -> state-change relationships over vague high-level summaries.
2. Include only relationships with concrete support in the trajectory.
3. Use the smallest useful set of edges; avoid adding generic adjacent-turn edges unless they explain a real state change.
4. The `cause` and `effect` fields must include enough textual detail to audit the edge.
5. `cause_turn` and `effect_turn` must be exact turn numbers from the trajectory.
6. If an action and resulting observation occur in the same turn, use the same turn number for both fields.
7. If the evidence is weak or merely correlated, omit the edge instead of guessing.
8. State memory should preserve objective state, unresolved uncertainty, and overrides/corrections over time.
9. Put concrete state changes in **STATE_DELTAS** so they can become typed state_delta nodes.

Task: {task}

Trajectory:
{trajectory_text}

{previous_state_text}

Your task is to identify and extract causal relationships from the trajectory.
For each causal relationship, identify:
1. The CAUSE: an action or event that triggers a change
2. The EFFECT: the resulting state change or consequence
3. The TURN(S): when this causal relationship occurs

Output your response after the markers below.

**CAUSAL_GRAPH**
[
  {{
    "cause": "description of triggering action/event",
    "effect": "description of resulting state change",
    "cause_turn": ,
    "effect_turn": ,
    "entities": ["entity1", "entity2"]
  }},
  ...
]

**STATE_DELTAS**
[
  {{
    "turn": ,
    "event_turn": ,
    "entity": "entity or object that changed",
    "change_type": "moved|opened|closed|unlocked|updated|created|removed|learned|failed|other",
    "before": "known prior state, or empty string if unknown",
    "after": "known resulting state",
    "delta": "concise description of the state change",
    "evidence": "short exact quote or close paraphrase from the trajectory",
    "source_turns": []
  }},
  ...
]

**STATE_MEMORY**
[Your state memory content here]
"""
