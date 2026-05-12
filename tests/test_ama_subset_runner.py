from causalmem.amabench import format_trajectory, iter_questions
from scripts.run_ama_subset import (
    _benchmark_category,
    _best_modes,
    _finalize_summary,
    _new_summary,
    _reference_metrics,
    _update_summary,
)


def test_format_trajectory_handles_real_amabench_turns():
    text = format_trajectory(
        [
            {"turn_idx": 0, "action": "left", "observation": "Saw a wall."},
            {"turn_idx": 1, "action": "right", "observation": "Returned."},
        ]
    )

    assert "Turn 0" in text
    assert "Action: left" in text
    assert "Observation: Returned." in text


def test_iter_questions_flattens_qa_pairs_with_filter():
    episode = {
        "qa_pairs": [
            {"question": "q1", "answer": "a1", "type": "A"},
            {"question": "q2", "answer": "a2", "type": "B"},
        ]
    }

    questions = list(iter_questions(episode, questions_per_episode=None, question_type="B"))

    assert len(questions) == 1
    assert questions[0]["question"] == "q2"


def test_reference_metrics_reward_answer_token_coverage():
    metrics = _reference_metrics(
        "The protected shutdown happened after coolant pump P-17 cavitated.",
        "coolant pump P-17 cavitated",
    )

    assert metrics["exact_contains"]
    assert metrics["recall"] == 1.0
    assert 0 < metrics["precision"] < 1.0


def test_best_modes_allows_ties_for_retrieval_diagnostics():
    winners = _best_modes(
        {
            "lexical": {"recall": 0.25},
            "unverified_graph": {"recall": 0.5},
            "verified_graph": {"recall": 0.5},
        },
        "recall",
    )

    assert winners == ["unverified_graph", "verified_graph"]


def test_benchmark_category_normalizes_leaderboard_domains():
    assert _benchmark_category("TEXT2SQL", "spider2") == "TEXT2SQL"
    assert _benchmark_category("Game", "babaisai") == "GAME"
    assert _benchmark_category("", "gaia_level3") == "OPENWORLD_QA"
    assert _benchmark_category("", "webarena") == "WEB"


def test_summary_reports_leaderboard_style_category_scores():
    summary = _new_summary()
    _update_summary(
        summary,
        {
            "benchmark_category": "GAME",
            "verification_changed_retrieval": True,
            "context_reference_metrics": {
                "lexical": {"recall": 0.1, "f1": 0.1},
                "unverified_graph": {"recall": 0.2, "f1": 0.2},
                "verified_graph": {"recall": 0.4, "f1": 0.4},
            },
            "context_recall_winners": ["verified_graph"],
            "context_f1_winners": ["verified_graph"],
        },
    )

    finalized = _finalize_summary(summary)

    assert finalized["benchmark_categories"]["GAME"]["examples"] == 1
    assert finalized["leaderboard_context_f1"]["verified_graph"]["GAME_score"] == 0.4
    assert finalized["leaderboard_context_f1"]["lexical"]["TEXT2SQL_score"] == 0.0
    assert finalized["leaderboard_answer_f1"]["verified_graph"]["GAME_score"] == 0.0
