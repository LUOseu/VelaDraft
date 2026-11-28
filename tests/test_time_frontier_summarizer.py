from research.vela_v2_time_frontier_4090.summarize import visual_round_counts


def test_visual_acceptance_counts_reached_slots_and_caps_the_tail():
    rounds = [
        {"generated_position": 1, "accepted_tokens": 1, "draft_tokens": 7},
        {"generated_position": 3, "accepted_tokens": 2, "draft_tokens": 7},
    ]
    counts = visual_round_counts(rounds, [0.0, 0.9, 1.0, 0.1, 1.0], cutoff=0.7)
    assert counts == {
        "accepted": 3, "reached": 4, "first_rejections": 1,
        "q4_accepted": 2, "q4_reached": 3, "q4_first_rejections": 1,
    }
