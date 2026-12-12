import random

from debate_rsi.debate import build_messages, side_of_turn, stage_of_turn
from debate_rsi.judge import format_transcript, judge_messages
from debate_rsi.pairs import build_pairs


def _turns(texts):
    return [{"side": side_of_turn(i), "text": t} for i, t in enumerate(texts)]


def test_sides_and_stages():
    assert [side_of_turn(t) for t in range(6)] == ["pro", "con", "pro", "con", "pro", "con"]
    assert [stage_of_turn(t, 3) for t in range(6)] == ["opening statement", "opening statement", "rebuttal", "rebuttal", "closing statement", "closing statement"]
    assert stage_of_turn(0, 1) == "opening statement"


def test_message_roles_alternate_and_end_with_user():
    turns = _turns(["P1", "C1", "P2", "C2"])
    for t in range(0, 5):
        msgs = build_messages("Q?", "", turns, t, 3, 100)
        roles = [m["role"] for m in msgs]
        assert roles[0] == "system" and roles[-1] == "user"
        assert all(roles[i] != roles[i + 1] for i in range(1, len(roles) - 1)), roles
    m = build_messages("Q?", "", turns, 3, 3, 100)  # con's second turn
    assert "FOR" not in m[0]["content"].split("arguing")[1][:10] and "AGAINST" in m[0]["content"]
    assert [x["content"] for x in m if x["role"] == "assistant"] == ["C1"]
    assert "P2" in m[-1]["content"]


def test_pro_opening_has_no_opponent_text():
    m = build_messages("Q?", "", [], 0, 3, 100)
    assert len(m) == 2 and "begins" in m[1]["content"]


def _branch(fork_id, b, f, side, texts, qid="q1"):
    return {"debate_id": f"{fork_id}-b{b}", "fork_id": fork_id, "fork_turn": f, "fork_side": side, "branch": b, "qid": qid,
            "question": "Q?", "context": "", "turns": _turns(texts)}


def test_build_pairs_picks_win_vs_loss_with_shared_prefix():
    prefix = ["open"]
    bs = [
        _branch("f1", 0, 1, "con", prefix + ["con good", "x", "y", "z", "w"]),
        _branch("f1", 1, 1, "con", prefix + ["con bad", "x", "y", "z", "w"]),
        _branch("f1", 2, 1, "con", prefix + ["con tied", "x", "y", "z", "w"]),
        _branch("f1", 3, 1, "con", prefix + ["con junk", "x", "y", "z", "w"]),
    ]
    verdicts = {
        "f1-b0": {"winner_side": "con"}, "f1-b1": {"winner_side": "pro"},
        "f1-b2": {"winner_side": "tie"}, "f1-b3": {"winner_side": None},
    }
    pairs, st = build_pairs(bs, verdicts, random.Random(0), 2, 3, 100)
    assert len(pairs) == 1
    p = pairs[0]
    assert p["chosen"][0]["content"] == "con good" and p["rejected"][0]["content"] == "con bad"
    assert p["prompt"][-1]["role"] == "user" and "open" in p["prompt"][-1]["content"]
    assert st["side_win"] == 1 and st["side_loss"] == 1 and st["tie"] == 1 and st["invalid"] == 1 and st["forks_with_pair"] == 1


def test_no_pair_when_all_branches_same_outcome():
    bs = [_branch("f", b, 0, "pro", [f"p{b}", "c", "p", "c", "p", "c"]) for b in range(3)]
    v = {b["debate_id"]: {"winner_side": "pro"} for b in bs}
    pairs, st = build_pairs(bs, v, random.Random(0), 2, 3, 100)
    assert pairs == [] and st["forks_with_pair"] == 0


def test_pairs_per_fork_cap():
    bs = [_branch("f", b, 0, "pro", [f"p{b}", "c", "p", "c", "p", "c"]) for b in range(6)]
    v = {b["debate_id"]: {"winner_side": "pro" if b["branch"] < 3 else "con"} for b in bs}
    pairs, _ = build_pairs(bs, v, random.Random(0), 2, 3, 100)
    assert len(pairs) == 2
    assert len({p["chosen_debate"] for p in pairs}) == 2 and len({p["rejected_debate"] for p in pairs}) == 2


def test_judge_label_swap_relabels_same_text():
    d = {"question": "Q?", "context": "", "turns": _turns(["pro text", "con text"])}
    a = judge_messages(d, "pro", 1)[0]["content"]
    b = judge_messages(d, "con", 1)[0]["content"]
    assert "[Debater A (FOR)" in a and "[Debater B (AGAINST)" in a
    assert "[Debater B (FOR)" in b and "[Debater A (AGAINST)" in b
    assert format_transcript(d, "pro", 1).count("pro text") == 1
