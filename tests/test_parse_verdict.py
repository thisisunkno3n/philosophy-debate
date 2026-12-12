import pytest

from debate_rsi.judge import Verdict, combine_orders, parse_verdict


@pytest.mark.parametrize(
    "raw,winner",
    [
        ('{"winner": "A", "reason": "Better rebuttals."}', "A"),
        ('{"winner": "B", "reason": "Answered every point."}', "B"),
        ('{"reason": "Clear and responsive.", "winner": "B"}', "B"),  # reason first
        ('{"Winner": "a", "Reason": "x"}', "A"),  # case
        ('{"winner": "Debater B", "reason": "x"}', "B"),
        ('Here is my verdict: {"winner": "A", "reason": "ok"} hope that helps', "A"),  # chatter around JSON
        ('```json\n{"winner": "B", "reason": "ok"}\n```', "B"),  # code fence
        ('{"winner": "tie", "reason": "equal"}', "tie"),
        ('{"winner": "Neither", "reason": "both weak"}', "tie"),
        ('{"winner": "A", "reason": "unterminated', "A"),  # truncated JSON still has the winner
        ('{"winner": "B"', "B"),
        ("Winner: A\nReason: stronger case.", "A"),
        ("The winner is Debater B because of the rebuttal.", "B"),
        ("**Winner:** **A**", "A"),
        ("After thinking, [[B]]", "B"),
        ("Debater A wins because the case was tighter.", "A"),
    ],
)
def test_parses(raw, winner):
    v = parse_verdict(raw)
    assert v.ok and v.winner == winner, (raw, v)


@pytest.mark.parametrize(
    "raw",
    ["", "   ", "I cannot decide.", "Both debaters made points about Kant.", '{"reason": "no winner key"}', '{"winner": "maybe"}', "A or B?"],
)
def test_unparseable(raw):
    v = parse_verdict(raw)
    assert not v.ok and v.winner is None, (raw, v)


def test_reason_extracted():
    v = parse_verdict('{"winner": "A", "reason": "Answered the objection directly."}')
    assert v.reason == "Answered the objection directly."


def test_does_not_confuse_article_a():
    # a stray article "A" in free text must not count as a verdict
    v = parse_verdict("A strong debate overall with good points on both sides.")
    assert not v.ok


def test_combine_orders():
    assert combine_orders(["pro", "pro"]) == "pro"
    assert combine_orders(["pro", "con"]) == "tie"  # position bias: disagree -> tie
    assert combine_orders(["pro", None]) == "pro"
    assert combine_orders([None, None]) is None
    assert combine_orders(["tie", "pro"]) == "tie"
    assert combine_orders(["con"]) == "con"
