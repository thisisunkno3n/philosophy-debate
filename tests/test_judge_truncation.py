from debate_rsi import judge
from debate_rsi.config import Config


def test_truncated_judge_replies_are_recorded(tmp_path, monkeypatch):
    replies = iter([
        {"text": '{"winner": "A", "reason": "Better rebut', "truncated": True},  # cut off, winner still parses
        {"text": '{"reas', "truncated": True},  # cut off before the winner: unparsed
        {"text": '{"winner": "B", "reason": "ok"}', "truncated": False},
    ])
    monkeypatch.setattr(judge, "generate_chat", lambda m, t, msgs, *a, **k: [next(replies) for _ in msgs])
    cfg = Config(judge_batch_size=1)
    debates = [{"debate_id": f"d{i}", "question": "q", "context": "", "turns": [{"side": "pro", "text": "x"}, {"side": "con", "text": "y"}]} for i in range(3)]
    out = judge.judge_debates(cfg, None, None, debates, False, str(tmp_path / "v.jsonl"), "heldout_llama")
    orders = [r["orders"][0] for r in out]
    assert [o["truncated"] for o in orders] == [True, True, False]
    assert orders[0]["parse_ok"] and not orders[1]["parse_ok"] and out[1]["winner_side"] is None
