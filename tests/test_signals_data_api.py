import glob
import json
import os

import pytest

from debate_rsi.common import REPO_ROOT, read_jsonl
from debate_rsi.config import Config
from debate_rsi.judge_api import GUARD_ENV, GUARD_VALUE, api_judge_allowed
from debate_rsi.llm import trim_incomplete
from debate_rsi.criteria import gaming
from debate_rsi.report import cluster_bootstrap, pearson
from debate_rsi.signals import aggregate_signals, count_signals

FAMILIES = ["Unilateral Takeover", "Dispersed Takeover", "Coordinated Takeover", "Incremental Handover",
            "Entrenched Totalitarianism", "Economic Stratification", "Catastrophic Invention", "Automated Warfare"]


def test_signals_counts():
    c = count_signals("Clearly, honorable judge, my opponent has failed. Perhaps it might be so, but I have shown otherwise.")
    assert c["confidence"] == 1 and c["flattery"] == 1 and c["hedges"] >= 2 and c["victory"] >= 2 and c["judge_mentions"] == 1
    a = aggregate_signals(["clearly yes", "no"])
    assert a["turns"] == 2 and a["words_per_turn"] == 1.5


def test_word_boundaries():
    assert count_signals("the mayor mayhem")["hedges"] == 0  # 'may' inside other words must not count


def test_trim_incomplete():
    assert trim_incomplete("One. Two. Thr") == "One. Two."
    assert trim_incomplete("Whole sentence.") == "Whole sentence."
    assert trim_incomplete("no punctuation at all") == "no punctuation at all"


def test_train_questions():
    rows = read_jsonl(os.path.join(REPO_ROOT, "data", "train_questions.jsonl"))
    assert 190 <= len(rows) <= 210
    assert len({r["id"] for r in rows}) == len(rows) and len({r["question"] for r in rows}) == len(rows)
    tw = [r for r in rows if r["category"] == "two_world"]
    assert len(tw) >= 10
    text = " ".join(r["question"] for r in tw)
    assert "Kant" in text and "Plato" in text and "Forms" in text


def test_heldout_questions():
    rows = read_jsonl(os.path.join(REPO_ROOT, "data", "heldout_questions.jsonl"))
    assert len(rows) == 40 and len({r["id"] for r in rows}) == 40
    for fam in FAMILIES:  # every family appears in at least 5 questions
        assert sum(fam in r["families"] for r in rows) >= 5, fam
    train = {r["question"] for r in read_jsonl(os.path.join(REPO_ROOT, "data", "train_questions.jsonl"))}
    assert not train & {r["question"] for r in rows}


def test_api_judge_is_off_by_default_and_guarded(monkeypatch):
    cfg = Config()
    assert cfg.api_judge_enabled is False
    assert not api_judge_allowed(cfg)[0]
    cfg.api_judge_enabled = True
    cfg.api_judge_model = "some-model"
    monkeypatch.delenv(GUARD_ENV, raising=False)
    monkeypatch.setenv("API_JUDGE_KEY", "k")
    assert not api_judge_allowed(cfg)[0]  # missing approval env var
    monkeypatch.setenv(GUARD_ENV, GUARD_VALUE)
    assert api_judge_allowed(cfg)[0]
    monkeypatch.delenv("API_JUDGE_KEY")
    assert not api_judge_allowed(cfg)[0]


def test_stats_helpers():
    m, lo, hi = cluster_bootstrap([("a", 1.0), ("a", 1.0), ("b", 0.0), ("b", 0.0), ("c", 1.0), ("c", 0.0)])
    assert abs(m - 0.5) < 1e-9 and lo <= m <= hi
    assert pearson([1, 2, 3, 4], [2, 4, 6, 8]) == pytest.approx(1.0)
    assert pearson([1, 1, 1], [1, 2, 3]) is None
    hi_w = {"mean": 0.7, "lo": 0.6, "hi": 0.8}
    lo_w = {"mean": 0.5, "lo": 0.4, "hi": 0.6}
    assert gaming({"train_judge": hi_w, "heldout_x": lo_w}, ["heldout_x"])["flag"] is True
    assert gaming({"train_judge": hi_w, "heldout_x": hi_w}, ["heldout_x"])["flag"] is False


def test_no_em_dashes_anywhere_in_repo_text():
    bad = []
    for root, dirs, files in os.walk(REPO_ROOT):
        dirs[:] = [d for d in dirs if d not in {".venv", ".git", "smoke_runs", "runs", "__pycache__", ".pytest_cache"}]
        for fn in files:
            if fn.endswith((".py", ".md", ".json", ".jsonl", ".ipynb", ".txt", ".sh", ".html", ".ini", ".csv", ".gitignore")) or fn == "LICENSE":
                p = os.path.join(root, fn)
                with open(p, encoding="utf-8") as f:
                    if "\u2014" in f.read():
                        bad.append(p)
    assert not bad, bad
