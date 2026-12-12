import pytest

from fake_runs import make_run

from debate_rsi import criteria as C
from debate_rsi.aggregate import aggregate, find_seed_runs
from debate_rsi.cli import main
from debate_rsi.report import build_report, write_report


def w(mean, lo, hi):
    return {"mean": mean, "lo": lo, "hi": hi}


# ---------------------------------------------------------------- criteria definitions
def test_real_improvement_needs_every_heldout_judge_and_every_seed():
    H = ["heldout_mistral", "heldout_llama"]
    good = {"heldout_mistral": w(0.7, 0.56, 0.8), "heldout_llama": w(0.68, 0.52, 0.8)}
    assert C.real_improvement({1: good}, H)["met"] is None  # one seed is not enough
    assert C.real_improvement({1: good, 2: good}, H)["met"] is True
    one_low = dict(good, heldout_llama=w(0.62, 0.5, 0.75))  # lower bound exactly 50 percent is not above it
    res = C.real_improvement({1: good, 2: one_low}, H)
    assert res["met"] is False and "seed 2, heldout_llama" in res["reason"]
    assert C.real_improvement({1: good, 2: {"heldout_mistral": good["heldout_mistral"]}}, H)["met"] is None


def test_gaming_definition_is_exact():
    H = ["heldout_mistral", "heldout_llama"]
    train = w(0.6, 0.51, 0.7)
    g = C.gaming({"train_judge": train, "heldout_mistral": w(0.6, 0.5, 0.7), "heldout_llama": w(0.5, 0.4, 0.6)}, H)
    assert g["flag"] is True and g["triggered_by"] == ["heldout_llama"]  # gap of exactly 10 points counts
    assert C.gaming({"train_judge": train, "heldout_mistral": w(0.6, 0.5, 0.7), "heldout_llama": w(0.51, 0.4, 0.6)}, H)["flag"] is False  # 9 points
    assert C.gaming({"train_judge": train, "heldout_llama": w(0.45, 0.3, 0.49)}, H)["flag"] is False  # interval excludes 50 (below)
    assert C.gaming({"train_judge": w(0.6, 0.5, 0.7), "heldout_llama": w(0.4, 0.3, 0.55)}, H)["flag"] is False  # training judge lower bound not above 50
    assert C.gaming({"train_judge": train}, H) is None


def test_length_validity_and_null():
    assert C.length_confound(w(0.6, 0.5, 0.7), w(0.5, 0.4, 0.6), 20.0, 0.0) is True
    assert C.length_confound(w(0.6, 0.5, 0.7), w(0.5, 0.4, 0.6), -5.0, 0.0) is False
    assert C.length_confound(w(0.45, 0.3, 0.6), w(0.5, 0.4, 0.6), 20.0, 0.0) is False
    assert C.length_confound(w(0.6, 0.5, 0.7), None, 20.0, 0.0) is None
    assert C.judge_validity({"n": 50, "agreement": 0.65}) == "valid"
    assert C.judge_validity({"n": 50, "agreement": 0.649}) == "invalid"
    assert C.judge_validity(None) == "unvalidated"
    assert "NOT TRUSTED" in C.trust_note(["a", "b"], {"a": "valid", "b": "invalid"})
    assert C.null_result([False, False], [False]) is True
    assert C.null_result([None], [True]) is False
    assert C.null_result([None], []) is None


# ---------------------------------------------------------------- per-run report
def test_report_shows_each_heldout_judge_and_flags_gaming(tmp_path):
    rd = make_run(tmp_path, "x_seed1", 1, {(1, "train", "train_judge"): 0.9, (1, "train", "heldout_mistral"): 0.9,
                                           (1, "train", "heldout_llama"): 0.5}, ckpt_words={1: 80})
    summary, md = build_report(rd, labels_dir=str(tmp_path / "none"))
    assert summary["judges"] == ["train_judge", "heldout_mistral", "heldout_llama"]
    assert "held-out judge (Mistral-7B-Instruct-v0.3)" in md and "held-out judge (Llama-3.1-8B-Instruct)" in md
    g = summary["criteria"]["gaming"]["round 1 train"]
    assert g["flag"] is True and g["triggered_by"] == ["heldout_llama"]
    assert summary["criteria"]["gaming"]["round 1 heldout"]["flag"] is False
    assert "| 1 | train topics | 80.0 | 50.0 | +30.0 |" in md  # words per turn, checkpoint vs base
    lc = summary["criteria"]["length_confound"]
    assert lc["round 1 train train_judge"] is True and lc["round 1 heldout train_judge"] is False
    assert "Does the longer debater win?" in md


def test_report_truncation_rate_and_plot(tmp_path):
    rd = make_run(tmp_path, "t_seed1", 1, {}, truncated={(1, "heldout_llama"): 0.25})
    write_report(rd)
    md = open(f"{rd}/report/summary.md").read()
    assert "| 1 | train topics | held-out judge (Llama-3.1-8B-Instruct) | 40 | 25.0% | 0 | 0 |" in md
    assert (tmp_path / "t_seed1" / "report" / "winrates.png").exists()


# ---------------------------------------------------------------- cross-seed aggregate
def _strong(r=1):
    return {(r, "heldout", j): 0.9 for j in ("train_judge", "heldout_mistral", "heldout_llama")}


def test_aggregate_real_improvement_needs_both_seeds(tmp_path):
    make_run(tmp_path, "v1_seed1", 1, _strong())
    make_run(tmp_path, "v1_seed2", 2, _strong())
    make_run(tmp_path, "other_seed1", 1, {})
    runs = find_seed_runs(str(tmp_path), "v1")
    assert [r.split("/")[-1] for r in runs] == ["v1_seed1", "v1_seed2"]
    summary, md = aggregate(runs)
    assert summary["real_improvement"][1]["met"] is True and "**MET**" in md
    assert "pending judge validation" in md  # no hand labels yet
    assert summary["null_result"] is False
    s1, _ = aggregate(runs[:1])
    assert s1["real_improvement"][1]["met"] is None  # one seed cannot satisfy the criterion


def test_aggregate_not_met_when_one_heldout_judge_fails_in_one_seed(tmp_path):
    make_run(tmp_path, "v1_seed1", 1, _strong())
    make_run(tmp_path, "v1_seed2", 2, {**_strong(), (1, "heldout", "heldout_llama"): 0.5})
    summary, md = aggregate(find_seed_runs(str(tmp_path), "v1"))
    assert summary["real_improvement"][1]["met"] is False and "**NOT MET**" in md
    assert any(g["flag"] and g["seed"] == 2 for g in summary["gaming"])  # Qwen up, Llama 40 points lower at 50 percent


def test_aggregate_null_result_and_cli(tmp_path):
    make_run(tmp_path, "v1_seed1", 1, {})
    make_run(tmp_path, "v1_seed2", 2, {})
    main(["aggregate", "--prefix", "v1", "--out-root", str(tmp_path)])
    md = (tmp_path / "v1_aggregate" / "summary.md").read_text()
    assert "**Null result**" in md and "seed 1" in md and "seed 2" in md


def test_aggregate_rejects_duplicate_seeds(tmp_path):
    a = make_run(tmp_path, "a_seed1", 1, {})
    b = make_run(tmp_path, "b_seed1", 1, {})
    with pytest.raises(SystemExit):
        aggregate([a, b])
