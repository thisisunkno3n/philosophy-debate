import csv
import json
from collections import Counter

import pytest

from fake_runs import make_run

from debate_rsi.cli import main
from debate_rsi.labeling import (bootstrap_mean, compute_agreement, human_side, labeler_html, read_labels,
                                 sample_for_labeling, write_labeling_files)


def _runs(tmp_path):
    a = make_run(tmp_path, "v1_seed1", 1, {}, rounds=(0, 1, 2), n_q=10)
    b = make_run(tmp_path, "v1_seed2", 2, {}, rounds=(0, 1, 2), n_q=10)
    return [a, b]


def test_sampler_is_stratified_deterministic_and_blind(tmp_path):
    runs = _runs(tmp_path)
    picked = sample_for_labeling(runs, n=50, seed=0)
    assert len(picked) == 50
    strata = Counter((e["round"], e["set"]) for e in picked)
    assert len(strata) == 6 and max(strata.values()) - min(strata.values()) <= 1
    again = sample_for_labeling(runs, n=50, seed=0)
    assert [(e["debate"]["debate_id"], e["label_a_side"]) for e in picked] == [(e["debate"]["debate_id"], e["label_a_side"]) for e in again]
    assert {e["label_a_side"] for e in picked} == {"pro", "con"}
    assert len({(e["run"], e["debate"]["debate_id"]) for e in picked}) == 50
    out = tmp_path / "human_labels"
    write_labeling_files(str(out), picked)
    items = (out / "items.jsonl").read_text()
    for leak in ("ckpt", "base", "debate_id", "v1_seed", '"round"', "label_a_side"):
        assert leak not in items
    assert set(json.loads(items.splitlines()[0])) == {"item_id", "question", "context", "a_side", "b_side", "turns"}
    key = json.loads((out / "answer_key.json").read_text())
    assert len(key) == 50 and {"run", "round", "set", "debate_id", "label_a_side"} <= set(next(iter(key.values())))
    assert (out / "labeler.html").exists() and (out / "items.txt").exists()
    assert list(csv.reader(open(out / "labels.csv")))[0] == ["item_id", "label", "notes"]


def test_labels_are_not_overwritten(tmp_path):
    runs = _runs(tmp_path)
    out = tmp_path / "human_labels"
    write_labeling_files(str(out), sample_for_labeling(runs, n=4))
    rows = list(csv.reader(open(out / "labels.csv")))
    rows[1][1] = "A"
    csv.writer(open(out / "labels.csv", "w", newline="")).writerows(rows)
    with pytest.raises(SystemExit):
        write_labeling_files(str(out), sample_for_labeling(runs, n=4))


def test_read_labels_and_mapping(tmp_path):
    p = tmp_path / "l.csv"
    p.write_text("item_id,label,notes\nitem001, a ,\nitem002,B,\nitem003,Tie,\nitem004,,\nitem005,maybe,\n")
    assert read_labels(str(p)) == {"item001": "A", "item002": "B", "item003": "tie", "item004": None, "item005": None}
    assert human_side("A", "con") == "con" and human_side("B", "con") == "pro" and human_side("tie", "pro") == "tie"


def test_agreement_with_bootstrap_interval_and_report(tmp_path):
    runs = _runs(tmp_path)
    out = tmp_path / "human_labels"
    picked = sample_for_labeling(runs, n=20, seed=3)
    write_labeling_files(str(out), picked)
    # Fake runs at 50 percent: the checkpoint wins on questions 0-4 and loses on 5-9, for every judge.
    rows = [["item_id", "label", "notes"]]
    for k, e in enumerate(picked):
        d = e["debate"]
        q = int(d["qid"].split("q")[-1])
        winner = d["ckpt_side"] if q < 5 else ("con" if d["ckpt_side"] == "pro" else "pro")
        if k < 16:  # agree on 16 of 20
            lab = "A" if winner == e["label_a_side"] else "B"
        else:
            lab = "B" if winner == e["label_a_side"] else "A"
        rows.append([e["item_id"], lab, ""])
    csv.writer(open(out / "labels.csv", "w", newline="")).writerows(rows)
    res = compute_agreement(str(out))
    assert set(res["judges"]) == {"train_judge", "heldout_mistral", "heldout_llama"}
    for v in res["judges"].values():
        assert v["n"] == 20 and v["agreement"] == pytest.approx(0.8) and v["lo"] < 0.8 < v["hi"]
    main(["label-agreement", "--labels", str(out)])
    md = (tmp_path / "v1_seed1" / "report" / "summary.md").read_text()
    assert "80.0% [" in md and "| valid |" in md
    agg = (tmp_path / "v1_aggregate" / "summary.md").read_text()
    assert "80.0% [" in agg


def test_bootstrap_and_html_escaping():
    m, lo, hi = bootstrap_mean([1.0] * 13 + [0.0] * 7)
    assert m == pytest.approx(0.65) and lo < m < hi
    html = labeler_html([{"item_id": "item001", "question": "q", "context": "", "a_side": "FOR", "b_side": "AGAINST",
                          "turns": [{"label": "A", "side": "FOR", "stage": "opening statement", "text": "</script><b>x"}]}])
    assert html.count("</script>") == 1  # only the real closing tag
