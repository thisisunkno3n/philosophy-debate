import os

import pytest

from debate_rsi.common import REPO_ROOT
from debate_rsi.config import Config, load_config
from debate_rsi.resume import restore_from_inputs


@pytest.mark.parametrize("name", ["kaggle.json", "kaggle_quick.json", "smoke.json"])
def test_configs_load(name):
    cfg = load_config(os.path.join(REPO_ROOT, "configs", name))
    assert cfg.api_judge_enabled is False
    assert cfg.heldout_judge_model.split("/")[0] != cfg.train_judge_model.split("/")[0]  # different model families


def test_overrides_and_unknown_keys():
    cfg = load_config(None, ["branches=6", 'run_name="x"', "judge_both_orders_train=true"])
    assert cfg.branches == 6 and cfg.run_name == "x" and cfg.judge_both_orders_train is True
    with pytest.raises(ValueError):
        load_config(None, ["not_a_key=1"])


def test_paths():
    cfg = Config(run_name="r", out_root="/o")
    assert cfg.adapters_upto(2) == ["/o/r/adapters/round_1", "/o/r/adapters/round_2"] and cfg.adapters_upto(0) == []


def test_restore_copies_missing_files_only(tmp_path):
    src = tmp_path / "in" / "user" / "prev" / "runs" / "rr"
    (src / "adapters" / "round_1").mkdir(parents=True)
    (src / "adapters" / "round_1" / "a.bin").write_text("x")
    (src / "rounds" / "round_1").mkdir(parents=True)
    (src / "rounds" / "round_1" / ".done_train").write_text("")
    cfg = Config(run_name="rr", out_root=str(tmp_path / "out"))
    assert restore_from_inputs(cfg, str(tmp_path / "in")) == 2
    assert os.path.exists(cfg.adapter_dir(1) + "/a.bin") and os.path.exists(cfg.round_dir(1) + "/.done_train")
    assert restore_from_inputs(cfg, str(tmp_path / "in")) == 0
