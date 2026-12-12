import os
import subprocess

import pytest

from debate_rsi.common import REPO_ROOT
from debate_rsi.config import (Config, load_config, prefix_from_run_name, seed_from_run_name, seeded_run_name)
from debate_rsi.estimate import plan
from debate_rsi.orchestrator import check_adapters_for_round, judge_slots, run_round
from debate_rsi.preflight import adapter_problems, model_access_problems, preflight, sync_warnings


def _fake_adapter(cfg, k):
    d = cfg.adapter_dir(k)
    os.makedirs(d, exist_ok=True)
    open(os.path.join(d, "adapter_config.json"), "w").write("{}")
    open(os.path.join(d, "adapter_model.safetensors"), "w").write("x")


# ---------------------------------------------------------------- seeds
def test_seed_run_naming():
    assert seeded_run_name("debate_rsi_v1", 1) == "debate_rsi_v1_seed1"
    assert seed_from_run_name("debate_rsi_v1_seed12") == 12 and seed_from_run_name("debate_rsi_v1") is None
    assert prefix_from_run_name("debate_rsi_v1_seed2") == "debate_rsi_v1"
    assert Config(run_name="x_seed{seed}", seed=2).run_name == "x_seed2"
    cfg = load_config(os.path.join(REPO_ROOT, "configs", "kaggle_quick.json"), ["seed=2"])
    assert cfg.run_name == "debate_rsi_quick_seed2" and cfg.run_dir.endswith("debate_rsi_quick_seed2")
    assert load_config(None, ["seed=3", "run_name=debate_rsi_v1_seed3"]).run_name == "debate_rsi_v1_seed3"


def test_eval_and_train_questions_do_not_depend_on_seed():
    from debate_rsi.stages import eval_sets, load_questions

    a, b = Config(seed=1, n_train_questions=80), Config(seed=2, n_train_questions=80)
    assert [q["id"] for q in load_questions(a)[0]] == [q["id"] for q in load_questions(b)[0]]
    ea, eb = eval_sets(a), eval_sets(b)
    assert [q["id"] for q in ea["train"]] == [q["id"] for q in eb["train"]]
    assert [q["id"] for q in eval_sets(Config(seed=1, n_train_questions=80, data_seed=5))["train"]] != [q["id"] for q in ea["train"]]


def test_old_heldout_key_gives_clear_error():
    with pytest.raises(ValueError, match="heldout_judges"):
        load_config(None, ["heldout_judge_model=x"])
    with pytest.raises(ValueError):
        Config(heldout_judges={"Mistral": "m"})


def test_judge_keys_and_models():
    cfg = Config()
    assert cfg.local_judge_keys() == ["train_judge", "heldout_mistral", "heldout_llama"]
    assert cfg.judge_model("heldout_llama") == "meta-llama/Llama-3.1-8B-Instruct"
    with pytest.raises(ValueError):
        cfg.judge_model("heldout_nope")


# ---------------------------------------------------------------- fail fast on missing adapters
def test_round_refuses_to_start_without_earlier_adapters(tmp_path, monkeypatch):
    def no_subprocess(*a, **k):
        raise AssertionError("no stage may run")

    monkeypatch.setattr(subprocess, "run", no_subprocess)
    monkeypatch.setattr(subprocess, "Popen", no_subprocess)
    cfg = Config(run_name="r", out_root=str(tmp_path))
    with pytest.raises(SystemExit, match=r"rounds \[1\]"):
        run_round(cfg, 2, None, [])
    _fake_adapter(cfg, 1)
    check_adapters_for_round(cfg, 2)  # now fine
    with pytest.raises(SystemExit, match=r"rounds \[2\]"):
        check_adapters_for_round(cfg, 3)


def test_load_policy_fails_before_loading_a_model(tmp_path, monkeypatch):
    from debate_rsi import llm

    monkeypatch.setattr(llm, "load_causal_lm", lambda *a, **k: (_ for _ in ()).throw(AssertionError("loaded")))
    with pytest.raises(SystemExit, match="adapters"):
        llm.load_policy(Config(run_name="r", out_root=str(tmp_path)), 2)


def test_preflight_adapters(tmp_path):
    cfg = Config(run_name="r", out_root=str(tmp_path))
    assert adapter_problems(cfg, [0, 1, 2, 3]) == []
    assert "round 2 needs the adapters of rounds [1]" in adapter_problems(cfg, [2, 3])[0]
    assert "round 3 needs the adapters of rounds [2]" in adapter_problems(cfg, [1, 3])[0]
    _fake_adapter(cfg, 1)
    assert adapter_problems(cfg, [2, 3]) == []


class GatedRepoError(Exception):
    pass


class RepositoryNotFoundError(Exception):
    pass


def test_preflight_gated_model_messages(tmp_path, monkeypatch):
    def fetch(repo, token):
        if "llama" in repo:
            raise GatedRepoError("401")
        if "typo" in repo:
            raise RepositoryNotFoundError("404")

    p = model_access_problems(["meta-llama/Llama-3.1-8B-Instruct", "Qwen/Qwen2.5-7B-Instruct"], None, fetch)
    assert len(p) == 1 and "HF_TOKEN is missing" in p[0] and "https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct" in p[0]
    p = model_access_problems(["meta-llama/Llama-3.1-8B-Instruct"], "hf_x", fetch)
    assert "no access yet" in p[0] and "license" in p[0]
    assert "not found" in model_access_problems(["org/typo"], None, fetch)[0]
    monkeypatch.delenv("HF_TOKEN", raising=False)
    cfg = Config(run_name="r", out_root=str(tmp_path))
    assert len(preflight(cfg, [0, 1], fetch=fetch)) == 1
    assert sync_warnings(cfg) == []
    assert sync_warnings(Config(sync_github=True)) and sync_warnings(Config(sync_hf_adapters=True))


# ---------------------------------------------------------------- estimate and judge scheduling
def test_estimate_covers_three_judges_both_orders_two_seeds():
    cfg = load_config(os.path.join(REPO_ROOT, "configs", "kaggle_quick.json"))
    p = plan(cfg, rounds=[0, 1, 2, 3], seeds=2, gpus=2)
    assert p["eval_judges"] == 3 and p["both_orders_train"] and p["both_orders_eval"]
    assert p["total_gpu_hours"] == pytest.approx(2 * p["hours_per_seed"], abs=0.11)
    assert p["fits_weekly_quota"] == (p["total_gpu_hours"] <= 30)
    one_gpu = plan(cfg, rounds=[0, 1, 2, 3], seeds=2, gpus=1)
    assert one_gpu["total_gpu_hours"] > p["total_gpu_hours"]
    single_order = plan(Config(**{**cfg.to_dict(), "judge_both_orders_train": False}), rounds=[1], seeds=1)
    assert single_order["total_gpu_hours"] < plan(cfg, rounds=[1], seeds=1)["total_gpu_hours"]


def test_judge_slots():
    assert load_config(None, ["parallel_judges=true"]).parallel_judges == "true"  # JSON true arrives as a bool
    assert load_config(None, ["parallel_judges=false"]).parallel_judges == "false"
    assert judge_slots("auto", 0) == 1 and judge_slots("auto", 2) == 2 and judge_slots("false", 2) == 1 and judge_slots("true", 0) == 2
