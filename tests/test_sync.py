import os
import subprocess

import pytest

from debate_rsi import sync
from debate_rsi.config import Config
from debate_rsi.sync import (push_run_outputs, restore_adapters, restore_from_branch, select_files, sync_after_stage,
                             upload_adapters)

TOKEN = "fake-test-token-not-a-secret-1234567890"


@pytest.fixture
def workdir(tmp_path, monkeypatch):
    monkeypatch.setattr(sync, "_workdir", lambda cfg: str(tmp_path / "sync_work" / cfg.run_name))


def _run_dir(cfg):
    rd = cfg.run_dir
    files = {
        "run_config.json": "{}",
        "timings.jsonl": "{}\n",
        "rounds/round_1/selfplay.jsonl": "{}\n",
        "rounds/round_1/.done_selfplay": "t",
        "rounds/round_1/dpo_tmp/trainer_state.json": "{}",
        "eval/round_1/verdicts_train_judge_train.jsonl": "{}\n",
        "report/summary.md": "# r\n",
        "report/winrates.png": "png",
        "adapters/round_1/adapter_config.json": "{}",
        "adapters/round_1/adapter_model.safetensors": "weights",
        "rounds/round_1/big.jsonl": "x" * 3000,
        "rounds/round_1/partial.jsonl.tmp": "x",
    }
    for rel, txt in files.items():
        p = os.path.join(rd, rel)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        open(p, "w").write(txt)
    return rd


def _bare(tmp_path):
    b = tmp_path / "remote.git"
    subprocess.run(["git", "init", "-q", "--bare", "-b", "main", str(b)], check=True)
    return str(b)


def _tree(bare, ref):
    return subprocess.run(["git", "--git-dir", bare, "ls-tree", "-r", "--name-only", ref], capture_output=True, text=True).stdout.split()


# ---------------------------------------------------------------- off by default
def test_sync_is_off_by_default(tmp_path, monkeypatch):
    def boom(*a, **k):
        raise AssertionError("sync must not run any command when off")

    monkeypatch.setattr(sync.subprocess, "run", boom)
    cfg = Config(run_name="r", out_root=str(tmp_path))
    assert cfg.sync_github is False and cfg.sync_hf_adapters is False and cfg.sync_branch == "runs"
    assert sync_after_stage(cfg, "x") == {"github": None, "hf": None}
    assert sync.restore_all(cfg) == 0


# ---------------------------------------------------------------- failure tolerance
def test_sync_failures_never_raise_and_never_print_the_token(tmp_path, monkeypatch, capsys, workdir):
    monkeypatch.setenv("GITHUB_TOKEN", TOKEN)
    cfg = Config(run_name="r", out_root=str(tmp_path), sync_github=True, sync_repo=str(tmp_path / "missing.git"),
                 sync_hf_adapters=True, sync_hf_repo="someone/adapters")
    _run_dir(cfg)
    monkeypatch.delenv("HF_TOKEN", raising=False)
    assert sync_after_stage(cfg, "x") == {"github": False, "hf": False}

    def leaky(args, **k):
        return subprocess.CompletedProcess(args, 128, "", f"fatal: auth failed for https://x-access-token:{TOKEN}@github.com/o/r.git")

    monkeypatch.setattr(sync.subprocess, "run", leaky)
    assert sync_after_stage(Config(**{**cfg.to_dict(), "sync_repo": "owner/repo"}), "x")["github"] is False
    out = capsys.readouterr().out
    assert "push failed, continuing" in out and TOKEN not in out and "***" in out

    def explode(*a, **k):
        raise OSError("disk full")

    monkeypatch.setattr(sync, "push_run_outputs", explode)
    assert sync_after_stage(cfg, "x")["github"] is False


def test_https_without_token_is_skipped(tmp_path, monkeypatch, workdir):
    monkeypatch.delenv("GITHUB_TOKEN", raising=False)
    cfg = Config(run_name="r", out_root=str(tmp_path), sync_github=True, sync_repo="owner/repo")
    with pytest.raises(sync.SyncError, match="GITHUB_TOKEN"):
        push_run_outputs(cfg, "x")
    assert sync_after_stage(cfg, "x")["github"] is False


# ---------------------------------------------------------------- real git push to a local bare repo
def test_push_to_runs_branch_and_restore(tmp_path, monkeypatch, workdir):
    monkeypatch.setenv("GITHUB_TOKEN", TOKEN)
    bare = _bare(tmp_path)
    cfg = Config(run_name="v1_seed1", out_root=str(tmp_path / "out"), sync_github=True, sync_repo=bare, sync_max_file_mb=0.002)
    _run_dir(cfg)
    keep, big = select_files(cfg.run_dir, cfg.sync_max_file_mb)
    assert big == ["rounds/round_1/big.jsonl"] and not any("adapters" in k or "dpo_tmp" in k or k.endswith(".tmp") for k in keep)
    assert sync_after_stage(cfg, "round 1: selfplay")["github"].startswith("pushed")
    files = _tree(bare, "runs")
    assert "runs/v1_seed1/rounds/round_1/.done_selfplay" in files and "runs/v1_seed1/report/winrates.png" in files
    assert "README.md" in files and not any("adapters" in f or "dpo_tmp" in f or "big.jsonl" in f for f in files)
    assert _tree(bare, "main") == []  # main is never touched
    assert push_run_outputs(cfg, "again") == "nothing new to push"

    other = Config(**{**cfg.to_dict(), "run_name": "v1_seed2"})
    _run_dir(other)
    push_run_outputs(other, "seed 2")
    open(os.path.join(cfg.run_dir, "eval", "round_1", ".done_eval_debates"), "w").write("t")
    push_run_outputs(cfg, "seed 1 again")  # starts from a fresh fetch, so seed 2's files survive
    files = _tree(bare, "runs")
    assert "runs/v1_seed2/timings.jsonl" in files and "runs/v1_seed1/eval/round_1/.done_eval_debates" in files

    for root, _, fns in os.walk(tmp_path):
        for fn in fns:
            p = os.path.join(root, fn)
            if os.path.isfile(p) and not os.path.islink(p):
                assert TOKEN.encode() not in open(p, "rb").read(), p

    fresh = Config(**{**cfg.to_dict(), "out_root": str(tmp_path / "second_account")})
    n = restore_from_branch(fresh)
    assert n > 0 and os.path.exists(os.path.join(fresh.round_dir(1), ".done_selfplay"))
    assert not os.path.exists(fresh.adapter_dir(1))
    assert restore_from_branch(fresh) == 0  # never overwrites


# ---------------------------------------------------------------- Hugging Face adapters (fake API)
class FakeApi:
    def __init__(self):
        self.calls = []

    def create_repo(self, repo_id, **k):
        self.calls.append(("create", repo_id, k.get("private")))

    def upload_folder(self, **k):
        self.calls.append(("upload", k["path_in_repo"], sorted(os.listdir(k["folder_path"]))))


def test_adapter_upload_once_and_restore(tmp_path):
    cfg = Config(run_name="v1_seed1", out_root=str(tmp_path), sync_hf_adapters=True, sync_hf_repo="me/adapters")
    _run_dir(cfg)
    os.makedirs(cfg.adapter_dir(2))  # incomplete adapter: not uploaded
    api = FakeApi()
    assert upload_adapters(cfg, api) == ["round_1"]
    assert ("create", "me/adapters", True) in api.calls
    assert ("upload", "v1_seed1/adapters/round_1", ["adapter_config.json", "adapter_model.safetensors"]) in api.calls
    assert upload_adapters(cfg, api) == []

    def download(repo_id, local_dir, allow_patterns, **k):
        assert repo_id == "me/adapters" and any("v1_seed1/adapters" in p for p in allow_patterns)
        d = os.path.join(local_dir, "v1_seed1", "adapters", "round_1")
        os.makedirs(d)
        for fn in ("adapter_config.json", "adapter_model.safetensors"):
            open(os.path.join(d, fn), "w").write("x")

    fresh = Config(**{**cfg.to_dict(), "out_root": str(tmp_path / "other")})
    assert restore_adapters(fresh, download) == 2
    assert fresh.missing_adapters(1) == []
