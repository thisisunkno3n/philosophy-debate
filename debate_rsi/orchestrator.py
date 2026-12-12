"""Run the stages of one round, each in its own subprocess so GPU memory is released between stages."""
from __future__ import annotations

import os
import subprocess
import sys

from .common import log, write_json
from .stages import is_done, mark_done
from .sync import sync_after_stage

TRAIN_STAGES = ["selfplay", "judge", "pairs", "train"]


def _cmd(stage: str, r: int, config_path, overrides, extra=None):
    cmd = [sys.executable, "-m", "debate_rsi", "stage", stage, "--round", str(r)]
    if config_path:
        cmd += ["--config", config_path]
    for o in overrides or []:
        cmd += ["--set", o]
    return cmd + (extra or [])


def _env(extra=None):
    env = dict(os.environ)
    env.setdefault("TOKENIZERS_PARALLELISM", "false")
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    env.update(extra or {})
    return env


def _run(cmd, env_extra=None):
    log("RUN " + " ".join(cmd[2:]))
    rc = subprocess.run(cmd, env=_env(env_extra)).returncode
    if rc != 0:
        raise SystemExit(f"stage failed (exit {rc}): {' '.join(cmd[2:])}")


def eval_judges(cfg) -> list[str]:
    from .judge_api import api_judge_allowed

    judges = cfg.local_judge_keys()
    ok, why = api_judge_allowed(cfg)
    if ok:
        judges.append("api_judge")
    else:
        log(f"API judge not used: {why}")
    return judges


def judge_slots(parallel_judges: str, n_gpus: int) -> int:
    """How many local eval judges run at once (one per GPU)."""
    if parallel_judges == "true":
        return max(2, n_gpus)
    if parallel_judges == "auto" and n_gpus >= 2:
        return n_gpus
    return 1


def check_adapters_for_round(cfg, r: int) -> None:
    """Fail fast: round r trains on base + adapters 1..r-1, so they must all be on disk before anything runs."""
    if r < 1:
        return
    missing = cfg.missing_adapters(r - 1)
    if missing:
        raise SystemExit(
            f"round {r} needs the adapters of rounds {missing}, but they are not in {cfg.run_dir}/adapters. "
            "Run the earlier rounds first, or restore them (add the previous notebook version as input, "
            "or turn on sync so restore can fetch them). Nothing was run."
        )


def _clear(d: str, name: str, force: bool) -> None:
    p = os.path.join(d, f".done_{name}")
    if force and os.path.exists(p):
        os.remove(p)


def run_round(cfg, r: int, config_path, overrides, only=None, force=False) -> None:
    check_adapters_for_round(cfg, r)
    os.makedirs(cfg.run_dir, exist_ok=True)
    write_json(os.path.join(cfg.run_dir, "run_config.json"), cfg.to_dict())
    try:
        _run_round(cfg, r, config_path, overrides, only, force)
    except SystemExit:
        sync_after_stage(cfg, f"round {r}: stage failed, partial outputs")
        raise


def _run_round(cfg, r: int, config_path, overrides, only, force) -> None:
    rd, ed = cfg.round_dir(r), cfg.eval_dir(r)
    wanted = lambda s: (only is None) or (s in only)
    if r >= 1:
        for st in TRAIN_STAGES:
            if not wanted(st):
                continue
            _clear(rd, st, force)
            if is_done(rd, st):
                log(f"skip {st} round {r} (done)")
                continue
            _run(_cmd(st, r, config_path, overrides), {"CUDA_VISIBLE_DEVICES": "0"} if st == "train" and os.environ.get("CUDA_VISIBLE_DEVICES") is None else None)
            mark_done(rd, st)
            sync_after_stage(cfg, f"round {r}: {st}")
    if wanted("eval_debates"):
        _clear(ed, "eval_debates", force)
        if is_done(ed, "eval_debates"):
            log(f"skip eval_debates round {r} (done)")
        else:
            missing = cfg.missing_adapters(r)
            if missing:
                raise SystemExit(f"eval of round {r} needs adapters for rounds {missing}; the train stage is marked done but its adapter is gone. "
                                 f"Restore it or rerun with --force --stages train.")
            _run(_cmd("eval_debates", r, config_path, overrides))
            mark_done(ed, "eval_debates")
            sync_after_stage(cfg, f"round {r}: eval_debates")
    if wanted("eval_judge"):
        todo = []
        for j in eval_judges(cfg):
            _clear(ed, f"eval_judge_{j}", force)
            if is_done(ed, f"eval_judge_{j}"):
                log(f"skip eval_judge {j} round {r} (done)")
            else:
                todo.append(j)
        import torch

        n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
        slots = judge_slots(cfg.parallel_judges, n_gpus)
        local = [j for j in todo if j != "api_judge"]
        if slots >= 2 and len(local) >= 2:
            for w in range(0, len(local), slots):
                wave = local[w : w + slots]
                procs = []
                for gpu, j in enumerate(wave):
                    cmd = _cmd("eval_judge", r, config_path, overrides, ["--judge", j])
                    log(f"RUN (parallel, GPU {gpu}) " + " ".join(cmd[2:]))
                    procs.append((j, subprocess.Popen(cmd, env=_env({"CUDA_VISIBLE_DEVICES": str(gpu)}))))
                failed = [j for j, p in procs if p.wait() != 0]
                for j, _ in procs:
                    if j not in failed:
                        mark_done(ed, f"eval_judge_{j}")
                sync_after_stage(cfg, f"round {r}: eval_judge {', '.join(j for j, _ in procs)}")
                if failed:
                    raise SystemExit(f"eval_judge failed: {failed}")
            todo = [j for j in todo if j not in local]
        for j in todo:
            _run(_cmd("eval_judge", r, config_path, overrides, ["--judge", j]))
            mark_done(ed, f"eval_judge_{j}")
            sync_after_stage(cfg, f"round {r}: eval_judge {j}")
    if wanted("report"):
        _run(_cmd("report", r, config_path, overrides))
        sync_after_stage(cfg, f"round {r}: report")
