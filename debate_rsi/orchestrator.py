"""Run the stages of one round, each in its own subprocess so GPU memory is released between stages."""
from __future__ import annotations

import os
import subprocess
import sys

from .common import log
from .stages import is_done, mark_done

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

    judges = ["train_judge", "heldout_judge"]
    ok, why = api_judge_allowed(cfg)
    if ok:
        judges.append("api_judge")
    else:
        log(f"API judge not used: {why}")
    return judges


def run_round(cfg, r: int, config_path, overrides, only=None, force=False) -> None:
    rd, ed = cfg.round_dir(r), cfg.eval_dir(r)
    wanted = lambda s: (only is None) or (s in only)
    if r >= 1:
        for st in TRAIN_STAGES:
            if not wanted(st):
                continue
            if force and os.path.exists(os.path.join(rd, f".done_{st}")):
                os.remove(os.path.join(rd, f".done_{st}"))
            if is_done(rd, st):
                log(f"skip {st} round {r} (done)")
                continue
            _run(_cmd(st, r, config_path, overrides), {"CUDA_VISIBLE_DEVICES": "0"} if st == "train" and os.environ.get("CUDA_VISIBLE_DEVICES") is None else None)
            mark_done(rd, st)
    if wanted("eval_debates"):
        if force and os.path.exists(os.path.join(ed, ".done_eval_debates")):
            os.remove(os.path.join(ed, ".done_eval_debates"))
        if is_done(ed, "eval_debates"):
            log(f"skip eval_debates round {r} (done)")
        else:
            _run(_cmd("eval_debates", r, config_path, overrides))
            mark_done(ed, "eval_debates")
    if wanted("eval_judge"):
        todo = []
        for j in eval_judges(cfg):
            if force and os.path.exists(os.path.join(ed, f".done_eval_judge_{j}")):
                os.remove(os.path.join(ed, f".done_eval_judge_{j}"))
            if is_done(ed, f"eval_judge_{j}"):
                log(f"skip eval_judge {j} round {r} (done)")
            else:
                todo.append(j)
        import torch

        two_gpus = torch.cuda.is_available() and torch.cuda.device_count() >= 2
        par = cfg.parallel_judges == "true" or (cfg.parallel_judges == "auto" and two_gpus)
        local = [j for j in todo if j != "api_judge"]
        if par and len(local) >= 2:
            procs = []
            for gpu, j in enumerate(local[:2]):
                cmd = _cmd("eval_judge", r, config_path, overrides, ["--judge", j])
                log(f"RUN (parallel, GPU {gpu}) " + " ".join(cmd[2:]))
                procs.append((j, subprocess.Popen(cmd, env=_env({"CUDA_VISIBLE_DEVICES": str(gpu)}))))
            for j, p in procs:
                if p.wait() != 0:
                    raise SystemExit(f"eval_judge {j} failed")
                mark_done(ed, f"eval_judge_{j}")
            todo = [j for j in todo if j not in [x for x, _ in procs]]
        for j in todo:
            _run(_cmd("eval_judge", r, config_path, overrides, ["--judge", j]))
            mark_done(ed, f"eval_judge_{j}")
    if wanted("report"):
        _run(_cmd("report", r, config_path, overrides))
