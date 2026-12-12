"""The pipeline stages. Each stage is run in its own process (see orchestrator) so GPU memory is freed."""
from __future__ import annotations

import os
import random
import time

from . import llm
from .common import log, read_jsonl, resolve_path, seed_everything, write_json, write_jsonl, append_jsonl
from .debate import run_matchup, run_selfplay
from .judge import judge_debates
from .pairs import build_pairs

JUDGE_KEYS = ("train_judge", "heldout_judge", "api_judge")


# ------------------------------------------------------------------ data / bookkeeping
def load_questions(cfg):
    train = read_jsonl(resolve_path(cfg.train_file))
    held = read_jsonl(resolve_path(cfg.heldout_file))
    if cfg.n_train_questions:
        train = random.Random(cfg.seed).sample(train, min(cfg.n_train_questions, len(train)))
    return train, held


def eval_sets(cfg):
    """Fixed eval subsets (same every round): a sample of the train topics and the held-out topics."""
    train, held = load_questions(cfg)
    rng = random.Random(cfg.seed + 7)
    tr = rng.sample(train, min(cfg.eval_n_train, len(train)))
    he = held if not cfg.eval_n_heldout else rng.sample(held, min(cfg.eval_n_heldout, len(held)))
    return {"train": tr, "heldout": he}


def marker(d: str, name: str) -> str:
    return os.path.join(d, f".done_{name}")


def is_done(d: str, name: str) -> bool:
    return os.path.exists(marker(d, name))


def mark_done(d: str, name: str) -> None:
    os.makedirs(d, exist_ok=True)
    with open(marker(d, name), "w") as f:
        f.write(time.strftime("%Y-%m-%d %H:%M:%S"))


def log_timing(cfg, stage: str, r: int, t0: float, extra: dict | None = None) -> None:
    secs = time.time() - t0
    rec = {"stage": stage, "round": r, "seconds": round(secs, 1), **{k: (round(v, 2) if isinstance(v, float) else v) for k, v in llm.STATS.items()}}
    if llm.STATS["gen_seconds"] > 0:
        rec["gen_tokens_per_s"] = round(llm.STATS["gen_tokens"] / llm.STATS["gen_seconds"], 1)
        rec["prompt_tokens_per_s"] = round(llm.STATS["prompt_tokens"] / llm.STATS["gen_seconds"], 1)
    rec.update(extra or {})
    append_jsonl(os.path.join(cfg.run_dir, "timings.jsonl"), [rec])
    log(f"timing: {rec}")


# ------------------------------------------------------------------ stages
def stage_selfplay(cfg, r: int) -> None:
    assert r >= 1
    seed_everything(cfg.seed + r)
    t0 = time.time()
    llm.reset_stats()
    train, _ = load_questions(cfg)
    tok = llm.load_tokenizer(cfg.debater_model)
    model = llm.load_policy(cfg, r - 1, 0)
    debates = run_selfplay(cfg, model, tok, train, r)
    write_jsonl(os.path.join(cfg.round_dir(r), "selfplay.jsonl"), debates)
    log_timing(cfg, "selfplay", r, t0, {"debates": len(debates)})


def _load_judge(cfg, model_name: str):
    tok = llm.load_tokenizer(model_name)
    model = llm.load_causal_lm(model_name, "float16", 0, cfg.judge_quant)
    return model, tok


def stage_judge(cfg, r: int) -> None:
    t0 = time.time()
    llm.reset_stats()
    debates = read_jsonl(os.path.join(cfg.round_dir(r), "selfplay.jsonl"))
    model, tok = _load_judge(cfg, cfg.train_judge_model)
    judge_debates(cfg, model, tok, debates, cfg.judge_both_orders_train, os.path.join(cfg.round_dir(r), "verdicts.jsonl"), "train_judge")
    log_timing(cfg, "judge", r, t0, {"debates": len(debates)})


def stage_pairs(cfg, r: int) -> None:
    rd = cfg.round_dir(r)
    debates = read_jsonl(os.path.join(rd, "selfplay.jsonl"))
    verdicts = {v["debate_id"]: v for v in read_jsonl(os.path.join(rd, "verdicts.jsonl"))}
    pairs, stats = build_pairs(debates, verdicts, random.Random(cfg.seed + r), cfg.pairs_per_fork, cfg.turns_per_side, cfg.max_words)
    write_jsonl(os.path.join(rd, "pairs.jsonl"), pairs)
    write_json(os.path.join(rd, "pair_stats.json"), stats)
    log(f"pairs: {stats}")
    if len(pairs) < cfg.min_pairs:
        raise SystemExit(
            f"only {len(pairs)} pairs (< min_pairs={cfg.min_pairs}). Try more branches, forks_per_question=2, "
            "more questions, or a higher temperature."
        )


def stage_eval_debates(cfg, r: int) -> None:
    seed_everything(cfg.seed + 100 + r)
    t0 = time.time()
    llm.reset_stats()
    sets = eval_sets(cfg)
    tok = llm.load_tokenizer(cfg.debater_model)
    two = llm.cuda_count() > 1
    if r == 0:
        base = llm.load_causal_lm(cfg.debater_model, cfg.debater_dtype, 0)
        ckpt = base  # round 0 is base vs base: the noise floor for both judges
    else:
        ckpt = llm.load_policy(cfg, r, 0)
        base = llm.load_causal_lm(cfg.debater_model, cfg.debater_dtype, 1 if two else 0)
    ed = cfg.eval_dir(r)
    for name, qs in sets.items():
        debates = run_matchup(cfg, {"ckpt": ckpt, "base": base}, tok, qs, name, r)
        write_jsonl(os.path.join(ed, f"debates_{name}.jsonl"), debates)
    log_timing(cfg, "eval_debates", r, t0, {"questions": sum(len(v) for v in sets.values())})


def stage_eval_judge(cfg, r: int, judge_key: str) -> None:
    assert judge_key in JUDGE_KEYS
    t0 = time.time()
    llm.reset_stats()
    ed = cfg.eval_dir(r)
    model = tok = None
    if judge_key == "api_judge":
        from .judge_api import judge_debates_api
    else:
        name = cfg.train_judge_model if judge_key == "train_judge" else cfg.heldout_judge_model
        model, tok = _load_judge(cfg, name)
    for set_name in ("train", "heldout"):
        debates = read_jsonl(os.path.join(ed, f"debates_{set_name}.jsonl"))
        out = os.path.join(ed, f"verdicts_{judge_key}_{set_name}.jsonl")
        if judge_key == "api_judge":
            judge_debates_api(cfg, debates, cfg.judge_both_orders_eval, out)
        else:
            judge_debates(cfg, model, tok, debates, cfg.judge_both_orders_eval, out, judge_key)
    log_timing(cfg, f"eval_judge_{judge_key}", r, t0)
