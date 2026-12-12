"""Back-of-envelope GPU time estimate. Every throughput number is an ASSUMPTION, not a measurement.

Run:  python -m debate_rsi estimate --config configs/kaggle_quick.json --seeds 2 --rounds 0-3 --gpus 2
After a first real run, rerun with --measured to print the numbers logged in runs/<run>/timings.jsonl.
"""
from __future__ import annotations

import json
import math
import os

KAGGLE_WEEKLY_GPU_H = 30.0  # approximate weekly GPU quota
KAGGLE_SESSION_LIMIT_H = 12.0

ASSUMPTIONS = dict(gen_tok_s=250.0, judge_prefill_tok_s=1200.0, judge_decode_tok_s=40.0, judge_reply_tokens=40,
                   turn_tokens=240, train_s_per_pair_epoch=6.0, load_min=4.0)
ASSUMPTION_TEXT = ("ESTIMATE ONLY. Throughput assumptions: ~250 aggregate decode tok/s for a 3B fp16 debater at batch 16 on a T4, "
                   "~1200 prefill tok/s and ~40 decode tok/s for every 4-bit 7B/8B judge (Llama-3.1-8B is assumed as fast as the 7B judges), "
                   "~40 tokens per judge reply, ~240 tokens per debate turn, 6 s per DPO pair-epoch, 4 min per model load. "
                   "Kaggle quota is assumed to be charged per session hour, also on GPU T4 x2.")


def estimate(cfg, gen_tok_s=250.0, judge_prefill_tok_s=1200.0, judge_decode_tok_s=40.0, judge_reply_tokens=40, turn_tokens=240,
             train_s_per_pair_epoch=6.0, load_min=4.0) -> dict:
    """Seconds per stage for one training round (r >= 1) plus the shared eval part (also round 0)."""
    load = load_min * 60
    T2 = cfg.total_turns
    nq = cfg.n_train_questions or 198
    forks = nq * cfg.forks_per_question
    avg_fork_turn = (sum(range(0, T2, 2)) / (T2 / 2) + sum(range(1, T2, 2)) / (T2 / 2)) / 2
    turn_gens = forks * (avg_fork_turn + cfg.branches * (T2 - avg_fork_turn))
    selfplay_s = turn_gens * turn_tokens / gen_tok_s
    prompt_tok = T2 * turn_tokens + 350
    judge_call_s = prompt_tok / judge_prefill_tok_s + judge_reply_tokens / judge_decode_tok_s
    train_calls = forks * cfg.branches * (2 if cfg.judge_both_orders_train else 1)
    pairs_est = forks * min(cfg.pairs_per_fork, cfg.branches // 2) * 0.6  # guess: 60 percent of forks yield a usable pair
    ev_q = cfg.eval_n_train + (cfg.eval_n_heldout or 40)
    ev_debates = 2 * ev_q
    ev_calls = ev_debates * (2 if cfg.judge_both_orders_eval else 1)
    judges = cfg.local_judge_keys()
    return {
        "train_stages_s": {
            "selfplay (debate generation)": selfplay_s + load,
            "judge self-play (training judge)": train_calls * judge_call_s + load,
            "DPO training": pairs_est * cfg.dpo_epochs * train_s_per_pair_epoch + load,
        },
        "eval_debates_s": ev_debates * T2 * turn_tokens / gen_tok_s,
        "eval_judge_s": {j: ev_calls * judge_call_s + load for j in judges},
        "counts": {"turn_generations": round(turn_gens), "judge_calls_selfplay": train_calls, "assumed_pairs": round(pairs_est),
                   "eval_debates": ev_debates, "judge_calls_eval_per_judge": ev_calls, "eval_judges": len(judges)},
    }


def round_seconds(e: dict, r: int, gpus: int) -> float:
    """Wall-clock seconds of round r. Eval judges run one per GPU, in waves."""
    load = ASSUMPTIONS["load_min"] * 60
    ev_debates = e["eval_debates_s"] + (1 if r == 0 else 2) * load  # round 0 loads only the base model
    js = sorted(e["eval_judge_s"].values(), reverse=True)
    slots = max(1, gpus)
    judges = sum(max(js[w : w + slots]) for w in range(0, len(js), slots))
    train = sum(e["train_stages_s"].values()) if r >= 1 else 0.0
    return train + ev_debates + judges


def plan(cfg, rounds=(0, 1, 2, 3), seeds: int = 2, gpus: int = 2, **assumptions) -> dict:
    e = estimate(cfg, **{**ASSUMPTIONS, **assumptions})
    per_round = {r: round_seconds(e, r, gpus) / 3600 for r in rounds}
    per_seed = sum(per_round.values())
    total = seeds * per_seed
    return {
        "rounds": list(rounds), "seeds": seeds, "gpus": gpus, "eval_judges": e["counts"]["eval_judges"],
        "both_orders_train": cfg.judge_both_orders_train, "both_orders_eval": cfg.judge_both_orders_eval,
        "hours_per_round": {r: round(h, 2) for r, h in per_round.items()},
        "hours_per_seed": round(per_seed, 1), "total_gpu_hours": round(total, 1),
        "fits_weekly_quota": total <= KAGGLE_WEEKLY_GPU_H, "weekly_quota_h": KAGGLE_WEEKLY_GPU_H,
        "weeks_needed": math.ceil(total / KAGGLE_WEEKLY_GPU_H) if total else 0,
        "longest_round_h": round(max(per_round.values()), 2) if per_round else 0.0,
        "every_round_fits_one_session": all(h <= KAGGLE_SESSION_LIMIT_H for h in per_round.values()),
        "stage_hours_training_round": {k: round(v / 3600, 2) for k, v in e["train_stages_s"].items()},
        "eval_hours": {"eval debates": round(e["eval_debates_s"] / 3600, 2), **{f"eval judge {j}": round(v / 3600, 2) for j, v in e["eval_judge_s"].items()}},
        "counts": e["counts"],
    }


def main(cfg, measured: bool = False, seeds: int = 2, rounds=(0, 1, 2, 3), gpus: int = 2) -> None:
    print(ASSUMPTION_TEXT)
    p = plan(cfg, rounds, seeds, gpus)
    print(json.dumps(p, indent=2))
    verdict = "fits" if p["fits_weekly_quota"] else f"does NOT fit (about {p['weeks_needed']} weeks of quota)"
    print(f"ESTIMATE: {p['total_gpu_hours']} GPU hours for {seeds} seed(s) x rounds {list(rounds)} with {p['eval_judges']} eval judges on {gpus} GPU(s); "
          f"{verdict} in Kaggle's ~{KAGGLE_WEEKLY_GPU_H:.0f} GPU h per week.")
    path = os.path.join(cfg.run_dir, "timings.jsonl")
    if measured and os.path.exists(path):
        print("MEASURED (from timings.jsonl):")
        for line in open(path):
            print(line.strip())
