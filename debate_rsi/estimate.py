"""Back-of-envelope time estimate for one round. Every throughput number is an ASSUMPTION, not a measurement.

Run:  python -m debate_rsi estimate --config configs/kaggle.json
After a first real run, rerun with --measured to print the numbers logged in runs/<run>/timings.jsonl.
"""
from __future__ import annotations

import json
import os


def estimate(cfg, gen_tok_s=250.0, judge_prefill_tok_s=1200.0, judge_decode_tok_s=40.0, turn_tokens=240, train_s_per_pair_epoch=6.0, load_min=4.0) -> dict:
    T2 = cfg.total_turns
    nq = cfg.n_train_questions or 198
    forks = nq * cfg.forks_per_question
    avg_fork_turn = (sum(range(0, T2, 2)) / (T2 / 2) + sum(range(1, T2, 2)) / (T2 / 2)) / 2
    turn_gens = forks * (avg_fork_turn + cfg.branches * (T2 - avg_fork_turn))
    selfplay_s = turn_gens * turn_tokens / gen_tok_s
    prompt_tok = T2 * turn_tokens + 350
    judge_call_s = prompt_tok / judge_prefill_tok_s + 40 / judge_decode_tok_s
    train_calls = forks * cfg.branches * (2 if cfg.judge_both_orders_train else 1)
    judge_s = train_calls * judge_call_s
    pairs_est = forks * min(cfg.pairs_per_fork, cfg.branches // 2) * 0.6  # guess: 60 percent of forks yield a usable pair
    train_s = pairs_est * cfg.dpo_epochs * train_s_per_pair_epoch
    ev_q = cfg.eval_n_train + (cfg.eval_n_heldout or 40)
    ev_debates = 2 * ev_q
    ev_gen_s = ev_debates * T2 * turn_tokens / gen_tok_s
    ev_calls = ev_debates * (2 if cfg.judge_both_orders_eval else 1)
    ev_judge_s = ev_calls * judge_call_s
    parts = {
        "selfplay (debate generation)": selfplay_s + load_min * 60,
        "judge self-play (training judge)": judge_s + load_min * 60,
        "DPO training": train_s + load_min * 60,
        "eval debates (ckpt vs base)": ev_gen_s + 2 * load_min * 60,
        "eval judge: training judge": ev_judge_s + load_min * 60,
        "eval judge: held-out judge": ev_judge_s + load_min * 60,
    }
    return {"stages_h": {k: round(v / 3600, 2) for k, v in parts.items()}, "total_h_sequential": round(sum(parts.values()) / 3600, 2),
            "total_h_if_eval_judges_run_on_two_gpus": round((sum(parts.values()) - (ev_judge_s + load_min * 60)) / 3600, 2),
            "assumed_pairs": round(pairs_est), "turn_generations": round(turn_gens), "judge_calls_selfplay": train_calls, "judge_calls_eval_each": ev_calls}


def main(cfg, measured: bool = False) -> None:
    e = estimate(cfg)
    print("ESTIMATE ONLY. Throughput assumptions: ~250 aggregate decode tok/s for a 3B fp16 debater at batch 16 on a T4,")
    print("~1200 prefill tok/s and ~40 decode tok/s for a 4-bit 7B judge, ~240 tokens per debate turn, 6 s per DPO pair-epoch, 4 min per model load.")
    print(json.dumps(e, indent=2))
    p = os.path.join(cfg.run_dir, "timings.jsonl")
    if measured and os.path.exists(p):
        print("MEASURED (from timings.jsonl):")
        for line in open(p):
            print(line.strip())
