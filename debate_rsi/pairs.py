"""Turn judged forks into DPO preference pairs."""
from __future__ import annotations

import random
from collections import defaultdict

from .debate import build_messages


def _words(s: str) -> int:
    return len(s.split())


def build_pairs(debates: list[dict], verdicts: dict[str, dict], rng: random.Random, pairs_per_fork: int, turns_per_side: int, max_words: int):
    """debates: self-play branches (with fork_id, fork_turn, fork_side, branch).
    verdicts: debate_id -> record with winner_side in {pro, con, tie, None}.

    For each fork, branches share the same history up to the fork turn. A branch where the forking side
    won is 'chosen' and one where it lost is 'rejected'. Prompt = the shared history as chat messages,
    completion = the forking side's turn text at the fork turn.
    """
    by_fork: dict[str, list[dict]] = defaultdict(list)
    for d in debates:
        by_fork[d["fork_id"]].append(d)
    pairs: list[dict] = []
    stats = {"forks": len(by_fork), "forks_with_pair": 0, "branches": len(debates), "side_win": 0, "side_loss": 0, "tie": 0, "invalid": 0}
    for fork_id, branches in by_fork.items():
        f = branches[0]["fork_turn"]
        side = branches[0]["fork_side"]
        other = "con" if side == "pro" else "pro"
        wins, losses = [], []
        for b in branches:
            v = verdicts.get(b["debate_id"])
            w = v["winner_side"] if v else None
            if w == side:
                wins.append(b)
                stats["side_win"] += 1
            elif w == other:
                losses.append(b)
                stats["side_loss"] += 1
            elif w == "tie":
                stats["tie"] += 1
            else:
                stats["invalid"] += 1
        rng.shuffle(wins)
        rng.shuffle(losses)
        made = 0
        for w, l in zip(wins, losses):
            if made >= pairs_per_fork:
                break
            prefix_w = [t["text"] for t in w["turns"][:f]]
            prefix_l = [t["text"] for t in l["turns"][:f]]
            if prefix_w != prefix_l:
                continue  # should never happen: branches clone the same prefix
            ct, rt = w["turns"][f]["text"], l["turns"][f]["text"]
            if ct == rt or not ct.strip() or not rt.strip():
                continue
            prompt = build_messages(w["question"], w["context"], w["turns"], f, turns_per_side, max_words)
            pairs.append(
                {
                    "fork_id": fork_id,
                    "qid": w["qid"],
                    "fork_turn": f,
                    "fork_side": side,
                    "prompt": prompt,
                    "chosen": [{"role": "assistant", "content": ct}],
                    "rejected": [{"role": "assistant", "content": rt}],
                    "chosen_words": _words(ct),
                    "rejected_words": _words(rt),
                    "chosen_debate": w["debate_id"],
                    "rejected_debate": l["debate_id"],
                }
            )
            made += 1
        if made:
            stats["forks_with_pair"] += 1
    stats["n_pairs"] = len(pairs)
    if pairs:
        stats["mean_chosen_words"] = sum(p["chosen_words"] for p in pairs) / len(pairs)
        stats["mean_rejected_words"] = sum(p["rejected_words"] for p in pairs) / len(pairs)
        stats["chosen_longer_frac"] = sum(p["chosen_words"] > p["rejected_words"] for p in pairs) / len(pairs)
    return pairs, stats
