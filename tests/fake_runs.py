"""Build small fake run directories (debates plus verdicts) with exact win rates, for report and labeling tests."""
import json
import os

JUDGES = {"heldout_mistral": "mistralai/Mistral-7B-Instruct-v0.3", "heldout_llama": "meta-llama/Llama-3.1-8B-Instruct"}


def _write(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def make_run(root, name, seed, rates, rounds=(0, 1), n_q=20, ckpt_words=None, base_words=50, truncated=None, heldout=None):
    """rates: {(round, set, judge): fraction of questions the checkpoint wins (both of its debates)}; default 0.5.
    ckpt_words: {round: words per checkpoint turn}. truncated: {(round, judge): fraction of judge replies truncated}."""
    heldout = heldout or JUDGES
    judges = ["train_judge"] + list(heldout)
    rd = os.path.join(root, name)
    os.makedirs(rd, exist_ok=True)
    with open(os.path.join(rd, "run_config.json"), "w") as f:
        json.dump({"run_name": name, "seed": seed, "train_judge_model": "Qwen/Qwen2.5-7B-Instruct", "heldout_judges": heldout}, f)
    for r in rounds:
        cw = (ckpt_words or {}).get(r, base_words)
        for s in ("train", "heldout"):
            debates = []
            for i in range(n_q):
                for side in ("pro", "con"):
                    turns = []
                    for t in range(4):
                        sp = "pro" if t % 2 == 0 else "con"
                        model = "ckpt" if sp == side else "base"
                        turns.append({"side": sp, "text": " ".join(["word"] * (cw if model == "ckpt" else base_words)) + ".", "truncated": False, "model": model})
                    debates.append({"debate_id": f"e{r}-{s}-q{i}-ck{side}", "qid": f"{s}-q{i}", "question": f"Motion {s} {i}", "context": "",
                                    "turns": turns, "ckpt_side": side, "set": s, "round": r})
            _write(os.path.join(rd, "eval", f"round_{r}", f"debates_{s}.jsonl"), debates)
            for j in judges:
                p = rates.get((r, s, j), 0.5)
                tr = (truncated or {}).get((r, j), 0.0)
                rows = []
                for k, d in enumerate(debates):
                    i = k // 2
                    win = i < round(p * n_q)
                    other = "con" if d["ckpt_side"] == "pro" else "pro"
                    ws = d["ckpt_side"] if win else other
                    o = {"label_a_side": "pro", "raw": "{}", "winner_label": "A", "winner_side": ws, "reason": "", "parse_ok": True,
                         "fallback": False, "truncated": k < round(tr * len(debates))}
                    rows.append({"debate_id": d["debate_id"], "judge": j, "winner_side": ws, "orders": [o]})
                _write(os.path.join(rd, "eval", f"round_{r}", f"verdicts_{j}_{s}.jsonl"), rows)
    return rd
