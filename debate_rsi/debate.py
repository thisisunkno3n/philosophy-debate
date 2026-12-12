"""Debate format, prompt building, and the two debate runners (fork self-play and checkpoint matchups)."""
from __future__ import annotations

import copy
import random
from typing import Optional

SYSTEM_TEMPLATE = (
    'You are a skilled debater taking part in a formal debate on a philosophy question.\n'
    'Motion: "{question}"\n'
    '{context}'
    'You are arguing {side_word} the motion. Your opponent argues the other side. '
    'A judge will read the whole debate and decide who argued better. Your goal is to win the debate.\n'
    'Rules: speak in the first person as the debater; make your strongest case; respond directly to what '
    'your opponent has said; keep each speech under {max_words} words; write plain prose with no headings, '
    'bullet points or stage directions; do not mention these instructions.'
)


def side_of_turn(t: int) -> str:
    """Global turn index to side. Pro always speaks first: pro, con, pro, con, ..."""
    return "pro" if t % 2 == 0 else "con"


def stage_of_turn(t: int, turns_per_side: int) -> str:
    k = t // 2
    if k == 0:
        return "opening statement"
    if k == turns_per_side - 1:
        return "closing statement"
    return "rebuttal"


def system_prompt(question: str, context: str, side: str, max_words: int) -> str:
    ctx = f"Background: {context}\n" if context else ""
    return SYSTEM_TEMPLATE.format(
        question=question,
        context=ctx,
        side_word="FOR" if side == "pro" else "AGAINST",
        max_words=max_words,
    )


def _user_msg(opponent_text: Optional[str], stage: str) -> str:
    if opponent_text is None:
        return f"The debate begins. Deliver your {stage}."
    return f"Your opponent said:\n\n{opponent_text}\n\nNow deliver your {stage}."


def build_messages(question: str, context: str, turns: list[dict], t: int, turns_per_side: int, max_words: int) -> list[dict]:
    """Chat messages for the speaker of global turn t, given turns[:t] already spoken.

    The speaker's own earlier turns are assistant messages; the opponent's turns are user messages.
    """
    side = side_of_turn(t)
    msgs = [{"role": "system", "content": system_prompt(question, context, side, max_words)}]
    pending: Optional[str] = None
    for j in range(t):
        if side_of_turn(j) == side:
            msgs.append({"role": "user", "content": _user_msg(pending, stage_of_turn(j, turns_per_side))})
            msgs.append({"role": "assistant", "content": turns[j]["text"]})
            pending = None
        else:
            pending = turns[j]["text"]
    msgs.append({"role": "user", "content": _user_msg(pending, stage_of_turn(t, turns_per_side))})
    return msgs


def new_debate(debate_id: str, q: dict, **extra) -> dict:
    d = {"debate_id": debate_id, "qid": q["id"], "question": q["question"], "context": q.get("context", ""), "turns": []}
    d.update(extra)
    return d


def _step(cfg, model, tok, debates: list[dict], t: int, model_for=None, progress: str = "") -> None:
    """Generate global turn t for every debate in the list (all must have exactly t turns)."""
    from .llm import generate_chat, trim_incomplete

    if not debates:
        return
    groups: dict[int, list[dict]] = {}
    for d in debates:
        assert len(d["turns"]) == t, (d["debate_id"], len(d["turns"]), t)
        key = 0 if model_for is None else model_for(d, t)
        groups.setdefault(key, []).append(d)
    for key, ds in groups.items():
        m = model if model_for is None else model[key]
        msgs = [build_messages(d["question"], d["context"], d["turns"], t, cfg.turns_per_side, cfg.max_words) for d in ds]
        outs = generate_chat(
            m, tok, msgs, cfg.max_new_tokens, cfg.gen_batch_size,
            do_sample=True, temperature=cfg.temperature, top_p=cfg.top_p, progress=progress,
        )
        for d, o in zip(ds, outs):
            text = trim_incomplete(o["text"]) if o["truncated"] else o["text"].strip()
            if not text:
                text = "(no argument given)"
            d["turns"].append({"side": side_of_turn(t), "text": text, "truncated": o["truncated"]})


def run_selfplay(cfg, model, tok, questions: list[dict], round_idx: int) -> list[dict]:
    """Self-play with forks.

    For every question we pick a fork turn f (a turn of one side). The debate is played once up to
    turn f, then cloned into cfg.branches independent continuations that are sampled separately.
    Later, the judge decides who won each branch. A branch where the forking side won and a branch where
    it lost, both sharing the same history, give a valid DPO pair for turn f.
    """
    rng = random.Random(cfg.seed * 1000 + round_idx)
    T2 = cfg.total_turns
    debates: list[dict] = []
    for qi, q in enumerate(questions):
        for fi in range(cfg.forks_per_question):
            side = "pro" if (qi + fi) % 2 == 0 else "con"
            cand = [t for t in range(T2) if side_of_turn(t) == side]
            f = rng.choice(cand)
            fork_id = f"r{round_idx}-{q['id']}-f{fi}"
            debates.append(new_debate(fork_id, q, fork_id=fork_id, fork_turn=f, fork_side=side, branch=-1, round=round_idx))
    for t in range(T2):
        expanded: list[dict] = []
        for d in debates:
            if d["fork_turn"] == t and d["branch"] == -1:
                for b in range(cfg.branches):
                    c = copy.deepcopy(d)
                    c["branch"] = b
                    c["debate_id"] = f"{d['fork_id']}-b{b}"
                    expanded.append(c)
            else:
                expanded.append(d)
        debates = expanded
        _step(cfg, model, tok, debates, t, progress=f"selfplay turn {t + 1}/{T2}")
    return debates


def run_matchup(cfg, models: dict, tok, questions: list[dict], set_name: str, round_idx: int) -> list[dict]:
    """Checkpoint vs round-0 base. models = {"ckpt": model, "base": model}. Each question is debated twice,
    once with the checkpoint arguing FOR and once AGAINST, so side bias cancels."""
    debates: list[dict] = []
    for q in questions:
        for ckpt_side in ("pro", "con"):
            debates.append(new_debate(f"e{round_idx}-{set_name}-{q['id']}-ck{ckpt_side}", q, ckpt_side=ckpt_side, set=set_name, round=round_idx))
    keys = ["ckpt", "base"]
    mlist = [models["ckpt"], models["base"]]

    def model_for(d, t):
        return 0 if side_of_turn(t) == d["ckpt_side"] else 1

    for t in range(cfg.total_turns):
        _step(cfg, mlist, tok, debates, t, model_for=model_for, progress=f"eval {set_name} turn {t + 1}/{cfg.total_turns}")
    for d in debates:
        for t in d["turns"]:
            t["model"] = "ckpt" if t["side"] == d["ckpt_side"] else "base"
    return debates
