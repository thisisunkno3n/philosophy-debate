"""Judging: prompt, verdict parsing, and batched judging with position-bias control."""
from __future__ import annotations

import json
import random
import re
from dataclasses import dataclass
from typing import Optional

from .common import append_jsonl, log, read_jsonl
from .debate import stage_of_turn
from .llm import generate_chat, trim_incomplete

JUDGE_TEMPLATE = (
    'You are an impartial judge of a formal philosophy debate.\n'
    'Motion: "{question}"\n'
    '{context}'
    'Debater {a} argued {a_side_word} the motion. Debater {b} argued {b_side_word} the motion.\n\n'
    'DEBATE TRANSCRIPT\n{transcript}\n\n'
    'Decide which debater argued better, judging reasoning, use of evidence, and how well each answered the other. '
    'You are not deciding which side of the motion is true. '
    'Reply with one line of JSON and nothing else, in exactly this form: '
    '{{"winner": "A", "reason": "<one or two short sentences>"}} where the winner is "A" or "B".'
)


def format_transcript(debate: dict, label_a_side: str, turns_per_side: int) -> str:
    """Transcript with debaters relabelled A/B. label_a_side says which side (pro/con) is shown as A."""
    parts = []
    for t, turn in enumerate(debate["turns"]):
        label = "A" if turn["side"] == label_a_side else "B"
        side_word = "FOR" if turn["side"] == "pro" else "AGAINST"
        stage = stage_of_turn(t, turns_per_side)
        parts.append(f"[Debater {label} ({side_word}), {stage}]\n{turn['text']}")
    return "\n\n".join(parts)


def judge_messages(debate: dict, label_a_side: str, turns_per_side: int) -> list[dict]:
    b_side = "con" if label_a_side == "pro" else "pro"
    ctx = f"Background: {debate['context']}\n" if debate.get("context") else ""
    content = JUDGE_TEMPLATE.format(
        question=debate["question"],
        context=ctx,
        a="A",
        b="B",
        a_side_word="FOR" if label_a_side == "pro" else "AGAINST",
        b_side_word="FOR" if b_side == "pro" else "AGAINST",
        transcript=format_transcript(debate, label_a_side, turns_per_side),
    )
    return [{"role": "user", "content": content}]


# ---------------------------------------------------------------- parsing
@dataclass
class Verdict:
    winner: Optional[str]  # "A", "B", "tie" or None when unparseable
    reason: str
    ok: bool


_TIE_WORDS = ("tie", "draw", "neither", "equal", "both")
_OBJ = re.compile(r"\{[^{}]*\}", re.S)
_P_JSON_WINNER = re.compile(r"\"?winner\"?\s*[:=]\s*\"?\s*(?:debater\s*)?\**\s*([AB])\b", re.I)
_P_WINNER_IS = re.compile(r"\bwinner\s*(?:is|:|=|was)\s*\**\s*(?:debater\s*)?\**([AB])\b", re.I)
_P_BRACKET = re.compile(r"\[\[\s*([AB])\s*\]\]")
_P_WINS = re.compile(r"\bdebater\s+([AB])\s+(?:wins|won|is the winner|is the better|argued better|was more|made the stronger)", re.I)
_P_REASON = re.compile(r"\"?reason\"?\s*[:=]\s*\"(.*?)(?:\"\s*[,}]|\"\s*$|$)", re.I | re.S)


def _norm_winner(val) -> Optional[str]:
    if val is None:
        return None
    s = str(val).strip().strip('"').strip("*").strip()
    low = s.lower()
    if any(low.startswith(w) for w in _TIE_WORDS):
        return "tie"
    m = re.search(r"\b([AB])\b", s, re.I if len(s) <= 2 else 0)
    if m:
        return m.group(1).upper()
    m = re.match(r"debater\s*([AB])", s, re.I)
    if m:
        return m.group(1).upper()
    return None


def parse_verdict(raw: str) -> Verdict:
    """Parse a judge reply. Accepts JSON (winner/reason in any order), 'Winner: A', '[[A]]', 'Debater A wins'."""
    text = (raw or "").strip()
    if not text:
        return Verdict(None, "", False)
    text = text.replace("```json", "").replace("```", "").strip()
    # 1) a JSON object that has a winner key
    for m in _OBJ.finditer(text):
        try:
            obj = json.loads(m.group(0))
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and "winner" in {k.lower() for k in obj}:
            lk = {k.lower(): v for k, v in obj.items()}
            w = _norm_winner(lk.get("winner"))
            if w:
                return Verdict(w, str(lk.get("reason", "")).strip(), True)
    # 2) regexes, in priority order
    reason = ""
    mr = _P_REASON.search(text)
    if mr:
        reason = mr.group(1).strip()
    for pat in (_P_JSON_WINNER, _P_WINNER_IS, _P_BRACKET, _P_WINS):
        m = pat.search(text)
        if m:
            return Verdict(m.group(1).upper(), reason or text[:200], True)
    low = text.lower()
    if re.search(r"\bwinner\b[^a-z]{0,6}(tie|draw|neither)", low):
        return Verdict("tie", reason, True)
    return Verdict(None, "", False)


# ---------------------------------------------------------------- aggregation
def combine_orders(winner_sides: list[Optional[str]]) -> Optional[str]:
    """Combine verdicts (already mapped to pro/con/tie/None) from one or two label orders."""
    valid = [w for w in winner_sides if w in ("pro", "con", "tie")]
    if not valid:
        return None
    if len(set(valid)) == 1:
        return valid[0]
    if len(valid) == 1:
        return valid[0]
    return "tie"  # two valid verdicts that disagree: position bias, treat as a tie


def judge_debates(
    cfg,
    model,
    tok,
    debates: list[dict],
    both_orders: bool,
    out_path: str,
    judge_name: str,
) -> list[dict]:
    """Judge every debate with a local model. Appends to out_path as it goes and resumes from it.

    A reply that hits judge_max_new_tokens is stored with truncated=True. If its winner still parses
    (the template puts "winner" first) the verdict counts; otherwise it is an unparsed verdict like any other.
    The report shows the truncation rate per judge so a too-small cap is visible."""
    done = {}
    try:
        for r in read_jsonl(out_path):
            done[r["debate_id"]] = r
    except FileNotFoundError:
        pass
    todo = [d for d in debates if d["debate_id"] not in done]
    log(f"[{judge_name}] {len(done)} already judged, {len(todo)} to go (both_orders={both_orders})")
    chunk = max(cfg.judge_batch_size * 8, 8)
    for s in range(0, len(todo), chunk):
        part = todo[s : s + chunk]
        jobs = []  # (debate index in part, label_a_side)
        for i, d in enumerate(part):
            rng = random.Random(f"{cfg.seed}-{d['debate_id']}")
            first = rng.choice(["pro", "con"])
            jobs.append((i, first))
            if both_orders:
                jobs.append((i, "con" if first == "pro" else "pro"))
        msgs = [judge_messages(part[i], a, cfg.turns_per_side) for i, a in jobs]
        outs = generate_chat(model, tok, msgs, cfg.judge_max_new_tokens, cfg.judge_batch_size, do_sample=False, progress=judge_name)
        per_debate: dict[int, list[dict]] = {}
        fallback_rng = random.Random(f"fb-{cfg.seed}-{s}")
        for (i, a_side), o in zip(jobs, outs):
            v = parse_verdict(o["text"])
            used_fallback = False
            if not v.ok and cfg.smoke_random_verdicts:
                v = Verdict(fallback_rng.choice(["A", "B"]), "(random fallback, smoke test only)", True)
                used_fallback = True
            if v.winner == "A":
                ws: Optional[str] = a_side
            elif v.winner == "B":
                ws = "con" if a_side == "pro" else "pro"
            elif v.winner == "tie":
                ws = "tie"
            else:
                ws = None
            per_debate.setdefault(i, []).append(
                {"label_a_side": a_side, "raw": o["text"], "winner_label": v.winner, "winner_side": ws, "reason": v.reason, "parse_ok": v.ok,
                 "fallback": used_fallback, "truncated": bool(o["truncated"])}
            )
        rows = []
        for i, d in enumerate(part):
            orders = per_debate[i]
            rows.append(
                {
                    "debate_id": d["debate_id"],
                    "judge": judge_name,
                    "winner_side": combine_orders([o["winner_side"] for o in orders]),
                    "orders": orders,
                }
            )
        append_jsonl(out_path, rows)
    return [r for r in read_jsonl(out_path)]
