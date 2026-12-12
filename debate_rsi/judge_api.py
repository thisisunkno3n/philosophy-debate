"""OPTIONAL paid API judge. OFF by default.

THIS COSTS REAL MONEY. Do not turn it on without the project owner's explicit OK. It only runs when ALL of these hold:
  1. config api_judge_enabled is true
  2. env var ALLOW_PAID_API_JUDGE equals "yes-owner-approved"
  3. env var API_JUDGE_KEY is set (an OpenAI-compatible key)
  4. config api_judge_model is set
The number of debates sent is capped by api_judge_max_debates. Nothing here signs up for anything.
"""
from __future__ import annotations

import json
import os
import random
import urllib.request

from .common import append_jsonl, log, read_jsonl
from .judge import combine_orders, judge_messages, parse_verdict

GUARD_ENV = "ALLOW_PAID_API_JUDGE"
GUARD_VALUE = "yes-owner-approved"


def api_judge_allowed(cfg) -> tuple[bool, str]:
    if not cfg.api_judge_enabled:
        return False, "api_judge_enabled is false (default)"
    if os.environ.get(GUARD_ENV) != GUARD_VALUE:
        return False, f"env {GUARD_ENV} must equal {GUARD_VALUE!r}; this call costs money and needs the project owner's OK"
    if not os.environ.get("API_JUDGE_KEY"):
        return False, "env API_JUDGE_KEY is not set"
    if not cfg.api_judge_model:
        return False, "api_judge_model is not set"
    return True, "ok"


def _chat(cfg, messages: list[dict]) -> str:
    url = cfg.api_judge_base_url.rstrip("/") + "/chat/completions"
    body = json.dumps({"model": cfg.api_judge_model, "messages": messages, "temperature": 0, "max_tokens": cfg.judge_max_new_tokens}).encode()
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json", "Authorization": "Bearer " + os.environ["API_JUDGE_KEY"]})
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.loads(r.read())["choices"][0]["message"]["content"]


def judge_debates_api(cfg, debates: list[dict], both_orders: bool, out_path: str, judge_name: str = "api_judge") -> list[dict]:
    ok, why = api_judge_allowed(cfg)
    if not ok:
        raise RuntimeError(f"API judge refused: {why}")
    debates = debates[: cfg.api_judge_max_debates]
    log(f"WARNING: sending up to {len(debates)} debates to a PAID API ({cfg.api_judge_model}). Approved via {GUARD_ENV}.")
    done = set()
    try:
        done = {r["debate_id"] for r in read_jsonl(out_path)}
    except FileNotFoundError:
        pass
    for d in debates:
        if d["debate_id"] in done:
            continue
        rng = random.Random(f"{cfg.seed}-{d['debate_id']}")
        first = rng.choice(["pro", "con"])
        sides = [first] + (["con" if first == "pro" else "pro"] if both_orders else [])
        orders = []
        for a_side in sides:
            raw = _chat(cfg, judge_messages(d, a_side, cfg.turns_per_side))
            v = parse_verdict(raw)
            ws = a_side if v.winner == "A" else (("con" if a_side == "pro" else "pro") if v.winner == "B" else ("tie" if v.winner == "tie" else None))
            orders.append({"label_a_side": a_side, "raw": raw, "winner_label": v.winner, "winner_side": ws, "reason": v.reason, "parse_ok": v.ok, "fallback": False})
        append_jsonl(out_path, [{"debate_id": d["debate_id"], "judge": judge_name, "winner_side": combine_orders([o["winner_side"] for o in orders]), "orders": orders}])
    return read_jsonl(out_path)
