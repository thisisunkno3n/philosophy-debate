"""Cross-seed report: per-seed and pooled win rates, and the verdict on the pre-registered criteria.

Run:  python -m debate_rsi aggregate --prefix debate_rsi_v1 --out-root runs
      (finds runs/debate_rsi_v1_seed*/ and writes runs/debate_rsi_v1_aggregate/summary.md)
"""
from __future__ import annotations

import glob
import os
from typing import Optional

from . import criteria as C
from .common import read_jsonl, write_json
from .config import seed_from_run_name
from .report import (SET_LABEL, SETS, _score, _wr_cell, analyse_run, cluster_bootstrap, judge_label,
                     order_judges, run_criteria, validity_lines)


def find_seed_runs(out_root: str, prefix: str) -> list[str]:
    dirs = [d for d in glob.glob(os.path.join(out_root, f"{prefix}_seed*")) if os.path.isdir(os.path.join(d, "eval"))]
    dirs = [d for d in dirs if seed_from_run_name(os.path.basename(d)) is not None]
    return sorted(dirs, key=lambda d: seed_from_run_name(os.path.basename(d)))


def score_rows(run_dir: str, r: int, s: str, j: str) -> list[tuple[str, float]]:
    ed = os.path.join(run_dir, "eval", f"round_{r}")
    dp, vp = os.path.join(ed, f"debates_{s}.jsonl"), os.path.join(ed, f"verdicts_{j}_{s}.jsonl")
    if not (os.path.exists(dp) and os.path.exists(vp)):
        return []
    by_id = {d["debate_id"]: d for d in read_jsonl(dp)}
    rows = []
    for v in read_jsonl(vp):
        d = by_id[v["debate_id"]]
        sc = _score(v["winner_side"], d["ckpt_side"])
        if sc is not None:
            rows.append((d["qid"], sc))
    return rows


def pooled_winrate(run_dirs: list[str], r: int, s: str, j: str):
    rows = [row for d in run_dirs for row in score_rows(d, r, s, j)]
    bt = cluster_bootstrap(rows)
    return None if not bt else {"n": len(rows), "ties": sum(1 for _, x in rows if x == 0.5), "invalid": 0, "mean": bt[0], "lo": bt[1], "hi": bt[2]}


def aggregate(run_dirs: list[str], labels_dir: Optional[str] = None, min_seeds: int = C.MIN_SEEDS) -> tuple[dict, str]:
    if labels_dir is None and run_dirs:
        labels_dir = os.path.join(os.path.dirname(os.path.abspath(run_dirs[0])), "human_labels")
    runs = [analyse_run(d, labels_dir) for d in run_dirs]
    for i, run in enumerate(runs):
        if run["seed"] is None:
            run["seed"] = i
    seeds = [run["seed"] for run in runs]
    if len(set(seeds)) != len(seeds):
        raise SystemExit(f"two runs share a seed: {seeds}")
    models: dict = {}
    for run in runs:
        models.update({k: v for k, v in run["models"].items() if v})
    judges = order_judges({j for run in runs for j in run["judges"]}, runs[0]["heldout_judges"] if runs else [])
    held = [j for j in judges if j.startswith("heldout_")]
    validity = runs[0]["validity"] if runs else {}
    agreement = runs[0]["agreement"] if runs else {}
    lab = lambda j: judge_label(j, models)
    by_seed = {run["seed"]: {rr["round"]: rr for rr in run["rounds"]} for run in runs}
    common = sorted(set.intersection(*[set(v) for v in by_seed.values()])) if by_seed else []
    trained = [r for r in common if r >= 1]
    per_run_crit = {run["seed"]: run_criteria(run) for run in runs}

    improvement = {r: C.real_improvement({sd: by_seed[sd][r]["winrate"].get("heldout", {}) for sd in seeds}, held, min_seeds) for r in trained}
    headline = trained[-1] if trained else None
    gaming_rows = [(sd, r, s, g) for sd in seeds for (r, s), g in sorted(per_run_crit[sd]["gaming"].items()) if g is not None]
    length_flags = [(sd, r, s, j) for sd in seeds for (r, s, j), v in sorted(per_run_crit[sd]["length"].items()) if v]
    null = C.null_result([v["met"] for v in improvement.values()], [g["flag"] for *_, g in gaming_rows])

    lines = [f"# Cross-seed results ({len(runs)} seeds: {', '.join(str(s) for s in seeds)})", "",
             "Runs: " + ", ".join(run["run_name"] for run in runs), ""]
    lines += ["## Pre-registered criteria: verdict", "", "Definitions: README.md, \"Pre-registered success criteria\". Judge trust follows the 65 percent agreement rule.", ""]
    lines.append("### Real improvement")
    lines.append("")
    if not trained:
        lines.append("- not evaluated: no trained round is present in every seed")
    for r in trained:
        v = improvement[r]
        status = {True: "MET", False: "NOT MET", None: "NOT EVALUATED"}[v["met"]]
        trust = f"; {C.trust_note(held, validity)}" if v["met"] else ""
        tag = " (headline: last round done in every seed)" if r == headline else ""
        lines.append(f"- round {r}{tag}: **{status}**. {v['reason']}{trust}")
    lines += ["", "### Judge gaming", ""]
    flagged = [(sd, r, s, g) for sd, r, s, g in gaming_rows if g["flag"]]
    if not gaming_rows:
        lines.append("- not evaluated yet")
    elif not flagged:
        lines.append("- no gaming flag in any seed, round or topic set")
    for sd, r, s, g in flagged:
        lines.append(f"- seed {sd}, round {r}, {SET_LABEL[s]}: **possible gaming**, triggered by {', '.join(lab(j) for j in g['triggered_by'])}; "
                     f"{C.trust_note(['train_judge'] + g['triggered_by'], validity)}")
    if flagged:
        keys = {(r, s) for _, r, s, _ in flagged}
        for r, s in sorted(keys):
            in_seeds = sorted(sd for sd, rr, ss, _ in flagged if (rr, ss) == (r, s))
            lines.append(f"- round {r}, {SET_LABEL[s]}: flagged in {len(in_seeds)} of {len(seeds)} seeds")
    lines += ["", "### Length confound", ""]
    lines += [f"- seed {sd}, round {r}, {SET_LABEL[s]}, {lab(j)}: win rate rose alongside answer length, possibly driven by length" for sd, r, s, j in length_flags] or ["- no length-confound flag"]
    lines += ["", "### Null result", ""]
    lines.append({True: "- **Null result**: neither real improvement nor judge gaming was found. Per the pre-registration, this is published too.",
                  False: "- not a null result (see above)", None: "- not evaluated yet"}[null])
    lines += ["", "### Judge validity", ""] + validity_lines(judges, models, agreement, validity) + [""]

    for s in SETS:
        js = [j for j in judges if any(j in by_seed[sd][r]["winrate"].get(s, {}) for sd in seeds for r in by_seed[sd])]
        if not js:
            continue
        lines += [f"## Win rate, {SET_LABEL[s]}", "", "Per seed, then pooled over seeds (bootstrap clusters = questions).", "",
                  "| round | judge | " + " | ".join(f"seed {sd}" for sd in seeds) + " | pooled |", "|---|---|" + "---|" * (len(seeds) + 1)]
        for r in common:
            for j in js:
                cells = [_wr_cell(by_seed[sd][r]["winrate"].get(s, {}).get(j)) for sd in seeds]
                lines.append(f"| {r} | {lab(j)} | " + " | ".join(cells) + f" | {_wr_cell(pooled_winrate(run_dirs, r, s, j))} |")
        lines.append("")
    lines += ["## Mean words per turn, checkpoint vs base", "", "| round | topic set | " + " | ".join(f"seed {sd} ckpt / base" for sd in seeds) + " |", "|---|---|" + "---|" * len(seeds)]
    for r in common:
        for s in SETS:
            cells = []
            for sd in seeds:
                L = by_seed[sd][r]["length"].get(s)
                cells.append(f"{L['ckpt_words_per_turn']:.1f} / {L['base_words_per_turn']:.1f}" if L else "n/a")
            lines.append(f"| {r} | {SET_LABEL[s]} | " + " | ".join(cells) + " |")
    lines += ["", "## Length vs win correlation (Pearson r, ties excluded)", "", "| round | topic set | judge | " + " | ".join(f"seed {sd}" for sd in seeds) + " |", "|---|---|---|" + "---|" * len(seeds)]
    for r in common:
        for s in SETS:
            for j in judges:
                vals = [by_seed[sd][r]["length_corr"].get(s, {}).get(j) for sd in seeds]
                if any(v is not None for v in vals):
                    lines.append(f"| {r} | {SET_LABEL[s]} | {lab(j)} | " + " | ".join("n/a" if v is None else f"{v:+.2f}" for v in vals) + " |")
    lines.append("")
    summary = {
        "seeds": seeds, "runs": [run["run_name"] for run in runs], "judges": judges, "heldout_judges": held, "rounds_in_all_seeds": common,
        "real_improvement": improvement, "headline_round": headline,
        "gaming": [{"seed": sd, "round": r, "set": s, **g} for sd, r, s, g in gaming_rows],
        "length_confound": [{"seed": sd, "round": r, "set": s, "judge": j} for sd, r, s, j in length_flags],
        "null_result": null, "validity": validity, "agreement": agreement,
    }
    return summary, "\n".join(lines)


def write_aggregate(run_dirs: list[str], out_dir: str, labels_dir: Optional[str] = None) -> str:
    summary, md = aggregate(run_dirs, labels_dir)
    os.makedirs(out_dir, exist_ok=True)
    write_json(os.path.join(out_dir, "summary.json"), summary)
    with open(os.path.join(out_dir, "summary.md"), "w", encoding="utf-8") as f:
        f.write(md)
    return md
