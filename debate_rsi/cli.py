"""Command line entry points:  python -m debate_rsi <command> ..."""
from __future__ import annotations

import argparse
import os

from .config import load_config, prefix_from_run_name


def _rounds(s: str) -> list[int]:
    out: list[int] = []
    for part in s.split(","):
        part = part.strip()
        if "-" in part:
            a, b = part.split("-")
            out += list(range(int(a), int(b) + 1))
        elif part:
            out.append(int(part))
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="debate_rsi")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p):
        p.add_argument("--config", default=None, help="JSON config (see configs/)")
        p.add_argument("--set", action="append", default=[], metavar="key=value", help="override a config key (JSON value)")

    p = sub.add_parser("round", help="run every stage of one round (resumable)")
    common(p)
    p.add_argument("--round", type=int, required=True, help="0 = base-vs-base noise floor only; 1.. = train + eval")
    p.add_argument("--stages", default=None, help="comma list, e.g. selfplay,judge")
    p.add_argument("--force", action="store_true")

    p = sub.add_parser("stage", help="run one stage in this process")
    common(p)
    p.add_argument("stage", choices=["selfplay", "judge", "pairs", "train", "eval_debates", "eval_judge", "report"])
    p.add_argument("--round", type=int, required=True)
    p.add_argument("--judge", default=None, help="train_judge, api_judge or a heldout_judges key")

    p = sub.add_parser("report", help="rebuild runs/<run>/report from existing outputs")
    common(p)
    p.add_argument("--labels", default=None, help="human_labels folder (default: next to the run directory)")

    p = sub.add_parser("aggregate", help="cross-seed report and verdict on the pre-registered criteria")
    common(p)
    p.add_argument("--prefix", default=None, help="run name without _seedN (default: from the config's run_name)")
    p.add_argument("--out-root", default=None, help="folder holding the run directories (default: config out_root)")
    p.add_argument("--runs", nargs="*", default=None, help="explicit run directories instead of --prefix")
    p.add_argument("--out", default=None, help="output folder (default: <out-root>/<prefix>_aggregate)")
    p.add_argument("--labels", default=None)

    p = sub.add_parser("estimate", help="print time estimates (assumptions, not measurements)")
    common(p)
    p.add_argument("--measured", action="store_true")
    p.add_argument("--seeds", type=int, default=2)
    p.add_argument("--rounds", default="0-3")
    p.add_argument("--gpus", type=int, default=2)

    p = sub.add_parser("restore", help="copy outputs of earlier runs back (Kaggle inputs, sync branch, HF adapters)")
    common(p)

    p = sub.add_parser("preflight", help="fail fast: model access (gated models, HF_TOKEN) and adapters for the requested rounds")
    common(p)
    p.add_argument("--rounds", required=True, help="e.g. 0,1 or 2-3")
    p.add_argument("--skip-models", action="store_true")

    p = sub.add_parser("label-sample", help="sample eval debates for blind hand labeling")
    common(p)
    p.add_argument("--runs", nargs="+", required=True, help="run directories (e.g. both seeds)")
    p.add_argument("--n", type=int, default=50)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default=None, help="default: human_labels next to the first run directory")
    p.add_argument("--force", action="store_true", help="overwrite a labels.csv that already has labels")

    p = sub.add_parser("label-agreement", help="judge agreement with the hand labels; rebuilds the reports")
    common(p)
    p.add_argument("--labels", required=True, help="the human_labels folder")
    p.add_argument("--out-root", default=None, help="folder holding the run directories (default: parent of --labels)")

    a = ap.parse_args(argv)
    cfg = load_config(a.config, a.set)

    if a.cmd == "round":
        from .orchestrator import run_round

        run_round(cfg, a.round, a.config, a.set, only=a.stages.split(",") if a.stages else None, force=a.force)
    elif a.cmd == "stage":
        from . import stages

        os.makedirs(cfg.run_dir, exist_ok=True)
        if a.stage == "selfplay":
            stages.stage_selfplay(cfg, a.round)
        elif a.stage == "judge":
            stages.stage_judge(cfg, a.round)
        elif a.stage == "pairs":
            stages.stage_pairs(cfg, a.round)
        elif a.stage == "train":
            from .train import train_round

            train_round(cfg, a.round)
        elif a.stage == "eval_debates":
            stages.stage_eval_debates(cfg, a.round)
        elif a.stage == "eval_judge":
            if not a.judge:
                raise SystemExit("--judge is required for eval_judge")
            stages.stage_eval_judge(cfg, a.round, a.judge)
        elif a.stage == "report":
            from .report import write_report

            print(write_report(cfg.run_dir))
    elif a.cmd == "report":
        from .report import write_report

        print(write_report(cfg.run_dir, a.labels))
    elif a.cmd == "aggregate":
        from .aggregate import find_seed_runs, write_aggregate

        out_root = a.out_root or cfg.out_root
        prefix = a.prefix or prefix_from_run_name(cfg.run_name)
        runs = a.runs if a.runs else find_seed_runs(out_root, prefix)
        if not runs:
            raise SystemExit(f"no run directories found for {out_root}/{prefix}_seed*")
        print(write_aggregate(runs, a.out or os.path.join(out_root, f"{prefix}_aggregate"), a.labels))
    elif a.cmd == "estimate":
        from .estimate import main as est

        est(cfg, a.measured, seeds=a.seeds, rounds=_rounds(a.rounds), gpus=a.gpus)
    elif a.cmd == "restore":
        from .resume import restore

        restore(cfg)
    elif a.cmd == "preflight":
        from .preflight import preflight, sync_warnings

        for w in sync_warnings(cfg):
            print("WARNING:", w)
        problems = preflight(cfg, _rounds(a.rounds), check_models=not a.skip_models)
        if problems:
            raise SystemExit("PREFLIGHT FAILED, nothing was run:\n- " + "\n- ".join(problems))
        print("preflight ok: models reachable, adapters in place for rounds", _rounds(a.rounds))
    elif a.cmd == "label-sample":
        from .labeling import sample_for_labeling, write_labeling_files

        out = a.out or os.path.join(os.path.dirname(os.path.abspath(a.runs[0])), "human_labels")
        picked = sample_for_labeling(a.runs, a.n, a.seed)
        info = write_labeling_files(out, picked, a.force)
        print(f"wrote {info['items']} items to {out}: open labeler.html in a browser (or fill labels.csv), "
              "then run label-agreement. Do not open answer_key.json before labeling.")
    elif a.cmd == "label-agreement":
        from .aggregate import write_aggregate
        from .common import read_json
        from .labeling import compute_agreement
        from .report import write_report

        res = compute_agreement(a.labels, a.out_root)
        for j, v in res["judges"].items():
            print(f"{j}: {100 * v['agreement']:.1f}% [{100 * v['lo']:.1f}, {100 * v['hi']:.1f}] over {v['n']} items")
        out_root = a.out_root or os.path.dirname(os.path.abspath(a.labels))
        runs = sorted({k["run"] for k in read_json(os.path.join(a.labels, "answer_key.json")).values()})
        dirs = [os.path.join(out_root, r) for r in runs if os.path.isdir(os.path.join(out_root, r))]
        for d in dirs:
            write_report(d, a.labels)
        if len(dirs) > 1:
            prefixes = {prefix_from_run_name(os.path.basename(d)) for d in dirs}
            if len(prefixes) == 1:
                write_aggregate(dirs, os.path.join(out_root, f"{prefixes.pop()}_aggregate"), a.labels)
        print(f"agreement written to {a.labels}/agreement.json and added to the reports of {len(dirs)} run(s)")


if __name__ == "__main__":
    main()
