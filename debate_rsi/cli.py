"""Command line entry points:  python -m debate_rsi <command> ..."""
from __future__ import annotations

import argparse
import os

from .config import load_config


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
    p.add_argument("--judge", default=None, choices=["train_judge", "heldout_judge", "api_judge"])

    p = sub.add_parser("report", help="rebuild runs/<run>/report from existing outputs")
    common(p)

    p = sub.add_parser("estimate", help="print time estimates (assumptions, not measurements)")
    common(p)
    p.add_argument("--measured", action="store_true")

    p = sub.add_parser("restore", help="Kaggle: copy outputs of a previous notebook version into the working dir")
    common(p)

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

        print(write_report(cfg.run_dir))
    elif a.cmd == "estimate":
        from .estimate import main as est

        est(cfg, a.measured)
    elif a.cmd == "restore":
        from .resume import restore_from_inputs

        restore_from_inputs(cfg)


if __name__ == "__main__":
    main()
