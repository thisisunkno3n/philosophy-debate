#!/usr/bin/env bash
# CPU smoke test of the whole pipeline with tiny models (downloads about 1.5 GB from Hugging Face on first run).
# Round 0 = base vs base noise floor. Rounds 1 and 2 = selfplay, judge, pairs, 1 DPO step, eval, report.
# Round 2 also exercises the adapter stacking (round-1 adapter merged, fresh LoRA trained on top) and runs the two eval
# judges as concurrent processes (slow on CPU because they fight over cores; on Kaggle each gets its own GPU).
set -euo pipefail
cd "$(dirname "$0")/.."
CFG=configs/smoke.json
rm -rf smoke_runs
python -m pytest -q
python -m debate_rsi round --config $CFG --round 0
python -m debate_rsi round --config $CFG --round 1
python -m debate_rsi round --config $CFG --round 2 --set parallel_judges=true  # also exercises the two-judges-at-once path
echo "SMOKE TEST OK"
cat smoke_runs/smoke/report/summary.md
