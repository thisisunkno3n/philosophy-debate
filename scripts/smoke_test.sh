#!/usr/bin/env bash
# CPU smoke test of the whole pipeline with tiny models (downloads about 1.8 GB from Hugging Face on first run).
# Round 0 = base vs base noise floor. Rounds 1 and 2 = selfplay, judge, pairs, 1 DPO step, eval, report.
# Round 2 also exercises the adapter stacking (round-1 adapter merged, fresh LoRA trained on top) and runs the three eval
# judges in parallel waves of two (slow on CPU because they fight over cores; on Kaggle each gets its own GPU).
# Sync is pointed at a local bare git repo, so the push to the "runs" branch and the restore from it are real.
set -euo pipefail
cd "$(dirname "$0")/.."
CFG=configs/smoke.json
RUN=smoke_runs/smoke_seed0
rm -rf smoke_runs
mkdir -p smoke_runs
git init -q --bare -b main smoke_runs/remote.git
SYNC=(--set sync_github=true --set "sync_repo=$PWD/smoke_runs/remote.git")
python -m pytest -q

echo "== preflight: model access, and a fail-fast check that round 3 cannot start without adapters 1 and 2"
python -m debate_rsi preflight --config $CFG --rounds 0-2
if python -m debate_rsi preflight --config $CFG --rounds 3 --skip-models 2>/dev/null; then echo "preflight should have failed"; exit 1; fi
if python -m debate_rsi round --config $CFG --round 3 2>/dev/null; then echo "round 3 should have refused to start"; exit 1; fi

python -m debate_rsi round --config $CFG "${SYNC[@]}" --round 0
python -m debate_rsi round --config $CFG "${SYNC[@]}" --round 1
python -m debate_rsi round --config $CFG "${SYNC[@]}" --round 2 --set parallel_judges=true 2>&1 | tee smoke_runs/round2.log
grep -q "RUN (parallel, GPU 1)" smoke_runs/round2.log  # the eval judges really ran in parallel waves

echo "== sync: the runs branch has the outputs, main is untouched, restore rebuilds them in an empty folder"
git --git-dir smoke_runs/remote.git ls-tree -r --name-only runs | grep -q "runs/smoke_seed0/eval/round_2/.done_eval_debates"
test -z "$(git --git-dir smoke_runs/remote.git branch --list main)"
python -m debate_rsi restore --config $CFG "${SYNC[@]}" --set out_root=smoke_runs/second_account
test -f smoke_runs/second_account/smoke_seed0/report/summary.md

echo "== hand labels (random here), agreement, cross-seed report"
python -m debate_rsi label-sample --runs $RUN --n 12
python - <<'PY'
import csv, random
p = "smoke_runs/human_labels/labels.csv"
rows = list(csv.reader(open(p)))
rng = random.Random(0)
for r in rows[1:]:
    r[1] = rng.choice(["A", "B", "tie"])
csv.writer(open(p, "w", newline="")).writerows(rows)
PY
python -m debate_rsi label-agreement --labels smoke_runs/human_labels
python -m debate_rsi aggregate --config $CFG --out-root smoke_runs
grep -q "Judge validity" $RUN/report/summary.md
echo "SMOKE TEST OK"
cat $RUN/report/summary.md
