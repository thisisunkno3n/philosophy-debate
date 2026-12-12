"""Write notebooks/kaggle_round.ipynb (one notebook with a ROUNDS config). Run: python scripts/make_notebook.py"""
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def md(src):
    return {"cell_type": "markdown", "metadata": {}, "source": src.strip("\n").splitlines(True)}


def code(src):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": src.strip("\n").splitlines(True)}


cells = [
    md("""
# Debate self-play RSI loop (Kaggle)

One notebook, one config cell. Set **SEED** and **ROUNDS**, then use **Save Version > Save & Run All (Commit)**. Needs: GPU T4 x2 (or P100),
Internet ON (phone-verified account), the code uploaded as a Kaggle Dataset, and a Kaggle secret HF_TOKEN with access to
meta-llama/Llama-3.1-8B-Instruct (accept Meta's license on the model page first). See README.md "Run it on Kaggle".

Resume: each run writes to /kaggle/working/runs/RUN_NAME (RUN_NAME includes the seed). For the next round, either add the previous
version's output as an input (Add Input > Notebook Output) or turn on SYNC so outputs are restored from GitHub and Hugging Face.
Cell 4 copies them back and finished stages are skipped.
"""),
    code("""
# ---- cell 1: edit these ----
SEED = 1                     # plan: two runs, SEED = 1 and SEED = 2 (same questions, different sampling and training randomness)
RUN_PREFIX = "debate_rsi_v1"
RUN_NAME = f"{RUN_PREFIX}_seed{SEED}"
ROUNDS = [1]                 # e.g. [1], then [2, 3]. Round 0 (base vs base noise floor) runs automatically before round 1.
CONFIG = "kaggle_quick.json" # or "kaggle.json" for the full-size run
CODE_DATASET_HINT = "philosophy-debate-rsi"   # part of the Kaggle Dataset name that holds this repo (used to pick it among inputs)
OVERRIDES = []               # e.g. ["n_train_questions=100", "branches=3"]

# Optional sync (off by default). Pushes small outputs to a git branch after every stage and adapters to a private
# Hugging Face model repo, so a run can be continued from another Kaggle account. Failures are logged, never fatal.
SYNC = False
GITHUB_REPO = ""             # "owner/name" of this repo; needs Kaggle secret GITHUB_TOKEN (fine-grained, this repo only, Contents read/write)
SYNC_BRANCH = "runs"         # never main
HF_ADAPTER_REPO = ""         # e.g. "your-hf-name/debate-rsi-adapters" (created private); needs HF_TOKEN with write access
"""),
    code("""
# ---- cell 2: find the code, install pinned libraries, set cache dirs ----
import glob, os, shutil, subprocess, sys
cands = sorted(set(glob.glob("/kaggle/input/*/debate_rsi") + glob.glob("/kaggle/input/*/*/debate_rsi") + glob.glob("/kaggle/input/*/*/*/debate_rsi")))
assert cands, "Upload the repo as a Kaggle Dataset and add it as input (see README). Looked for /kaggle/input/**/debate_rsi"
hinted = [c for c in cands if CODE_DATASET_HINT and CODE_DATASET_HINT in c]
if len(cands) > 1 and not hinted:
    raise SystemExit(f"Several inputs contain debate_rsi and none matches CODE_DATASET_HINT={CODE_DATASET_HINT!r}: {cands}")
SRC = os.path.dirname((hinted or cands)[0])
print("code from", SRC)
CODE = "/kaggle/working/code"
if os.path.exists(CODE):
    shutil.rmtree(CODE)
shutil.copytree(SRC, CODE, ignore=shutil.ignore_patterns(".git", ".venv", "smoke_runs", "runs", "__pycache__"))
os.chdir(CODE)
sys.path.insert(0, CODE)
# Hugging Face cache outside /kaggle/working (which is capped at about 20 GB and saved as output)
hf = "/kaggle/temp/hf" if os.path.isdir("/kaggle/temp") else "/tmp/hf"
os.environ["HF_HOME"] = hf
os.environ["TOKENIZERS_PARALLELISM"] = "false"
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", "requirements.txt"], check=True)
print(subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout)
"""),
    code("""
# ---- cell 3: secrets (never printed) and preflight: fails here, in the first minutes, if a model or adapter is missing ----
def secret(name):
    try:
        from kaggle_secrets import UserSecretsClient
        return UserSecretsClient().get_secret(name)
    except Exception:
        return None
tok = secret("HF_TOKEN")
if tok:
    os.environ["HF_TOKEN"] = tok
print("HF_TOKEN:", "set" if tok else "MISSING (meta-llama/Llama-3.1-8B-Instruct is gated, the preflight below will stop the run)")
if SYNC and GITHUB_REPO:
    gh = secret("GITHUB_TOKEN")
    if gh:
        os.environ["GITHUB_TOKEN"] = gh
    print("GITHUB_TOKEN:", "set" if gh else "MISSING (sync to GitHub will be skipped)")
del tok
CFG = f"configs/{CONFIG}"
SETS = [f"seed={SEED}", f"run_name={RUN_NAME}"] + list(OVERRIDES)
if SYNC:
    SETS += [f"sync_github={'true' if GITHUB_REPO else 'false'}", f"sync_repo={GITHUB_REPO}", f"sync_branch={SYNC_BRANCH}",
             f"sync_hf_adapters={'true' if HF_ADAPTER_REPO else 'false'}", f"sync_hf_repo={HF_ADAPTER_REPO}"]
BASE_ARGS = ["--config", CFG] + [a for s in SETS for a in ("--set", s)]
runs_dir = f"/kaggle/working/runs/{RUN_NAME}"
todo = sorted(set([0] + list(ROUNDS)))  # round 0 is skipped stage by stage once it is done
"""),
    code("""
# ---- cell 4: restore earlier outputs (Kaggle inputs, then sync branch and HF adapters if SYNC), preflight, estimate ----
subprocess.run([sys.executable, "-m", "debate_rsi", "restore"] + BASE_ARGS, check=True)
subprocess.run([sys.executable, "-m", "debate_rsi", "preflight", "--rounds", ",".join(map(str, todo))] + BASE_ARGS, check=True)
subprocess.run([sys.executable, "-m", "debate_rsi", "estimate", "--seeds", "1", "--rounds", ",".join(map(str, todo))] + BASE_ARGS, check=True)
"""),
    code("""
# ---- cell 5: run the rounds. Finished stages are skipped, so re-running after a crash resumes. ----
for r in todo:
    print("=" * 20, "ROUND", r, "=" * 20, flush=True)
    subprocess.run([sys.executable, "-m", "debate_rsi", "round", "--round", str(r)] + BASE_ARGS, check=True)
"""),
    code("""
# ---- cell 6: results ----
print(open(f"{runs_dir}/report/summary.md").read())
print(open(f"{runs_dir}/timings.jsonl").read())
"""),
]

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
os.makedirs(os.path.join(ROOT, "notebooks"), exist_ok=True)
with open(os.path.join(ROOT, "notebooks", "kaggle_round.ipynb"), "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=1)
print("wrote notebooks/kaggle_round.ipynb")
