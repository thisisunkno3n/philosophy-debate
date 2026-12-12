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

One notebook, one config cell. Set **ROUNDS**, then use **Save Version > Save & Run All (Commit)**. Needs: GPU T4 x2 (or P100),
Internet ON (phone-verified account), the code uploaded as a Kaggle Dataset. See README.md "Run it on Kaggle".

Resume: each run writes to /kaggle/working/runs/RUN_NAME. For the next round, open the next version of this notebook and add the
previous version's output as an input (Add Input > Notebook Output). Cell 4 copies it back and finished stages are skipped.
"""),
    code("""
# ---- cell 1: edit these ----
RUN_NAME = "debate_rsi_v1"
ROUNDS = [1]                 # e.g. [1], then [2, 3] on Sunday morning. Round 0 (base vs base noise floor) runs automatically before round 1.
CONFIG = "kaggle.json"       # or "kaggle_quick.json" for a smaller, faster pass
CODE_DATASET_HINT = "philosophy-debate-rsi"   # the name you gave the Kaggle Dataset that holds this repo
OVERRIDES = []               # e.g. ["n_train_questions=100", "branches=3"]
"""),
    code("""
# ---- cell 2: find the code, install pinned libraries, set cache dirs ----
import glob, os, shutil, subprocess, sys
cands = glob.glob("/kaggle/input/*/debate_rsi") + glob.glob("/kaggle/input/*/*/debate_rsi")
assert cands, "Upload the repo as a Kaggle Dataset and add it as input (see README). Looked for /kaggle/input/*/debate_rsi"
SRC = os.path.dirname(cands[0])
CODE = "/kaggle/working/code"
if os.path.exists(CODE):
    shutil.rmtree(CODE)
shutil.copytree(SRC, CODE, ignore=shutil.ignore_patterns(".git", ".venv", "smoke_runs", "__pycache__"))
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
# ---- cell 3: Hugging Face token (only needed if you swap in a gated model such as Gemma) ----
try:
    from kaggle_secrets import UserSecretsClient
    os.environ["HF_TOKEN"] = UserSecretsClient().get_secret("HF_TOKEN")
    print("HF_TOKEN loaded from Kaggle secrets")
except Exception as e:
    print("No HF_TOKEN secret (fine for the default non-gated models):", type(e).__name__)
"""),
    code("""
# ---- cell 4: restore outputs of a previous notebook version (resume) and show the time estimate ----
CFG = f"configs/{CONFIG}"
BASE_ARGS = ["--config", CFG, "--set", f"run_name={RUN_NAME!r}".replace("'", '"')] + [a for o in OVERRIDES for a in ("--set", o)]
subprocess.run([sys.executable, "-m", "debate_rsi", "restore"] + BASE_ARGS, check=True)
subprocess.run([sys.executable, "-m", "debate_rsi", "estimate"] + BASE_ARGS, check=True)
"""),
    code("""
# ---- cell 5: run the rounds. Finished stages are skipped, so re-running after a crash resumes. ----
import json
runs_dir = f"/kaggle/working/runs/{RUN_NAME}"
todo = list(ROUNDS)
if not os.path.exists(f"{runs_dir}/eval/round_0/.done_eval_judge_heldout_judge"):
    todo = [0] + todo
for r in todo:
    print("=" * 20, "ROUND", r, "=" * 20, flush=True)
    subprocess.run([sys.executable, "-m", "debate_rsi", "round", "--round", str(r)] + BASE_ARGS, check=True)
"""),
    code("""
# ---- cell 6: results ----
print(open(f"/kaggle/working/runs/{RUN_NAME}/report/summary.md").read())
print(open(f"/kaggle/working/runs/{RUN_NAME}/timings.jsonl").read())
"""),
]

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
os.makedirs(os.path.join(ROOT, "notebooks"), exist_ok=True)
with open(os.path.join(ROOT, "notebooks", "kaggle_round.ipynb"), "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=1)
print("wrote notebooks/kaggle_round.ipynb")
