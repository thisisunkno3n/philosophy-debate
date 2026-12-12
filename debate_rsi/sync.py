"""Optional sync of run outputs. OFF by default and never fatal: every failure is logged and the run continues.

Two channels, each with its own switch:
  * sync_github: after every stage the run directory's small outputs (jsonl, json, md, png, csv, txt and
    the .done_* markers) are committed to a dedicated branch (default "runs", never main) under
    runs/<run_name>/ and pushed. Each sync starts from a fresh shallow fetch of that branch, so two
    notebooks (for example two seeds on two Kaggle accounts) can push to the same branch.
  * sync_hf_adapters: LoRA adapters go to a private Hugging Face model repo under <run_name>/adapters/round_k.
    A round-k adapter of the 3B debater is about 120 MB (fp32), above GitHub's 100 MB file limit.

The GitHub token is read from the env var named by sync_token_env. It is passed to git only through
GIT_CONFIG_* environment variables (an http.extraHeader), so it never appears on the command line, in a
remote URL, in .git/config or in any file, and it is scrubbed from every logged message.
"""
from __future__ import annotations

import base64
import fnmatch
import json
import os
import shutil
import subprocess
import tempfile
from typing import Optional

from .common import log

SYNC_PATTERNS = ("*.jsonl", "*.json", "*.md", "*.png", "*.csv", "*.txt", ".done_*")
SKIP_DIRS = {"adapters", "dpo_tmp", "__pycache__"}
STATE_FILE = ".sync_state.json"
BRANCH_README = (
    "# Run outputs\n\n"
    "This branch holds small outputs of debate self-play runs (transcripts, verdicts, reports, stage markers),\n"
    "pushed automatically by debate_rsi/sync.py. Code lives on main. LoRA adapters are not here (see README).\n"
)


class SyncError(RuntimeError):
    pass


# ------------------------------------------------------------------ helpers
def _secrets(cfg) -> list[str]:
    out = []
    for env in (cfg.sync_token_env, cfg.sync_hf_token_env):
        v = os.environ.get(env or "")
        if v:
            out += [v, base64.b64encode(f"x-access-token:{v}".encode()).decode()]
    return out


def scrub(text: str, secrets: list[str]) -> str:
    for s in secrets:
        if s:
            text = text.replace(s, "***")
    return text


def remote_url(repo: str) -> str:
    """'owner/name' means GitHub over https; anything else (URL or local path) is used as given."""
    if "://" in repo or repo.startswith(("git@", "/", ".", "file:")) or os.path.exists(repo):
        return repo
    return f"https://github.com/{repo.strip('/')}.git"


def git_env(token: Optional[str]) -> dict:
    env = dict(os.environ)
    env["GIT_TERMINAL_PROMPT"] = "0"
    if token:
        basic = base64.b64encode(f"x-access-token:{token}".encode()).decode()
        env["GIT_CONFIG_COUNT"] = "1"
        env["GIT_CONFIG_KEY_0"] = "http.https://github.com/.extraheader"
        env["GIT_CONFIG_VALUE_0"] = f"AUTHORIZATION: basic {basic}"
    return env


def _git(args: list[str], cwd: Optional[str], env: dict, timeout: int, secrets: list[str], check: bool = True):
    p = subprocess.run(["git"] + args, cwd=cwd, env=env, capture_output=True, text=True, timeout=timeout)
    if check and p.returncode != 0:
        raise SyncError(scrub(f"git {args[0]} failed ({p.returncode}): {(p.stderr or p.stdout).strip()[-400:]}", secrets))
    return p


def select_files(run_dir: str, max_mb: float) -> tuple[list[str], list[str]]:
    """Relative paths of the small outputs to sync, and the ones skipped for size."""
    keep, too_big = [], []
    for root, dirs, files in os.walk(run_dir):
        dirs[:] = [d for d in dirs if d not in SKIP_DIRS]
        for fn in files:
            if fn.endswith(".tmp") or not any(fnmatch.fnmatch(fn, p) for p in SYNC_PATTERNS):
                continue
            full = os.path.join(root, fn)
            rel = os.path.relpath(full, run_dir)
            (too_big if os.path.getsize(full) > max_mb * 1e6 else keep).append(rel)
    return sorted(keep), sorted(too_big)


def _workdir(cfg) -> str:
    return os.path.join(tempfile.gettempdir(), f"debate_rsi_sync_{cfg.run_name}")


# ------------------------------------------------------------------ GitHub branch
def push_run_outputs(cfg, message: str, attempts: int = 3) -> str:
    """Commit runs/<run_name>/ to cfg.sync_branch and push. Raises SyncError on failure."""
    if not cfg.sync_repo:
        raise SyncError("sync_repo is empty")
    token = os.environ.get(cfg.sync_token_env or "")
    url = remote_url(cfg.sync_repo)
    if url.startswith("https://") and not token:
        raise SyncError(f"env {cfg.sync_token_env} is not set")
    env, secrets, t = git_env(token), _secrets(cfg), cfg.sync_timeout_s
    files, too_big = select_files(cfg.run_dir, cfg.sync_max_file_mb)
    for rel in too_big:
        log(f"sync: skipping {rel} (over {cfg.sync_max_file_mb} MB)")
    wd = _workdir(cfg)
    branch = cfg.sync_branch
    last = ""
    for attempt in range(1, attempts + 1):
        has_branch = bool(_git(["ls-remote", "--heads", url, branch], None, env, t, secrets).stdout.strip())
        if has_branch and os.path.isdir(os.path.join(wd, ".git")):
            _git(["fetch", "--depth", "1", url, branch], wd, env, t, secrets)
            _git(["checkout", "-q", "-B", branch, "FETCH_HEAD"], wd, env, t, secrets)
            _git(["reset", "-q", "--hard", "FETCH_HEAD"], wd, env, t, secrets)
            _git(["clean", "-q", "-fdx"], wd, env, t, secrets)
        else:
            shutil.rmtree(wd, ignore_errors=True)
            os.makedirs(wd)
            _git(["init", "-q", "-b", branch], wd, env, t, secrets)
            if has_branch:
                _git(["fetch", "--depth", "1", url, branch], wd, env, t, secrets)
                _git(["checkout", "-q", "-B", branch, "FETCH_HEAD"], wd, env, t, secrets)
            else:
                with open(os.path.join(wd, "README.md"), "w", encoding="utf-8") as f:
                    f.write(BRANCH_README)
        dest = os.path.join(wd, "runs", cfg.run_name)
        shutil.rmtree(dest, ignore_errors=True)
        for rel in files:
            os.makedirs(os.path.dirname(os.path.join(dest, rel)), exist_ok=True)
            shutil.copy2(os.path.join(cfg.run_dir, rel), os.path.join(dest, rel))
        _git(["add", "-A", "."], wd, env, t, secrets)
        if _git(["diff", "--cached", "--quiet"], wd, env, t, secrets, check=False).returncode == 0:
            return "nothing new to push"
        _git(["-c", "user.name=debate-rsi sync", "-c", "user.email=debate-rsi-sync@users.noreply.github.com",
              "commit", "-q", "-m", f"{cfg.run_name}: {message}"], wd, env, t, secrets)
        p = _git(["push", "-q", url, f"HEAD:refs/heads/{branch}"], wd, env, t, secrets, check=False)
        if p.returncode == 0:
            return f"pushed {len(files)} files to {branch}"
        last = scrub((p.stderr or p.stdout).strip()[-300:], secrets)
        log(f"sync: push attempt {attempt} rejected, refetching ({last})")
    raise SyncError(f"push failed after {attempts} attempts: {last}")


def restore_from_branch(cfg, dest_run_dir: Optional[str] = None) -> int:
    """Copy runs/<run_name>/ from the sync branch into the run dir (missing files only). Raises SyncError."""
    from .resume import copy_missing

    token = os.environ.get(cfg.sync_token_env or "")
    url = remote_url(cfg.sync_repo)
    env, secrets, t = git_env(token), _secrets(cfg), cfg.sync_timeout_s
    if not _git(["ls-remote", "--heads", url, cfg.sync_branch], None, env, t, secrets).stdout.strip():
        log(f"restore: branch {cfg.sync_branch} does not exist yet, nothing to restore")
        return 0
    tmp = tempfile.mkdtemp(prefix="debate_rsi_restore_")
    try:
        _git(["clone", "-q", "--depth", "1", "--single-branch", "--branch", cfg.sync_branch, url, tmp], None, env, t, secrets)
        src = os.path.join(tmp, "runs", cfg.run_name)
        if not os.path.isdir(src):
            log(f"restore: no runs/{cfg.run_name} on branch {cfg.sync_branch}")
            return 0
        n = copy_missing(src, dest_run_dir or cfg.run_dir)
        log(f"restore: {n} files from branch {cfg.sync_branch}")
        return n
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# ------------------------------------------------------------------ Hugging Face adapters
def _hf_api(cfg):
    from huggingface_hub import HfApi

    token = os.environ.get(cfg.sync_hf_token_env or "")
    if not token:
        raise SyncError(f"env {cfg.sync_hf_token_env} is not set")
    return HfApi(token=token)


def _read_state(cfg) -> dict:
    p = os.path.join(cfg.run_dir, STATE_FILE)
    try:
        with open(p, encoding="utf-8") as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def _write_state(cfg, state: dict) -> None:
    with open(os.path.join(cfg.run_dir, STATE_FILE), "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2)


def upload_adapters(cfg, api=None) -> list[str]:
    """Upload every complete local adapter not uploaded yet. Returns the round names uploaded."""
    from .config import adapter_present

    if not cfg.sync_hf_repo:
        raise SyncError("sync_hf_repo is empty")
    root = os.path.join(cfg.run_dir, "adapters")
    if not os.path.isdir(root):
        return []
    api = api or _hf_api(cfg)
    state = _read_state(cfg)
    done = set(state.get("hf_adapters_uploaded", []))
    todo = sorted(d for d in os.listdir(root) if d not in done and adapter_present(os.path.join(root, d)))
    if not todo:
        return []
    try:
        api.create_repo(cfg.sync_hf_repo, repo_type="model", private=True, exist_ok=True)
    except Exception as e:  # a fine-grained token may be allowed to write to the repo but not to create repos
        log(f"sync: could not create {cfg.sync_hf_repo} ({type(e).__name__}); assuming it exists")
    for d in todo:
        api.upload_folder(repo_id=cfg.sync_hf_repo, repo_type="model", folder_path=os.path.join(root, d),
                          path_in_repo=f"{cfg.run_name}/adapters/{d}", commit_message=f"{cfg.run_name}: adapter {d}")
        done.add(d)
        state["hf_adapters_uploaded"] = sorted(done)
        _write_state(cfg, state)
        log(f"sync: uploaded adapter {d} to {cfg.sync_hf_repo}")
    return todo


def restore_adapters(cfg, download=None) -> int:
    """Download <run_name>/adapters/** from the HF repo into the run dir (missing files only)."""
    from .resume import copy_missing

    if download is None:
        from huggingface_hub import snapshot_download as download
    tmp = tempfile.mkdtemp(prefix="debate_rsi_adapters_")
    try:
        token = os.environ.get(cfg.sync_hf_token_env or "") or None
        download(repo_id=cfg.sync_hf_repo, repo_type="model", local_dir=tmp, token=token,
                 allow_patterns=[f"{cfg.run_name}/adapters/*", f"{cfg.run_name}/adapters/**"])
        src = os.path.join(tmp, cfg.run_name, "adapters")
        if not os.path.isdir(src):
            return 0
        n = copy_missing(src, os.path.join(cfg.run_dir, "adapters"))
        log(f"restore: {n} adapter files from {cfg.sync_hf_repo}")
        return n
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# ------------------------------------------------------------------ entry points (never raise)
def sync_after_stage(cfg, message: str) -> dict:
    """Run the enabled sync channels. Returns {"github": ..., "hf": ...}; None means the channel is off."""
    out: dict = {"github": None, "hf": None}
    if not (cfg.sync_github or cfg.sync_hf_adapters):
        return out
    secrets = _secrets(cfg)
    if cfg.sync_hf_adapters:
        try:
            out["hf"] = upload_adapters(cfg)
        except Exception as e:
            out["hf"] = False
            log("sync: adapter upload failed, continuing: " + scrub(f"{type(e).__name__}: {e}", secrets))
    if cfg.sync_github:
        try:
            out["github"] = push_run_outputs(cfg, message)
            log(f"sync: {out['github']}")
        except Exception as e:
            out["github"] = False
            log("sync: push failed, continuing: " + scrub(f"{type(e).__name__}: {e}", secrets))
    return out


def restore_all(cfg) -> int:
    """Restore from the enabled sync channels. Never raises."""
    n = 0
    secrets = _secrets(cfg)
    if cfg.sync_github and cfg.sync_repo:
        try:
            n += restore_from_branch(cfg)
        except Exception as e:
            log("restore from branch failed: " + scrub(f"{type(e).__name__}: {e}", secrets))
    if cfg.sync_hf_adapters and cfg.sync_hf_repo:
        try:
            n += restore_adapters(cfg)
        except Exception as e:
            log("restore of adapters failed: " + scrub(f"{type(e).__name__}: {e}", secrets))
    return n
