"""Resume: bring back a previous run's outputs before running more rounds.

Sources, in order (files already present locally are never overwritten):
  1. Kaggle "Notebook Output" inputs mounted under /kaggle/input.
  2. The sync branch on GitHub (if sync_github is on), via a shallow git clone of that branch.
  3. The Hugging Face adapter repo (if sync_hf_adapters is on).
"""
from __future__ import annotations

import glob
import os
import shutil

from .common import log


def copy_missing(src: str, dst: str) -> int:
    copied = 0
    for root, _, files in os.walk(src):
        rel = os.path.relpath(root, src)
        for fn in files:
            if rel.split(os.sep)[0] == ".git":
                continue
            out = os.path.normpath(os.path.join(dst, rel, fn))
            if not os.path.exists(out):
                os.makedirs(os.path.dirname(out), exist_ok=True)
                shutil.copy2(os.path.join(root, fn), out)
                copied += 1
    return copied


def restore_from_inputs(cfg, input_root: str = "/kaggle/input") -> int:
    """Find every <input_root>/**/runs/<run_name> and copy files that are missing locally.
    Kaggle mounts "Notebook Output" inputs at a path whose exact shape varies, so search recursively."""
    copied = 0
    seen = set()
    for src in glob.glob(os.path.join(input_root, "**", "runs", cfg.run_name), recursive=True):
        if src in seen or os.path.abspath(src) == os.path.abspath(cfg.run_dir):
            continue
        seen.add(src)
        log(f"restoring previous outputs from {src}")
        copied += copy_missing(src, cfg.run_dir)
    log(f"restored {copied} files from {len(seen)} input source(s)")
    return copied


def restore(cfg, input_root: str = "/kaggle/input") -> int:
    from .sync import restore_all

    n = restore_from_inputs(cfg, input_root) if os.path.isdir(input_root) else 0
    return n + restore_all(cfg)
