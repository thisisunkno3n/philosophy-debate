"""Kaggle resume: copy a previous notebook version's outputs (mounted under /kaggle/input) into the working dir."""
from __future__ import annotations

import glob
import os
import shutil

from .common import log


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
        for root, _, files in os.walk(src):
            rel = os.path.relpath(root, src)
            for fn in files:
                dst = os.path.join(cfg.run_dir, rel, fn)
                if not os.path.exists(dst):
                    os.makedirs(os.path.dirname(dst), exist_ok=True)
                    shutil.copy2(os.path.join(root, fn), dst)
                    copied += 1
    log(f"restored {copied} files from {len(seen)} source(s)")
    return copied
