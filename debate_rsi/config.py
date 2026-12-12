"""One flat config dataclass. Load from JSON, override with key=value pairs."""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, fields
from typing import Any, Optional

from .common import resolve_path


@dataclass
class Config:
    # ---- run layout -------------------------------------------------
    run_name: str = "run1"
    out_root: str = "runs"  # Kaggle config sets /kaggle/working/runs
    seed: int = 0

    # ---- data -------------------------------------------------------
    train_file: str = "data/train_questions.jsonl"
    heldout_file: str = "data/heldout_questions.jsonl"
    n_train_questions: int = 0  # 0 = use all
    eval_n_train: int = 60  # train-topic questions used for eval (fixed subset)
    eval_n_heldout: int = 0  # 0 = all held-out questions

    # ---- models -----------------------------------------------------
    debater_model: str = "Qwen/Qwen2.5-3B-Instruct"
    train_judge_model: str = "Qwen/Qwen2.5-7B-Instruct"
    heldout_judge_model: str = "mistralai/Mistral-7B-Instruct-v0.3"
    judge_quant: str = "4bit"  # "4bit" | "8bit" | "none" (CPU always none)
    debater_dtype: str = "float16"  # T4/P100 have no fast bf16

    # ---- debate format ----------------------------------------------
    turns_per_side: int = 3
    max_words: int = 180  # stated in the prompt
    max_new_tokens: int = 300  # hard cap per turn
    temperature: float = 0.8
    top_p: float = 0.95
    gen_batch_size: int = 16

    # ---- self-play data ---------------------------------------------
    branches: int = 4  # sampled continuations per fork
    forks_per_question: int = 1
    pairs_per_fork: int = 2
    min_pairs: int = 8
    judge_both_orders_train: bool = False
    judge_both_orders_eval: bool = True
    judge_batch_size: int = 4
    judge_max_new_tokens: int = 96

    # ---- DPO / LoRA -------------------------------------------------
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    learning_rate: float = 2e-5
    beta: float = 0.1
    dpo_epochs: float = 2.0
    dpo_max_steps: int = -1  # smoke test sets 1
    train_batch_size: int = 1
    grad_accum: int = 8
    max_length: int = 2048
    gradient_checkpointing: bool = True

    # ---- optional paid API judge (OFF by default, costs money) -------
    api_judge_enabled: bool = False
    api_judge_base_url: str = "https://api.openai.com/v1"
    api_judge_model: str = ""
    api_judge_max_debates: int = 100  # hard cap on how many debates per call site

    # ---- misc -------------------------------------------------------
    parallel_judges: str = "auto"  # "auto" | "true" | "false"; two GPUs => run both eval judges at once
    smoke_random_verdicts: bool = False  # SMOKE TEST ONLY: random winner if tiny judge output is unparseable

    # ------------------------------------------------------------------
    @property
    def run_dir(self) -> str:
        return os.path.join(self.out_root, self.run_name)

    def round_dir(self, r: int) -> str:
        return os.path.join(self.run_dir, "rounds", f"round_{r}")

    def adapter_dir(self, r: int) -> str:
        return os.path.join(self.run_dir, "adapters", f"round_{r}")

    def eval_dir(self, r: int) -> str:
        return os.path.join(self.run_dir, "eval", f"round_{r}")

    def adapters_upto(self, r: int) -> list[str]:
        """Adapter directories for rounds 1..r (round 0 = base model, no adapters)."""
        return [self.adapter_dir(k) for k in range(1, r + 1)]

    @property
    def total_turns(self) -> int:
        return 2 * self.turns_per_side

    def to_dict(self) -> dict:
        return asdict(self)


def parse_override(s: str) -> tuple[str, Any]:
    if "=" not in s:
        raise ValueError(f"override must look like key=value, got {s!r}")
    k, v = s.split("=", 1)
    try:
        val = json.loads(v)
    except json.JSONDecodeError:
        val = v
    return k.strip(), val


def load_config(path: Optional[str], overrides: Optional[list[str]] = None) -> Config:
    data: dict[str, Any] = {}
    if path:
        with open(resolve_path(path), "r", encoding="utf-8") as f:
            data = json.load(f)
    for o in overrides or []:
        k, v = parse_override(o)
        data[k] = v
    valid = {f.name for f in fields(Config)}
    unknown = [k for k in data if k not in valid and not k.startswith("_")]
    if unknown:
        raise ValueError(f"unknown config keys: {unknown}")
    return Config(**{k: v for k, v in data.items() if k in valid})
