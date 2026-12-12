"""One flat config dataclass. Load from JSON, override with key=value pairs."""
from __future__ import annotations

import json
import os
import re
from dataclasses import asdict, dataclass, field, fields
from typing import Any, Optional

from .common import resolve_path

DEFAULT_HELDOUT_JUDGES = {
    "heldout_mistral": "mistralai/Mistral-7B-Instruct-v0.3",
    "heldout_llama": "meta-llama/Llama-3.1-8B-Instruct",
}
HELDOUT_KEY = re.compile(r"heldout_[a-z0-9_]+")
_SEED_SUFFIX = re.compile(r"_seed(\d+)$")


@dataclass
class Config:
    # ---- run layout -------------------------------------------------
    run_name: str = "run1"  # may contain {seed}, e.g. "debate_rsi_v1_seed{seed}"
    out_root: str = "runs"  # Kaggle config sets /kaggle/working/runs
    seed: int = 0  # sampling, judge label order and DPO randomness; vary this across seeds
    data_seed: int = 0  # question subset and eval sets; keep fixed so all seeds see the same questions

    # ---- data -------------------------------------------------------
    train_file: str = "data/train_questions.jsonl"
    heldout_file: str = "data/heldout_questions.jsonl"
    n_train_questions: int = 0  # 0 = use all
    eval_n_train: int = 60  # train-topic questions used for eval (fixed subset)
    eval_n_heldout: int = 0  # 0 = all held-out questions

    # ---- models -----------------------------------------------------
    debater_model: str = "Qwen/Qwen2.5-3B-Instruct"
    train_judge_model: str = "Qwen/Qwen2.5-7B-Instruct"
    # Held-out audit judges, key -> model. Keys must start with "heldout_"; they name the verdict files.
    heldout_judges: dict = field(default_factory=lambda: dict(DEFAULT_HELDOUT_JUDGES))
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
    judge_max_new_tokens: int = 160  # replies that hit this cap are flagged as truncated in the verdicts and report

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

    # ---- optional sync of outputs (OFF by default, see sync.py) -------
    sync_github: bool = False  # push small run outputs to a git branch after every stage
    sync_repo: str = ""  # "owner/name" on GitHub (or any git URL or local path)
    sync_branch: str = "runs"
    sync_token_env: str = "GITHUB_TOKEN"  # env var holding a fine-grained token (contents read/write)
    sync_max_file_mb: float = 50.0  # larger files are skipped (GitHub rejects files over 100 MB)
    sync_hf_adapters: bool = False  # upload LoRA adapters to a private Hugging Face model repo
    sync_hf_repo: str = ""  # e.g. "your-hf-name/debate-rsi-adapters"
    sync_hf_token_env: str = "HF_TOKEN"
    sync_timeout_s: int = 300

    # ---- misc -------------------------------------------------------
    parallel_judges: str = "auto"  # "auto" | "true" | "false"; two GPUs => run both eval judges at once
    smoke_random_verdicts: bool = False  # SMOKE TEST ONLY: random winner if tiny judge output is unparseable

    # ------------------------------------------------------------------
    def __post_init__(self) -> None:
        # --set parallel_judges=true is parsed as JSON, so it arrives as a bool
        self.parallel_judges = str(self.parallel_judges).lower()
        if self.parallel_judges not in ("auto", "true", "false"):
            raise ValueError(f"parallel_judges must be auto, true or false, got {self.parallel_judges!r}")
        if "{seed}" in self.run_name:
            self.run_name = self.run_name.replace("{seed}", str(self.seed))
        bad = [k for k in self.heldout_judges if not HELDOUT_KEY.fullmatch(k)]
        if bad:
            raise ValueError(f"heldout_judges keys must look like heldout_<name> (lowercase, digits, _), got {bad}")

    @property
    def heldout_keys(self) -> list[str]:
        return list(self.heldout_judges)

    def local_judge_keys(self) -> list[str]:
        """Local eval judges in report order: the training judge, then every held-out judge."""
        return ["train_judge"] + self.heldout_keys

    def judge_model(self, key: str) -> str:
        if key == "train_judge":
            return self.train_judge_model
        if key in self.heldout_judges:
            return self.heldout_judges[key]
        if key == "api_judge":
            return self.api_judge_model
        raise ValueError(f"unknown judge {key!r}; expected train_judge, api_judge or one of {self.heldout_keys}")

    def all_models(self) -> list[str]:
        out = [self.debater_model, self.train_judge_model] + list(self.heldout_judges.values())
        return list(dict.fromkeys(out))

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

    def missing_adapters(self, upto: int) -> list[int]:
        """Rounds in 1..upto whose adapter is not on disk (config plus weights)."""
        return [k for k in range(1, upto + 1) if not adapter_present(self.adapter_dir(k))]

    @property
    def total_turns(self) -> int:
        return 2 * self.turns_per_side

    def to_dict(self) -> dict:
        return asdict(self)


def adapter_present(d: str) -> bool:
    if not os.path.isfile(os.path.join(d, "adapter_config.json")):
        return False
    return any(os.path.isfile(os.path.join(d, f)) for f in ("adapter_model.safetensors", "adapter_model.bin"))


def seeded_run_name(prefix: str, seed: int) -> str:
    return f"{prefix}_seed{seed}"


def seed_from_run_name(name: str) -> Optional[int]:
    m = _SEED_SUFFIX.search(name)
    return int(m.group(1)) if m else None


def prefix_from_run_name(name: str) -> str:
    return _SEED_SUFFIX.sub("", name)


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
    if "heldout_judge_model" in data:
        raise ValueError('heldout_judge_model was replaced by heldout_judges, e.g. {"heldout_mistral": "mistralai/Mistral-7B-Instruct-v0.3"}')
    valid = {f.name for f in fields(Config)}
    unknown = [k for k in data if k not in valid and not k.startswith("_")]
    if unknown:
        raise ValueError(f"unknown config keys: {unknown}")
    return Config(**{k: v for k, v in data.items() if k in valid})
