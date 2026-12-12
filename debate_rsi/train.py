"""DPO training of one round: merge adapters 1..r-1 into the base, add a fresh LoRA, train on pairs."""
from __future__ import annotations

import inspect
import os
import time

from . import llm
from .common import log, read_jsonl, seed_everything, write_json
from .stages import log_timing


def _filter_kwargs(cls, kwargs: dict) -> dict:
    allowed = set(inspect.signature(cls).parameters) if not hasattr(cls, "__dataclass_fields__") else set(cls.__dataclass_fields__)
    dropped = [k for k in kwargs if k not in allowed]
    if dropped:
        log(f"note: {cls.__name__} does not accept {dropped}, skipping them (library version differences)")
    return {k: v for k, v in kwargs.items() if k in allowed}


def _ckpt_kwargs(cls, on: bool) -> dict:
    # transformers 5 renamed gradient_checkpointing to activation_checkpointing
    f = cls.__dataclass_fields__
    if "activation_checkpointing" in f:
        return {"activation_checkpointing": on, "activation_checkpointing_kwargs": {"use_reentrant": False}}
    return {"gradient_checkpointing": on, "gradient_checkpointing_kwargs": {"use_reentrant": False}}


def _warmup_kwargs(cls) -> dict:
    f = cls.__dataclass_fields__
    return {"warmup_ratio": 0.1} if "warmup_ratio" in f else {"warmup_steps": 0.1}


def train_round(cfg, r: int) -> None:
    import torch
    from datasets import Dataset
    from peft import LoraConfig
    from trl import DPOConfig, DPOTrainer

    assert r >= 1
    seed_everything(cfg.seed + r)
    t0 = time.time()
    llm.reset_stats()
    rd = cfg.round_dir(r)
    pairs = read_jsonl(os.path.join(rd, "pairs.jsonl"))
    if len(pairs) < cfg.min_pairs:
        raise SystemExit(f"{len(pairs)} pairs < min_pairs={cfg.min_pairs}")
    ds = Dataset.from_list([{"prompt": p["prompt"], "chosen": p["chosen"], "rejected": p["rejected"]} for p in pairs])
    tok = llm.load_tokenizer(cfg.debater_model)
    # Policy of the previous round becomes the frozen reference: with PEFT, TRL uses the model with the
    # adapter disabled as the reference, and that equals base + adapters 1..r-1 merged.
    model = llm.load_policy(cfg, r - 1, 0)
    model.config.use_cache = False
    on_gpu = llm.cuda_count() > 0
    fp16 = on_gpu and cfg.debater_dtype == "float16"
    peft_config = LoraConfig(
        r=cfg.lora_r, lora_alpha=cfg.lora_alpha, lora_dropout=cfg.lora_dropout,
        target_modules="all-linear", task_type="CAUSAL_LM",
    )
    args_kwargs = dict(
        output_dir=os.path.join(rd, "dpo_tmp"),
        per_device_train_batch_size=cfg.train_batch_size,
        gradient_accumulation_steps=cfg.grad_accum,
        learning_rate=cfg.learning_rate,
        num_train_epochs=cfg.dpo_epochs,
        max_steps=cfg.dpo_max_steps,
        beta=cfg.beta,
        max_length=cfg.max_length,
        **_ckpt_kwargs(DPOConfig, cfg.gradient_checkpointing),
        fp16=fp16,
        bf16=False,
        logging_steps=1,
        save_strategy="no",
        report_to="none",
        seed=cfg.seed + r,
        use_cpu=not on_gpu,
        lr_scheduler_type="cosine",
        **_warmup_kwargs(DPOConfig),
        dataset_num_proc=1,
        remove_unused_columns=False,
    )
    args = DPOConfig(**_filter_kwargs(DPOConfig, args_kwargs))
    trainer_kwargs = dict(model=model, args=args, train_dataset=ds, peft_config=peft_config)
    sig = inspect.signature(DPOTrainer.__init__).parameters
    trainer_kwargs["processing_class" if "processing_class" in sig else "tokenizer"] = tok
    trainer = DPOTrainer(**trainer_kwargs)
    # fp16 AMP needs fp32 trainable weights. PEFT normally does this; make sure.
    for p in trainer.model.parameters():
        if p.requires_grad and p.dtype == torch.float16:
            p.data = p.data.float()
    trainer.train()
    ad = cfg.adapter_dir(r)
    os.makedirs(ad, exist_ok=True)
    trainer.model.save_pretrained(ad)
    write_json(os.path.join(rd, "train_log.json"), {"n_pairs": len(pairs), "log_history": trainer.state.log_history})
    log_timing(cfg, "train", r, t0, {"pairs": len(pairs)})
