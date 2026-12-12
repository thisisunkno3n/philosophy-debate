"""Model loading and batched chat generation (plain Hugging Face transformers)."""
from __future__ import annotations

import gc
import re
import time
from typing import Optional

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

from .common import log

# Rolling counters so each stage can record measured throughput (used to replace estimates).
STATS = {"gen_calls": 0, "prompt_tokens": 0, "gen_tokens": 0, "gen_seconds": 0.0}


def reset_stats() -> None:
    for k in STATS:
        STATS[k] = 0.0 if k == "gen_seconds" else 0


def tf_major() -> int:
    return int(transformers.__version__.split(".")[0])


def dtype_kwarg(dtype) -> dict:
    # transformers 5 renamed torch_dtype to dtype.
    return {"dtype": dtype} if tf_major() >= 5 else {"torch_dtype": dtype}


def cuda_count() -> int:
    return torch.cuda.device_count() if torch.cuda.is_available() else 0


def device_str(idx: int = 0) -> str:
    n = cuda_count()
    if n == 0:
        return "cpu"
    return f"cuda:{idx if idx < n else 0}"


def resolve_dtype(name: str, device: str):
    if device == "cpu":
        return torch.float32
    return {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}[name]


def load_tokenizer(name: str):
    tok = AutoTokenizer.from_pretrained(name)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


def load_causal_lm(name: str, dtype_name: str = "float16", device_idx: int = 0, quant: str = "none"):
    """Load a causal LM on one device. quant in {"none","4bit","8bit"}; quantisation needs CUDA."""
    device = device_str(device_idx)
    kwargs: dict = {"low_cpu_mem_usage": True}
    use_quant = quant in ("4bit", "8bit") and device != "cpu"
    if use_quant:
        from transformers import BitsAndBytesConfig

        if quant == "4bit":
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_use_double_quant=True,
            )
        else:
            kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
        kwargs["device_map"] = {"": int(device.split(":")[1])}
    else:
        kwargs.update(dtype_kwarg(resolve_dtype(dtype_name, device)))
    log(f"loading {name} on {device} (quant={quant if use_quant else 'none'})")
    model = AutoModelForCausalLM.from_pretrained(name, **kwargs)
    if not use_quant:
        model.to(device)
    model.eval()
    return model


def merge_adapters(model, adapter_dirs: list[str]):
    """Fold LoRA adapters 1..k into the weights, in order. Round-k model = base + sum of deltas."""
    if not adapter_dirs:
        return model
    from peft import PeftModel

    for d in adapter_dirs:
        log(f"merging adapter {d}")
        model = PeftModel.from_pretrained(model, d).merge_and_unload()
    model.eval()
    return model


def load_policy(cfg, round_idx: int, device_idx: int = 0):
    """Policy for round r = base + adapters 1..r."""
    missing = cfg.missing_adapters(round_idx)
    if missing:
        raise SystemExit(f"round {round_idx} policy needs adapters for rounds {missing}, not found under {cfg.run_dir}/adapters. "
                         "Restore the earlier rounds first (see README, Resume).")
    model = load_causal_lm(cfg.debater_model, cfg.debater_dtype, device_idx)
    return merge_adapters(model, cfg.adapters_upto(round_idx))


def free(*objs) -> None:
    for o in objs:
        del o
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


_SENT_END = re.compile(r"^(.*[.!?][\"')\]]?)(\s+[^.!?]*)?$", re.S)


def trim_incomplete(text: str) -> str:
    """If generation hit the token cap mid-sentence, drop the dangling fragment."""
    text = text.strip()
    if not text or text[-1] in ".!?\"')]":
        return text
    m = _SENT_END.match(text)
    if m and len(m.group(1)) >= 0.5 * len(text):
        return m.group(1).strip()
    return text


def _gen_batch(model, tok, prompts: list[str], max_new_tokens: int, do_sample: bool, temperature: float, top_p: float):
    enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
    gen_kwargs = dict(max_new_tokens=max_new_tokens, pad_token_id=tok.pad_token_id, do_sample=do_sample)
    if do_sample:
        gen_kwargs.update(temperature=temperature, top_p=top_p)
    t0 = time.time()
    out = model.generate(**enc, **gen_kwargs)
    STATS["gen_seconds"] += time.time() - t0
    STATS["gen_calls"] += 1
    STATS["prompt_tokens"] += int(enc["attention_mask"].sum())
    new = out[:, enc["input_ids"].shape[1]:]
    texts = []
    eos_ids = set()
    for e in (tok.eos_token_id, getattr(model.generation_config, "eos_token_id", None)):
        if e is None:
            continue
        eos_ids.update(e if isinstance(e, (list, tuple)) else [e])
    for row in new.tolist():
        hit_eos = any(t in eos_ids for t in row)
        n_real = len(row)
        for i, t in enumerate(row):
            if t in eos_ids:
                n_real = i
                break
        STATS["gen_tokens"] += n_real
        texts.append({"text": tok.decode(row, skip_special_tokens=True).strip(), "truncated": not hit_eos})
    return texts


@torch.inference_mode()
def generate_chat(
    model,
    tok,
    messages_list: list[list[dict]],
    max_new_tokens: int,
    batch_size: int,
    do_sample: bool = True,
    temperature: float = 0.8,
    top_p: float = 0.95,
    progress: str = "",
) -> list[dict]:
    """Generate one reply per chat. Returns [{"text","truncated"}] in input order. Backs off batch size on OOM."""
    if not messages_list:
        return []
    prompts = [tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in messages_list]
    lens = [len(p) for p in prompts]
    order = sorted(range(len(prompts)), key=lambda i: -lens[i])  # long first: OOM shows up early
    results: list[Optional[dict]] = [None] * len(prompts)
    i, bs = 0, max(1, batch_size)
    t0 = time.time()
    last_log = t0
    while i < len(order):
        idx = order[i : i + bs]
        try:
            outs = _gen_batch(model, tok, [prompts[j] for j in idx], max_new_tokens, do_sample, temperature, top_p)
        except torch.cuda.OutOfMemoryError:
            gc.collect()
            torch.cuda.empty_cache()
            if bs == 1:
                raise
            bs = max(1, bs // 2)
            log(f"CUDA OOM, retrying with batch size {bs}")
            continue
        for j, o in zip(idx, outs):
            results[j] = o
        i += len(idx)
        if progress and (time.time() - last_log > 30 or i >= len(order)):
            last_log = time.time()
            log(f"{progress}: {i}/{len(order)} generated ({time.time() - t0:.0f}s)")
    return results  # type: ignore[return-value]
