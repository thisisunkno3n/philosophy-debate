"""Checks that should fail in the first minute of a notebook run, not hours in.

  * every configured model is downloadable with the current HF_TOKEN (gated models such as
    meta-llama/Llama-3.1-8B-Instruct need the license accepted on the model page and a token);
  * every round that is about to run has the adapters of the rounds before it (on disk or produced
    earlier in the same run).
"""
from __future__ import annotations

import os
from typing import Callable, Optional


def _fetch_config(repo_id: str, token: Optional[str]) -> None:
    from huggingface_hub import hf_hub_download

    hf_hub_download(repo_id, "config.json", token=token)


def _kinds(e: BaseException) -> set[str]:
    return {c.__name__ for c in type(e).__mro__}


def model_access_problems(models: list[str], token: Optional[str], fetch: Callable = _fetch_config) -> list[str]:
    problems = []
    for m in models:
        try:
            fetch(m, token or None)
        except Exception as e:
            k = _kinds(e)
            url = f"https://huggingface.co/{m}"
            if "GatedRepoError" in k and not token:
                problems.append(f"{m} is gated and HF_TOKEN is missing. Accept the license at {url} (logged in to Hugging Face), "
                                "create a read token at https://huggingface.co/settings/tokens, add it as a Kaggle secret named HF_TOKEN "
                                "and attach the secret to this notebook (Add-ons > Secrets).")
            elif "GatedRepoError" in k:
                problems.append(f"{m} is gated and this HF_TOKEN has no access yet. Accept the license at {url} with the same "
                                "Hugging Face account as the token and wait for the approval email (Meta approves manually). "
                                "A fine-grained token also needs 'Read access to contents of all public gated repos you can access'.")
            elif "RepositoryNotFoundError" in k:
                problems.append(f"{m} was not found (typo in the config, or HF_TOKEN is invalid).")
            else:
                problems.append(f"could not reach {m}: {type(e).__name__}: {str(e).splitlines()[0][:200]} (is Internet on?)")
    return problems


def adapter_problems(cfg, rounds: list[int]) -> list[str]:
    """Rounds run in ascending order; round r needs adapters 1..r-1 on disk or produced by an earlier round in this list."""
    produced: set[int] = set()
    problems = []
    for r in sorted(set(rounds)):
        if r >= 1:
            missing = [k for k in cfg.missing_adapters(r - 1) if k not in produced]
            if missing:
                problems.append(f"round {r} needs the adapters of rounds {missing}, which are neither in {cfg.run_dir}/adapters "
                                "nor produced earlier in this run. Add the previous notebook version's output as an input "
                                "(or enable sync so restore can fetch them), or include those rounds in ROUNDS.")
            produced.add(r)
    return problems


def sync_warnings(cfg) -> list[str]:
    """Sync never stops a run, so its problems are warnings only."""
    out = []
    if cfg.sync_github and not (cfg.sync_repo and os.environ.get(cfg.sync_token_env)):
        out.append(f"sync_github is on but sync_repo or the env var {cfg.sync_token_env} is empty: outputs will not be pushed.")
    if cfg.sync_hf_adapters and not (cfg.sync_hf_repo and os.environ.get(cfg.sync_hf_token_env)):
        out.append(f"sync_hf_adapters is on but sync_hf_repo or the env var {cfg.sync_hf_token_env} is empty: adapters will not be uploaded.")
    return out


def preflight(cfg, rounds: list[int], check_models: bool = True, fetch: Callable = _fetch_config) -> list[str]:
    """Blocking problems only (an empty list means go)."""
    problems = adapter_problems(cfg, rounds)
    if check_models:
        problems += model_access_problems(cfg.all_models(), os.environ.get("HF_TOKEN"), fetch)
    return problems
