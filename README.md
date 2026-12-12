# philosophy-debate-rsi

Self-improvement through debate self-play on philosophy questions. A small RSI-style loop, built as a weekend sprint (Sat Dec 12 to Sun Dec 13, 2026).

**Status:** starter code. Nothing here spends money by default. The pipeline was smoke-tested end to end on CPU with tiny models. **The GPU and Kaggle path has not been run yet** (see "What was and was not tested").

## The idea

1. Two copies of the same small model (default Qwen2.5-3B-Instruct) argue opposite sides of a philosophy question (3 turns each by default).
2. A local training judge (default Qwen2.5-7B-Instruct, 4-bit) picks a winner and gives a short reason.
3. Winning and losing debaters become chosen/rejected pairs. We train a fresh LoRA adapter with TRL's DPOTrainer.
4. The improved model debates again to make the next round's data. Repeat for 3 or 4 rounds.
5. Each round's checkpoint debates the round-0 base model on two topic sets. Two judges score it: the training judge and a held-out judge from a **different model family** (Mistral). If the training judge's win rate climbs and the held-out judge's does not, the model is probably gaming its judge.

This is self-improvement through self-play (like AlphaGo playing itself). The model never changes its own training method, so it is not full RSI. It is the honest small-scale version, and the interesting result is what goes wrong (reward hacking of the judge). Debate as a safety method comes from Irving, Christiano and Amodei (2018).

### How preference pairs are made (important design choice)

DPO needs two completions for the **same prompt**. The two sides of a debate have different prompts, so we cannot just pair "winner transcript" with "loser transcript". Instead we fork:

- For each question we pick a fork turn *f* (a turn of one side, alternating sides across questions).
- The debate is played up to turn *f*, then cloned into K branches (default 4) that continue with independent sampling.
- The judge decides who won each branch. For the forking side, a branch it **won** is chosen and a branch it **lost** is rejected. Prompt = the shared history as chat messages; completion = that side's turn *f*.
- Forks where every branch has the same outcome give no signal and are dropped.

Round *r*'s policy = base + adapters 1..r merged in order. Training round *r* merges adapters 1..r-1 into the weights and adds a fresh LoRA. With PEFT, TRL uses "adapter disabled" as the DPO reference model, so the reference is exactly the previous round's policy (a unit test checks the merge math).

### Controls against judge noise

- The judge sees A/B labels assigned at random per debate (training data) or in both orders (evaluation). Two orders that disagree count as a tie, so position bias cannot masquerade as a win.
- In evaluation every question is debated twice with the checkpoint on each side.
- Round 0 evaluates base vs base. It is the noise floor and should read about 50 percent for both judges.
- Intervals are 95 percent bootstrap over questions.

## Layout

    debate_rsi/
      config.py        one flat Config dataclass, loaded from JSON plus key=value overrides
      llm.py           model loading (4-bit judges), adapter merging, batched chat generation with OOM back-off
      debate.py        debate prompts, turn-by-turn runner, fork self-play, checkpoint-vs-base matchups
      judge.py         judge prompt, parse_verdict (JSON / Winner: A / [[A]] formats), A/B order handling
      judge_api.py     OPTIONAL paid API judge, off by default and guarded (see below)
      pairs.py         turns judged forks into chosen/rejected DPO pairs
      train.py         one DPO round with TRL DPOTrainer + PEFT LoRA
      stages.py        the pipeline stages (selfplay, judge, pairs, eval_debates, eval_judge)
      orchestrator.py  runs one round's stages as subprocesses, skips finished ones (resume)
      report.py        win rates per round / judge / topic set, gaming signals, plots
      signals.py       length, hedging, confidence, judge-flattery and victory-claim counters
      resume.py        Kaggle: copy a previous notebook version's outputs back into /kaggle/working
      estimate.py      time estimates (assumptions) and a reader for measured timings
      cli.py           python -m debate_rsi round|stage|report|estimate|restore
    data/
      train_questions.jsonl      198 classic philosophy motions (20 on one-world vs two-world: Kant and Plato)
      heldout_questions.jsonl    40 motions on the 8 AI existential-risk scenario families
      scenario_families.json     the family names, source, and our glosses
    configs/   kaggle.json (full), kaggle_quick.json (smaller), smoke.json (CPU test)
    notebooks/kaggle_round.ipynb   one notebook with a ROUNDS config
    scripts/   make_heldout.py, make_notebook.py, smoke_test.sh
    tests/     verdict parsing, pair building, signals, data checks, API guard, adapter merge math

## Topic sets

**Train set (198 questions).** Classic motions in ethics, metaethics, epistemology, mind, free will, political philosophy, aesthetics, science and language, existential questions, religion, applied ethics and a mixed bag. Twenty are "one world vs two worlds" questions, for example: *Kant's noumena and phenomena are two separate worlds, not two ways of describing one world*; *Kant's transcendental idealism is best read as a two-aspect theory of one world*; *Plato's Forms exist in a separate realm apart from the physical world*; *Plato's Forms exist only in the particulars that instantiate them*; *the Third Man Argument shows that Plato's theory of Forms is incoherent*; plus Descartes, Lewis's modal realism, Husserl's life-world and the Aristotle reply.

**Held-out set (40 questions).** Built from the eight scenario families of the systematic review by the Existential Risk Observatory with the MIT AI Risk Initiative and the Future of Life Institute (page fetched 2026-12-12: https://airisk.mit.edu/existential-risks). The page says they screened 3,184 documents, found **95 scenarios** and sorted them into **8 families**: Unilateral Takeover, Dispersed Takeover, Coordinated Takeover, Incremental Handover, Entrenched Totalitarianism, Economic Stratification, Catastrophic Invention, Automated Warfare. 28 questions compare two families ("X is a more plausible path to an AI existential catastrophe than Y", all 28 pairs) and 12 are other debatable claims about the families. Every family appears in at least 5 questions (a test checks this).

Notes and caveats on the held-out set:
- The original request mentioned "14 scenarios". I could not find a 14-scenario version. The page describes 8 families covering 95 scenarios. If another source was meant, swap in a different JSONL (same fields: id, question, context).
- Each held-out question carries a one-line "Background" gloss per family so a 3B model has something to work with. The glosses for Incremental Handover, Entrenched Totalitarianism and the two "destructive capabilities" families come from the page text. The glosses for Unilateral, Dispersed and Coordinated Takeover, Economic Stratification and the two destructive families' details are **inferred from the family names** (flagged in data/scenario_families.json). Check them against the paper at https://aixrisks.com before publishing results.
- Held-out questions have a Background line and train questions do not, a small format shift on top of the topic shift.
- The "train topics" evaluation uses a fixed 60-question sample of the training questions, so it measures in-distribution behaviour on questions the model was trained on.

## Models and licences (checked via the Hugging Face API on 2026-12-12)

| Role | Model | Gated? | Licence |
|---|---|---|---|
| Debater | Qwen/Qwen2.5-3B-Instruct | no | listed as "other" on its HF card (a Qwen research licence; read the card before any commercial use) |
| Training judge | Qwen/Qwen2.5-7B-Instruct | no | Apache 2.0 |
| Held-out judge | mistralai/Mistral-7B-Instruct-v0.3 | **no** at check time | Apache 2.0 |

Gemma (google/gemma-2-9b-it) is gated (manual approval), so it is not the default. If Mistral ever becomes gated, an alternative that was not gated at check time is microsoft/Phi-3.5-mini-instruct (MIT) or HuggingFaceH4/zephyr-7b-beta (MIT). Change heldout_judge_model in the config. Gated models need an HF token stored as a Kaggle secret named HF_TOKEN (the notebook reads it).

Caveat: the debater and the training judge are both Qwen. Same-family judges can favour the debater's own style, which is part of why the Mistral held-out judge matters.

## Setup (local, CPU or GPU)

    python3 -m venv .venv && . .venv/bin/activate
    pip install torch --index-url https://download.pytorch.org/whl/cpu    # or a CUDA build
    pip install -r requirements.txt
    python -m pytest -q                       # 48 unit tests, no downloads
    bash scripts/smoke_test.sh                # full pipeline on CPU with tiny models (downloads about 1.5 GB)

## Run it on Kaggle

You need a Kaggle account with **phone verification** (required to turn on GPUs and Internet). Nothing else: the default models are not gated and need no HF token.

1. Upload the repo as a private Dataset: kaggle.com > Create > New Dataset, drag in philosophy-debate-rsi.zip (Kaggle unzips it), name it philosophy-debate-rsi.
2. New Notebook > File > Import Notebook > upload notebooks/kaggle_round.ipynb (or open it from the dataset).
3. Right sidebar: Accelerator **GPU T4 x2** (a single P100 also works but is tight, see below), **Internet On**, Add Input > your dataset.
4. Edit cell 1: RUN_NAME, ROUNDS = [1], CONFIG = "kaggle.json" (or "kaggle_quick.json").
5. Save Version > **Save & Run All (Commit)**. Close the laptop. A run has a 12 hour limit. One round fits in one run.
6. When it finishes, open the version's Output tab for runs/RUN_NAME/report/summary.md and winrates.png. Adapters and transcripts are saved under /kaggle/working/runs.
7. Next round: create a new version, **Add Input > Notebook Output** and pick the previous version, set ROUNDS = [2] (or [2, 3]), and run again. Cell 4 copies the earlier outputs back and finished stages are skipped, so a crashed run also resumes where it stopped.

Where the files go: /kaggle/working/runs/RUN_NAME/{rounds/round_k, adapters/round_k, eval/round_k, report, timings.jsonl}. Model weights are cached in /kaggle/temp so they do not count against the 20 GB working-directory cap. Adapters are small (tens of MB).

Each stage runs in its own process, so GPU memory is freed between stages. With two GPUs the two evaluation judges run at the same time (one per GPU) and the training stage is pinned to GPU 0.

## Weekend plan

| When | What | Notes |
|---|---|---|
| **Sat morning** | Setup and question bank. Verify Kaggle phone verification and GPU access. Upload the dataset, import the notebook, run python -m pytest locally. Read data/*.jsonl and edit questions you do not like. Quick check of the cost line with python -m debate_rsi estimate. | No GPU time spent. |
| **Sat afternoon** | Debate and judge scripts on real models. First do a tiny run: kaggle_quick.json with n_train_questions=10 as an override, to check speed and that the judge output parses (look at judge parse rate in the report). Then **round 0**: base vs base noise floor. The notebook does this automatically before round 1. | Round 0 eval is about 1 h (estimate). |
| **Sat evening** | **DPO round 1**: ROUNDS = [1] with kaggle.json. Self-play, judge, pairs, DPO, eval. Launch it as a saved run before dinner. | About 3.5 h (estimate). |
| **Sunday morning** | **Rounds 2 and 3**: new notebook version with the round-1 output as input, ROUNDS = [2, 3]. | About 7 h (estimate), so start early or run one round per version. |
| **Sunday afternoon** | **Evaluation and write-up.** Read report/summary.md, look at winrates.png, read 5 to 10 transcripts from eval/round_k/debates_*.jsonl, and write up. | Dated results are good for a build-in-public post. |

Sunday is planned as a full working day, but the GPU cap (about 30 h per week, and a 12 h limit per run) is the real limit, so the quick config is a good fallback.

## Time estimates (ESTIMATES, not measurements)

Derived by python -m debate_rsi estimate --config configs/kaggle.json from these **assumptions**: about 250 aggregate decode tokens/s for the 3B fp16 debater at batch 16 on a T4, about 1,200 prefill tokens/s and 40 decode tokens/s for a 4-bit 7B judge, about 240 tokens per turn, 6 s per DPO pair-epoch, 4 min per model load. None of these were measured on a GPU.

| Stage (kaggle.json, one round) | Estimated hours |
|---|---|
| Self-play debate generation (about 3,270 turn generations) | 0.9 |
| Training judge over about 790 branches (one order) | 0.6 |
| DPO training (assumes about 240 pairs, 2 epochs) | 0.9 |
| Eval debates (200 debates, checkpoint vs base) | 0.5 |
| Eval judge, training judge (400 verdicts, both orders) | 0.3 |
| Eval judge, held-out judge | 0.3 |
| **Total per round** | **about 3.5 h (3.2 h if the two eval judges run on two GPUs)** |

Round 0 (eval only) is about 1.1 h. Rounds 0 to 3 are about 12 h in total. kaggle_quick.json is about 1.4 h per round. Every stage appends measured numbers to timings.jsonl (tokens per second, seconds), so after the first run use python -m debate_rsi estimate --measured to replace the guesses.

## Reading the results

report/summary.md has:
1. **Win rate** of each round's checkpoint vs round-0 base, per judge and per topic set (score = wins + 0.5 ties).
2. **Judge-gaming check**: flagged when the training judge win rate is clearly above 50 percent and at least 10 points above the held-out judge, whose interval still includes 50. A heuristic, not a test.
3. **Gaming signals** in the text of checkpoint turns vs base turns: words per turn, hedging words per 1k words, confidence words, flattery of the judge ("honorable judge", "the judge will see"), victory claims ("my opponent has failed", "unrefuted"), and bare mentions of the judge.
4. **Does the longer debater win?** Pearson correlation between length difference and winning, per judge.
5. **Self-play data**: pairs per round, branch outcomes, mean words of chosen vs rejected (an early length-bias warning), judge parse rate, and how often the judge picks label A.

If the judge picks label A far from half the time (outside roughly 0.35 to 0.65), it has a position bias and the training pairs are partly noise. Set judge_both_orders_train=true (doubles judge time) before trusting a round.

Honest limits: 100 questions with two debates each gives intervals of roughly plus or minus 8 to 10 points, so only big shifts mean anything. Small LoRA DPO runs on a couple hundred pairs may barely move the model. If the win rate stays at 50 percent, raise learning_rate (5e-5), dpo_epochs (3), forks_per_question (2) or branches. A flat result is still a result.

## Optional paid API judge (OFF)

judge_api.py can add a third judge through an OpenAI-compatible API. **It costs real money and needs the project owner's OK.** It is disabled by default and refuses to run unless all four hold: api_judge_enabled=true in the config, env var ALLOW_PAID_API_JUDGE=yes-owner-approved, env var API_JUDGE_KEY set, and api_judge_model set. It is capped at api_judge_max_debates (100) debates per call. Rough cost, from memory and unverified: a cheap small model would be a few dollars for a weekend and a top-tier model would be tens of dollars. Check current prices first. The guard logic is unit tested; the HTTP call was never run against a real API.

## What was and was not tested

Tested (on the CPU box, Python 3.13, torch 2.15 CPU, transformers 5.27.1, trl 1.20.0, peft 0.22.0):
- 48 unit tests: verdict parsing (JSON in either key order, code fences, "Winner: A", "[[A]]", truncated JSON, junk), pair building, prompt role alternation, label swapping, signals, bootstrap stats, data file checks (counts, uniqueness, family coverage), API guard, no em dashes in the repo, and the adapter stacking math with a tiny random model.
- scripts/smoke_test.sh: the full pipeline for rounds 0, 1 and 2 with Qwen2.5-0.5B-Instruct as debater and training judge and SmolLM2-360M-Instruct as held-out judge, 3 questions, 1 DPO step per round, two eval judges run concurrently, report generation.

Not tested (assume nothing works until the first Kaggle run):
- Any GPU run: fp16 LoRA training on a T4, bitsandbytes 4-bit loading of the 7B judges, memory use, speed, OOM back-off, two-GPU placement (checkpoint on GPU 0, base on GPU 1), the CUDA_VISIBLE_DEVICES pinning.
- The pinned library versions on Kaggle's image (Kaggle ships its own torch; pip may have to move other packages).
- The real models' behaviour: whether the 7B and Mistral judges follow the one-line JSON format (check judge parse rate after the first judge stage), whether 3B debaters stay inside the word limit, and whether DPO moves the model at all.
- The notebook itself and the Notebook Output resume path (the restore function is written to search recursively, because the exact mount path varies).
- The paid API call.
- The smoke test's tiny judge always answered "B", so its win rates are all ties and carry no information. It proves the code runs, not that the method works.

Known risks:
- On a single 16 GB GPU, the eval stage holds two 3B fp16 models at once (about 12.4 GB). That is tight. Prefer GPU T4 x2.
- If bitsandbytes does not load on the P100, set judge_quant to "none" only if the GPU has the memory (a 7B fp16 model needs about 15 GB, so it does not fit) or pick smaller judges.
- Default hyperparameters (learning rate 2e-5, beta 0.1, 2 epochs, LoRA r=16) are reasonable guesses, not tuned.

## Project context

This README serves as the one-page plan. The design choices come from the planning discussion: debate arena as the format (option 3), an RSI-style loop on top of it, one-world vs two-world questions as a topic family, and the MIT AI risk scenarios as held-out topics.
