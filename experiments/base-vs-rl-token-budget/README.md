# Pilot: base vs RL-zero model at matched token budgets

A small experiment for the seminar paper's discussion section. Prior comparisons of base and
RL-trained checkpoints (Yue et al., 2025; Zhang et al.) match the **number of attempts** k.
RL-trained models often write longer answers, so equal k is not equal compute. This pilot asks:

1. Does the RL model's pass@1 lead disappear at large k (a small replication of Yue et al.)?
2. Does the RL model's majority-vote lead survive when both models get the **same number of
   generated tokens** per problem?
3. (Optional) Does the picture change under a **learned verifier** (best-of-n with a process
   reward model) instead of majority voting?

It is a pilot: one model pair, one benchmark, one sampling setting. Report it as such.

## Models

| role | Hugging Face id | notes |
|---|---|---|
| base | [`Qwen/Qwen2.5-Math-1.5B`](https://huggingface.co/Qwen/Qwen2.5-Math-1.5B) | 4096-token context |
| RL-zero | [`sail/Qwen2.5-Math-1.5B-Oat-Zero`](https://huggingface.co/sail/Qwen2.5-Math-1.5B-Oat-Zero) | model card: "Base model: Qwen/Qwen2.5-Math-1.5B", Dr. GRPO on MATH level 3–5, Qwen-Math template (Liu et al., 2025, [arXiv:2503.20783](https://arxiv.org/abs/2503.20783)) |
| verifier (optional) | [`Qwen/Qwen2.5-Math-PRM-7B`](https://huggingface.co/Qwen/Qwen2.5-Math-PRM-7B) | process reward model, step scores at `<extra_0>` separators |

The **RL model** gets the **Qwen-Math chat template**, copied from the authors'
[`evaluate_model.py`](https://github.com/sail-sg/understand-r1-zero/blob/main/evaluate_model.py).
The **base model** gets the **bare question** without any template. With the Qwen-Math template it
mostly repeated the question and only 26.9% of its samples were correct in a check on 10 problems x 64 samples (2026-12-01), against 62.0% without the template; Liu et al.
(Table 1) report 33.0% with this template and 61.8% without one on MATH-500. The template is:

```
<|im_start|>system
Please reason step by step, and put your final answer within \boxed{}.<|im_end|>
<|im_start|>user
{problem}<|im_end|>
<|im_start|>assistant
```

Why this pair: the RL model starts from exactly these base weights, it is small enough for one free GPU,
and it was trained with this template (Liu et al. show a mismatched template can make a base model look
artificially weak). A SimpleRL-Zoo checkpoint could be swapped in through `MODELS` in `common.py`, but
check its template first.

### Same prompt for both models

`--model rl_bare` samples the RL model with the bare question, the prompt the base model gets.
It writes to `results/rl_bare` and leaves the `rl` run as it is. Compare it with the base model by

```
python sample.py --model rl_bare --n-problems 100 --n-samples 32
python analyze.py --models base rl_bare --out-name analysis_same_prompt
```

The RL model was trained with the Qwen-Math template, so this run evaluates it outside its
training prompt. Report it next to the `rl` run, not in place of it.

## Data

MATH-500 (the Lightman et al. 2023 test split of Hendrycks MATH), downloaded from
[`openai/prm800k`](https://github.com/openai/prm800k/blob/main/prm800k/math_splits/test.jsonl)
(Hugging Face mirror as fallback) and cached in `data/`. By default a seeded random subset of
**200 problems** (`--subset-seed 0`) is used; `--n-problems 500` uses all.

## Settings (defaults)

| setting | value | why |
|---|---|---|
| samples per problem | 64 | enough for pass@k / maj@k curves up to k = 64 |
| temperature / top-p | 0.6 / 0.95 | a common setting for sampling-based reasoning evaluation; check it against Yue et al.'s setup before citing it as matched |
| max new tokens | 3000 | Oat-Zero evaluation setting; context limit is 4096 |
| seeds | per-problem seed derived from `--seed` and the problem's position | resumed runs draw the same samples |

Every setting is written to `results/<model>/config.json`; a re-run with different settings
into the same folder is refused, so mixed runs cannot happen by accident.

## Files

| file | what it does |
|---|---|
| `common.py` | model pair, prompt template, MATH-500 loading, JSONL I/O |
| `grading.py` | last-`\boxed{}` extraction, normalisation, equivalence via [`math-verify`](https://github.com/huggingface/Math-Verify), answer clustering for voting |
| `sample.py` | vLLM sampling + grading; appends one line per problem, resumable |
| `score_prm.py` | optional PRM scoring of saved samples, resumable |
| `analyze.py` | metrics, bootstrap CIs, figures, `summary.md` |
| `make_fake_data.py` | synthetic results for testing the analysis without a GPU |
| `colab.ipynb` | the whole pipeline as a notebook |
| `tests/` | grading, estimator, resumability and end-to-end tests (CPU) |

## How to run

**Colab:** open `colab.ipynb` in Colab
([link](https://colab.research.google.com/github/Nikolaj2127/Emerging-Topics-in-Machine-Learning-and-AI/blob/main/experiments/base-vs-rl-token-budget/colab.ipynb)),
pick a GPU runtime, and run the cells top to bottom. Results go to
Google Drive, so after a disconnect you just run the cells again.

**Command line** (any machine with a CUDA GPU):

```bash
pip install -r requirements.txt
python -m pytest -q tests                     # ~10 s, CPU
python sample.py --model base                 # 200 problems x 64 samples
python sample.py --model rl
python analyze.py                             # -> results/analysis/
# optional learned verifier (restart first so vLLM frees the GPU)
python score_prm.py --model base --max-samples 16 --load-in-4bit
python score_prm.py --model rl   --max-samples 16 --load-in-4bit
python analyze.py
```

**Kaggle (2x T4):** run the two models in parallel, one per GPU:
`CUDA_VISIBLE_DEVICES=0 python sample.py --model base & CUDA_VISIBLE_DEVICES=1 python sample.py --model rl`.
Kaggle's P100 is not supported by vLLM; choose "GPU T4 x2".

## Runtime estimates

The run reported in the paper (2026-12-04, Colab T4) used **100 problems and 32 samples** per
problem, not the defaults of 200 and 64. The figures below are estimates, not measurements. The work is
200 problems x 64 samples x roughly 500–800 tokens ≈ 6–10 M generated tokens per model.

| GPU | rough vLLM throughput, 1.5B model | time per model (200 x 64) | both models |
|---|---|---|---|
| T4 (Colab free, Kaggle) | 1–2 k tokens/s | 1–3 h | 2–6 h (Kaggle 2xT4 in parallel: 1–3 h) |
| L4 (Colab Pro) | 3–5 k tokens/s | 30–60 min | 1–2 h |
| A100 | 8–15 k tokens/s | 10–20 min | 20–40 min |
| PRM scoring, 16 samples/problem, T4 4-bit | | ~1–2 h per model | |
| analysis | CPU | ~1 min | |

Run the timing cell in the notebook first (10 problems) and scale from its printed tokens/s.
If time is short, `--n-samples 32` halves the cost and still gives curves up to k = 32.

Colab free sessions stop after a few hours; because results are appended per chunk of 20 problems,
a stop loses at most one chunk.

**If vLLM fails on a T4:** newer vLLM releases occasionally drop or break support for older
(pre-Ampere) GPUs. Install an older release, for example `pip install "vllm==0.8.5"`, and use
`--dtype float16` (chosen automatically on T4).

## What the analysis reports

All figures go to `results/analysis/` as PDF (for LaTeX) and PNG; `summary.md` holds the tables.

- **`fig_pass_at_k`**: unbiased pass@k (Chen et al., 2021) for k = 1…64 with 95% bootstrap CIs over
  problems. Expected if Yue et al. replicates: RL ahead at k = 1, gap closes or reverses at large k.
- **`fig_majority_vs_tokens`** (key plot): majority-vote accuracy over n samples, plotted against the
  mean *total generated tokens* per problem rather than n.
- **`fig_budget_matched`**: majority vote when each problem gets exactly the same token budget B for both
  models (samples consumed in random order until the budget would be exceeded), with the paired
  RL − base difference and its 95% bootstrap CI. Budgets run from one typical sample up to the largest
  budget at which no problem runs out of samples.
- **`fig_prm_best_of_n`** (only after `score_prm.py`): best-of-n and PRM-weighted voting under
  Qwen2.5-Math-PRM-7B (response score = minimum step score).
- Descriptives: mean/median tokens per sample, share of answers cut off at 3000 tokens, share with no
  `\boxed{}` answer.

Grading: the last `\boxed{...}` in a completion is compared with the reference answer, first by
normalised string, then by `math-verify` (symbolic and numeric equivalence). A completion with no box
counts as wrong and does not vote. As a sanity check, all 500 MATH-500 reference solutions grade as
correct (`tests/test_grading.py`). Majority voting clusters answers by the same equivalence test, so
`0.5` and `\frac{1}{2}` vote together.

## Caveats to state in the paper

- One small model pair (1.5B) and one benchmark; effects at 7B+ or on AIME may differ.
- The RL model was trained on MATH level 3–5 questions; MATH-500 is held out from that training set but
  comes from the same distribution.
- Token budgets count generated tokens only, not prompt tokens (identical for both models).
- The PRM is itself trained on Qwen-family outputs, which may favour one model's style.
- Majority voting needs an answer-equivalence test; grading errors affect both models equally but not zero.

## References

- Chen et al. (2021), *Evaluating Large Language Models Trained on Code* (unbiased pass@k).
- Lightman et al. (2023), *Let's Verify Step by Step* (MATH-500 split).
- Liu et al. (2025), *Understanding R1-Zero-Like Training: A Critical Perspective*, arXiv:2503.20783 (Oat-Zero).
- Yue et al. (2025), *Does Reinforcement Learning Really Incentivize Reasoning Capacity in LLMs Beyond the Base Model?*
- Zhang et al. (2025), *The Lessons of Developing Process Reward Models in Mathematical Reasoning* (Qwen2.5-Math-PRM).
