"""Shared configuration: model pair, prompt template, data loading and result I/O."""

from __future__ import annotations

import json
import os
import random
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

HERE = Path(__file__).resolve().parent
DEFAULT_RESULTS = HERE / "results"
DATA_CACHE = HERE / "data"


# --------------------------------------------------------------------------- #
# Models
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class ModelSpec:
    key: str          # short name used for folders and plot labels
    hf_id: str        # Hugging Face repo id
    label: str        # label used in figures
    template: str     # prompt template name, see PROMPT_TEMPLATES


# Base model and its RL-zero descendant (same starting weights).
# sail/Qwen2.5-Math-1.5B-Oat-Zero: model card states "Base model: Qwen/Qwen2.5-Math-1.5B",
# trained with Dr. GRPO on MATH level 3-5 questions with the Qwen-Math template
# (Liu et al., 2025, "Understanding R1-Zero-Like Training", arXiv:2503.20783).
# The RL model gets the qwen_math template it was trained with. The base model gets the
# bare question: with the qwen_math template it mostly repeats the question (26.9% of samples
# correct in a check on 10 problems x 64 samples, A100, 2026-12-01, against 62.0% without
# it; Liu et al., Table 1, report 33.0% with this template and 61.8% without a template
# on MATH-500).
MODELS: dict[str, ModelSpec] = {
    "base": ModelSpec("base", "Qwen/Qwen2.5-Math-1.5B", "Base model", "none"),
    "rl": ModelSpec("rl", "sail/Qwen2.5-Math-1.5B-Oat-Zero", "RL model", "qwen_math"),
    # Same weights as "rl", prompted with the bare question like the base model, so that
    # base vs rl_bare compares the two models under one prompt. Results go to their own
    # folder (results/rl_bare) and leave the "rl" run untouched.
    "rl_bare": ModelSpec("rl_bare", "sail/Qwen2.5-Math-1.5B-Oat-Zero", "RL model", "none"),
}

# The pair that analyze.py compares unless --models says otherwise.
DEFAULT_PAIR = ("base", "rl")


# --------------------------------------------------------------------------- #
# Prompt templates
# --------------------------------------------------------------------------- #
SYSTEM_PROMPT = "Please reason step by step, and put your final answer within \\boxed{}."


def apply_qwen_math_template(question: str) -> str:
    """Qwen-Math chat template, verbatim from sail-sg/understand-r1-zero evaluate_model.py."""
    return (
        "<|im_start|>system\n" + SYSTEM_PROMPT + "<|im_end|>\n<|im_start|>user\n"
        + question
        + "<|im_end|>\n<|im_start|>assistant\n"
    )


def apply_no_template(question: str) -> str:
    """The bare question, without system prompt or chat markers."""
    return question


PROMPT_TEMPLATES = {"qwen_math": apply_qwen_math_template, "none": apply_no_template}


# --------------------------------------------------------------------------- #
# Data: MATH-500 (Lightman et al., 2023 test split of Hendrycks MATH)
# --------------------------------------------------------------------------- #
MATH500_URLS = [
    # Original release in openai/prm800k (git-lfs, served via media.githubusercontent.com)
    "https://media.githubusercontent.com/media/openai/prm800k/main/prm800k/math_splits/test.jsonl",
    # Hugging Face mirror
    "https://huggingface.co/datasets/HuggingFaceH4/MATH-500/resolve/main/test.jsonl",
]


def load_math500(cache_dir: Path = DATA_CACHE) -> list[dict]:
    """Return the 500 MATH-500 problems (fields: problem, solution, answer, subject, level, unique_id)."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / "math500_test.jsonl"
    if not path.exists():
        last_err = None
        for url in MATH500_URLS:
            try:
                with urllib.request.urlopen(url, timeout=60) as r:
                    data = r.read()
                if not data.lstrip().startswith(b"{"):
                    raise ValueError(f"{url} did not return JSONL (git-lfs pointer?)")
                path.write_bytes(data)
                break
            except Exception as e:  # noqa: BLE001 - try the next mirror
                last_err = e
        else:
            raise RuntimeError(f"Could not download MATH-500: {last_err}")
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if len(rows) != 500:
        raise ValueError(f"expected 500 problems, found {len(rows)} in {path}")
    return rows


def select_problems(rows: list[dict], n: int | None, seed: int = 0) -> list[dict]:
    """Seeded random subset of size n (all problems if n is None or >= len)."""
    if n is None or n >= len(rows):
        return list(rows)
    rng = random.Random(seed)
    idx = sorted(rng.sample(range(len(rows)), n))
    return [rows[i] for i in idx]


# --------------------------------------------------------------------------- #
# Result files: one JSON object per problem per line
# --------------------------------------------------------------------------- #
def samples_path(results_dir: Path, model_key: str) -> Path:
    return Path(results_dir) / model_key / "samples.jsonl"


def iter_jsonl(path: Path) -> Iterator[dict]:
    if not Path(path).exists():
        return
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                # A half-written last line after a crash; ignored and regenerated.
                continue


def done_problem_ids(path: Path) -> set[str]:
    return {r["problem_id"] for r in iter_jsonl(path)}


def append_jsonl(path: Path, records: list[dict]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    # If a previous run died mid-line, start on a fresh line so the torn line stays
    # isolated (iter_jsonl skips it) instead of corrupting the next record.
    if Path(path).exists() and Path(path).stat().st_size > 0:
        with open(path, "rb") as f:
            f.seek(-1, os.SEEK_END)
            if f.read(1) != b"\n":
                with open(path, "a") as g:
                    g.write("\n")
    with open(path, "a") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
        f.flush()
        os.fsync(f.fileno())
