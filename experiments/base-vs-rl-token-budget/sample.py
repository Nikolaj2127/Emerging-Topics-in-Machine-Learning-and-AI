"""Sample N completions per problem from one model with vLLM, grade them, save to disk.

Resumable: results are appended one line per problem to results/<model>/samples.jsonl.
Re-running the same command skips problems that are already in the file, so a
Colab/Kaggle disconnect only loses the chunk that was in flight.

Example:
    python sample.py --model base --n-problems 200 --n-samples 64
    python sample.py --model rl   --n-problems 200 --n-samples 64
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from common import (DEFAULT_RESULTS, MODELS, PROMPT_TEMPLATES, append_jsonl, done_problem_ids,
                    load_math500, samples_path, select_problems)
from grading import cluster_answers, grade


# ChatML control tokens: the end of the assistant turn, or the start of a new turn.
STOP_TOKENS = ("<|im_end|>", "<|im_start|>", "<|endoftext|>")


# --------------------------------------------------------------------------- #
# Backends
# --------------------------------------------------------------------------- #
class VLLMBackend:
    def __init__(self, hf_id: str, max_model_len: int, gpu_memory_utilization: float, dtype: str):
        import torch
        import vllm

        if dtype == "auto":
            # T4/P100 (compute capability < 8.0) have no bfloat16
            major, _ = torch.cuda.get_device_capability()
            dtype = "bfloat16" if major >= 8 else "float16"
        self.vllm = vllm
        self.llm = vllm.LLM(
            hf_id,
            dtype=dtype,
            max_model_len=max_model_len,
            gpu_memory_utilization=gpu_memory_utilization,
            enable_prefix_caching=True,
            seed=0,
        )
        # End generation at the end of the assistant turn. The base model was never trained
        # to emit <|im_end|> as EOS, so without this it keeps writing new fake "user" and
        # "assistant" turns (with their own \boxed{} answers) until max_tokens. That inflates
        # token counts and makes the last-\boxed{} extraction grade the wrong answer.
        tok = self.llm.get_tokenizer()
        self.stop_token_ids = sorted({
            i for t in STOP_TOKENS
            if isinstance(i := tok.convert_tokens_to_ids(t), int) and i != tok.unk_token_id and i >= 0
        })
        print(f"stop_token_ids: {self.stop_token_ids}")

    def generate(self, prompts: list[str], seeds: list[int], n: int, temperature: float,
                 top_p: float, max_tokens: int) -> list[list[dict]]:
        params = [
            self.vllm.SamplingParams(n=n, temperature=temperature, top_p=top_p,
                                     max_tokens=max_tokens, seed=s, stop_token_ids=self.stop_token_ids)
            for s in seeds
        ]
        outs = self.llm.generate(prompts, params)
        return [
            [{"text": o.text, "n_tokens": len(o.token_ids), "finish": o.finish_reason} for o in out.outputs]
            for out in outs
        ]


class FakeBackend:
    """CPU stand-in used by the tests: emits random boxed answers, no model needed."""

    def __init__(self, p_correct: float = 0.5, golds: dict[str, str] | None = None):
        import random
        self.rng = random.Random(0)
        self.p = p_correct
        self.golds = golds or {}

    def generate(self, prompts, seeds, n, temperature, top_p, max_tokens):
        res = []
        for prompt in prompts:
            gold = self.golds.get(prompt, "0")
            outs = []
            for _ in range(n):
                ans = gold if self.rng.random() < self.p else str(self.rng.randint(1, 5))
                k = self.rng.randint(20, max_tokens)
                outs.append({"text": "step\n\n" * 3 + f"So the answer is \\boxed{{{ans}}}.",
                             "n_tokens": k, "finish": "stop"})
            res.append(outs)
        return res


# --------------------------------------------------------------------------- #
def run(model_key: str, results_dir: Path, n_problems: int | None, subset_seed: int, n_samples: int,
        temperature: float, top_p: float, max_tokens: int, chunk_size: int, seed: int,
        backend=None, max_model_len: int = 4096, gpu_memory_utilization: float = 0.9,
        dtype: str = "auto", save_text: bool = True) -> Path:
    spec = MODELS[model_key]
    template = PROMPT_TEMPLATES[spec.template]
    problems = select_problems(load_math500(), n_problems, subset_seed)
    out_path = samples_path(results_dir, model_key)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    config = dict(model=spec.hf_id, template=spec.template, n_problems=len(problems),
                  subset_seed=subset_seed, n_samples=n_samples, temperature=temperature,
                  top_p=top_p, max_tokens=max_tokens, max_model_len=max_model_len, seed=seed,
                  stop_tokens=list(STOP_TOKENS))
    cfg_path = out_path.parent / "config.json"
    if cfg_path.exists():
        old = json.loads(cfg_path.read_text())
        if old != config:
            raise SystemExit(f"{cfg_path} was written with different settings:\n{old}\nvs\n{config}\n"
                             "Use another --results-dir or delete the old results.")
    else:
        cfg_path.write_text(json.dumps(config, indent=2))

    done = done_problem_ids(out_path)
    todo = [(i, p) for i, p in enumerate(problems) if p["unique_id"] not in done]
    print(f"[{model_key}] {len(done)} problems done, {len(todo)} to go -> {out_path}")
    if not todo:
        return out_path

    if backend is None:
        backend = VLLMBackend(spec.hf_id, max_model_len, gpu_memory_utilization, dtype)

    t0, n_tok = time.time(), 0
    for c in range(0, len(todo), chunk_size):
        chunk = todo[c : c + chunk_size]
        prompts = [template(p["problem"]) for _, p in chunk]
        # per-problem seed: fixed by the problem's position in the subset, so a resumed
        # run draws the same samples as an uninterrupted one
        seeds = [seed * 100_003 + i for i, _ in chunk]
        outs = backend.generate(prompts, seeds, n_samples, temperature, top_p, max_tokens)
        records = []
        for (i, p), samples in zip(chunk, outs):
            answers, correct = [], []
            for s in samples:
                a, ok = grade(s["text"], p["answer"])
                answers.append(a)
                correct.append(ok)
            rec = {
                "problem_id": p["unique_id"],
                "index": i,
                "level": p["level"],
                "subject": p["subject"],
                "gold": p["answer"],
                "n_tokens": [s["n_tokens"] for s in samples],
                "finish": [s["finish"] for s in samples],
                "answers": answers,
                "correct": correct,
                "cluster": cluster_answers(answers),
            }
            if save_text:
                rec["texts"] = [s["text"] for s in samples]
            records.append(rec)
            n_tok += sum(rec["n_tokens"])
        append_jsonl(out_path, records)
        el = time.time() - t0
        n_s = max(1, sum(len(r["correct"]) for r in records))
        acc = sum(sum(r["correct"]) for r in records) / n_s
        mean_len = sum(sum(r["n_tokens"]) for r in records) / n_s
        trunc = sum(f == "length" for r in records for f in r["finish"]) / n_s
        left_min = (len(todo) - c - len(chunk)) * el / (c + len(chunk)) / 60
        print(f"[{model_key}] {c + len(chunk)}/{len(todo)} problems | chunk acc {acc:.3f} | "
              f"mean {mean_len:.0f} tok/answer | truncated {trunc:.1%} | "
              f"{n_tok / max(el, 1e-9):.0f} tok/s | {el / 60:.1f} min | ~{left_min:.0f} min left")
    return out_path


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", choices=sorted(MODELS), required=True)
    ap.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS)
    ap.add_argument("--n-problems", type=int, default=200, help="seeded MATH-500 subset size (500 = all)")
    ap.add_argument("--subset-seed", type=int, default=0)
    ap.add_argument("--n-samples", type=int, default=64)
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--max-tokens", type=int, default=3000)
    ap.add_argument("--max-model-len", type=int, default=4096, help="Qwen2.5-Math context is 4096")
    ap.add_argument("--chunk-size", type=int, default=20, help="problems per vLLM call (saved after each)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.9)
    ap.add_argument("--dtype", default="auto", help="auto picks float16 on T4, bfloat16 on Ampere+")
    ap.add_argument("--no-save-text", action="store_true",
                    help="drop completion texts (smaller files, but no reward-model scoring later)")
    a = ap.parse_args()
    run(a.model, a.results_dir, a.n_problems, a.subset_seed, a.n_samples, a.temperature, a.top_p,
        a.max_tokens, a.chunk_size, a.seed, max_model_len=a.max_model_len,
        gpu_memory_utilization=a.gpu_memory_utilization, dtype=a.dtype, save_text=not a.no_save_text)


if __name__ == "__main__":
    main()
