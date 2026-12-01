"""Optional: score saved samples with an open process reward model (learned verifier).

Uses Qwen/Qwen2.5-Math-PRM-7B (Zhang et al., 2025, "The Lessons of Developing Process
Reward Models in Mathematical Reasoning"). Following its model card, each response is
split into steps on blank lines, a "<extra_0>" token is appended after every step, and
the PRM's positive-class probability at each separator is that step's reward.
A response's score is the minimum step reward (also saved: last step and product).

Resumable, one line per problem in results/<model>/prm_scores.jsonl.

Memory: the PRM is ~7.6B parameters. bfloat16 needs ~16 GB (A100/L4). On a 16 GB T4 use
--load-in-4bit (needs bitsandbytes). Use --max-samples to score only the first k
samples of each problem; analysis then restricts best-of-N to those k.

Example:
    python score_prm.py --model base --max-samples 16 --load-in-4bit
"""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

from common import DEFAULT_RESULTS, MODELS, SYSTEM_PROMPT, append_jsonl, done_problem_ids, iter_jsonl, \
    load_math500, samples_path

PRM_ID = "Qwen/Qwen2.5-Math-PRM-7B"
STEP_SEP = "<extra_0>"


def prm_path(results_dir: Path, model_key: str) -> Path:
    return Path(results_dir) / model_key / "prm_scores.jsonl"


def split_steps(text: str) -> list[str]:
    steps = [s.strip() for s in text.split("\n\n")]
    steps = [s for s in steps if s]
    return steps or [text.strip() or "(empty)"]


def build_conversation(tokenizer, question: str, response: str) -> str:
    steps = split_steps(response)
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
        {"role": "assistant", "content": STEP_SEP.join(steps) + STEP_SEP},
    ]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)


def aggregate(step_scores: list[float]) -> dict:
    if not step_scores:
        return {"min": 0.0, "last": 0.0, "prod": 0.0}
    return {"min": min(step_scores), "last": step_scores[-1],
            "prod": math.exp(sum(math.log(max(s, 1e-9)) for s in step_scores))}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", choices=sorted(MODELS), required=True, help="whose samples to score")
    ap.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS)
    ap.add_argument("--max-samples", type=int, default=16, help="score the first k samples per problem")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--max-length", type=int, default=4096)
    ap.add_argument("--load-in-4bit", action="store_true")
    a = ap.parse_args()

    import torch
    import torch.nn.functional as F
    from transformers import AutoModel, AutoTokenizer

    src = samples_path(a.results_dir, a.model)
    out = prm_path(a.results_dir, a.model)
    done = done_problem_ids(out)
    questions = {r["unique_id"]: r["problem"] for r in load_math500()}
    todo = [r for r in iter_jsonl(src) if r["problem_id"] not in done]
    if todo and "texts" not in todo[0]:
        raise SystemExit("samples were saved with --no-save-text; nothing to score")
    print(f"[prm:{a.model}] {len(done)} done, {len(todo)} to go")
    if not todo:
        return

    tok = AutoTokenizer.from_pretrained(PRM_ID, trust_remote_code=True)
    kw = dict(device_map="auto", trust_remote_code=True)
    if a.load_in_4bit:
        from transformers import BitsAndBytesConfig
        kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16,
                                                       bnb_4bit_quant_type="nf4")
    else:
        major, _ = torch.cuda.get_device_capability()
        kw["torch_dtype"] = torch.bfloat16 if major >= 8 else torch.float16
    model = AutoModel.from_pretrained(PRM_ID, **kw).eval()
    sep_id = tok.encode(STEP_SEP)[0]
    tok.padding_side = "right"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    t0 = time.time()
    for n_done, rec in enumerate(todo, 1):
        q = questions[rec["problem_id"]]
        texts = rec["texts"][: a.max_samples]
        all_steps = []
        for b in range(0, len(texts), a.batch_size):
            convs = [build_conversation(tok, q, t) for t in texts[b : b + a.batch_size]]
            enc = tok(convs, return_tensors="pt", padding=True, truncation=True, max_length=a.max_length)
            enc = {k: v.to(model.device) for k, v in enc.items()}
            with torch.no_grad():
                logits = model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"])[0]
            probs = F.softmax(logits.float(), dim=-1)[..., 1]          # (B, L) positive-class prob
            mask = (enc["input_ids"] == sep_id) & enc["attention_mask"].bool()
            for i in range(probs.shape[0]):
                all_steps.append(probs[i][mask[i]].tolist())
        aggs = [aggregate(s) for s in all_steps]
        append_jsonl(out, [{
            "problem_id": rec["problem_id"],
            "n_scored": len(texts),
            "step_scores": all_steps,
            "min": [x["min"] for x in aggs],
            "last": [x["last"] for x in aggs],
            "prod": [x["prod"] for x in aggs],
        }])
        if n_done % 10 == 0:
            print(f"[prm:{a.model}] {n_done}/{len(todo)} | {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
