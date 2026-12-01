"""Write synthetic results in the same format as sample.py, to test the analysis without a GPU.

The fake "base" model is less accurate per sample but has broader coverage and shorter
answers; the fake "rl" model is more accurate per sample, more concentrated and longer.
The numbers mean nothing; they only exercise the pipeline.

    python make_fake_data.py --out /tmp/fake_results && python analyze.py --results-dir /tmp/fake_results
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from common import append_jsonl, samples_path
from grading import cluster_answers, grade


def fake_model(rng, n_problems, n_samples, skill, sharpness, mean_len, prm=False):
    recs, prm_recs = [], []
    for p in range(n_problems):
        gold = str(p + 10)
        difficulty = rng.uniform(-3, 3)
        logit = skill - difficulty
        p_correct = 1 / (1 + np.exp(-sharpness * logit))
        wrong_pool = [str(p + 1000 + j) for j in range(int(rng.integers(2, 8)))]
        texts, toks, finish = [], [], []
        for _ in range(n_samples):
            u = rng.random()
            if u < 0.03:
                ans_text = "I am not sure."  # no boxed answer
            else:
                ans = gold if rng.random() < p_correct else rng.choice(wrong_pool)
                # equivalent surface forms exercise the clustering
                if ans == gold and rng.random() < 0.2:
                    ans = f"{gold}.0"
                ans_text = f"Thus the answer is $\\boxed{{{ans}}}$."
            n_tok = int(max(30, rng.lognormal(np.log(mean_len), 0.4)))
            fin = "length" if n_tok > 3000 else "stop"
            n_tok = min(n_tok, 3000)
            if fin == "length":
                ans_text = "..."
            texts.append("Step 1.\n\nStep 2.\n\n" + ans_text)
            toks.append(n_tok)
            finish.append(fin)
        answers, correct = zip(*[grade(t, gold) for t in texts])
        pid = f"fake/{p}.json"
        recs.append({"problem_id": pid, "index": p, "level": int(rng.integers(1, 6)), "subject": "Fake",
                     "gold": gold, "n_tokens": toks, "finish": finish, "answers": list(answers),
                     "correct": list(correct), "cluster": cluster_answers(list(answers)), "texts": texts})
        if prm:
            # noisy verifier: correct samples score higher on average
            s = np.clip(np.array(correct, float) * 0.4 + rng.normal(0.4, 0.2, n_samples), 0, 1)[:16]
            prm_recs.append({"problem_id": pid, "n_scored": len(s), "step_scores": [[float(x)] for x in s],
                             "min": s.tolist(), "last": s.tolist(), "prod": s.tolist()})
    return recs, prm_recs


def write_fake(out: Path, n_problems=60, n_samples=32, seed=0, prm=True):
    rng = np.random.default_rng(seed)
    for key, skill, sharp, mlen in [("base", -0.3, 0.8, 450), ("rl", 0.6, 1.6, 700)]:
        path = samples_path(out, key)
        if path.exists():
            path.unlink()
        recs, prm_recs = fake_model(rng, n_problems, n_samples, skill, sharp, mlen, prm)
        append_jsonl(path, recs)
        (path.parent / "config.json").write_text(json.dumps({"fake": True, "n_samples": n_samples}))
        prm_path = path.parent / "prm_scores.jsonl"
        if prm_path.exists():
            prm_path.unlink()
        if prm:
            append_jsonl(prm_path, prm_recs)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n-problems", type=int, default=60)
    ap.add_argument("--n-samples", type=int, default=32)
    ap.add_argument("--no-prm", action="store_true")
    a = ap.parse_args()
    write_fake(a.out, a.n_problems, a.n_samples, prm=not a.no_prm)
    print(f"fake results in {a.out}")
