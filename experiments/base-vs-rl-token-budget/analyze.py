"""Analyse sampled results: pass@k, majority vote at matched token budgets, best-of-N.

Reads results/<model>/samples.jsonl (and prm_scores.jsonl if present) for the base and
RL models, restricts both to the problems they share, and writes figures and tables to
results/analysis/.

Metrics
- pass@k: unbiased estimator of Chen et al. (2021) from n samples with c correct.
- maj@n: majority vote over n samples drawn without replacement from the N saved ones
  (R random draws per problem, ties broken at random); x-axis = mean total generated
  tokens per problem for those n samples.
- budget-matched majority: for a budget B tokens per problem, samples are taken in a
  random order while the running token total stays <= B; the vote uses only those.
  Both models therefore spend (at most) the same compute per problem.
- best-of-n / PRM-weighted majority (optional): choose the answer with the highest PRM
  score, or sum PRM scores per answer cluster.
Confidence intervals are 95% percentile bootstraps over problems (paired for differences).

Example:
    python analyze.py                       # uses ./results
    python analyze.py --results-dir /content/drive/MyDrive/base-vs-rl/results
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from common import DEFAULT_PAIR, DEFAULT_RESULTS, MODELS, iter_jsonl, samples_path

COLORS = {"base": "#257de0", "rl": "#f47230", "rl_bare": "#f47230"}   # categorical slots 1-2, CVD-checked pair
STYLES = {"base": dict(ls="-", marker="o"), "rl": dict(ls="--", marker="s"), "rl_bare": dict(ls="--", marker="s")}


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #
def load_samples(path: Path) -> dict:
    recs = list(iter_jsonl(path))
    if not recs:
        raise FileNotFoundError(f"no samples in {path}")
    n = min(len(r["correct"]) for r in recs)
    return {
        "ids": [r["problem_id"] for r in recs],
        "level": np.array([r.get("level", 0) for r in recs]),
        "C": np.array([r["correct"][:n] for r in recs], dtype=bool),
        "T": np.array([r["n_tokens"][:n] for r in recs], dtype=np.int64),
        "K": np.array([r["cluster"][:n] for r in recs], dtype=np.int64),
        "trunc": np.array([[f == "length" for f in r["finish"][:n]] for r in recs], dtype=bool),
    }


def load_prm(path: Path, ids: list[str], key: str = "min") -> np.ndarray | None:
    if not path.exists():
        return None
    by_id = {r["problem_id"]: r[key] for r in iter_jsonl(path)}
    if not all(i in by_id for i in ids):
        return None
    k = min(len(by_id[i]) for i in ids)
    return np.array([by_id[i][:k] for i in ids], dtype=float)


def align(data: dict[str, dict]) -> dict[str, dict]:
    """Restrict all models to the problems they share, in the same order."""
    common = set.intersection(*(set(d["ids"]) for d in data.values()))
    order = sorted(common)
    out = {}
    for m, d in data.items():
        pos = {pid: i for i, pid in enumerate(d["ids"])}
        idx = np.array([pos[p] for p in order], dtype=int)
        out[m] = {k: ([d["ids"][i] for i in idx] if k == "ids" else v[idx]) for k, v in d.items()}
    return out


# --------------------------------------------------------------------------- #
# Estimators
# --------------------------------------------------------------------------- #
def pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased pass@k = 1 - C(n-c, k) / C(n, k)  (Chen et al., 2021)."""
    if n - c < k:
        return 1.0
    return 1.0 - float(np.prod(1.0 - k / np.arange(n - c + 1, n + 1)))


def pass_curve(C: np.ndarray, ks: list[int]) -> np.ndarray:
    """Per-problem pass@k, shape (P, len(ks))."""
    n = C.shape[1]
    c = C.sum(1)
    return np.array([[pass_at_k(n, int(ci), k) for k in ks] for ci in c])


def _cluster_correct(C_row: np.ndarray, K_row: np.ndarray) -> dict[int, bool]:
    out = {}
    for k in np.unique(K_row[K_row >= 0]):
        out[int(k)] = bool(C_row[K_row == k].mean() >= 0.5)
    return out


def _vote(idx: np.ndarray, K_row: np.ndarray, cc: dict[int, bool], rng, weights=None) -> bool:
    ks = K_row[idx]
    valid = ks >= 0
    if not valid.any():
        return False
    w = np.ones(valid.sum()) if weights is None else weights[idx][valid]
    tally = np.bincount(ks[valid], weights=w)
    best = np.flatnonzero(tally == tally.max())
    return cc[int(rng.choice(best))]


def majority_at_n(C, T, K, n: int, R: int, rng, weights=None):
    """Per-problem maj@n accuracy and mean total tokens, averaged over R random draws."""
    P, N = C.shape
    acc, tok = np.zeros(P), np.zeros(P)
    for p in range(P):
        cc = _cluster_correct(C[p], K[p])
        reps = 1 if n == N else R
        for _ in range(reps):
            idx = rng.choice(N, size=n, replace=False)
            acc[p] += _vote(idx, K[p], cc, rng, None if weights is None else weights[p])
            tok[p] += T[p, idx].sum()
        acc[p] /= reps
        tok[p] /= reps
    return acc, tok


def no_fit_share(T, budget: float) -> np.ndarray:
    """Per-problem share of samples that are longer than `budget` on their own.

    The first sample of a random order is uniform over the saved samples, so this is the
    probability that a draw in `majority_at_budget` has no voter and counts as a failure.
    """
    return (T > budget).mean(1)


def majority_at_budget(C, T, K, budget: float, R: int, rng, first_always: bool = False):
    """Per-problem majority accuracy when each problem gets `budget` generated tokens.

    Samples are consumed in random order while the cumulative token count stays within
    the budget. If even the first sample is longer than the budget, no sample votes and
    the draw counts as a failure; with `first_always=True` the first sample votes anyway
    (the tokens used can then exceed the budget). Returns (accuracy, tokens actually
    used, number of samples used).
    """
    P, N = C.shape
    acc, tok, nused = np.zeros(P), np.zeros(P), np.zeros(P)
    for p in range(P):
        cc = _cluster_correct(C[p], K[p])
        for _ in range(R):
            perm = rng.permutation(N)
            m = int(np.searchsorted(np.cumsum(T[p, perm]), budget, side="right"))
            if first_always:
                m = max(m, 1)
            idx = perm[:m]
            acc[p] += _vote(idx, K[p], cc, rng) if m else False
            tok[p] += T[p, idx].sum()
            nused[p] += m
    return acc / R, tok / R, nused / R


def best_of_n(C, S, n: int, R: int, rng):
    """Per-problem best-of-n accuracy using scores S (P, N') over the first N' samples."""
    P, N = S.shape
    acc = np.zeros(P)
    for p in range(P):
        reps = 1 if n == N else R
        for _ in range(reps):
            idx = rng.choice(N, size=n, replace=False)
            s = S[p, idx]
            best = idx[np.flatnonzero(s == s.max())]
            acc[p] += C[p, rng.choice(best)]
        acc[p] /= reps
    return acc


def bootstrap_ci(x: np.ndarray, B: int, rng, y: np.ndarray | None = None) -> tuple[float, float]:
    """95% bootstrap CI of mean(x) (or of mean(y - x) if y is given, paired by problem)."""
    v = x if y is None else y - x
    P = len(v)
    means = v[rng.integers(0, P, size=(B, P))].mean(1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def powers_of_two(n: int) -> list[int]:
    ks, k = [], 1
    while k <= n:
        ks.append(k)
        k *= 2
    if ks[-1] != n:
        ks.append(n)
    return ks


# --------------------------------------------------------------------------- #
# Main analysis
# --------------------------------------------------------------------------- #
def analyse(results_dir: Path, R: int = 100, B: int = 1000, seed: int = 0, n_budgets: int = 12,
            make_plots: bool = True, models: tuple[str, ...] = DEFAULT_PAIR, out_name: str = "analysis") -> dict:
    rng = np.random.default_rng(seed)
    raw = {m: load_samples(samples_path(results_dir, m)) for m in models}
    data = align(raw)
    models = list(models)
    P = len(data[models[0]]["ids"])
    N = min(d["C"].shape[1] for d in data.values())
    for d in data.values():
        for k in ("C", "T", "K", "trunc"):
            d[k] = d[k][:, :N]
    ks = powers_of_two(N)
    out_dir = Path(results_dir) / out_name
    out_dir.mkdir(parents=True, exist_ok=True)

    summary: dict = {"n_problems": P, "n_samples": N, "ks": ks, "models": {}}

    # ---- descriptive stats, pass@k, maj@n -------------------------------------------
    per_problem = {}
    for m in models:
        d = data[m]
        pk = pass_curve(d["C"], ks)
        maj = [majority_at_n(d["C"], d["T"], d["K"], n, R, rng) for n in ks]
        per_problem[m] = {"pass": pk, "maj_acc": np.stack([a for a, _ in maj], 1),
                          "maj_tok": np.stack([t for _, t in maj], 1)}
        summary["models"][m] = {
            "hf_id": MODELS[m].hf_id,
            "template": MODELS[m].template,
            "mean_tokens_per_sample": float(d["T"].mean()),
            "median_tokens_per_sample": float(np.median(d["T"])),
            "truncated_rate": float(d["trunc"].mean()),
            "no_answer_rate": float((d["K"] < 0).mean()),
            "pass_at_k": {k: float(v) for k, v in zip(ks, pk.mean(0))},
            "pass_at_k_ci": {k: bootstrap_ci(pk[:, j], B, rng) for j, k in enumerate(ks)},
            "maj_at_n": {k: float(v) for k, v in zip(ks, per_problem[m]["maj_acc"].mean(0))},
            "maj_at_n_ci": {k: bootstrap_ci(per_problem[m]["maj_acc"][:, j], B, rng) for j, k in enumerate(ks)},
            "maj_at_n_tokens": {k: float(v) for k, v in zip(ks, per_problem[m]["maj_tok"].mean(0))},
        }

    # ---- paired differences at the same number of samples ----------------------------
    # With answers of similar length in both models, the same n is close to the same
    # number of generated tokens, and this comparison covers the whole range up to N.
    if len(models) == 2:
        p0, p1 = per_problem[models[0]], per_problem[models[1]]
        summary["paired_diff_by_n"] = [{
            "n": int(k),
            "pass_diff": float((p1["pass"][:, j] - p0["pass"][:, j]).mean()),
            "pass_diff_ci": bootstrap_ci(p0["pass"][:, j], B, rng, y=p1["pass"][:, j]),
            "maj_diff": float((p1["maj_acc"][:, j] - p0["maj_acc"][:, j]).mean()),
            "maj_diff_ci": bootstrap_ci(p0["maj_acc"][:, j], B, rng, y=p1["maj_acc"][:, j]),
            **{f"{m}_tokens": float(per_problem[m]["maj_tok"][:, j].mean()) for m in models},
        } for j, k in enumerate(ks)]

    # ---- budget-matched majority ------------------------------------------------------
    # Largest budget at which no problem runs out of samples for either model.
    b_max = min(float(data[m]["T"].sum(1).min()) for m in models)
    # Smallest budget: about one typical sample of the longer-answering model.
    b_min = max(float(np.median(data[m]["T"])) for m in models)
    budgets = np.unique(np.geomspace(b_min, b_max, n_budgets).round().astype(int))
    bud = {m: [majority_at_budget(data[m]["C"], data[m]["T"], data[m]["K"], b, R, rng) for b in budgets]
           for m in models}
    # Same comparison when the first sample always votes, so that an answer longer than
    # the budget is not scored as a failure.
    bud1 = {m: [majority_at_budget(data[m]["C"], data[m]["T"], data[m]["K"], b, R, rng, first_always=True)
                for b in budgets] for m in models}
    budget_rows = []
    for j, b in enumerate(budgets):
        row = {"budget_tokens": int(b)}
        for m in models:
            acc, _, nused = bud[m][j]
            row[f"{m}_acc"] = float(acc.mean())
            row[f"{m}_ci"] = bootstrap_ci(acc, B, rng)
            row[f"{m}_samples_used"] = float(nused.mean())
            row[f"{m}_no_fit_share"] = float(no_fit_share(data[m]["T"], b).mean())
            acc1, tok1, _ = bud1[m][j]
            row[f"{m}_acc_first_always"] = float(acc1.mean())
            row[f"{m}_tokens_first_always"] = float(tok1.mean())
        if len(models) == 2:
            a0, a1 = bud[models[0]][j][0], bud[models[1]][j][0]
            row["diff_rl_minus_base"] = float((a1 - a0).mean())
            row["diff_ci"] = bootstrap_ci(a0, B, rng, y=a1)
            f0, f1 = bud1[models[0]][j][0], bud1[models[1]][j][0]
            row["diff_first_always"] = float((f1 - f0).mean())
            row["diff_first_always_ci"] = bootstrap_ci(f0, B, rng, y=f1)
        budget_rows.append(row)
    summary["budget_matched_majority"] = budget_rows

    # ---- optional PRM best-of-n -------------------------------------------------------
    prm = {}
    for m in models:
        S = load_prm(Path(results_dir) / m / "prm_scores.jsonl", data[m]["ids"])
        if S is None:
            continue
        Np = S.shape[1]
        C, T, K = data[m]["C"][:, :Np], data[m]["T"][:, :Np], data[m]["K"][:, :Np]
        nks = powers_of_two(Np)
        bon = np.stack([best_of_n(C, S, n, R, rng) for n in nks], 1)
        wmaj = np.stack([majority_at_n(C, T, K, n, R, rng, weights=S)[0] for n in nks], 1)
        mtok = np.array([T.mean() * n for n in nks])
        prm[m] = {"ks": nks, "bon": bon.mean(0), "wmaj": wmaj.mean(0), "tokens": mtok}
        summary["models"][m]["prm_best_of_n"] = {k: float(v) for k, v in zip(nks, bon.mean(0))}
        summary["models"][m]["prm_weighted_maj"] = {k: float(v) for k, v in zip(nks, wmaj.mean(0))}

    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    (out_dir / "summary.md").write_text(render_markdown(summary))
    if make_plots:
        plot_all(summary, per_problem, bud, budgets, prm, out_dir)
    print(render_markdown(summary))
    print(f"Wrote {out_dir}")
    return summary


def render_markdown(s: dict) -> str:
    ms = list(s["models"])
    L = [f"# Base vs RL pilot: {s['n_problems']} MATH-500 problems, {s['n_samples']} samples each", ""]
    L += ["| | " + " | ".join(ms) + " |", "|---|" + "---|" * len(ms)]
    if all("template" in s["models"][m] for m in ms):
        L.append("| prompt template | " + " | ".join(s["models"][m]["template"] for m in ms) + " |")
    for name, key, fmt in [("mean tokens / sample", "mean_tokens_per_sample", "{:.0f}"),
                           ("median tokens / sample", "median_tokens_per_sample", "{:.0f}"),
                           ("truncated at max_tokens", "truncated_rate", "{:.1%}"),
                           ("no boxed answer", "no_answer_rate", "{:.1%}")]:
        L.append(f"| {name} | " + " | ".join(fmt.format(s["models"][m][key]) for m in ms) + " |")
    for k in s["ks"]:
        L.append(f"| pass@{k} | " + " | ".join(f"{s['models'][m]['pass_at_k'][k]:.3f}" for m in ms) + " |")
    for k in s["ks"]:
        L.append(f"| maj@{k} (tokens/problem) | " + " | ".join(
            f"{s['models'][m]['maj_at_n'][k]:.3f} ({s['models'][m]['maj_at_n_tokens'][k]:.0f})" for m in ms) + " |")
    if "paired_diff_by_n" in s:
        L += ["", "## Paired difference (second model minus first) at the same number of samples", "",
              "| n | tokens/problem (" + ", ".join(ms) + ") | pass@n diff [95% CI] | maj@n diff [95% CI] |",
              "|---|---|---|---|"]
        for r in s["paired_diff_by_n"]:
            L.append(f"| {r['n']} | " + ", ".join(f"{r[f'{m}_tokens']:.0f}" for m in ms)
                     + f" | {r['pass_diff']:+.3f} [{r['pass_diff_ci'][0]:+.3f}, {r['pass_diff_ci'][1]:+.3f}]"
                     + f" | {r['maj_diff']:+.3f} [{r['maj_diff_ci'][0]:+.3f}, {r['maj_diff_ci'][1]:+.3f}] |")
    L += ["", "## Majority vote at matched token budget per problem", "",
          "| budget (tokens) | " + " | ".join(f"{m} acc [95% CI] (samples)" for m in ms) + " | RL - base [95% CI] |",
          "|---|" + "---|" * (len(ms) + 1)]
    for r in s["budget_matched_majority"]:
        cells = [f"{r[f'{m}_acc']:.3f} [{r[f'{m}_ci'][0]:.3f}, {r[f'{m}_ci'][1]:.3f}] ({r[f'{m}_samples_used']:.1f})"
                 for m in ms]
        diff = (f"{r['diff_rl_minus_base']:+.3f} [{r['diff_ci'][0]:+.3f}, {r['diff_ci'][1]:+.3f}]"
                if "diff_ci" in r else "")
        L.append(f"| {r['budget_tokens']} | " + " | ".join(cells) + f" | {diff} |")
    if all(f"{m}_no_fit_share" in r for r in s["budget_matched_majority"] for m in ms):
        L += ["", "### Draws in which no sample fits, and the result when the first sample always votes", "",
              "A draw whose first sample is longer than the budget has no voter and counts as a failure in the "
              "table above. The right-hand columns let the first sample vote anyway.", "",
              "| budget (tokens) | " + " | ".join(f"{m} no sample fits" for m in ms) + " | "
              + " | ".join(f"{m} acc, first always (tokens used)" for m in ms) + " | RL - base [95% CI] |",
              "|---|" + "---|" * (2 * len(ms) + 1)]
        for r in s["budget_matched_majority"]:
            diff = (f"{r['diff_first_always']:+.3f} [{r['diff_first_always_ci'][0]:+.3f}, "
                    f"{r['diff_first_always_ci'][1]:+.3f}]" if "diff_first_always" in r else "")
            L.append(f"| {r['budget_tokens']} | " + " | ".join(f"{r[f'{m}_no_fit_share']:.1%}" for m in ms) + " | "
                     + " | ".join(f"{r[f'{m}_acc_first_always']:.3f} ({r[f'{m}_tokens_first_always']:.0f})"
                                  for m in ms) + f" | {diff} |")
    if any("prm_best_of_n" in s["models"][m] for m in ms):
        L += ["", "## Learned verifier (Qwen2.5-Math-PRM-7B, min step score)", ""]
        for m in ms:
            if "prm_best_of_n" in s["models"][m]:
                bon = ", ".join(f"n={k}: {v:.3f}" for k, v in s["models"][m]["prm_best_of_n"].items())
                L.append(f"- {m} best-of-n: {bon}")
    return "\n".join(L) + "\n"


# --------------------------------------------------------------------------- #
# Plots
# --------------------------------------------------------------------------- #
def _style_axes(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(True, color="#e6e6e6", linewidth=0.6)
    ax.set_axisbelow(True)


def plot_all(summary, per_problem, bud, budgets, prm, out_dir: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8, "legend.fontsize": 7,
                         "lines.linewidth": 1.5, "lines.markersize": 4, "figure.dpi": 150})
    ks = summary["ks"]
    ms = list(summary["models"])
    label = {m: MODELS[m].label for m in ms}

    def save(fig, name):
        fig.tight_layout()
        for ext in ("pdf", "png"):
            fig.savefig(out_dir / f"{name}.{ext}", bbox_inches="tight")
        plt.close(fig)

    # 1) pass@k vs k
    fig, ax = plt.subplots(figsize=(3.4, 2.5))
    for m in ms:
        y = per_problem[m]["pass"].mean(0)
        lo, hi = zip(*[summary["models"][m]["pass_at_k_ci"][k] for k in ks])
        ax.plot(ks, 100 * y, color=COLORS[m], label=label[m], **STYLES[m])
        ax.fill_between(ks, 100 * np.array(lo), 100 * np.array(hi), color=COLORS[m], alpha=0.15, linewidth=0)
    ax.set_xscale("log", base=2)
    ax.set_xticks(ks, [str(k) for k in ks])
    ax.set_xlabel("Samples per problem k")
    ax.set_ylabel("Pass@k (%)")
    _style_axes(ax)
    ax.legend(frameon=False)
    save(fig, "fig_pass_at_k")

    # 2) majority vote vs total generated tokens (the key plot)
    fig, ax = plt.subplots(figsize=(3.4, 2.5))
    for m in ms:
        x = per_problem[m]["maj_tok"].mean(0)
        y = per_problem[m]["maj_acc"].mean(0)
        ax.plot(x, y, color=COLORS[m], label=label[m], **STYLES[m])
        for k, xi, yi in zip(ks, x, y):
            if k in (1, ks[len(ks) // 2], ks[-1]):
                ax.annotate(f"n={k}", (xi, yi), textcoords="offset points", xytext=(-4, 5), ha="right",
                            fontsize=6, color="#666666")
    ax.set_xscale("log")
    ax.set_xlabel("mean generated tokens per problem")
    ax.set_ylabel("majority-vote accuracy")
    ax.set_title("Majority vote vs. token budget")
    _style_axes(ax)
    ax.legend(frameon=False, loc="lower right")
    save(fig, "fig_majority_vs_tokens")

    # 3) budget-matched majority + paired difference
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.8, 2.5))
    for m in ms:
        y = [r[f"{m}_acc"] for r in summary["budget_matched_majority"]]
        lo, hi = zip(*[r[f"{m}_ci"] for r in summary["budget_matched_majority"]])
        a1.plot(budgets, y, color=COLORS[m], label=label[m], **STYLES[m])
        a1.fill_between(budgets, lo, hi, color=COLORS[m], alpha=0.15, linewidth=0)
    a1.set_xscale("log")
    a1.set_xlabel("token budget per problem")
    a1.set_ylabel("majority-vote accuracy")
    a1.set_title("Accuracy at matched token budget")
    a1.legend(frameon=False, loc="lower right")
    _style_axes(a1)
    if "diff_ci" in summary["budget_matched_majority"][0]:
        d = [r["diff_rl_minus_base"] for r in summary["budget_matched_majority"]]
        lo, hi = zip(*[r["diff_ci"] for r in summary["budget_matched_majority"]])
        a2.axhline(0, color="#666666", linewidth=0.8)
        a2.plot(budgets, d, color="#191919", marker="o")
        a2.fill_between(budgets, lo, hi, color="#191919", alpha=0.12, linewidth=0)
        a2.set_xscale("log")
        a2.set_xlabel("token budget per problem")
        a2.set_ylabel("RL − base (accuracy)")
        a2.set_title("Paired difference, 95% bootstrap CI")
        _style_axes(a2)
    save(fig, "fig_budget_matched")

    # 4) optional learned verifier
    if prm:
        fig, ax = plt.subplots(figsize=(3.4, 3.0))
        for m, r in prm.items():
            ax.plot(r["tokens"], r["bon"], color=COLORS[m], label=f"{label[m]}: best-of-n (PRM)", **STYLES[m])
            ax.plot(r["tokens"], r["wmaj"], color=COLORS[m], alpha=0.6, ls=":", marker="^",
                    label=f"{label[m]}: PRM-weighted vote")
        ax.set_xscale("log")
        ax.set_xlabel("mean generated tokens per problem")
        ax.set_ylabel("accuracy")
        ax.set_title("Learned verifier (Qwen2.5-Math-PRM-7B)")
        _style_axes(ax)
        ax.legend(frameon=False, fontsize=6, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=1)
        save(fig, "fig_prm_best_of_n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS)
    ap.add_argument("--resamples", type=int, default=100, help="random draws per problem for maj@n / budgets")
    ap.add_argument("--bootstrap", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-budgets", type=int, default=12)
    ap.add_argument("--no-plots", action="store_true")
    ap.add_argument("--models", nargs=2, default=list(DEFAULT_PAIR), choices=sorted(MODELS),
                    metavar=("FIRST", "SECOND"), help="the two runs to compare; differences are SECOND minus FIRST")
    ap.add_argument("--out-name", default="analysis", help="subfolder of --results-dir for tables and figures")
    a = ap.parse_args()
    analyse(a.results_dir, a.resamples, a.bootstrap, a.seed, a.n_budgets, not a.no_plots,
            models=tuple(a.models), out_name=a.out_name)


if __name__ == "__main__":
    main()
