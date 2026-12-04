import itertools
import math

import numpy as np
import pytest

import analyze as A
from make_fake_data import write_fake


def brute_pass_at_k(n, c, k):
    combos = list(itertools.combinations(range(n), k))
    return sum(any(i < c for i in s) for s in combos) / len(combos)


@pytest.mark.parametrize("n,c,k", [(5, 0, 1), (5, 1, 1), (5, 2, 3), (6, 3, 2), (6, 6, 4), (8, 1, 8)])
def test_pass_at_k_matches_brute_force(n, c, k):
    assert math.isclose(A.pass_at_k(n, c, k), brute_pass_at_k(n, c, k), abs_tol=1e-12)


def test_pass_at_1_is_mean_accuracy():
    rng = np.random.default_rng(0)
    C = rng.random((20, 16)) < 0.3
    assert np.allclose(A.pass_curve(C, [1])[:, 0], C.mean(1))


def test_majority_full_and_ties():
    rng = np.random.default_rng(0)
    # problem 0: clusters 0 (correct) x3, 1 (wrong) x2 -> majority correct
    # problem 1: no answers at all -> wrong
    C = np.array([[1, 1, 1, 0, 0], [0, 0, 0, 0, 0]], dtype=bool)
    K = np.array([[0, 0, 0, 1, 1], [-1, -1, -1, -1, -1]])
    T = np.full((2, 5), 10)
    acc, tok = A.majority_at_n(C, T, K, 5, R=10, rng=rng)
    assert acc.tolist() == [1.0, 0.0]
    assert tok.tolist() == [50, 50]
    # exact tie (2 vs 2) is broken at random -> about 0.5 over many draws
    C2 = np.array([[1, 1, 0, 0]], dtype=bool)
    K2 = np.array([[0, 0, 1, 1]])
    acc2, _ = A.majority_at_n(C2, np.ones((1, 4), int), K2, 4, R=1, rng=rng)
    accs = [A.majority_at_n(C2, np.ones((1, 4), int), K2, 4, R=1, rng=rng)[0][0] for _ in range(400)]
    assert 0.4 < np.mean(accs) < 0.6


def test_maj1_equals_pass1():
    rng = np.random.default_rng(1)
    C = rng.random((30, 8)) < 0.5
    K = np.where(C, 0, 1 + rng.integers(0, 3, C.shape))
    T = rng.integers(10, 100, C.shape)
    acc, _ = A.majority_at_n(C, T, K, 1, R=2000, rng=rng)
    assert abs(acc.mean() - C.mean()) < 0.02


def test_budget_respected_and_monotone():
    rng = np.random.default_rng(2)
    C = rng.random((10, 16)) < 0.6
    K = np.where(C, 0, 1 + rng.integers(0, 4, C.shape))
    T = rng.integers(50, 500, C.shape)
    prev = -1
    for b in [100, 400, 1000, 3000]:
        acc, tok, n = A.majority_at_budget(C, T, K, b, R=50, rng=rng)
        assert (tok <= b).all()
        assert n.mean() >= prev
        prev = n.mean()
    # zero budget -> no samples -> nothing correct
    acc, tok, n = A.majority_at_budget(C, T, K, 0, R=5, rng=rng)
    assert acc.sum() == 0 and n.sum() == 0


def test_best_of_n_with_perfect_verifier_equals_pass_at_k():
    rng = np.random.default_rng(3)
    C = rng.random((25, 8)) < 0.3
    S = C.astype(float)  # oracle scores
    for n in (1, 2, 4, 8):
        bon = A.best_of_n(C, S, n, R=1, rng=rng) if n == 8 else A.best_of_n(C, S, n, R=3000, rng=rng)
        assert abs(bon.mean() - A.pass_curve(C, [n])[:, 0].mean()) < 0.02


def test_end_to_end_on_fake_data(tmp_path):
    write_fake(tmp_path, n_problems=25, n_samples=16, seed=0, prm=True)
    s = A.analyse(tmp_path, R=10, B=100, make_plots=True)
    assert s["n_problems"] == 25 and s["n_samples"] == 16
    for m in ("base", "rl"):
        pk = list(s["models"][m]["pass_at_k"].values())
        assert all(a <= b + 1e-12 for a, b in zip(pk, pk[1:]))  # pass@k non-decreasing
        assert "prm_best_of_n" in s["models"][m]
    for f in ("fig_pass_at_k.pdf", "fig_majority_vs_tokens.pdf", "fig_budget_matched.pdf",
              "fig_prm_best_of_n.pdf", "summary.json", "summary.md"):
        assert (tmp_path / "analysis" / f).exists()


def test_align_uses_shared_problems(tmp_path):
    write_fake(tmp_path, n_problems=10, n_samples=4, seed=0, prm=False)
    # drop two problems from the RL file to simulate an unfinished run
    p = tmp_path / "rl" / "samples.jsonl"
    lines = p.read_text().splitlines()
    p.write_text("\n".join(lines[:8]) + "\n")
    s = A.analyse(tmp_path, R=2, B=10, make_plots=False)
    assert s["n_problems"] == 8


def test_first_always_and_no_fit_share():
    rng = np.random.default_rng(0)
    C = np.array([[True, True, False, False]])
    T = np.array([[10, 10, 500, 500]])
    K = np.array([[0, 0, 1, 2]])
    # Budget 20: half of the first samples are too long and have no voter.
    assert A.no_fit_share(T, 20)[0] == 0.5
    strict, _, n_strict = A.majority_at_budget(C, T, K, 20, R=400, rng=rng)
    loose, tok, n_loose = A.majority_at_budget(C, T, K, 20, R=400, rng=rng, first_always=True)
    assert n_loose[0] >= 1.0 > n_strict[0]
    assert loose[0] >= strict[0]
    # Zero budget: strict rule has no voter; with first_always it equals pass@1.
    acc, _, n = A.majority_at_budget(C, T, K, 0, R=2000, rng=rng, first_always=True)
    assert n[0] == 1.0 and abs(acc[0] - 0.5) < 0.05


def test_same_prompt_pair_goes_to_its_own_folder(tmp_path):
    import shutil
    write_fake(tmp_path, n_problems=20, n_samples=8, prm=False)
    shutil.copytree(tmp_path / "rl", tmp_path / "rl_bare")
    s = A.analyse(tmp_path, R=5, B=50, make_plots=False, models=("base", "rl_bare"), out_name="analysis_same_prompt")
    assert list(s["models"]) == ["base", "rl_bare"]
    assert s["models"]["base"]["template"] == s["models"]["rl_bare"]["template"] == "none"
    assert (tmp_path / "analysis_same_prompt" / "summary.md").exists()
    assert not (tmp_path / "analysis").exists()
    assert len(s["paired_diff_by_n"]) == len(s["ks"])
