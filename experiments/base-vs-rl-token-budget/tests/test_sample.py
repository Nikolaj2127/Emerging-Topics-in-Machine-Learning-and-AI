import json

import pytest

import sample
from common import iter_jsonl

PROBLEMS = [{"problem": f"What is {i}+0?", "solution": "", "answer": str(i), "subject": "Algebra",
             "level": 1, "unique_id": f"test/{i}.json"} for i in range(7)]


@pytest.fixture(autouse=True)
def fake_dataset(monkeypatch):
    monkeypatch.setattr(sample, "load_math500", lambda: PROBLEMS)


class CountingBackend(sample.FakeBackend):
    def __init__(self, fail_after=None):
        template = sample.PROMPT_TEMPLATES[sample.MODELS["base"].template]
        golds = {template(p["problem"]): p["answer"] for p in PROBLEMS}
        super().__init__(p_correct=0.7, golds=golds)
        self.calls = 0
        self.fail_after = fail_after

    def generate(self, *a, **k):
        if self.fail_after is not None and self.calls >= self.fail_after:
            raise RuntimeError("simulated disconnect")
        self.calls += 1
        return super().generate(*a, **k)


def run(tmp_path, backend, **kw):
    args = dict(model_key="base", results_dir=tmp_path, n_problems=None, subset_seed=0, n_samples=4,
                temperature=0.6, top_p=0.95, max_tokens=200, chunk_size=3, seed=0, backend=backend)
    args.update(kw)
    return sample.run(**args)


def test_resume_after_crash(tmp_path):
    with pytest.raises(RuntimeError):
        run(tmp_path, CountingBackend(fail_after=1))       # writes the first chunk of 3 then dies
    path = tmp_path / "base" / "samples.jsonl"
    assert len(list(iter_jsonl(path))) == 3
    b = CountingBackend()
    run(tmp_path, b)
    recs = list(iter_jsonl(path))
    assert sorted(r["problem_id"] for r in recs) == sorted(p["unique_id"] for p in PROBLEMS)
    assert b.calls == 2                                   # only the 4 missing problems, in chunks of 3
    b2 = CountingBackend()
    run(tmp_path, b2)                                     # nothing left to do
    assert b2.calls == 0


def test_record_format(tmp_path):
    run(tmp_path, CountingBackend())
    r = next(iter_jsonl(tmp_path / "base" / "samples.jsonl"))
    n = 4
    for key in ("n_tokens", "finish", "answers", "correct", "cluster", "texts"):
        assert len(r[key]) == n
    assert all(c == (a == r["gold"]) for a, c in zip(r["answers"], r["correct"]))


def test_partial_last_line_is_ignored(tmp_path):
    with pytest.raises(RuntimeError):
        run(tmp_path, CountingBackend(fail_after=1))
    path = tmp_path / "base" / "samples.jsonl"
    with open(path, "a") as f:
        f.write('{"problem_id": "test/5.json", "trunc')      # torn write
    run(tmp_path, CountingBackend())
    ids = [r["problem_id"] for r in iter_jsonl(path)]
    assert len(ids) == len(set(ids)) == len(PROBLEMS)


def test_config_mismatch_refuses(tmp_path):
    run(tmp_path, CountingBackend())
    with pytest.raises(SystemExit):
        run(tmp_path, CountingBackend(), temperature=1.0)
    cfg = json.loads((tmp_path / "base" / "config.json").read_text())
    assert cfg["temperature"] == 0.6
