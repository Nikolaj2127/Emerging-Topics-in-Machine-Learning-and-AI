import pytest

from grading import cluster_answers, extract_answer, grade, is_equiv, normalize


@pytest.mark.parametrize("text,expected", [
    (r"so $\boxed{5}$.", "5"),
    (r"\boxed{\frac{1}{2}}", r"\frac{1}{2}"),
    (r"first \boxed{1} then \boxed{2}", "2"),                 # last box wins
    (r"\boxed{\left( 3, \frac{\pi}{2} \right)}", r"\left( 3, \frac{\pi}{2} \right)"),
    (r"\fbox{7}", "7"),
    (r"answer: \boxed 9$", "9"),
    ("no box here", None),
    (r"\boxed{unclosed", None),
    ("", None),
])
def test_extract(text, expected):
    assert extract_answer(text) == expected


@pytest.mark.parametrize("pred,gold", [
    ("0.5", r"\frac{1}{2}"),
    (r"\dfrac{1}{2}", r"\frac12"),
    ("1,000", "1000"),
    ("10.0", "10"),
    (r"x = 3", "3"),
    (r"90^\circ", "90"),
    (r"\text{(C)}", "(C)"),
    (r"2\sqrt{2}", r"\sqrt{8}"),
    (r"\left(3, \frac{\pi}{2}\right)", r"\left( 3, \frac{\pi}{2} \right)"),
    (r"[2, 5)", r"[2,5)"),
    (r"x^2+2x+1", r"(x+1)^2"),
    (r"5\%", "5"),
    (r"12\text{ cm}", "12"),
])
def test_equivalent(pred, gold):
    assert is_equiv(pred, gold)


@pytest.mark.parametrize("pred,gold", [
    ("3", "4"),
    (r"\frac{1}{3}", "0.33"),
    (r"(2,5)", r"[2,5)"),
    ("-2", "2"),
    (None, "2"),
    ("", "2"),
])
def test_not_equivalent(pred, gold):
    assert not is_equiv(pred, gold)


def test_grade_and_normalize():
    assert grade(r"... so the answer is $\boxed{\dfrac{3}{4}}$", "0.75") == (r"\dfrac{3}{4}", True)
    assert normalize(r"\text{ 12 }") == "12"


def test_cluster_answers():
    ids = cluster_answers(["1/2", r"\frac{1}{2}", "0.5", "3", None, "3.0", ""])
    assert ids[0] == ids[1] == ids[2]
    assert ids[3] == ids[5] != ids[0]
    assert ids[4] == ids[6] == -1


def test_math500_reference_solutions_grade_correct():
    """Every MATH-500 reference solution's boxed answer must grade as correct."""
    from common import load_math500
    try:
        rows = load_math500()
    except Exception as e:  # offline
        pytest.skip(f"MATH-500 not available: {e}")
    wrong = [r["unique_id"] for r in rows if not grade(r["solution"], r["answer"])[1]]
    assert wrong == []
