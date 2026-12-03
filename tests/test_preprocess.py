"""Tests for dataset preprocessing."""

from datasets import Dataset

from mcts_llm.data.preprocess import preprocess_gsm8k, preprocess_math500


def test_gsm8k_rows():
    raw = Dataset.from_dict({"question": ["Q"], "answer": ["some steps\n#### 1,000"]})
    row = preprocess_gsm8k(raw)[0]
    assert (row["problem"], row["solution"], row["problem_id"]) == ("Q", "1000", "gsm8k_0")


def test_math500_rows():
    raw = Dataset.from_dict(
        {
            "problem": ["P"],
            "solution": ["\\boxed{\\frac{1}{2}}"],
            "answer": ["\\frac{1}{2}"],
            "level": [3],
        }
    )
    row = preprocess_math500(raw)[0]
    assert (row["solution"], row["level"]) == ("\\frac{1}{2}", 3)


def test_math500_falls_back_to_boxed_solution():
    raw = Dataset.from_dict({"problem": ["P"], "solution": ["so \\boxed{7}"], "level": ["Level 2"]})
    row = preprocess_math500(raw)[0]
    assert (row["solution"], row["level"]) == ("7", 2)
