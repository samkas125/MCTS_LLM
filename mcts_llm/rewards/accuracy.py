"""Accuracy reward function using symbolic equivalence checking."""

import logging

from mcts_llm.rewards.answer_extraction import extract_answer

try:
    from math_verify import ExprExtractionConfig, LatexExtractionConfig, parse, verify

    HAS_MATH_VERIFY = True
except ImportError:
    HAS_MATH_VERIFY = False

logger = logging.getLogger(__name__)
if not HAS_MATH_VERIFY:
    logger.warning("math_verify is not installed: equivalent LaTeX answers will be marked wrong")


def normalize_answer(s: str) -> str:
    """Normalize answer string for comparison."""
    s = s.strip().lower()
    s = s.replace(" ", "")
    s = s.replace(",", "")
    # Remove trailing .0 for integers
    try:
        f = float(s)
        if f == int(f):
            return str(int(f))
        return s
    except ValueError:
        return s


def _as_math(s: str) -> str:
    """Wrap bare LaTeX in $...$ so math_verify parses it."""
    return s if "$" in s or "\\boxed" in s else f"${s}$"


def check_answer_equivalence(predicted: str, ground_truth: str) -> bool:
    """Check if the predicted answer is mathematically equivalent to the ground truth.

    Compares normalized strings first, then uses math_verify for symbolic
    equivalence (\\frac{1}{2} == 0.5). Without math_verify installed, only the
    string comparison applies, so equivalent LaTeX forms are marked wrong.
    """
    if normalize_answer(predicted) == normalize_answer(ground_truth):
        return True
    if not HAS_MATH_VERIFY:
        return False
    config = [LatexExtractionConfig(), ExprExtractionConfig()]
    try:
        gold = parse(_as_math(ground_truth), extraction_config=config)
        pred = parse(_as_math(predicted), extraction_config=config)
        return bool(verify(gold, pred))
    except Exception as e:
        logger.debug("math_verify failed on %r vs %r: %s", predicted, ground_truth, e)
        return False


def accuracy_reward_func(completions, solution, **kwargs) -> list[float]:
    """TRL-compatible accuracy reward function.

    Args:
        completions: list of completions (each is list[dict] in conversational format
                     or a string)
        solution: list[str] ground truth answers

    Returns:
        list[float]: 1.0 for correct, 0.0 for incorrect
    """
    rewards = []
    for completion, gt in zip(completions, solution, strict=True):
        # Handle both conversational and string formats
        if isinstance(completion, list):
            content = completion[-1]["content"]
        else:
            content = completion

        predicted = extract_answer(content)
        if predicted is None:
            rewards.append(0.0)
        else:
            rewards.append(1.0 if check_answer_equivalence(predicted, gt) else 0.0)
    return rewards
