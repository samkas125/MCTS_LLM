"""Tests for evaluation safeguards."""

import pytest

from mcts_llm.evaluation.evaluator import require_full_model


def test_adapter_is_rejected(tmp_path):
    (tmp_path / "adapter_config.json").write_text("{}")
    with pytest.raises(ValueError, match="LoRA adapter"):
        require_full_model(str(tmp_path))


def test_full_model_is_accepted(tmp_path):
    assert require_full_model(str(tmp_path)) == str(tmp_path)
    assert require_full_model("Qwen/Qwen2.5-Math-1.5B") == "Qwen/Qwen2.5-Math-1.5B"
