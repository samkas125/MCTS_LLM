"""End-to-end MCTS search with a scripted LLM client."""

import asyncio

import pytest

from mcts_llm.mcts.tree import MCTSConfig, MCTSTree


class ScriptedClient:
    """Reasons for two steps, then answers. Records the settings of every call."""

    def __init__(self, answer: str):
        self.answer = answer
        self.max_tokens_seen = set()
        self.counter = 0

    async def generate_n_for_prompt(self, messages, n, temperature, max_tokens, **kwargs):
        self.max_tokens_seen.add(max_tokens)
        final_allowed = "A2" in messages[1]["content"]
        out = []
        for _ in range(n):
            self.counter += 1
            if final_allowed:
                out.append(f"ACTION: A2\nAttempt {self.counter}: \\boxed{{{self.answer}}}")
            else:
                out.append(f"ACTION: A1\nReasoning step {self.counter}")
        return out


@pytest.mark.parametrize("answer, solved", [("42", True), ("41", False)])
def test_search_finds_only_correct_answers(answer, solved):
    tree = MCTSTree("What is 6*7?", "42", MCTSConfig(num_rollouts=8, num_candidates=2))
    trajectories = asyncio.run(tree.run(ScriptedClient(answer)))
    assert bool(trajectories) is solved
    assert (tree.root.q_value > 0) is solved


def test_config_reaches_rollouts():
    client = ScriptedClient("42")
    config = MCTSConfig(num_rollouts=2, num_candidates=2, max_tokens_per_step=123)
    asyncio.run(MCTSTree("What is 6*7?", "42", config).run(client))
    assert client.max_tokens_seen == {123}
