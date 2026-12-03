"""MCTS node expansion: generate candidate reasoning steps via LLM.

Uses the rStar action-type framework: the model first commits to an action type
(A1: single step, A2: full solution, A3: sub-question), then generates content.
A2 is hard-gated behind min_terminal_depth — rejected in code, not just via prompt.
"""

from __future__ import annotations

import re
from typing import Optional

from mcts_llm.inference.prompt_builder import build_action_expansion_prompt
from mcts_llm.inference.vllm_client import VLLMClient
from mcts_llm.mcts.node import MCTSNode
from mcts_llm.sandbox.executor import execute_code_safely


def parse_action_and_step(completion: str) -> tuple[str, str]:
    """Extract action type and step content from a model completion.

    Expected format:
        ACTION: A1
        <step content>

    Returns:
        (action_type, step_text) where action_type is 'A1', 'A2', 'A3'.
        Falls back to 'A1' (no terminal) if the model doesn't follow format.
    """
    match = re.match(r"ACTION:\s*(A[123])\b", completion.strip(), re.IGNORECASE)
    if match:
        action = match.group(1).upper()
        step_text = completion[match.end():].strip()
        return action, step_text
    # Model didn't declare an action — treat as A1 (single step, never terminal)
    return "A1", completion.strip()


def parse_step_and_code(completion: str) -> tuple[str, str]:
    """Parse a completion into natural language step and Python code.

    Returns:
        (step_text, code_text) — code_text may be empty if no code block found.
    """
    code_match = re.search(r"```python\s*\n(.*?)```", completion, re.DOTALL)
    code_text = code_match.group(1).strip() if code_match else ""
    step_text = completion.strip()
    return step_text, code_text


def check_terminal(completion: str) -> tuple[bool, Optional[str]]:
    """Check if a completion contains \\boxed{answer} indicating a final answer.

    Returns:
        (is_terminal, final_answer) — final_answer is None if not terminal.
    """
    matches = list(re.finditer(r"\\boxed\{", completion))
    if not matches:
        return False, None

    last_match = matches[-1]
    start = last_match.end()
    depth = 1
    i = start
    while i < len(completion) and depth > 0:
        if completion[i] == "{":
            depth += 1
        elif completion[i] == "}":
            depth -= 1
        i += 1

    if depth == 0:
        answer = completion[start : i - 1].strip()
        return True, answer

    return False, None


async def expand_node(
    node: MCTSNode,
    problem: str,
    vllm_client: VLLMClient,
    num_candidates: int = 4,
    temperature: float = 0.7,
    max_tokens_per_step: int = 256,
    sandbox_timeout: int = 10,
    min_terminal_depth: int = 3,
) -> list[MCTSNode]:
    """Generate k candidate next steps from the current node.

    Uses the rStar action-type framework:
    - A1: single reasoning step (always accepted, \\boxed{} hard-rejected)
    - A2: full solution (accepted only when child depth >= min_terminal_depth)
    - A3: sub-question decomposition (always accepted, \\boxed{} hard-rejected)

    Args:
        node: Current node to expand from.
        problem: Original math problem text.
        vllm_client: vLLM client for generating completions.
        num_candidates: Number of candidate completions to sample.
        temperature: Sampling temperature.
        max_tokens_per_step: Max tokens per generated step.
        sandbox_timeout: Timeout for code execution in seconds.
        min_terminal_depth: Minimum child depth at which A2 (final answer) is allowed.

    Returns:
        List of new child nodes (may be fewer than num_candidates after filtering).
    """
    trajectory_so_far = node.get_trajectory_text()
    step_num = node.depth + 1
    # allow_final is True when children of this node are deep enough to terminate
    allow_final = (node.depth + 1) >= min_terminal_depth

    prompt = build_action_expansion_prompt(
        problem, trajectory_so_far, step_num, allow_final_answer=allow_final
    )

    completions = await vllm_client.generate_n_for_prompt(
        messages=prompt,
        n=num_candidates,
        temperature=temperature,
        max_tokens=max_tokens_per_step,
    )

    children = []
    for completion in completions:
        if not completion or not completion.strip():
            continue

        action, step_text = parse_action_and_step(completion)

        # Hard-enforce depth gate: A2 is only valid when deep enough
        if action == "A2" and not allow_final:
            continue

        # Parse out any code block from the step text
        step_text_clean, code_text = parse_step_and_code(step_text)

        # Execute code in sandbox if present
        code_output = ""
        if code_text:
            success, code_output = execute_code_safely(
                code_text, timeout_seconds=sandbox_timeout
            )
            if not success:
                continue

        # Determine terminal status based on action type
        is_terminal = False
        final_answer = None

        if action == "A2":
            # Must contain \boxed{} to be a valid terminal
            is_terminal, final_answer = check_terminal(step_text)
            if not is_terminal:
                continue  # model chose A2 but forgot \boxed{} — discard
        else:
            # A1 or A3: hard-reject if model snuck in \boxed{} anyway
            if check_terminal(step_text)[0]:
                continue

        # Deduplicate within this expansion
        is_duplicate = False
        for existing in children:
            if code_output and existing.code_output and code_output == existing.code_output:
                is_duplicate = True
                break
            if step_text_clean.strip() == existing.step_text.strip():
                is_duplicate = True
                break
        if is_duplicate:
            continue

        child = MCTSNode(
            step_text=step_text_clean,
            code_text=code_text,
            code_output=code_output,
            is_terminal=is_terminal,
            final_answer=final_answer,
        )
        node.add_child(child)
        children.append(child)

    return children
