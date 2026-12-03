"""Prompt formatting for Qwen2.5-Math models."""

SYSTEM_PROMPT_COT = (
    "Please reason step by step, and put your final answer within \\boxed{}."
)

SYSTEM_PROMPT_TIR = (
    "Please integrate natural language reasoning with programs to solve the problem above, "
    "and put your final answer within \\boxed{}."
)

# Used for MCTS expansion — model must declare its action type before generating
SYSTEM_PROMPT_MCTS = (
    "You are a math reasoning assistant. You solve problems one action at a time.\n"
    "Actions:\n"
    "  A1: Write the next single reasoning step (one calculation or deduction). Stop after that one step.\n"
    "  A2: Write the complete remaining solution and give the final answer in \\boxed{}.\n"
    "  A3: Identify a key sub-question needed to solve the problem, then answer just that sub-question.\n"
    "Always start your reply with 'ACTION: Ax' on its own line, then write the content of that action."
)

# User-turn template when A2 (full solution) is NOT yet available
_TEMPLATE_NO_FINAL = (
    "Available actions: A1, A3\n\n"
    "Problem:\n{problem}\n\n"
    "{trajectory}"
    "Step {step_num}: Choose ACTION: A1 or ACTION: A3, then write exactly that one action. "
    "Do NOT write multiple steps. Do NOT include \\boxed{{}} in this step."
)

# User-turn template when A2 IS available (deep enough in tree)
_TEMPLATE_WITH_FINAL = (
    "Available actions: A1, A2, A3\n\n"
    "Problem:\n{problem}\n\n"
    "{trajectory}"
    "Step {step_num}: Choose ACTION: A1, ACTION: A2, or ACTION: A3, then write that action. "
    "If you choose A2, write the complete remaining solution ending with \\boxed{{<answer>}}."
)


def build_action_expansion_prompt(
    problem: str,
    trajectory_so_far: str,
    step_num: int,
    allow_final_answer: bool = False,
) -> list[dict]:
    """Build prompt for MCTS expansion using the rStar action-type framework.

    The model must first declare its action type (A1/A2/A3) before generating.
    A2 (full solution) is only listed as available when allow_final_answer=True.

    Args:
        problem: The math problem text
        trajectory_so_far: Concatenated text of all steps so far
        step_num: Current step number (1-indexed)
        allow_final_answer: If True, include A2 in the available actions list

    Returns:
        Conversational format messages list
    """
    trajectory_block = ""
    if trajectory_so_far:
        trajectory_block = f"Progress so far:\n{trajectory_so_far}\n\n"

    template = _TEMPLATE_WITH_FINAL if allow_final_answer else _TEMPLATE_NO_FINAL
    user_content = template.format(
        problem=problem,
        trajectory=trajectory_block,
        step_num=step_num,
    )

    return [
        {"role": "system", "content": SYSTEM_PROMPT_MCTS},
        {"role": "user", "content": user_content},
    ]


# Keep old function name as alias for any callers that haven't been updated
build_expansion_prompt = build_action_expansion_prompt


def build_grpo_prompt(problem: str) -> list[dict]:
    """Build prompt-only format for GRPO training."""
    return [
        {"role": "system", "content": SYSTEM_PROMPT_COT},
        {"role": "user", "content": problem},
    ]


def build_eval_prompt(problem: str) -> list[dict]:
    """Build prompt for evaluation (greedy decoding)."""
    return build_grpo_prompt(problem)
