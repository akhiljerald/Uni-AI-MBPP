"""Setup B, plan then code (the control): one agent writes a short plan and then the code, in one answer."""

from setups.common import CODER_SYSTEM, THINKING_TOKENS, deliverable, plan_instruction, task_text


def prompt(group):
    return (
        task_text(group)
        + f"\nFirst {plan_instruction(group)}. Then write {deliverable(group)} in a single ```python code block."
    )


def solve(agent, groups, seed):
    budget = 896 * len(groups[0]) + (THINKING_TOKENS if agent.thinking else 0)
    return [[reply] for reply in agent.ask(CODER_SYSTEM, [prompt(g) for g in groups], budget, seed)]
