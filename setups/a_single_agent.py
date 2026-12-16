"""Setup A, single agent (the baseline): one call, task in, code out."""

from setups.common import CODE_ONLY, CODER_SYSTEM, THINKING_TOKENS, deliverable, task_text


def prompt(group):
    return task_text(group) + f"\nWrite {deliverable(group)}. {CODE_ONLY}"


def solve(agent, groups, seed):
    budget = 512 * len(groups[0]) + (THINKING_TOKENS if agent.thinking else 0)
    return [[reply] for reply in agent.ask(CODER_SYSTEM, [prompt(g) for g in groups], budget, seed)]
