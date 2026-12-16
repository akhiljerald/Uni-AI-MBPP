from setups.common import CODER_SYSTEM, PLAN_AND_CODE_TOKENS_PER_FUNCTION, deliverable, plan_instruction, task_text


def prompt(group):
    return (
        task_text(group)
        + f"\nFirst {plan_instruction(group)}. Then write {deliverable(group)} in a single ```python code block."
    )


def solve(agent, groups, seed):
    answers = agent.ask(CODER_SYSTEM, [prompt(group) for group in groups], PLAN_AND_CODE_TOKENS_PER_FUNCTION * len(groups[0]), seed)
    return [[answer] for answer in answers]
