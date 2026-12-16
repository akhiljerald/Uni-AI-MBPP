from setups.common import CODE_ONLY, CODE_TOKENS_PER_FUNCTION, CODER_SYSTEM, deliverable, task_text


def prompt(group):
    return task_text(group) + f"\nWrite {deliverable(group)}. {CODE_ONLY}"


def solve(agent, groups, seed):
    answers = agent.ask(CODER_SYSTEM, [prompt(group) for group in groups], CODE_TOKENS_PER_FUNCTION * len(groups[0]), seed)
    return [[answer] for answer in answers]
