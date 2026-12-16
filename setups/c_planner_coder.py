from setups.common import (
    CODE_ONLY,
    CODE_TOKENS_PER_FUNCTION,
    CODER_SYSTEM,
    PLAN_TOKENS_PER_FUNCTION,
    PLANNER_SYSTEM,
    deliverable,
    plan_instruction,
    task_text,
)


def prompt_planner(group):
    return task_text(group) + f"\nOnly {plan_instruction(group)} for solving this. Do not write any code."


def prompt_coder(group, plan):
    return (
        task_text(group)
        + f"\nA planner wrote this plan:\n{plan.strip()}\n\nFollow the plan and write {deliverable(group)}. {CODE_ONLY}"
    )


def solve(agent, groups, seed):
    functions = len(groups[0])
    plans = agent.ask(PLANNER_SYSTEM, [prompt_planner(group) for group in groups], PLAN_TOKENS_PER_FUNCTION * functions, seed)
    coder_prompts = [prompt_coder(group, plan["text"]) for group, plan in zip(groups, plans)]
    codes = agent.ask(CODER_SYSTEM, coder_prompts, CODE_TOKENS_PER_FUNCTION * functions, seed + 1)
    return [[plan, code] for plan, code in zip(plans, codes)]
