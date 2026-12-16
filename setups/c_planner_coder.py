"""Setup C, planner + coder (the team): a planner agent writes the plan, a separate coder agent turns the task
and that plan into code. Two calls, two system prompts."""

from setups.common import CODE_ONLY, CODER_SYSTEM, PLANNER_SYSTEM, THINKING_TOKENS, deliverable, plan_instruction, task_text


def prompt_planner(group):
    return task_text(group) + f"\nOnly {plan_instruction(group)} for solving this. Do not write any code."


def prompt_coder(group, plan):
    return (
        task_text(group)
        + f"\nA planner wrote this plan:\n{plan.strip()}\n\nFollow the plan and write {deliverable(group)}. {CODE_ONLY}"
    )


def solve(agent, groups, seed):
    k, extra = len(groups[0]), THINKING_TOKENS if agent.thinking else 0
    plans = agent.ask(PLANNER_SYSTEM, [prompt_planner(g) for g in groups], 384 * k + extra, seed)
    codes = agent.ask(CODER_SYSTEM, [prompt_coder(g, p["text"]) for g, p in zip(groups, plans)], 512 * k + extra, seed + 1)
    return [[plan, code] for plan, code in zip(plans, codes)]
