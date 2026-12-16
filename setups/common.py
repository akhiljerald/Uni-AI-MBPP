CODE_TOKENS_PER_FUNCTION = 512
PLAN_AND_CODE_TOKENS_PER_FUNCTION = 896
PLAN_TOKENS_PER_FUNCTION = 384

CODER_SYSTEM = "You are an expert Python programmer."
PLANNER_SYSTEM = "You are a software architect. You write plans, you never write code."
CODE_ONLY = "Reply with a single ```python code block and nothing else."


def describe(task):
    if task["dataset"] == "humaneval":
        return f"Complete this Python function:\n```python\n{task['prompt'].strip()}\n```\n"
    tests = "\n".join(task["test_list"])
    return f"{task['prompt']}\nYour code should pass these tests:\n{tests}\n"


def task_text(group):
    if len(group) == 1:
        return describe(group[0])
    parts = [f"Write a Python module with the following {len(group)} functions.\n"]
    parts += [f"Function {i}: {describe(task)}" for i, task in enumerate(group, 1)]
    return "\n".join(parts)


def deliverable(group):
    return "the Python function" if len(group) == 1 else f"all {len(group)} Python functions in one module"


def plan_instruction(group):
    steps = "at most 5 numbered steps" if len(group) == 1 else "at most 5 numbered steps per function"
    return f"write a short step-by-step plan ({steps})"
