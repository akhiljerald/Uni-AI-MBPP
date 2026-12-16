"""The three setups compared in the experiment, one module each. Every module has solve(agent, groups, seed),
which returns, per task group, the list of model calls it made; the last call's text holds the code."""

from setups import a_single_agent, b_plan_then_code, c_planner_coder

SOLVERS = {"A": a_single_agent.solve, "B": b_plan_then_code.solve, "C": c_planner_coder.solve}
