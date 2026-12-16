from setups import a_single_agent, b_plan_then_code, c_planner_coder

SOLVERS = {"A": a_single_agent.solve, "B": b_plan_then_code.solve, "C": c_planner_coder.solve}
