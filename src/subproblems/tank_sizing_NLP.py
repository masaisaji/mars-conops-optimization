import numpy as np
import sys
import pyomo.environ as pyo
from pyomo.environ import (
    ConcreteModel,
    Var,
    Objective,
    Constraint,
    log,
)
from .nlp_helper import repair_initial_guess, solve_pyomo_model_w_ipopt


try:
    from input_data_cls import UserInput
except (ModuleNotFoundError, ImportError):
    sys.path.append(".")
    sys.path.append("..")
    from input_data_cls import UserInput


def solve_tank_sizing_NLP(
    local_shared_var_target: np.ndarray,
    lagrange_est: np.ndarray,
    penalty_weight: np.ndarray,
    local_var_idx: list[int],
    local_shared_var_idx: list[int],  # global
    args,
    initial_guess=None,
):
    input: UserInput = args["input"]
    if initial_guess is None:
        raise ValueError("Initial guess is required for tank sizing NLP")
    initial_guess = repair_initial_guess(
        ini_guess=initial_guess,
        lb=[args["tank cap bounds"][0], args["tank dry mass bounds"][0]],
        ub=[args["tank cap bounds"][1], args["tank dry mass bounds"][1]],
    )

    m: ConcreteModel = ConcreteModel()
    m.tank_prop_cap = Var(
        bounds=args["tank cap bounds"],
        initialize=initial_guess[
            local_shared_var_idx.index(input.shard_var_dict["tank capacity"])
        ],
    )
    m.tank_dry_mass = Var(
        bounds=args["tank dry mass bounds"],
        initialize=initial_guess[
            local_shared_var_idx.index(input.shard_var_dict["tank dry mass"])
        ],
    )

    if input.mission.use_implicit_tank_sizing:
        tank_sizing_res = (
            1772 * log(m.tank_prop_cap + m.tank_dry_mass) - 14952 - m.tank_dry_mass
        )
    else:
        tank_sizing_res = 0.7699 * m.tank_prop_cap ** (0.813) - m.tank_dry_mass
    m.tank_sizing_const = Constraint(expr=(tank_sizing_res == 0))

    penalty_term = 0
    for id in range(len(local_var_idx)):
        var_name: str = input.alc.shared_var_names[local_var_idx[id]]
        if var_name == "tank capacity":
            consis_vio = local_shared_var_target[id] - m.tank_prop_cap
        elif var_name == "tank dry mass":
            consis_vio = local_shared_var_target[id] - m.tank_dry_mass
        else:
            raise ValueError("Unknown variable type in tank sizing NLP: ", var_name)
        penalty_term += (
            lagrange_est[id] * consis_vio + (penalty_weight[id] * consis_vio) ** 2
        )

    m.obj = Objective(expr=penalty_term)

    m = solve_pyomo_model_w_ipopt(m)

    obj = pyo.value(m.obj)
    design_var = np.array(
        [pyo.value(m.tank_prop_cap), pyo.value(m.tank_dry_mass)], dtype=float
    )

    subp_res = {"objective": obj, "design var": design_var}
    return subp_res
