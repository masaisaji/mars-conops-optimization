import numpy as np
import sys
import pyomo.environ as pyo
from pyomo.environ import (
    ConcreteModel,
    Var,
    Objective,
    Constraint,
    NonNegativeReals,
)
from .nlp_helper import repair_initial_guess, solve_pyomo_model_w_ipopt


try:
    from input_data_cls import UserInput
except (ModuleNotFoundError, ImportError):
    sys.path.append(".")
    sys.path.append("..")
    from input_data_cls import UserInput


def solve_sc_str_sizing_NLP(
    local_shared_var_target: np.ndarray,
    lagrange_est: np.ndarray,
    penalty_weight: np.ndarray,
    local_var_idx: list[int],
    local_shared_var_idx: list[int],
    args,
    initial_guess=None,
):
    input: UserInput = args["input"]
    if initial_guess is None:
        raise ValueError("Initial guess is required for tank sizing NLP")
    initial_guess = repair_initial_guess(
        ini_guess=initial_guess,
        lb=[0, args["tot prop mass bounds"][0]],
        ub=[100000, args["tot prop mass bounds"][1]],
    )

    m: ConcreteModel = ConcreteModel()
    m.sc_str_mass = Var(
        bounds=(0, 35000),
        domain=NonNegativeReals,
        initialize=initial_guess[
            local_shared_var_idx.index(input.shard_var_dict["sc structural mass"])
        ],
    )
    m.tot_prop_mass = Var(
        bounds=args["tot prop mass bounds"],
        initialize=initial_guess[
            local_shared_var_idx.index(input.shard_var_dict["total propellant mass"])
        ],
    )

    m.sc_sizing_constr = Constraint(
        expr=(
            m.sc_str_mass
            == -1.3 * 1e-7 * m.tot_prop_mass**2 + 0.1305 * m.tot_prop_mass + 125.2
        )
    )

    penalty_term = 0
    for id in range(len(local_var_idx)):
        var_name: str = input.alc.shared_var_names[local_var_idx[id]]
        if var_name == "sc structural mass":
            consis_vio = local_shared_var_target[id] - m.sc_str_mass
        elif var_name == "total propellant mass":
            consis_vio = local_shared_var_target[id] - m.tot_prop_mass
        else:
            raise ValueError("Unknown variable type in SC sizing NLP: ", var_name)
        penalty_term += (
            lagrange_est[id] * consis_vio + (penalty_weight[id] * consis_vio) ** 2
        )

    m.obj = Objective(expr=penalty_term)

    m = solve_pyomo_model_w_ipopt(m)

    obj = pyo.value(m.obj)
    design_var = np.array(
        [pyo.value(m.sc_str_mass), pyo.value(m.tot_prop_mass)], dtype=float
    )

    subp_res = {"objective": obj, "design var": design_var}
    return subp_res
