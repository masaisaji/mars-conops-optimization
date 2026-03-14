from src.input_data_cls import (
    MissionParameters,
    ALCParameters,
    SolverParameters,
    InitialGuessDef,
)
from src.conops_opt_cls import DropTankConOpsOpt
import numpy as np

mis_params = MissionParameters(
    delta_v_list=[500, 500, 4500, 3200, 3200, 50, 50, 4500],
    m_payload_list=[0, 0, 25000, -500, -20000, 0, 0, -500],
    m_struc=20000,
    n_tanks=12,
    n_side_tanks=8,
    inline_drop_burn=2,
    isp=900,
    use_implicit_tank_sizing=False,
)

alc_params = ALCParameters(
    initial_weight=1,
    weight_update_coefficient=2,
    weight_update_fraction=0.25,
    tol_outer=1e-5,
    tol_inner=1e-7,
    use_admm=False,
    update_initial_weight=False,
    shared_var_names=["tank capacity", "tank dry mass"],
)

solver_params = SolverParameters(
    mip_solver_name="gurobi",
    mip_solver_verbose=False,
    mip_solver_tol=1e-4,
)

ini_guess_def = InitialGuessDef(
    tank_dry_mass_frac=0.15,
    optimize_tank_cap=True,
    vary_sc_struc_mass=False,
    tank_cap=None,
)

inst = DropTankConOpsOpt(
    mis_params=mis_params,
    alc_params=alc_params,
    solver_params=solver_params,
    ini_guess_def=ini_guess_def,
    n_pwl_intervals=10,
)
ref_lin_obj: float = 268712.53341783196
ref_lin_des_vars: np.ndarray = np.array(
    [20664.85847671, 3099.72877151, 20000, 214615.516931]
)


def test_opt_with_linear_model(assert_opt_result):
    """Test optimization process with linearized model/formulation"""
    lin_obj, lin_des_vars = inst.solve_MILP()
    assert_opt_result(
        res={"obj": lin_obj, "design vars": lin_des_vars},
        ref_obj=ref_lin_obj,
        ref_design_vars=ref_lin_des_vars,
        rtol_obj=1e-4,
        rtol_var=1e-4,
        prefix="linear model",
    )


ref_pwl_obj: float = 248579.68509385147
ref_pwl_des_vars: np.ndarray = np.array(
    [20402.47432172, 2455.49418767, 20000.0, 204024.74321716]
)


def test_opt_with_pwl_model(assert_opt_result):
    """Test optimization process with piecewise linear model"""
    pwl_obj, pwl_des_vars = inst.solve_PWL_MILP()
    assert_opt_result(
        res={"obj": pwl_obj, "design vars": pwl_des_vars},
        ref_obj=ref_pwl_obj,
        ref_design_vars=ref_pwl_des_vars,
        rtol_obj=1e-4,
        rtol_var=1e-4,
        prefix="piecewise linear model",
    )


ref_obj: float = 248591.19577020567
ref_des_vars: np.ndarray = np.array(
    [20403.1834672, 2455.93981164, 20000.0, 204031.85356464]
)


def test_opt_with_nonlinear_tank_sizing(assert_opt_result):
    """Test optimization process with nonlinear tank sizing"""
    result = inst.run_alc_loop()
    assert_opt_result(
        res={"obj": result["objectives"][0], "design vars": result["design vars"]},
        ref_obj=ref_obj,
        ref_design_vars=ref_des_vars,
        rtol_obj=1e-4,
        rtol_var=1e-4,
        prefix="nonlinear model solved with decomposition",
    )
