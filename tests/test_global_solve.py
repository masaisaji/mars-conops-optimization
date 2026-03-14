from src.input_data_cls import (
    MissionParameters,
    ALCParameters,
    SolverParameters,
    InitialGuessDef,
)
from src.conops_opt_cls import DropTankConOpsOpt
import numpy as np

delta_v_list = [1039, 1267, 4185, 1429, 1908, 685, 685, 989]
m_payload_list = [0, 0, 45000, -500, -40000, 0, 0, -500]
n_tanks = 12

mis_params = MissionParameters(
    delta_v_list=delta_v_list,
    m_payload_list=m_payload_list,
    n_tanks=n_tanks,
    n_side_tanks=8,
    inline_drop_burn=2,
    isp=900,
)

alc_params = ALCParameters(
    initial_weight=0.01,
    weight_update_coefficient=2,
    weight_update_fraction=0.25,
    tol_outer=1e-6,
    tol_inner=1e-5,
    use_admm=False,
    update_initial_weight=True,
    inner_loop_verbose=False,
    outer_loop_verbose=False,
    keep_outer_loop_log=False,
    shared_var_names=[
        "tank capacity",
        "tank dry mass",
        "sc structural mass",
        "total propellant mass",
    ],
)

solver_params = SolverParameters(
    mip_solver_name="gurobi",
    mip_solver_verbose=False,
    mip_solver_tol=1e-5,
)

ini_guess_def = InitialGuessDef(
    tank_dry_mass_frac=0.15,
    optimize_tank_cap=True,
    vary_sc_struc_mass=True,
    tank_cap=None,
)

inst = DropTankConOpsOpt(
    mis_params=mis_params,
    alc_params=alc_params,
    solver_params=solver_params,
    ini_guess_def=ini_guess_def,
    n_pwl_intervals=10,
)

ref_obj: float = 143489
ref_des_vars: np.ndarray = np.array(
    [16591.4748767, 2075.87512803, 13463.15399862, 115494.39965085]
)


def test_minlp_global_solve(assert_opt_result):
    """Test global MINLP solve process with nonlinear tank and sc str sizing"""
    result = inst.global_solve()
    assert_opt_result(
        res={"obj": result["objective"], "design vars": result["design vars"]},
        ref_obj=ref_obj,
        ref_design_vars=ref_des_vars,
        rtol_obj=1e-4,
        rtol_var=1e-4,
        prefix="custom global MINLP solver",
    )
