from input_data_cls import (
    MissionParameters,
    ALCParameters,
    SolverParameters,
    InitialGuessDef,
)
from conops_opt_cls import DropTankConOpsOpt


def main():
    instance_id: int = 1
    n_pwl = 10
    if instance_id == 1:
        delta_v_list = [1039, 1267, 4185, 1429, 1908, 685, 685, 989]
        m_payload_list = [0, 0, 45000, -500, -40000, 0, 0, -500]
        n_tanks = 12
    elif instance_id == 2:  # fig. 6
        delta_v_list = [1284, 1582, 954, 1422, 1848, 1431, 1919, 982]
        m_payload_list = [0, 0, 45000, 0, 0, 0, 0, 0]  # case 2
        n_tanks = 12
    elif instance_id == 3:  # fig. 5
        delta_v_list = [1017, 1249, 1477, 845, 1937, 1112, 1019]
        m_payload_list = [0, 0, 45000, 0, 0, 0, 0]
        n_tanks = 8
    else:
        raise ValueError("Invalid instance_id")

    mis_params = MissionParameters(
        delta_v_list=delta_v_list,
        m_payload_list=m_payload_list,
        m_struc=20000,
        n_tanks=n_tanks,
        n_side_tanks=8,
        inline_drop_burn=2,
        isp=900,
        use_implicit_tank_sizing=False,
    )

    alc_params = ALCParameters(
        initial_weight=0.01,
        weight_update_coefficient=2,
        weight_update_fraction=0.25,
        tol_outer=1e-6,
        tol_inner=1e-5,
        skip_inner_loop=False,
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

    DropTankConOpsOpt(
        mis_params=mis_params,
        alc_params=alc_params,
        solver_params=solver_params,
        ini_guess_def=ini_guess_def,
        n_pwl_intervals=n_pwl,
    ).global_solve()
    # ).run_alc_loop()
    # ).solve_MILP()
    # ).solve_PWL_MILP()
    # ).solve_MINLP()


if __name__ == "__main__":
    main()
