from input_data_cls import (
    MissionParameters,
    ALCParameters,
    SolverParameters,
    InitialGuessDef,
    UserInput,
)
from datetime import datetime
from pandas import DataFrame
import sys
import numpy as np
import time
import warnings

try:
    from lib.alc.alc import InnerLoop, OuterLoop, DimensionConverter
    from subproblems.drop_tank_conops_MIP import DropTankConOpsMIP
    from subproblems.tank_sizing_NLP import solve_tank_sizing_NLP
    from subproblems.sc_str_mass_est_NLP import solve_sc_str_sizing_NLP
except (ModuleNotFoundError, ImportError):
    sys.path.append("..")
    from lib.alc.alc import InnerLoop, OuterLoop, DimensionConverter
    from src.subproblems.drop_tank_conops_MIP import DropTankConOpsMIP
    from src.subproblems.tank_sizing_NLP import solve_tank_sizing_NLP
    from src.subproblems.sc_str_mass_est_NLP import solve_sc_str_sizing_NLP


class DropTankConOpsOpt:
    """Drop tank ConOps optimization wrapper class

    Args:
        mis_params: mission parameters dataclass
        alc_params: ALC parameters dataclass
        solver_params: solver parameters dataclass
        ini_guess_def: initial guess definition dataclass
        n_pwl_intervals (optional): number of piecewise linear intervals
            for approximating/relaxing nonlinear functions
    """

    def __init__(
        self,
        mis_params: MissionParameters,
        alc_params: ALCParameters,
        solver_params: SolverParameters,
        ini_guess_def: InitialGuessDef,
        n_pwl_intervals: int = 10,
        write_global_solve_log: bool = False,
    ) -> None:
        self.mis_params = mis_params
        self.alc_params = alc_params
        self.sovler_params = solver_params
        self.ini_guess_def = ini_guess_def
        self.user_input = UserInput(
            mis_params,
            alc_params,
            solver_params,
            ini_guess_def,
        )
        self.n_pwl_intervals = n_pwl_intervals
        self._start_time: float | None = None
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self._log_file = f"global_solve_log_{timestamp}.csv"
        self._write_log: bool = write_global_solve_log

    def solve_MILP(self):
        """Run drop tank ConOps optimization with linear tank design"""
        time0 = time.time()
        result = DropTankConOpsMIP(
            self.user_input
        ).solve_with_fixed_tank_dry_mass_ratio()
        print(result)
        print(f"Total time: {time.time() - time0}")
        return result

    def solve_PWL_MILP(self):
        """Run drop tank ConOps optimization with
        piecewise linear (PWL) approximation for nonlinar system design
        """
        time0 = time.time()
        result = DropTankConOpsMIP(self.user_input).solve_with_PWL_approx(
            self.n_pwl_intervals
        )
        print(result)
        print(f"Total time: {time.time() - time0}")
        return result

    def solve_MINLP(self):
        """Run drop tank ConOps optimization with convexifiable nonlinearity"""
        time0 = time.time()
        result = DropTankConOpsMIP(self.user_input).solve_MINLP_w_spatial_bb()
        print(result)
        print(f"Total time: {time.time() - time0}")
        return result

    def run_alc_loop(
        self,
        initial_guess: np.ndarray | None = None,
        conops_mip_cls: DropTankConOpsMIP | None = None,
    ) -> dict[str, list[float] | np.ndarray]:
        """Run drop tank ConOps optimization with nonlinear tank design
        with ALC/ADMM decomposition, no global optimality guarantee.
        """
        time0 = time.time()
        if conops_mip_cls is None:
            conops_mip_cls = DropTankConOpsMIP(self.user_input)
        if initial_guess is None:
            pwl_obj, initial_guess = self.solve_PWL_MILP()

        mip_dependency = [1, 1, 1, 1]
        tank_sizing_NLP_dependency = [1, 1, 0, 0]
        sc_str_mass_est_NLP_dependency = [0, 0, 1, 1]

        dependency_matrix = [
            mip_dependency,
            tank_sizing_NLP_dependency,
        ]

        subprob_dict = {
            0: {
                "optim type": "MIP",
                "function": conops_mip_cls.solve_MIP_subproblem,
                "args": None,
            },
            1: {
                "optim type": "NLP",
                "function": solve_tank_sizing_NLP,
                "args": {
                    "input": self.user_input,
                    "tank cap bounds": (
                        conops_mip_cls.tank_cap_lb,
                        conops_mip_cls.tank_cap_ub,
                    ),
                    "tank dry mass bounds": (
                        conops_mip_cls.tank_dry_mass_lb,
                        conops_mip_cls.tank_dry_mass_ub,
                    ),
                },
            },
        }
        if self.ini_guess_def.vary_sc_struc_mass:
            dependency_matrix.append(sc_str_mass_est_NLP_dependency)
            subprob_dict[2] = {
                "optim type": "NLP",
                "function": solve_sc_str_sizing_NLP,
                "args": {
                    "input": self.user_input,
                    "tot prop mass bounds": (
                        conops_mip_cls.tot_prop_mass_lb,
                        conops_mip_cls.tot_prop_mass_ub,
                    ),
                },
            }
            prioritized_var = (
                {
                    "prioritized var idx": self.user_input.shard_var_dict[
                        "sc structural mass"
                    ],
                    "prioritized subp id": 2,
                },
                {
                    "prioritized var idx": self.user_input.shard_var_dict[
                        "total propellant mass"
                    ],
                    "prioritized subp id": 0,
                },
            )
        else:
            prioritized_var = ()

        dim_conv = DimensionConverter(
            dependency_matrix=dependency_matrix, dim_all_var=len(initial_guess)
        )

        inner_loop = InnerLoop(
            dc=dim_conv,
            all_subprob_dict=subprob_dict,
            initial_guess=initial_guess,
            tol_inner=self.alc_params.tol_inner,
            prioritized_var=prioritized_var,
            use_admm=self.alc_params.use_admm,
            verbose=self.alc_params.inner_loop_verbose,
        )

        outer_loop = OuterLoop(
            inner_loop=inner_loop,
            dc=dim_conv,
            initial_weight=self.alc_params.initial_weight,
            weight_update_coefficient=self.alc_params.weight_update_coefficient,
            weight_update_fraction=self.alc_params.weight_update_fraction,
            tol_outer=self.alc_params.tol_outer,
            update_initial_weight=self.alc_params.update_initial_weight,
            initial_weight_coefficient=self.alc_params.initial_weight_coefficient,
            verbose=self.alc_params.outer_loop_verbose,
            store_results=self.alc_params.keep_outer_loop_log,
        )

        result = outer_loop.run()
        if self.alc_params.keep_outer_loop_log:
            outer_res: DataFrame = outer_loop.iter_logs
            outer_res["Objective"] = outer_res["Objectives"].apply(lambda x: x[0])
            outer_res_filtered = outer_res[
                [
                    "Outer Iteration",
                    "Elapsed Time (s)",
                    "Max Abs. Violation",
                    "Objective",
                ]
            ]
            outer_res_filtered.to_csv("alc_outer_loop_log.csv", index=False)

        print(result)
        print(f"Total time: {time.time() - time0}")
        return result

    def global_solve(self, opt_tol: float = 1e-5, max_iter: int = 20):
        """Run drop tank ConOps optimization with nonlinear tank design"""
        self._start_time = time.time()
        self._init_log_file()
        mip_cls = DropTankConOpsMIP(self.user_input)
        lb, initial_guess = self.solve_PWL_MILP()
        self._log_progress(
            lb,
            float("inf"),
            mip_cls.tank_cap_lb,
            mip_cls.tank_cap_ub,
            mip_cls.tot_prop_mass_lb,
            mip_cls.tot_prop_mass_ub,
        )
        mip_cls.obj_lb = lb
        alc_res = self.run_alc_loop(
            initial_guess=initial_guess,
            conops_mip_cls=mip_cls,
        )
        ub: float = alc_res["objectives"][0]
        m_cap: float = alc_res["design vars"][
            self.user_input.shard_var_dict["tank capacity"]
        ]
        tot_prop_mass: float = alc_res["design vars"][
            self.user_input.shard_var_dict["total propellant mass"]
        ]
        self._log_progress(
            lb,
            ub,
            mip_cls.tank_cap_lb,
            mip_cls.tank_cap_ub,
            mip_cls.tot_prop_mass_lb,
            mip_cls.tot_prop_mass_ub,
        )
        print("\n### Starting bound tighetning loop ###")
        iter: int = 1
        while ub - lb > opt_tol * abs(ub) and iter < max_iter:
            print("\nRelative optimality gap: ", (ub - lb) / abs(ub))
            print("upper bound: ", ub)
            print("lower bound: ", lb)

            self._range_reduction_on_tank_cap(mip_cls, m_cap, ub, lb)
            self._range_reduction_on_tot_prop_mass(mip_cls, tot_prop_mass, ub, lb)

            lb_new, initial_guess = mip_cls.solve_with_PWL_approx(
                self.n_pwl_intervals, verbose=False
            )
            print("PWL obj w reduced bounds: ", lb_new)

            lb = max(lb, lb_new)
            self._log_progress(
                lb,
                ub,
                mip_cls.tank_cap_lb,
                mip_cls.tank_cap_ub,
                mip_cls.tot_prop_mass_lb,
                mip_cls.tot_prop_mass_ub,
            )
            mip_cls.obj_lb = lb

            alc_res = self.run_alc_loop(
                initial_guess=initial_guess, conops_mip_cls=mip_cls
            )

            ub_tmp: float = alc_res["objectives"][0]
            if ub_tmp < ub:
                print("\nLower upper bound found")
                ub = ub_tmp
                m_cap: float = alc_res["design vars"][
                    self.user_input.shard_var_dict["tank capacity"]
                ]
                tot_prop_mass: float = alc_res["design vars"][
                    self.user_input.shard_var_dict["total propellant mass"]
                ]
                self._log_progress(
                    lb,
                    ub,
                    mip_cls.tank_cap_lb,
                    mip_cls.tank_cap_ub,
                    mip_cls.tot_prop_mass_lb,
                    mip_cls.tot_prop_mass_ub,
                )
            iter += 1

        mip_cls._print_opt_results()
        print("\nFinal relative optimality gap: ", (ub - lb) / abs(ub))
        print("Final upper bound: ", ub)
        print("Final lower bound: ", lb)
        print("Number of domain reduction iterations: ", iter)
        print("Number of PWL intervals: ", self.n_pwl_intervals)
        print(f"Total time: {time.time() - self._start_time}")
        return {"objective": ub, "design vars": alc_res["design vars"]}

    def _range_reduction_on_tank_cap(
        self, mip_cls: DropTankConOpsMIP, m_cap: float, ub: float, lb: float
    ):
        if mip_cls.tank_cap_ub - mip_cls.tank_cap_lb < mip_cls.tank_cap_ub * 1e-8:
            return
        tank_cap_ub_original: float = mip_cls.tank_cap_ub
        m_cap_lb, range_reduced_below = self._range_reduction_from_below_w_PWL(
            mip_cls=mip_cls,
            var_name="tank_cap",
            var_val=m_cap,
            ub=ub,
            lb=lb,
            verbose=False,
        )
        mip_cls.tank_cap_ub = tank_cap_ub_original
        m_cap_ub, range_reduced_above = self._range_reduction_from_above_w_PWL(
            mip_cls=mip_cls,
            var_name="tank_cap",
            var_val=m_cap,
            ub=ub,
            lb=lb,
            verbose=False,
        )
        if not range_reduced_below and not range_reduced_above:
            warnings.warn("""
            Range reduction from below and above failed. Global search stopped.
            Try increasing the number of PWL intervals, or
            tune parameters to find a better upper bound.
            """)
            self.n_pwl_intervals *= 2

        if m_cap_ub - m_cap_lb < mip_cls.tank_cap_ub * 1e-6:
            warnings.warn(
                "Bounds on tank capacity are too close. Slightly expanding bounds."
            )
            mip_cls.tank_cap_lb = m_cap_ub * (1 - 1e-6)
            mip_cls.tank_cap_ub = m_cap_ub * (1 + 1e-6)
        else:
            mip_cls.tank_cap_lb = m_cap_lb
            mip_cls.tank_cap_ub = m_cap_ub
        return mip_cls

    def _range_reduction_on_tot_prop_mass(
        self, mip_cls: DropTankConOpsMIP, tot_prop_mass: float, ub: float, lb: float
    ):
        if (
            mip_cls.tot_prop_mass_ub - mip_cls.tot_prop_mass_lb
            < mip_cls.tot_prop_mass_ub * 1e-8
        ):
            return
        tot_prop_mass_ub_original: float = mip_cls.tot_prop_mass_ub
        tot_prop_mass_lb, range_reduced_below = self._range_reduction_from_below_w_PWL(
            mip_cls=mip_cls,
            var_name="tot_prop_mass",
            var_val=tot_prop_mass,
            ub=ub,
            lb=lb,
            verbose=False,
        )
        mip_cls.tot_prop_mass_ub = tot_prop_mass_ub_original
        tot_prop_mass_ub, range_reduced_above = self._range_reduction_from_above_w_PWL(
            mip_cls=mip_cls,
            var_name="tot_prop_mass",
            var_val=tot_prop_mass,
            ub=ub,
            lb=lb,
            verbose=False,
        )
        if not range_reduced_below and not range_reduced_above:
            warnings.warn("""
            Range reduction from below and above failed. Global search stopped.
            Try increasing the number of PWL intervals, or
            tune parameters to find a better upper bound.
            """)
            self.n_pwl_intervals *= 2

        if tot_prop_mass_ub - tot_prop_mass_lb < mip_cls.tot_prop_mass_ub * 1e-6:
            warnings.warn(
                "Bounds on total prop mass are too close. Slightly expanding bounds."
            )
            # FIX: what if ub is negative?
            mip_cls.tot_prop_mass_lb = tot_prop_mass_ub * (
                1 - self.n_pwl_intervals * 1e-6
            )
            mip_cls.tot_prop_mass_ub = tot_prop_mass_ub * (
                1 + self.n_pwl_intervals * 1e-6
            )
        else:
            mip_cls.tot_prop_mass_lb = tot_prop_mass_lb
            mip_cls.tot_prop_mass_ub = tot_prop_mass_ub
        return mip_cls

    def _range_reduction_from_below_w_PWL(
        self,
        mip_cls: DropTankConOpsMIP,
        var_val: float,
        var_name: str,
        ub: float,
        lb: float,
        mergin_coeff: float = 1e-8,
        verbose: bool = True,
    ) -> tuple[float, bool]:
        """Range reduction (from below) on tank capacity via PWL

        Given the current objective lower and upper bounds (obj_lb, obj_ub) and
        x value for the current best upper bound/feasible solution,
        this func attempts to reduce the range of x where f(x) is concave.
        It first divide the lower side of the variable [x_lb, x]
        into n equally spaced intervals.

        From the smallest interval, solve PWL MILP with variable bounds like
        x_lb_test <= x <= x_ub_test. Let obj_test be the optimal obj value for this problem.
        If  - MILP is infeasible or unbounded, OR
            - obj_test > obj_ub (obj_test is greater than current obj upper bound),
        then update/increase the lower bound: x_lb <- x_ub_test
            because the global optima cannot exist in the tested range.
        if obj_test < obj_ub
            if obj_lb < obj_test
            then obj_lb <- obj_test
        then x_lb <- x_lb_test
        break
            because the global optima can exist in the tested range

        Returns:
            var_lb: possibly tightend/increased lower bound of the variable
            sol: solution of problem corresp. to possibly updated lb
                or None if range reduction failed.
        """
        assert var_name in ["tank_cap", "tot_prop_mass"]
        var_lb_attr = f"{var_name}_lb"
        var_ub_attr = f"{var_name}_ub"
        var_lb: float = getattr(mip_cls, var_lb_attr)
        var_ub: float = getattr(mip_cls, var_ub_attr)
        interval_step_size: float = (
            var_val - var_lb - mergin_coeff * var_val
        ) / self.n_pwl_intervals
        if interval_step_size < 1e-8:
            warnings.warn(
                "Further range reduction from below might be numerically unstable. Exiting"
            )
            return var_lb, False
        var_lb_tmp = None
        range_reduced: bool = False

        for int_id in range(self.n_pwl_intervals):
            var_lb_test = var_lb + int_id * interval_step_size
            var_ub_test = var_lb + (int_id + 1) * interval_step_size
            setattr(mip_cls, var_lb_attr, var_lb_test)
            setattr(mip_cls, var_ub_attr, var_ub_test)
            lb_test, _ = mip_cls.solve_with_PWL_approx(
                n_pwl_intervals=self.n_pwl_intervals,
                verbose=False,
            )
            if np.isinf(lb_test) or ub < lb_test:
                var_lb_tmp = var_ub_test
                range_reduced = True
                if var_name == "tank_cap":
                    self._log_progress(
                        lb,
                        ub,
                        var_lb_tmp,
                        var_ub,
                        mip_cls.tot_prop_mass_lb,
                        mip_cls.tot_prop_mass_ub,
                    )
                elif var_name == "tot_prop_mass":
                    self._log_progress(
                        lb,
                        ub,
                        mip_cls.tank_cap_lb,
                        mip_cls.tank_cap_ub,
                        var_lb_tmp,
                        var_ub,
                    )
                if verbose:
                    print("\nRange reduction successful")
                    print(f"New {var_name}_lb: ", var_lb_tmp)
            elif lb_test <= ub:
                if lb <= lb_test:
                    lb = lb_test
                    if verbose:
                        print("Higher lower bound found: ", lb)
                    if int_id == 0:
                        warnings.warn("No range reduction from below was successful")
                return var_lb_test, range_reduced

        if var_lb_tmp is None:
            var_lb_tmp = var_lb
            warnings.warn("No range reduction from below was successful")
        return var_lb_tmp, range_reduced

    def _range_reduction_from_above_w_PWL(
        self,
        mip_cls: DropTankConOpsMIP,
        var_name: str,
        var_val: float,
        ub: float,
        lb: float,
        mergin_coeff: float = 1e-8,
        verbose: bool = True,
    ) -> tuple[float, bool]:
        var_lb_attr = f"{var_name}_lb"
        var_ub_attr = f"{var_name}_ub"
        var_lb: float = getattr(mip_cls, var_lb_attr)
        var_ub: float = getattr(mip_cls, var_ub_attr)
        interval_step_size: float = (
            var_ub - var_val + mergin_coeff * var_val
        ) / self.n_pwl_intervals
        if interval_step_size < 1e-8:
            warnings.warn(
                "Further range reduction from above might be numerically unstable. Exiting"
            )
            return var_ub, False
        var_ub_tmp = None
        range_reduced: bool = False

        for int_id in range(self.n_pwl_intervals):
            var_lb_test = var_ub - (int_id + 1) * interval_step_size
            var_ub_test = var_ub - int_id * interval_step_size
            setattr(mip_cls, var_lb_attr, var_lb_test)
            setattr(mip_cls, var_ub_attr, var_ub_test)
            lb_test, _ = mip_cls.solve_with_PWL_approx(
                self.n_pwl_intervals, verbose=False
            )
            if np.isinf(lb_test) or ub < lb_test:
                var_ub_tmp = var_lb_test
                range_reduced = True

                if var_name == "tank_cap":
                    self._log_progress(
                        lb,
                        ub,
                        var_lb,
                        var_ub_tmp,
                        mip_cls.tot_prop_mass_lb,
                        mip_cls.tot_prop_mass_ub,
                    )
                elif var_name == "tot_prop_mass":
                    self._log_progress(
                        lb,
                        ub,
                        mip_cls.tank_cap_lb,
                        mip_cls.tank_cap_ub,
                        var_lb,
                        var_ub_tmp,
                    )
                if verbose:
                    print("\nRange reduction successful")
                    print(f"New {var_name}_ub: ", var_ub_tmp)
            elif lb_test <= ub:
                if lb <= lb_test:
                    lb = lb_test
                    if verbose:
                        print("Higher lower bound found: ", lb)
                    if int_id == 0:
                        warnings.warn("No range reduction from above was successful")
                return var_ub_test, range_reduced

        if var_ub_tmp is None:
            var_ub_tmp = var_ub
            warnings.warn("No range reduction from above was successful")
        return var_ub_tmp, range_reduced

    def _init_log_file(self) -> None:
        if not self._write_log:
            return
        with open(self._log_file, "w") as f:
            f.write(
                "Time (s),Lower bound,Upper bound,Gap (%),m_cap_lb,m_cap_ub,m_tot_prop_lb,m_tot_prop_ub\n"
            )
        return

    def _log_progress(
        self,
        lb: float,
        ub: float,
        m_cap_lb: float,
        m_cap_ub: float,
        tot_prop_mass_lb: float,
        tot_prop_mass_ub: float,
    ) -> None:
        if not self._write_log:
            return
        time_elapsed = time.time() - self._start_time
        gap = (ub - lb) / abs(ub) * 100 if abs(ub) > 1e-8 else float("inf")
        with open(self._log_file, "a") as f:
            f.write(
                f"{time_elapsed:.2f},{lb:.6f},{ub:.6f},{gap:.6f},{m_cap_lb:.3f},{m_cap_ub:.3f},{tot_prop_mass_lb:.3f},{tot_prop_mass_ub:.3f}\n"
            )
        return
