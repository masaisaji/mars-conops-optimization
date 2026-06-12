import numpy as np
import math
import sys
import multiprocessing as mp
import warnings
from pyomo.core import Piecewise
from pyomo.environ import (
    ConcreteModel,
    Set,
    Var,
    Param,
    Objective,
    Constraint,
    Reals,
    NonNegativeReals,
    Binary,
    minimize,
    log,
)
from pyomo.opt import SolverFactory, TerminationCondition
from scipy.optimize import root

try:
    from input_data_cls import UserInput
except (ModuleNotFoundError, ImportError):
    sys.path.append(".")
    sys.path.append("..")
    from input_data_cls import UserInput


class DropTankConOpsMIP:
    """Build and solve the drop tank ConOps mixed-integer problem.
    Used for both ALC subproblem and linear formulation."""

    def __init__(
        self,
        usr_input: UserInput,
    ) -> None:
        """Initialize the class and set attributes.

        Additional attributes are defined via setters and getters.

        Args:
            usr_input: dataclass containing user input
        """
        self.usr_input = usr_input
        self.delta_v_list = self.usr_input.mission.delta_v_list
        self.m_payload_list = self.usr_input.mission.m_payload_list
        self.m_struc = self.usr_input.mission.m_struc
        self.n_tanks = self.usr_input.mission.n_tanks
        self.n_tanks_side = self.usr_input.mission.n_side_tanks
        self.inline_drop_burn = self.usr_input.mission.inline_drop_burn
        self.isp = self.usr_input.mission.isp
        self.tank_dry_mass_frac = self.usr_input.ini_guess.tank_dry_mass_frac
        self.n_burns = len(self.delta_v_list)
        self.mass_frac_list = np.exp(np.array(self.delta_v_list) / (self.isp * 9.8))
        self.shared_var_dict = self.usr_input.shard_var_dict
        self.vary_sc_struc_mass = self.usr_input.ini_guess.vary_sc_struc_mass
        # TODO: Use dimension converter for complex subproblem interactions
        self.dim_shared_var = self.usr_input.dim_shared_var
        # FIXME: Hardcoded values
        self.obj_lb: float = 0.0
        self.tank_dry_mass_lb: float = 0
        self.tank_dry_mass_ub: float = 4000
        if self.usr_input.mission.use_implicit_tank_sizing:
            self._tank_cap_lb: float = 5000
        else:
            self._tank_cap_lb: float = 0
        self._tank_cap_ub: float = 25000
        self._tot_prop_mass_lb: float = 0.0
        self._tot_prop_mass_ub: float = self.n_tanks * self.tank_cap_ub

    @property
    def tank_cap_lb(self):
        """Getter for tank_cap_lb"""
        return self._tank_cap_lb

    @tank_cap_lb.setter
    def tank_cap_lb(self, value: float):
        """Setter for tank_cap_lb with validation"""
        if value < 0:
            raise ValueError("tank_cap_lb must be non-negative")
        if value > self.tank_cap_ub + 1e-6:
            raise ValueError(
                """
            tank_cap_lb must be less than tank_cap_ub. Received:
            lb: {}, ub: {}
            """.format(value, self.tank_cap_ub)
            )
        self._tank_cap_lb = value

    @property
    def tank_cap_ub(self):
        """Getter for tank_cap_ub"""
        return self._tank_cap_ub

    @tank_cap_ub.setter
    def tank_cap_ub(self, value: float):
        """Setter for tank_cap_ub with validation"""
        if value < 0:
            raise ValueError("tank_cap_ub must be non-negative")
        if value < self.tank_cap_lb - 1e-6:
            raise ValueError(
                """
            tank_cap_ub must be greater than tank_cap_lb. Received:
            lb: {}, ub: {}
            """.format(self.tank_cap_lb, value)
            )
        self._tank_cap_ub = value

    @property
    def tot_prop_mass_lb(self) -> float:
        """Lower bound for total propellant mass"""
        return self._tot_prop_mass_lb

    @tot_prop_mass_lb.setter
    def tot_prop_mass_lb(self, value: float) -> None:
        """Setter for total propellant mass lower bound with validation"""
        if value < 0:
            raise ValueError("tot_prop_mass_lb must be non-negative")
        if value > self.tot_prop_mass_ub + 1e-6:
            raise ValueError(
                """
            tot_prop_mass_lb must be less than tot_prop_mass_ub. Received:
            lb: {}, ub: {}
            """.format(value, self.tot_prop_mass_ub)
            )
        self._tot_prop_mass_lb = value

    @property
    def tot_prop_mass_ub(self) -> float:
        """Upper bound for total propellant mass"""
        return self._tot_prop_mass_ub

    @tot_prop_mass_ub.setter
    def tot_prop_mass_ub(self, value: float) -> None:
        """Setter for total propellant mass upper bound with validation"""
        if value < 0:
            raise ValueError("tot_prop_mass_ub must be non-negative")
        if value < self.tot_prop_mass_lb - 1e-6:
            raise ValueError(
                """
            tot_prop_mass_ub must be greater than tot_prop_mass_lb. Received:
            lb: {}, ub: {}
            """.format(self.tot_prop_mass_lb, value)
            )
        self._tot_prop_mass_ub = value

    @property
    def mode(self) -> str:
        """Mode for MIP formulation (subproblem or linear)"""
        return self._mode

    @mode.setter
    def mode(self, mode: str) -> None:
        supported_modes = [
            "linear model",
            "piecewise linear",
            "subproblem",
            "spatial BB",
        ]
        if mode not in supported_modes:
            raise ValueError(
                "Mode is invalid. Must be one of: {}".format(supported_modes)
            )
        self._mode = mode

    @property
    def local_shared_var_target(self) -> np.ndarray:
        """Target shared variables for ALC subproblem"""
        return self._local_shared_var_target

    @local_shared_var_target.setter
    def local_shared_var_target(self, local_shared_var_target: np.ndarray) -> None:
        if not isinstance(local_shared_var_target, np.ndarray):
            raise ValueError("target shared variables is not a numpy array")
        if local_shared_var_target.shape != (self.dim_shared_var,):
            raise ValueError(
                """
                Target shared variables has invalid shape for subproblem 0
                Expected ({},) received {}
                """.format(self.dim_shared_var, local_shared_var_target.shape)
            )
        self._local_shared_var_target = local_shared_var_target

    @property
    def lagrange_est(self) -> np.ndarray:
        """Lagrange multiplier estimate for ALC subproblem"""
        return self._lagrange_est

    @lagrange_est.setter
    def lagrange_est(self, lagrange_est: np.ndarray) -> None:
        if not isinstance(lagrange_est, np.ndarray):
            raise ValueError("Lagrange multiplier is not a numpy array")
        if lagrange_est.shape != (self.dim_shared_var,):
            raise ValueError("Lagrange multiplier has invalid shape for MIP subproblem")
        self._lagrange_est = lagrange_est

    @property
    def penalty_weight(self) -> np.ndarray:
        """Penalty weight for ALC subproblem"""
        return self._penalty_weight

    @penalty_weight.setter
    def penalty_weight(self, penalty_weight: np.ndarray) -> None:
        if not isinstance(penalty_weight, np.ndarray):
            raise ValueError("Penalty weight is not a numpy array")
        if penalty_weight.shape != (self.dim_shared_var,):
            raise ValueError("Penalty weight has invalid shape for subproblem 0")
        self._penalty_weight = penalty_weight

    def _build_model(self, obj_lb: float | None = None) -> None:
        """Build pyomo model for MIP (sub)problem"""
        model = ConcreteModel()

        # Define index sets
        model.tank_idx = Set(initialize=[i for i in range(self.n_tanks)])
        model.burn_idx = Set(initialize=[i for i in range(self.n_burns)])

        if (
            self.mode in ["piecewise linear", "subproblem", "spatial BB"]
            and self.vary_sc_struc_mass
        ):
            model.m_sc_str = Var(domain=NonNegativeReals)
        else:
            model.m_sc_str = Param(initialize=self.m_struc)

        model = self._add_variables(model)
        model = self._add_constraints(model)
        if self.mode == "subproblem":
            model = self._add_subproblem_components(model)
        elif self.mode == "spatial BB":
            model = self._add_convexifiable_nonlinearity(model)
        elif self.mode == "piecewise linear":
            model = self._add_piecewise_linear_approximations(model)
        model = self._add_objective(model)
        self.model: ConcreteModel = model

    def _add_variables(self, model: ConcreteModel) -> ConcreteModel:
        """Add variables to the model."""
        model.tank_bin = Var(
            model.tank_idx,
            model.burn_idx,
            domain=Binary,
        )
        model.m_prop = Var(
            model.tank_idx,
            model.burn_idx,
            domain=NonNegativeReals,
            bounds=(0, self.tank_cap_ub),
        )
        model.m_prop_eff = Var(
            model.tank_idx,
            model.burn_idx,
            domain=NonNegativeReals,
            bounds=(0, self.tank_cap_ub),
        )
        model.m_tank_cap = Var(
            domain=NonNegativeReals,
            bounds=(self.tank_cap_lb, self.tank_cap_ub),
        )
        model.m_tank_dry = Var(
            domain=NonNegativeReals,
            bounds=(
                self.tank_dry_mass_lb,
                self.tank_dry_mass_ub,
                # self._tank_sizing_const(self.tank_cap_lb),
                # self._tank_sizing_const(self.tank_cap_ub),
            ),
        )
        model.m_tank_dry_eff = Var(
            model.tank_idx,
            model.burn_idx,
            domain=NonNegativeReals,
            bounds=(
                self.tank_dry_mass_lb,
                self.tank_dry_mass_ub,
                # self._tank_sizing_const(self.tank_cap_lb),
                # self._tank_sizing_const(self.tank_cap_ub),
            ),
        )
        model.total_mass = Var(bounds=(self.obj_lb, None))
        model.total_prop_mass = Var(
            domain=NonNegativeReals,
            bounds=(
                self.tot_prop_mass_lb,
                self.tot_prop_mass_ub,
            ),
        )
        return model

    def _add_constraints(self, model: ConcreteModel) -> ConcreteModel:
        """Add constraints to the model."""

        def prop_cap_const_rule(model, tank):
            """Tank cannot have more propellant than its capacity."""
            return (
                sum(model.m_prop[tank, burn] for burn in model.burn_idx)
                <= model.m_tank_cap
            )

        model.prop_cap_const = Constraint(model.tank_idx, rule=prop_cap_const_rule)

        def last_tank_const_rule(model):
            """Last tank cannot be dropped."""
            return model.tank_bin[self.n_tanks - 1, self.n_burns - 1] == 1

        model.last_tank_const = Constraint(rule=last_tank_const_rule)

        def no_reattach_const_rule(model, tank, burn):
            """Once a tank is dropped, it cannot be reattached."""
            if burn == 0:
                return Constraint.Skip
            else:
                return model.tank_bin[tank, burn] <= model.tank_bin[tank, burn - 1]

        model.no_reattach_const = Constraint(
            model.tank_idx, model.burn_idx, rule=no_reattach_const_rule
        )

        def inline_drop_const_rule(model, tank, burn):
            """Inline tanks (except the last one) must drop before the hab joins."""
            if burn < self.inline_drop_burn or tank >= self.n_tanks - (
                self.n_tanks_side + 1
            ):
                return Constraint.Skip
            else:
                return model.tank_bin[tank, burn] == 0

        model.inline_drop_const = Constraint(
            model.tank_idx, model.burn_idx, rule=inline_drop_const_rule
        )

        def rocket_eqn_rule(model, burn):
            """Each burn obeys the rocket equation."""
            m_burned_prop = sum(model.m_prop_eff[tank, burn] for tank in model.tank_idx)
            pl_mass_change = sum(self.m_payload_list[: burn + 1])
            tank_wet_mass = sum(
                model.m_tank_dry_eff[tank, burn]
                + sum(
                    model.m_prop[tank, future_burns]
                    for future_burns in range(burn + 1, self.n_burns)
                )
                for tank in model.tank_idx
            )
            burned_over_final_mass = self.mass_frac_list[burn] - 1
            final_mass = model.m_sc_str + pl_mass_change + tank_wet_mass
            return m_burned_prop == burned_over_final_mass * final_mass

        model.rocket_eqn = Constraint(model.burn_idx, rule=rocket_eqn_rule)

        def const_tank_mass_frac_rule(model):
            """Fixed tank dry mass fraction for linear formulation."""
            return model.m_tank_dry == model.m_tank_cap * self.tank_dry_mass_frac
            # return model.m_tank_dry == 0.0642 * model.m_tank_cap + 1346.9

        if self.mode == "linear model":
            model.tank_mass_frac_const = Constraint(rule=const_tank_mass_frac_rule)

        def total_prop_mass_def(model):
            """Placeholder variable to define total propellant mass."""
            return model.total_prop_mass == sum(
                model.m_prop[tank, burn]
                for burn in model.burn_idx
                for tank in model.tank_idx
            )

        model.total_prop_mass_def_cnst = Constraint(rule=total_prop_mass_def)

        def big_M_const_1_for_tank_dry_mass(model, tank, burn):
            """Big M constraint for bilinear terms."""
            return (
                model.m_tank_dry_eff[tank, burn]
                <= model.tank_bin[tank, burn] * self.tank_dry_mass_ub
            )

        model.tank_dry_mass_big_M_const_1 = Constraint(
            model.tank_idx, model.burn_idx, rule=big_M_const_1_for_tank_dry_mass
        )

        def big_M_const_2_for_tank_dry_mass(model, tank, burn):
            """Big M constraint for bilinear terms."""
            return model.m_tank_dry <= model.m_tank_dry_eff[
                tank, burn
            ] + self.tank_dry_mass_ub * (1 - model.tank_bin[tank, burn])

        model.tank_dry_mass_big_M_const_2 = Constraint(
            model.tank_idx, model.burn_idx, rule=big_M_const_2_for_tank_dry_mass
        )

        def big_M_const_3_for_tank_dry_mass(model, tank, burn):
            """Big M constraint for bilinear terms."""
            return model.m_tank_dry_eff[tank, burn] <= model.m_tank_dry

        model.tank_dry_mass_big_M_const_3 = Constraint(
            model.tank_idx, model.burn_idx, rule=big_M_const_3_for_tank_dry_mass
        )

        def big_M_const_1_for_prop_mass(model, tank, burn):
            """Big M constraint for bilinear terms."""
            return (
                model.m_prop_eff[tank, burn]
                <= model.tank_bin[tank, burn] * self.tank_cap_ub
            )

        model.prop_mass_big_M_const_1 = Constraint(
            model.tank_idx, model.burn_idx, rule=big_M_const_1_for_prop_mass
        )

        def big_M_const_2_for_prop_mass(model, tank, burn):
            """Big M constraint for bilinear terms."""
            return model.m_prop[tank, burn] <= model.m_prop_eff[
                tank, burn
            ] + self.tank_cap_ub * (1 - model.tank_bin[tank, burn])

        model.prop_mass_big_M_const_2 = Constraint(
            model.tank_idx, model.burn_idx, rule=big_M_const_2_for_prop_mass
        )

        def big_M_const_3_for_prop_mass(model, tank, burn):
            """Big M constraint for bilinear terms."""
            return model.m_prop_eff[tank, burn] <= model.m_prop[tank, burn]

        model.prop_mass_big_M_const_3 = Constraint(
            model.tank_idx, model.burn_idx, rule=big_M_const_3_for_prop_mass
        )

        return model

    def _add_subproblem_components(self, model: ConcreteModel) -> ConcreteModel:
        """Add ALC subproblem specific components to the model."""
        model.shared_var_idx = Set(initialize=[i for i in range(self.dim_shared_var)])
        model.discrepancy = Var(model.shared_var_idx, domain=Reals)

        def shared_var_const_rule(model, idx):
            if idx == self.shared_var_dict["tank capacity"]:
                return (
                    model.discrepancy[idx]
                    == self.local_shared_var_target[idx] - model.m_tank_cap
                )
            elif idx == self.shared_var_dict["tank dry mass"]:
                return (
                    model.discrepancy[idx]
                    == self.local_shared_var_target[idx] - model.m_tank_dry
                )
            elif idx == self.shared_var_dict["sc structural mass"]:
                return (
                    model.discrepancy[idx]
                    == self.local_shared_var_target[idx] - model.m_sc_str
                )
            elif idx == self.shared_var_dict["total propellant mass"]:
                return (
                    model.discrepancy[idx]
                    == self.local_shared_var_target[idx] - model.total_prop_mass
                )

        model.shared_var_const = Constraint(
            model.shared_var_idx, rule=shared_var_const_rule
        )
        return model

    def _tank_sizing_const(self, m_tank_cap: float) -> float:
        """
        Given tank capacity, returns correspoinding tank dry mass

        There are explicit and implicit dry mass calculation.
        If implicit one is specified, the explicit value will be used
        as the initial guess for root-solving.

        Args:
            mc_tank_cap: Tank capacity in kg
        Returns:
            tank dry mass in kg
        """
        explicit_m_tank_dry = 0.7699 * m_tank_cap ** (0.813)
        if not self.usr_input.mission.use_implicit_tank_sizing:
            return explicit_m_tank_dry

        def imp_func(m_tank_dry: float, m_tank_cap: float) -> float:
            """Implicit function for tank sizing constraint."""
            return m_tank_dry - 1772 * math.log(m_tank_cap + m_tank_dry) + 14952

        m_tank_dry_initial = 0.7699 * m_tank_cap ** (0.813)
        sol = root(
            fun=imp_func,
            x0=m_tank_dry_initial,
            args=(m_tank_cap,),
            method="hybr",
        )

        if sol.success:
            return sol.x[0]
        else:
            raise ValueError("Root solving for tank dry mass failed")

    def _sc_sizing_const(self, total_prop_mass: float) -> float:
        return -1.3 * 1e-7 * total_prop_mass**2 + 0.1305 * total_prop_mass + 125.2

    def _add_piecewise_linear_approximations(
        self, model: ConcreteModel
    ) -> ConcreteModel:
        tank_sizing_step: float = (
            self.tank_cap_ub - self.tank_cap_lb
        ) / self._n_pwl_intervals
        tank_sizing_domain_points: list[float] = [
            self.tank_cap_lb + i * tank_sizing_step
            for i in range(self._n_pwl_intervals + 1)
        ]
        tank_sizing_func_vals: list[float] = [
            self._tank_sizing_const(x) for x in tank_sizing_domain_points
        ]
        if tank_sizing_step < 1e-8:
            warnings.warn(
                "PWL step size is too small, using a simple inequality for tank cap."
            )
            model.tank_sizing_pwl_const = Constraint(
                expr=model.m_tank_dry >= self._tank_sizing_const(self.tank_cap_lb)
            )
        else:
            model.tank_sizing_pwl_const = Piecewise(
                model.m_tank_dry,
                model.m_tank_cap,
                pw_pts=tank_sizing_domain_points,
                pw_repn="SOS2",
                pw_constr_type="LB",
                f_rule=tank_sizing_func_vals,
                warning_tol=1e-10,
            )

        if not self.usr_input.ini_guess.vary_sc_struc_mass:
            return model

        sc_sizing_step: float = (
            self.tot_prop_mass_ub - self.tot_prop_mass_lb
        ) / self._n_pwl_intervals
        sc_sizing_domain_points: list[float] = [
            self.tot_prop_mass_lb + i * sc_sizing_step
            for i in range(self._n_pwl_intervals + 1)
        ]
        sc_sizing_func_vals: list[float] = [
            self._sc_sizing_const(x) for x in sc_sizing_domain_points
        ]
        if sc_sizing_step < 1e-8:
            warnings.warn(
                "PWL step size is too small, using a simple inequality for total prop mass."
            )
            model.sc_sizing_pwl_const = Constraint(
                expr=model.m_sc_str >= self._sc_sizing_const(self.tot_prop_mass_lb)
            )
        else:
            model.sc_sizing_pwl_const = Piecewise(
                model.m_sc_str,
                model.total_prop_mass,
                pw_pts=sc_sizing_domain_points,
                pw_repn="SOS2",
                pw_constr_type="LB",
                f_rule=sc_sizing_func_vals,
                warning_tol=1e-10,
            )
        return model

    # TODO: Refactor and avoid repeating the same expressions for sizing
    def _add_convexifiable_nonlinearity(self, model: ConcreteModel) -> ConcreteModel:
        """Add convexifiable nonconvexity for spatial branch-and-bound"""
        if self.usr_input.mission.use_implicit_tank_sizing:
            model.tank_sizing_const = Constraint(
                expr=(
                    model.m_tank_dry
                    == 1772 * log(model.m_tank_cap + model.m_tank_dry) - 14952
                )
            )
        else:
            model.tank_sizing_const = Constraint(
                expr=(model.m_tank_dry == 0.7699 * model.m_tank_cap ** (0.813))
            )

        if self.vary_sc_struc_mass:
            model.sc_struc_mass_const = Constraint(
                expr=(
                    model.m_sc_str
                    == -1.3 * 1e-7 * model.total_prop_mass**2
                    + 0.1305 * model.total_prop_mass
                    + 125.2
                )
            )
        return model

    def _add_objective(self, model: ConcreteModel) -> ConcreteModel:
        """Add objective to the model depending on the mode."""

        def total_mass_def(model):
            return model.total_mass == model.m_sc_str + sum(
                sum(model.m_prop[tank, burn] for burn in model.burn_idx)
                + model.m_tank_dry_eff[tank, 0]
                for tank in model.tank_idx
            )

        model.obj_def = Constraint(rule=total_mass_def)

        def obj_rule(model):
            if self.mode == "subproblem":
                return (
                    model.total_mass
                    + sum(
                        self.lagrange_est[idx] * model.discrepancy[idx]
                        for idx in model.shared_var_idx
                    )
                    + sum(
                        (self.penalty_weight[idx] * model.discrepancy[idx]) ** 2
                        for idx in model.shared_var_idx
                    )
                )
            else:
                return model.total_mass

        model.obj = Objective(rule=obj_rule, sense=minimize)
        return model

    def solve_MIP_subproblem(
        self,
        local_shared_var_target: np.ndarray,
        lagrange_est: np.ndarray,
        penalty_weight: np.ndarray,
        local_var_idx: list[int],
        local_shared_var_idx: list[int],
        args: None,
        initial_guess=None,
        verbose: bool = False,
    ) -> dict[str, float | np.ndarray]:
        """Build and solve the drop tank ConOps problem

        Shared varaibles are tank prop. capacity and tank dry mass.
        Args:
            local_shared_var_target: Target shared variables
            lagrange_est: Lagrange multiplier estimate
            penalty_weight: Penalty weight
            local_var_idx_list: List of local variable indices (not used)
            local_shard_var_idx_list: List of local shared variable indices (not used)
            args: Additional arguments (optional)
        Returns:
            Tuple containing:
                obj (float): Objective function value
                m_tank_cap, m_tank_dry (np.ndarray): Tank capacity and dry mass
        """
        self.local_shared_var_target = local_shared_var_target
        self.lagrange_est = lagrange_est
        self.penalty_weight = penalty_weight
        self.mode = "subproblem"
        self._build_model()
        opt = SolverFactory(
            _name=self.usr_input.solver.mip_solver_name,
        )
        if self.usr_input.solver.mip_solver_name == "baron":
            opt.options["LPSol"] = 3  # use CPLEX
            opt.options["MaxTime"] = -1
            opt.options["threads"] = mp.cpu_count()
            opt.options["ProblemIsConvex"] = 1
            opt.options["EpsR"] = self.usr_input.solver.mip_solver_tol
        elif self.usr_input.solver.mip_solver_name == "gurobi":
            opt.options["MIPGap"] = self.usr_input.solver.mip_solver_tol
        else:
            NotImplementedError(
                "User options for the specified MILP solver is not supported yet;"
                "continuing with default options."
            )
        opt.solve(
            self.model,
            tee=self.usr_input.solver.mip_solver_verbose,
        )
        if verbose:
            print("MIP subproblem results")
            self._print_opt_results()
        subp_res = {
            "objective": self.model.total_mass.value,
            "design var": np.array(
                [
                    self.model.m_tank_cap.value,
                    self.model.m_tank_dry.value,
                    self.model.m_sc_str.value,
                    self.model.total_prop_mass.value,
                ]
            ),
        }
        return subp_res

    def solve_with_fixed_tank_dry_mass_ratio(
        self, verbose: bool = True
    ) -> tuple[float, np.ndarray]:
        """Build and solve the drop tank ConOps problem with linear formulation"""
        self.mode = "linear model"
        self._build_model()
        opt = SolverFactory(
            _name=self.usr_input.solver.mip_solver_name,
        )
        if self.usr_input.solver.mip_solver_name == "baron":
            opt.options["LPSol"] = 3  # use CPLEX
            opt.options["MaxTime"] = -1
            opt.options["threads"] = mp.cpu_count()
            opt.options["ProblemIsConvex"] = 1
            opt.options["EpsR"] = self.usr_input.solver.mip_solver_tol
        elif self.usr_input.solver.mip_solver_name == "gurobi":
            opt.options["MIPGap"] = self.usr_input.solver.mip_solver_tol
        else:
            NotImplementedError(
                "User options for the specified MILP solver is not supported yet;"
                "continuing with default options."
            )
        opt.solve(
            self.model,
            tee=self.usr_input.solver.mip_solver_verbose,
        )
        print("MILP results with fixed tank dry mass ratio")
        if verbose:
            self._print_opt_results()
        return (
            self.model.obj(),
            np.array(
                [
                    self.model.m_tank_cap.value,
                    self.model.m_tank_dry.value,
                    self.model.m_sc_str.value,
                    self.model.total_prop_mass.value,
                ]
            ),
        )

    def solve_with_PWL_approx(
        self, n_pwl_intervals: int = 10, verbose: bool = True
    ) -> tuple[float, np.ndarray]:
        """Build and solve the drop tank ConOps problem with PWL approximation"""
        self.mode = "piecewise linear"
        self._n_pwl_intervals = n_pwl_intervals
        self._build_model()
        opt = SolverFactory(
            _name=self.usr_input.solver.mip_solver_name,
        )
        if self.usr_input.solver.mip_solver_name == "baron":
            opt.options["LPSol"] = 3  # use CPLEX
            opt.options["MaxTime"] = -1
            opt.options["threads"] = mp.cpu_count()
            opt.options["ProblemIsConvex"] = 1
            opt.options["EpsR"] = self.usr_input.solver.mip_solver_tol
        elif self.usr_input.solver.mip_solver_name == "gurobi":
            opt.options["MIPGap"] = self.usr_input.solver.mip_solver_tol
        else:
            NotImplementedError(
                "User options for the specified MILP solver is not supported yet;"
                "continuing with default options."
            )
        opt_res = opt.solve(
            self.model,
            tee=self.usr_input.solver.mip_solver_verbose,
            load_solutions=False,
        )
        if verbose:
            print("MILP results with PWL approximation")
        if opt_res.solver.termination_condition == TerminationCondition.optimal:
            self.model.solutions.load_from(opt_res)
            if verbose:
                self._print_opt_results()
            return (
                self.model.obj(),
                np.array(
                    [
                        self.model.m_tank_cap.value,
                        self.model.m_tank_dry.value,
                        self.model.m_sc_str.value,
                        self.model.total_prop_mass.value,
                    ]
                ),
            )
        else:
            return (np.inf, np.array([0, 0, 0, 0]))

    # FIXME: hard-coding
    def solve_MINLP_w_spatial_bb(
        self, verbose: bool = True
    ) -> tuple[float, np.ndarray]:
        self.mode = "spatial BB"
        self._build_model()
        opt = SolverFactory(
            _name=self.usr_input.solver.mip_solver_name,
            # "mindtpy",
        )
        if self.usr_input.solver.mip_solver_name == "baron":
            opt.options["LPSol"] = 3  # use CPLEX
            opt.options["MaxTime"] = -1
            opt.options["threads"] = mp.cpu_count()
            opt.options["EpsR"] = self.usr_input.solver.mip_solver_tol
            opt.options["MaxTime"] = 3600 * 24  # 24 hours
        else:
            NotImplementedError(
                "User options for the specified MINLP solver is not supported yet;"
                "continuing with default options."
            )

        opt.solve(
            self.model,
            tee=self.usr_input.solver.mip_solver_verbose,
        )
        print("MINLP results with Spatial Branch-and-Bound")
        if verbose:
            self._print_opt_results()
        return (
            self.model.obj(),
            np.array(
                [
                    self.model.m_tank_cap.value,
                    self.model.m_tank_dry.value,
                    self.model.m_sc_str.value,
                    self.model.total_prop_mass.value,
                ]
            ),
        )

    def _print_opt_results(self) -> None:
        print(
            "Total number of tanks used: {}".format(
                int(
                    sum(
                        self.model.tank_bin[tank, 0].value
                        for tank in self.model.tank_idx
                    )
                )
            )
        )
        print("Propellant usage for each tank")
        for tank in self.model.tank_idx:
            print([self.model.m_prop[tank, burn].value for burn in self.model.burn_idx])
        print("Number of tanks attached, and total propellant usage for each maneuver")
        for burn in self.model.burn_idx:
            print(
                "Maneuver {}: {} tanks, {} kg propellant".format(
                    burn,
                    sum(
                        self.model.tank_bin[tank, burn].value
                        for tank in self.model.tank_idx
                    ),
                    sum(
                        self.model.m_prop[tank, burn].value
                        for tank in self.model.tank_idx
                    ),
                )
            )
        print("Total spacecraft mass: {}".format(self.model.total_mass.value))
