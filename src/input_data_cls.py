from dataclasses import dataclass, field
from bidict import bidict
import warnings


@dataclass(frozen=True)
class MissionParameters:
    """Data class containing drop tank ConOps mission parameters

    Args:
        delta_v_list: List of Δv value in m/s for each maneuver.
        m_payload_list: List of payload mass in kg for each maneuver.
            Positive value means payload is picked up, and
            negative value means payload is dropped off.
        m_struc: Structural mass of spacecraft in kg.
        n_tanks: Max. number of propellant tanks
        n_side_tanks: Max. number of side tanks.
            Inline (non-side) tanks must be dropped before a certain maneuver.
        inline_drop_burn: Bunr/maneuver by which in-line tanks must be dropped.
        isp: Spacecraft engine specific impulse in seconds
        use_implicit_tank_sizing (optional): Flag to wheather to use implicit
            tank sizing constraint or not. If False, explicit one will be used.
    """

    delta_v_list: list[float] = field(
        default_factory=lambda: [500, 500, 4500, 3200, 3200, 50, 50, 4500],
    )
    m_payload_list: list[float] = field(
        default_factory=lambda: [0, 0, 25000, -500, -20000, 0, 0, -500],
    )
    m_struc: float = 20000
    n_tanks: int = 12
    n_side_tanks: int = 8
    inline_drop_burn: int = 2
    isp: float = 900
    use_implicit_tank_sizing: bool = False

    def __post_init__(self) -> None:
        """Sanity check for input values"""

        assert len(self.delta_v_list) == len(self.m_payload_list), """
        Size of list for Δv ({}) and payload mass ({}) does not match.
        Make sure they are defined for each burn.
        """.format(len(self.delta_v_list), len(self.m_payload_list))

        assert self.n_side_tanks <= self.n_tanks, """
        Number of side tanks ({}) cannot be greater than
        total number of tanks ({})""".format(self.n_side_tanks, self.n_tanks)

        assert all(value >= 0 for value in self.delta_v_list), """
        All Δv values must be nonnegative. Received Δv list: {}""".format(
            self.delta_v_list
        )

        assert all(
            value > 0
            for value in [
                self.m_struc,
                self.n_tanks,
                self.n_side_tanks,
                self.isp,
            ]
        ), """
        All of the following must be positive.
        Received values:
            Structural mass: {}
            Total number of tanks: {}
            Number of side tanks: {}
            Specific impulse: {}
        """.format(
            self.m_struc,
            self.n_tanks,
            self.n_side_tanks,
            self.isp,
        )


@dataclass(frozen=True)
class ALCParameters:
    """Data class containing ALC parameters

    Args:
        initial_weight: Initial penalty weight
        weight_update_coefficient: Penalty weight update coefficient.
            When consistency violation is significant, weight is multiplied
            by this number(higher=more aggressive weight update).
            Recommended range is [2, 3], must be greater than 1.
        weight_update_fraction: Value to define pen weight update condition.
            If consistency violation is not improved by this fraction
            from the previous iteration, penalty weight is increased
            (lower=more aggressive weight update).
            Recommended range is [0.25, 0.5], must be in (0, 1).
        tol_outer: ALC outer loop tolerance
        tol_inner: ALC inner loop tolerance
        skip_inner_loop: Indicator for whether ADMM scheme(skips inner loop) is used.
        update_initial_weight: Indicator for whether weight is updated after the 1st iteration.
        initial_weight_coefficient: Coefficient for initial weight update
            Update itself is optional.
        inner_loop_verbose: Indicator for verbose output from inner loop
            Default is False.
        outer_loop_verbose: Indicator for verbose output from outer loop
            Default is False.
        keep_outer_loop_log: Indicator for whether to keep outer loop log
            Default is False.
        shared_var_names: List of names of shared variables.
            Supported variables are "tank capacity", "tank dry mass",
            "sc structural mass", and "total propellant mass".
    """

    initial_weight: float = 1
    weight_update_coefficient: float = 2
    weight_update_fraction: float = 0.25
    tol_outer: float = 1e-5
    tol_inner: float = 1e-7
    skip_inner_loop: bool = False
    update_initial_weight: bool = False
    initial_weight_coefficient: float = 0.01
    inner_loop_verbose: bool = False
    outer_loop_verbose: bool = False
    keep_outer_loop_log: bool = False
    shared_var_names: list[str] = field(
        default_factory=lambda: ["tank capacity", "tank dry mass"]
    )

    def __post_init__(self) -> None:
        """Sanity check for input values"""

        assert self.initial_weight > 0, """
        Initial weight must be positive. Received value: {}
        """.format(self.initial_weight)

        assert self.weight_update_coefficient > 1, """
        Weight update coefficient must be greater than 1.
        Recommended range is (2, 3). Received value: {}
        """.format(self.weight_update_coefficient)

        if self.weight_update_coefficient < 2:
            warnings.warn("""Weight update coeff. is low,
                convergence might be slow.
                Consider increasing it for faster convergence""")
        elif self.weight_update_coefficient > 3:
            warnings.warn("""Weight update coeff. is high,
                penalty update might be too aggressive.
                Consider lowering it for better solution space exploration.""")

        assert 0 < self.weight_update_fraction < 1, """
        Weight update fraction must be in (0, 1). Recommended value is 0.25.
        Received value: {}""".format(self.weight_update_fraction)
        if self.weight_update_fraction < 0.25:
            warnings.warn("""Weight update fraction is low,
                penalty update might be too aggressive.
                Consider increasing it for better solution space exploration.""")
        elif self.weight_update_fraction > 0.5:
            warnings.warn("""Weight update fraction is high,
                convergence might be slow.
                Consider lowering it for faster convergence""")

        assert self.tol_outer > 0, """
        Inner loop tolerance must be positive. Received value: {}
        """.format(self.tol_outer)

        assert self.tol_inner > 0, """
        Inner loop tolerance must be positive. Received value: {}
        """.format(self.tol_inner)

        assert 1e-3 <= self.initial_weight_coefficient < 1, """
        Initial weight coefficient must be in [1e-3, 1). Received value: {}
        """.format(self.initial_weight_coefficient)

        supported_names = [
            "tank capacity",
            "tank dry mass",
            "sc structural mass",
            "total propellant mass",
        ]
        for var_name in self.shared_var_names:
            assert var_name in supported_names, """
            {} is not supported as a shared variable.
            Currently supported variables are {}""".format(var_name, supported_names)


@dataclass(frozen=True)
class SolverParameters:
    """Data class containing solver parameters

    Args:
        mip_solver_name: Name of MIP solver to use. Allowed values are:
            "gurobi", "cplex", "cbc", "glpk"
        mip_solver_verbose: Indicator for verbose output from MIP solver
        mip_solver_tol: Tolerance for MIP solver
    """

    mip_solver_name: str = "gurobi"
    mip_solver_verbose: bool = False
    mip_solver_tol: float = 1e-4

    def __post_init__(self) -> None:
        "Sanity check for input values"

        assert self.mip_solver_name in [
            "gurobi",
            "cplex",
            "highs",
            "appsi_highs",
            "scip",
            "baron",
            "cbc",
            "glpk",
        ], """Specifeid MIP solver is not supported. Allowed values are:
        "gurobi", "cplex", "highs", "scip", "cbc", "glpk". Received value: {}""".format(
            self.mip_solver_name
        )


@dataclass(frozen=True)
class InitialGuessDef:
    """Data class containing initial guess definitions

    Args:
        tank_dry_mass_frac: Ratio of tank dry mass over tank prop capacity.
            Must be between 0 and 1, and recommended range is 0.05 to 0.2.
        optimize_tank_cap: Indication of whether tank capacity is optimized.
            If set to False, a fixed value of tank capacity will be used.
        tank_cap: Propellant tank capacity in kg. Only needed if
            optimize_tank_cap option is False.
    """

    tank_dry_mass_frac: float = 0.15
    optimize_tank_cap: bool = True
    vary_sc_struc_mass: bool = True
    tank_cap: float | None = None

    def __post_init__(self) -> None:
        """Sanity check for input values"""
        assert 0 < self.tank_dry_mass_frac < 1, """
        Tank dry mass fraction must be between 0 and 1.
        Recieved value: {}""".format(self.tank_dry_mass_frac)

        if self.tank_dry_mass_frac > 0.2:
            warnings.warn("""Tank dry mass fraction seems too large.
                          Recommended range is (0.05, 0.2)""")
        if self.tank_dry_mass_frac < 0.05:
            warnings.warn("""Tank dry mass fraction seems too small.
                          Recommended range is (0.05, 0.2)""")

        if self.optimize_tank_cap and self.tank_cap is not None:
            warnings.warn(
                """Specified tank capacity will be ignored
                since the initial guess will be autogenerated with the given
                tank dry mass fraction of {}. If you want to use
                a specific value for the tank capacity, turn off
                optimize_tank_cap""".format(self.tank_dry_mass_frac)
            )

        if not self.optimize_tank_cap:
            if self.tank_cap is None:
                raise ValueError("""You must either turn on
                    optimize_tank_cap or specify  tank capacity.""")
            else:
                assert self.tank_cap > 0, """
                Initial guess for tank capacity must be positive.
                Received value: {} """.format(self.tank_cap)


@dataclass
class UserInput:
    """Wrapper class for user inputs"""

    mission: MissionParameters
    alc: ALCParameters
    solver: SolverParameters
    ini_guess: InitialGuessDef

    def __post_init__(self):
        self.dim_shared_var: int = len(self.alc.shared_var_names)
        shard_var_dict: dict[str, int] = {}
        for name_id in range(self.dim_shared_var):
            var_name = self.alc.shared_var_names[name_id]
            shard_var_dict[var_name] = name_id
        self.shard_var_dict: bidict[str, int] = bidict(shard_var_dict)
        if self.ini_guess.vary_sc_struc_mass:
            for var_name in ["sc structural mass", "total propellant mass"]:
                assert var_name in self.alc.shared_var_names, """
                Add {} to shared_var_names or turn off vary_sc_struc_mass option""".format(
                    var_name
                )
