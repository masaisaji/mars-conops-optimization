import numpy as np
import warnings
from pyomo.opt import SolverStatus, TerminationCondition, SolverFactory
from pyomo.environ import ConcreteModel


def solve_pyomo_model_w_ipopt(m: ConcreteModel, verbose: bool = True):
    """
    Solve a Pyomo model with IPOPT using fixed default options and load the
    resulting solution back into the model.

    This helper solves the given model with IPOPT using a limited-memory
    Hessian approximation and the tolerances specified inside the function.
    The solver results are first obtained with ``load_solutions=False`` so
    that IPOPT termination can be inspected before loading values into the
    model.

    Termination handling:
    - If IPOPT terminates optimally, the solution is loaded normally.
    - If IPOPT reports ``Search Direction becomes Too Small``, the routine
      treats this as a recoverable "tiny step" termination and attempts to
      load the best available solution. For compatibility with Pyomo's
      result-loading logic, the solver status may be temporarily overwritten
      before calling ``m.solutions.load_from(results)``.
      Note:
        In the tiny-step case, IPOPT may not have reached the requested
        tolerance. The loaded values therefore correspond to the best
        available solution returned by IPOPT, or the previous model values
        if no new solution payload is present.
    - All other error-like terminations raise a ``RuntimeError``.

    Args:
        m: Pyomo ``ConcreteModel`` or compatible model instance to be solved.
        verbose (optional): If ``True``, emit warnings for recoverable
            non-optimal IPOPT terminations such as the tiny-step case.
            Defaults to ``False``.

    Returns:
        The input model ``m``, potentially updated in place with the loaded
        solution values.

    Raises:
        RuntimeError: If IPOPT terminates with an unrecoverable error or with
            a non-accepted termination condition.
    """
    solver = SolverFactory("ipopt")
    solver.options["tol"] = 1e-8
    solver.options["constr_viol_tol"] = 1e-8
    solver.options["hessian_approximation"] = "limited-memory"
    solver.options["check_derivatives_for_naninf"] = "yes"
    solver.options["derivative_test"] = "first-order"
    solver.options["acceptable_tol"] = 1e-5
    solver.options["acceptable_iter"] = 3
    solver.options["acceptable_compl_inf_tol"] = 0.1
    solver.options["acceptable_obj_change_tol"] = 1e-6

    if solver.has_linear_solver("ma27"):
        solver.options["linear_solver"] = "ma27"
    else:
        solver.options["linear_solver"] = "mumps"

    results = solver.solve(m, tee=False, load_solutions=False)

    status = results.solver.status
    term_cond = results.solver.termination_condition
    message: str = str(results.solver.message or "")
    exit_type: str = _ipopt_exit_category(term_cond, message)

    if exit_type == "optimal":
        m.solutions.load_from(results)
    elif exit_type == "tiny step":
        if verbose:
            warnings.warn(
                "Ipopt terminated with 'Search Direction becomes Too Small'; "
                "requested tolerance may not have been reached,"
                "continuing with the best available or previous solution.",
                RuntimeWarning,
            )
        results.solver.status = SolverStatus.ok
        results.solver.termination_condition = TerminationCondition.minStepLength
        m.solutions.load_from(results)
    elif exit_type == "other" and verbose:
        warnings.warn(
            f"Ipopt terminated with unclassified status: "
            f"status={status}, termination_condition={term_cond}, message={message}",
            RuntimeWarning,
        )
    elif exit_type == "error":
        _print_ipopt_error(status, term_cond, message)
    else:
        _print_ipopt_error(status, term_cond, message)

    return m


def _ipopt_exit_category(term_cond: TerminationCondition, message: str) -> str:
    if "Search Direction becomes Too Small" in message:
        return "tiny step"
    if term_cond == TerminationCondition.optimal:
        return "optimal"
    if term_cond == TerminationCondition.internalSolverError:
        return "error"
    return "other"


def _print_ipopt_error(status, term_cond, message) -> None:
    raise RuntimeError(
        f"IPOPT solve failed:\n"
        f"status={status}\ntermination={term_cond}\nmessage={message}",
    )


def repair_initial_guess(
    ini_guess: np.ndarray,
    lb: np.ndarray,
    ub: np.ndarray,
    abs_offset: float = 1e-3,
) -> np.ndarray:
    # TODO: relative offset?
    """
    Repair an initial guess so it lies within bounds, optionally nudged
    slightly into the interior for numerical stability.

    If the initial guess is too close to the bounds, it will be moved towards
    the interior by an absolute offset. If the bounds are too tight to allow the offset,
    the guess will be moved to the midpoint of the bounds.

    Args:
        ini_guess: Initial guess vector.
        lb: Lower bound vector for variables in initial guess.
        ub: Upper bound vector for variables in initial guess.
        abs_offset: Absolute interior offset.

    Returns:
        Repaired (or original) initial guess
    """
    ini_guess = np.asarray(ini_guess, dtype=float)
    lb = np.asarray(lb, dtype=float)
    ub = np.asarray(ub, dtype=float)
    if ini_guess.shape != lb.shape or ini_guess.shape != ub.shape:
        raise ValueError("initial guess, lb, and ub must have the same shape")
    if np.any(lb > ub):
        raise ValueError("Lower bounds exceed upper bounds")
    if abs_offset < 0:
        raise ValueError("Offsets must be non-negative")
    if np.all(lb + abs_offset < ini_guess) and np.all(ini_guess < ub - abs_offset):
        return ini_guess.copy()

    repaired_guess = np.asarray(ini_guess, dtype=float).copy()
    bound_width = ub - lb
    lb_finite = np.isfinite(lb)
    ub_finite = np.isfinite(ub)
    lb_vio_indices = np.where(np.isfinite(lb) & (repaired_guess < lb + abs_offset))[0]
    ub_vio_indices = np.where(np.isfinite(ub) & (repaired_guess > ub - abs_offset))[0]

    for lb_idx in lb_vio_indices:
        if not ub_finite[lb_idx] or bound_width[lb_idx] > 2.0 * abs_offset:
            repaired_guess[lb_idx] = lb[lb_idx] + abs_offset
        else:
            repaired_guess[lb_idx] = lb[lb_idx] + 0.5 * bound_width[lb_idx]
    for ub_idx in ub_vio_indices:
        if not lb_finite[ub_idx] or bound_width[ub_idx] > 2.0 * abs_offset:
            repaired_guess[ub_idx] = ub[ub_idx] - abs_offset
        else:
            repaired_guess[ub_idx] = lb[ub_idx] + 0.5 * bound_width[ub_idx]

    return repaired_guess
