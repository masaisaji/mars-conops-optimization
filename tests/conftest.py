import pytest
import numpy as np
from numpy.typing import ArrayLike


def pytest_addoption(parser):
    parser.addoption("--show-metrics", action="store_true")


@pytest.fixture
def assert_opt_result(metrics_printer):
    """
    This fixture returns a callable; call it inside tests to assert closeness
    and print metrics (with `--show-metrics` flag).
    ”"""

    def _assert_opt_result(
        res: dict,
        *,
        ref_obj: float,
        ref_design_vars: np.ndarray,
        rtol_obj: float,
        rtol_var: float,
        atol_obj: float = 0.0,
        atol_var: float = 0.0,
        prefix: str = "",
    ) -> None:
        """
        Assert an optimization result dict matches reference values, while optionally printing
        NumPy allclose-style diagnostics (for use with `pytest --show-metrics`).

        Expects `res` to contain:
        - "obj": scalar objective value
        - "design vars": array-like design-variable values

        Prints diagnostics via `metrics_printer(...)` (typically a fixture that only emits output
        when a CLI flag is enabled), then performs:
        - pytest.approx check on the objective using (rtol_obj, atol_obj)
        - np.testing.assert_allclose check on design vars using (rtol_var, atol_var)

        Args:
            res: Optimization result dictionary with keys "obj" and "design vars".
            ref_obj: Reference objective value.
            ref_design_vars: Reference design-variable array.
            rtol_obj: Relative tolerance for objective comparison.
            rtol_var: Relative tolerance for design-variable comparison.
            atol_obj: Absolute tolerance for objective comparison.
            atol_var: Absolute tolerance for design-variable comparison.
            prefix: Optional label prefix added to printed metric names.
        """
        p = f"{prefix} " if prefix else ""

        metrics_printer(
            format_allclose_metrics(
                actual=res["obj"],
                desired=ref_obj,
                rtol=rtol_obj,
                atol=atol_obj,
                name=f"{p}objective",
            )
        )
        metrics_printer(
            format_allclose_metrics(
                actual=res["design vars"],
                desired=ref_design_vars,
                rtol=rtol_var,
                atol=atol_var,
                name=f"{p}design vars",
            )
        )

        assert res["obj"] == pytest.approx(expected=ref_obj, rel=rtol_obj, abs=atol_obj)
        np.testing.assert_allclose(
            res["design vars"], ref_design_vars, rtol=rtol_var, atol=atol_var
        )

    return _assert_opt_result


@pytest.fixture
def metrics_printer(pytestconfig, capsys):
    """
    Returns a function that prints to the real terminal only when --show-metrics is set.
    Solver output remains captured (unless you use -s).
    """
    enabled = pytestconfig.getoption("--show-metrics")

    def _print(msg: str) -> None:
        if enabled:
            # Bypass pytest capture *only for this print*
            with capsys.disabled():
                print(msg)

    return _print


def format_allclose_metrics(
    actual: ArrayLike,
    desired: ArrayLike,
    *,
    rtol: float,
    atol=0.0,
    name: str = "",
) -> str:
    """
    Print NumPy allclose-style diagnostics regardless of tests pass/fail

    Computes absolute error |actual - desired| and the per-entry tolerance
    atol + rtol*|desired| (same rule used by numpy.isclose/allclose), then prints:
      - for scalars (0-D): a single-line summary with abs_diff, tol, rel_diff, margin
      - for arrays: max abs/rel diffs and the worst (largest margin) index/value

    Intended for debugging tests with `pytest -s` (or `--capture=tee-sys`).

    Args:
        actual: Test output (scalar or array-like).
        desired: Reference value(s) (scalar or array-like).
        rtol: Relative tolerance used in the allclose rule.
        atol: Absolute tolerance used in the allclose rule.
        name: Optional label prefix for the printed block (e.g., "design vars").
    """

    actual = np.asarray(actual, float)
    desired = np.asarray(desired, float)

    abs_diff = np.abs(actual - desired)
    tol = atol + rtol * np.abs(desired)
    rel_diff = abs_diff / np.maximum(np.abs(desired), 1e-300)

    margin = abs_diff - tol
    worst = np.unravel_index(np.argmax(margin), margin.shape)

    prefix = f"{name}: " if name else ""

    # 0-D (scalar)
    if abs_diff.ndim == 0:
        rel_diff = float(abs_diff / max(float(np.abs(desired)), 1e-300))
        return (
            f"\n{prefix}rtol={rtol} atol={atol}\n"
            f"  actual={float(actual):.9g} desired={float(desired):.9g}\n"
            f"  abs_diff={float(abs_diff):.3e} rel_diff={rel_diff:.3e}\n"
        )

    # N-D (arrays)
    rel_diff = abs_diff / np.maximum(np.abs(desired), 1e-300)
    margin = abs_diff - tol
    worst = np.unravel_index(np.argmax(margin), margin.shape)

    return (
        f"{prefix}rtol={rtol} atol={atol}\n"
        f"  max_abs_diff={abs_diff.max(initial=0.0):.3e}  max_rel_diff={rel_diff.max(initial=0.0):.3e}\n"
        f"  worst@{worst}: actual={actual[worst]:.6g} desired={desired[worst]:.6g}\n"
        f"  abs_diff={abs_diff[worst]:.3e}  rel_diff={rel_diff[worst]:.3e}"
    )
