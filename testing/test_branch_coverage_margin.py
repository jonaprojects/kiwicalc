"""Targeted branch-coverage tests for equations.system, plotting.math_plots, plotting.advanced_plots, and functions."""

import math

import matplotlib.pyplot as plt
import numpy as np
import pytest

import kiwicalc as kw
from kiwicalc.plotting import advanced_plots, math_plots


# ---------------------------------------------------------------------------
# kiwicalc.equations.system
# ---------------------------------------------------------------------------

def test_linear_system_helpers_and_validation_branches(capsys):
    system = kw.LinearSystem(["x+y=5", "x-y=1"])
    assert system.variables == []
    matrix, vector = system.to_matrix_and_vector()
    assert len(matrix) == 2 and len(vector) == 2
    system.simplify()
    system.print_solutions()
    captured = capsys.readouterr().out
    assert "x = 3" in captured and "y = 2" in captured

    with pytest.raises(ValueError, match="at least one variable"):
        kw.solve_linear_system(["1=1"])
    with pytest.raises(ValueError, match="distinct, non-empty"):
        kw.solve_linear_system(["x=1"], variables=["x", "x"])
    with pytest.raises(ValueError, match="distinct, non-empty"):
        kw.solve_linear_system(["x=1"], variables=[""])
    with pytest.raises(TypeError, match="must be strings"):
        kw.solve_linear_system([123], variables=["x"])
    with pytest.raises(ValueError, match="at least one equation"):
        kw.solve_linear_system([], variables=["x"])
    with pytest.raises(ValueError, match="inconsistent"):
        kw.solve_linear_system(["x+y=1", "x+y=2"])
    with pytest.raises(ValueError, match="unique solution"):
        kw.solve_linear_system(["x+y=1"], variables=["x", "y"])


def test_solve_poly_system_and_random_generators_validation_branches(capsys):
    with pytest.raises(ValueError, match="At least one"):
        kw.solve_poly_system([])
    with pytest.raises(ValueError, match="epsilon"):
        kw.solve_poly_system(["x=0"], epsilon=0)
    with pytest.raises(ValueError, match="nmax"):
        kw.solve_poly_system(["x=0"], nmax=0)
    with pytest.raises(ValueError, match="nmax"):
        kw.solve_poly_system(["x=0"], nmax=True)
    with pytest.raises(TypeError, match="show_steps"):
        kw.solve_poly_system(["x=0"], show_steps="yes")
    with pytest.raises(ValueError, match="At least one variable"):
        kw.solve_poly_system(["1=0"])
    with pytest.raises(ValueError, match="finite"):
        kw.solve_poly_system(["x=0"], initial_vals={"x": float("nan")})
    with pytest.raises(ValueError, match="one equation per variable"):
        kw.solve_poly_system(["x+y=1"], initial_vals={"x": 0.0, "y": 0.0})
    with pytest.raises(TypeError, match="Poly objects"):
        kw.solve_poly_system([object()], initial_vals={"x": 0.0})
    with pytest.raises(ValueError, match="must match"):
        kw.solve_poly_system(["x=0"], initial_vals={"y": 0.0})

    solved = kw.solve_poly_system(["x-2=0", "y-3=0"], initial_vals={"x": 0.0, "y": 0.0}, show_steps=True)
    assert solved["x"] == pytest.approx(2.0)
    assert "0:" in capsys.readouterr().out

    with pytest.warns(UserWarning):
        kw.solve_poly_system(["x^2-2=0"], initial_vals={"x": 100.0}, epsilon=1e-12, nmax=1)

    with pytest.raises(ValueError):
        kw.random_linear_system([])
    with pytest.raises(ValueError):
        kw.random_linear_system(["x", "x"])
    with pytest.raises(ValueError, match="invertible"):
        kw.random_linear_system(["x", "y"], coefficients_range=(0, 0))
    equations, solutions = kw.random_linear_system(["x", "y"], get_solutions=True)
    assert len(equations) == 2 and len(solutions) == 2

    poly_eqs = kw.random_poly_system(["x", "y"])
    assert len(poly_eqs) == 2
    with pytest.raises(ValueError):
        kw.random_poly_system([])
    with pytest.raises(ValueError):
        kw.random_poly_system(["1bad"])


# ---------------------------------------------------------------------------
# kiwicalc.plotting.math_plots
# ---------------------------------------------------------------------------

def test_math_plots_helpers_and_piecewise_branches():
    with pytest.raises(TypeError):
        math_plots._count(True, "n")
    with pytest.raises(ValueError):
        math_plots._count(0, "n", minimum=1)
    with pytest.raises(ValueError):
        math_plots._interval((1,), "bounds")
    with pytest.raises(ValueError):
        math_plots._interval((2, 1), "bounds")
    with pytest.raises(ValueError):
        math_plots._function(float("inf"))
    with pytest.raises(TypeError):
        math_plots._function(object())

    assert math_plots._evaluate(kw.Function("f(x)=x+1"), [1, 2]).tolist() == [2.0, 3.0]
    assert math_plots._evaluate(kw.Poly("x+1"), [1, 2]).tolist() == [2.0, 3.0]
    assert math_plots._evaluate(lambda x: 5.0, [1, 2]).tolist() == [5.0, 5.0]

    def scalar_only(x):
        if isinstance(x, np.ndarray):
            raise TypeError("scalar only")
        if x == 0:
            raise ZeroDivisionError
        return 1.0 / x

    evaluated = math_plots._evaluate(scalar_only, [0.0, 2.0])
    assert np.isnan(evaluated[0]) and evaluated[1] == pytest.approx(0.5)

    for alias in ("[]", "[)", "(]", "()"):
        assert len(math_plots._closure(alias)) == 2
    with pytest.raises(ValueError):
        math_plots._closure("invalid")
    with pytest.raises(ValueError):
        math_plots._closure((True,))
    with pytest.raises(ValueError):
        math_plots._closure((1, 0))

    fig, ax = plt.subplots()
    with pytest.raises(ValueError):
        math_plots.plot_piecewise([((0, 1), "x")], endpoint_size=-1, show=False)
    with pytest.raises(TypeError):
        math_plots.plot_piecewise(123, show=False)
    with pytest.raises(ValueError):
        math_plots.plot_piecewise([], show=False)
    with pytest.raises(ValueError):
        math_plots.plot_piecewise([((0, 1),)], show=False)

    res = math_plots.plot_piecewise(
        [((0, 1), lambda x: np.where(x == 0, np.nan, x)), ((1, 2), "x^2", "[]")],
        sampling="adaptive",
        samples=20,
        fig=fig,
        ax=ax,
        show=False,
    )
    assert len(res.lines) == 2
    plt.close(fig)


def test_math_plots_region_inequality_parametric_polar_sequence_and_error_band():
    fig, ax = plt.subplots()
    art1 = math_plots.plot_region(
        0, "x", interval=(0, 2), samples=11,
        where=lambda x, lo, hi: hi > lo, fig=fig, ax=ax, show=False,
    )
    assert art1 is not None
    art2 = math_plots.plot_region(
        0, "x", interval=(0, 2), samples=11,
        where=lambda x: x > 0.5, fig=fig, ax=ax, show=False,
    )
    assert art2 is not None
    art3 = math_plots.plot_region(
        0, "x", interval=(0, 2), samples=11,
        where=np.ones(11, dtype=bool), fig=fig, ax=ax, show=False,
    )
    assert art3 is not None
    with pytest.raises(ValueError, match="shape"):
        math_plots.plot_region(0, "x", interval=(0, 2), samples=11, where=[True, False], show=False)

    with pytest.raises(ValueError, match="max_points"):
        math_plots.plot_inequality("x+y<=1", samples=10, max_points=50, show=False)
    with pytest.raises(ValueError, match="must contain"):
        math_plots.plot_inequality("x+y=1", samples=5, show=False)
    with pytest.raises(ValueError, match="relation"):
        math_plots.plot_inequality("x", "y", relation="==", samples=5, show=False)

    def scalar_pred(x, y):
        if isinstance(x, np.ndarray):
            raise TypeError("scalar only")
        return x + y > 0

    ineq1 = math_plots.plot_inequality(
        scalar_pred, x_range=(-1, 1), y_range=(-1, 1), samples=6,
        boundary=False, color="blue", fig=fig, ax=ax, show=False,
    )
    assert ineq1.kiwicalc_boundary is None
    ineq2 = math_plots.plot_inequality(
        "x", 0, relation=">=", x_range=(-1, 1), y_range=(-1, 1), samples=6,
        fig=fig, ax=ax, show=False,
    )
    assert ineq2 is not None
    with pytest.raises(ValueError):
        math_plots.plot_inequality(lambda x, y: np.array([True, False]), samples=4, show=False)

    p1 = math_plots.plot_parametric("cos(t)", "sin(t)", samples=15, equal_aspect=True, fig=fig, ax=ax, show=False)
    assert p1 is not None
    p2 = math_plots.plot_polar("1+cos(theta)", samples=15, equal_aspect=False, fig=fig, ax=ax, show=False)
    assert p2 is not None

    with pytest.raises(TypeError):
        math_plots.plot_sequence(lambda n: n, start=True, show=False)
    with pytest.raises(ValueError, match="zero"):
        math_plots.plot_sequence(lambda n: n, start=1, stop=5, step=0, show=False)
    with pytest.raises(ValueError, match="integers"):
        math_plots.plot_sequence(lambda n: n, indices=[], show=False)
    with pytest.raises(ValueError, match="empty"):
        math_plots.plot_sequence(lambda n: n, start=5, stop=1, step=1, show=False)
    with pytest.raises(ValueError, match="match"):
        math_plots.plot_sequence([1, 2], indices=[1, 2, 3], show=False)
    with pytest.raises(ValueError, match="finite"):
        math_plots.plot_sequence([1.0, float("nan")], indices=[1, 2], show=False)

    seq_container = math_plots.plot_sequence(lambda n: n * 2, start=3, stop=1, step=-1, fig=fig, ax=ax, show=False)
    assert seq_container.kiwicalc_indices.tolist() == [3, 2, 1]
    seq_obj = math_plots.plot_sequence(kw.ArithmeticProg(1, 2), indices=[1, 2, 3], fig=fig, ax=ax, show=False)
    assert seq_obj.kiwicalc_values.tolist() == [1.0, 3.0, 5.0]

    with pytest.raises(ValueError, match="non-negative"):
        math_plots.plot_error_band("x", -1, start=0, stop=1, samples=5, show=False)
    band = math_plots.plot_error_band("x^2", 0.2, start=0, stop=1, samples=10, sampling="adaptive", fig=fig, ax=ax, show=False)
    assert band is not None
    plt.close(fig)


# ---------------------------------------------------------------------------
# kiwicalc.plotting.advanced_plots
# ---------------------------------------------------------------------------

def test_advanced_plots_phase_portrait_validation_and_branches():
    with pytest.raises(ValueError, match="max_field_points"):
        advanced_plots.plot_phase_portrait("y", "-x", density=10, max_field_points=50, show=False)
    with pytest.raises(ValueError, match="escape"):
        advanced_plots.plot_phase_portrait("y", "-x", density=5, escape=-1, show=False)
    with pytest.raises(ValueError, match="equilibrium_tolerance"):
        advanced_plots.plot_phase_portrait("y", "-x", density=5, equilibrium_tolerance=-1, show=False)
    with pytest.raises(TypeError):
        advanced_plots.plot_phase_portrait("not_callable", None, density=5, show=False)
    with pytest.raises(TypeError):
        advanced_plots.plot_phase_portrait("y", "-x", density=5, initial_conditions=123, show=False)
    with pytest.raises(ValueError, match="max_trajectory_points"):
        advanced_plots.plot_phase_portrait("y", "-x", density=5, initial_conditions=[(1, 0)], trajectory_steps=20, max_trajectory_points=5, show=False)
    with pytest.raises(ValueError, match="finite coordinates"):
        advanced_plots.plot_phase_portrait("y", "-x", density=5, initial_conditions=[(1, float("nan"))], trajectory_steps=5, show=False)

    fig, ax = plt.subplots()
    result = advanced_plots.plot_phase_portrait(
        lambda x, y: (y, -x),
        density=6,
        initial_conditions=[(1.0, 0.0)],
        t_span=(0, 1),
        trajectory_steps=10,
        equilibria=False,
        fig=fig,
        ax=ax,
        show=False,
    )
    assert result.equilibria is None and len(result.trajectories) == 1

    # Scalar constant component + string component + escape break
    result_const = advanced_plots.plot_phase_portrait(
        1.0, "y",
        density=5,
        initial_conditions=[(0.0, 1.0)],
        t_span=(0, 10),
        trajectory_steps=20,
        escape=2.0,
        equilibria=True,
        fig=fig,
        ax=ax,
        show=False,
    )
    assert len(result_const.trajectories) == 1
    plt.close(fig)


def test_advanced_plots_convergence_transform_and_bifurcation_branches():
    with pytest.raises(ValueError, match="metric"):
        advanced_plots.plot_convergence([1.0, 0.5], metric="bad", show=False)
    with pytest.raises(TypeError, match="log_scale"):
        advanced_plots.plot_convergence([1.0, 0.5], log_scale="yes", show=False)
    with pytest.raises(TypeError, match="iterable"):
        advanced_plots.plot_convergence(123, show=False)
    with pytest.raises(ValueError, match="equal length"):
        advanced_plots.plot_convergence([1.0, 0.5], x=[1], show=False)
    with pytest.raises(ValueError, match="finite"):
        advanced_plots.plot_convergence([1.0, float("nan")], show=False)
    with pytest.raises(ValueError, match="non-negative"):
        advanced_plots.plot_convergence([1.0, -0.5], log_scale=True, show=False)

    fig, ax = plt.subplots()
    l1 = advanced_plots.plot_convergence([1.0, 0.1, 0.0], metric="residual", fig=fig, ax=ax, show=False)
    assert l1 is not None
    l2 = advanced_plots.plot_convergence([1.0, 1.5, 2.0], metric="estimate", log_scale=False, fig=fig, ax=ax, show=False)
    assert l2 is not None

    with pytest.raises(ValueError, match="coordinate array"):
        advanced_plots.plot_transform([1, 2, 3], np.eye(3), show=False)
    with pytest.raises(ValueError, match="finite"):
        advanced_plots.plot_transform([[0.0, float("nan")]], np.eye(3), show=False)
    with pytest.raises(TypeError, match="connect"):
        advanced_plots.plot_transform([[0.0, 0.0], [1.0, 1.0]], np.eye(3), connect="yes", show=False)
    with pytest.raises(ValueError, match="zero homogeneous"):
        advanced_plots.plot_transform([[0.0, 0.0]], np.zeros((3, 3)), show=False)
    with pytest.raises(ValueError, match="3x3 matrix"):
        advanced_plots.plot_transform([[0.0, 0.0]], "not_a_transform", show=False)
    with pytest.raises(ValueError, match="two coordinates"):
        advanced_plots.plot_transform([[0.0, 0.0]], lambda pt: (1.0, 2.0, 3.0), show=False)
    with pytest.raises(ValueError, match="finite"):
        advanced_plots.plot_transform([[0.0, 0.0]], lambda pt: (float("nan"), 0.0), show=False)

    # Point-by-point callable fallback + connectors + equal_aspect=False
    t_res = advanced_plots.plot_transform(
        [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]],
        lambda pt: (pt[0] + 1.0, pt[1] + 2.0) if isinstance(pt, tuple) else (_ for _ in ()).throw(TypeError()),
        connect=False,
        connectors=2,
        equal_aspect=False,
        fig=fig,
        ax=ax,
        show=False,
    )
    assert len(t_res.connectors) == 2

    # Curve2D transform branch
    c1 = kw.Ellipse(radius_x=2, radius_y=1)
    c2 = kw.Ellipse(radius_x=1, radius_y=2)
    t_curve = advanced_plots.plot_transform(c1, c2, samples=10, fig=fig, ax=ax, show=False)
    assert t_curve.original is not None

    with pytest.raises(ValueError, match="max_points"):
        advanced_plots.plot_bifurcation(lambda x, r: r * x * (1 - x), parameter_range=(2.5, 3.5), parameter_samples=10, keep=10, max_points=50, show=False)
    with pytest.raises(ValueError, match="max_iterations"):
        advanced_plots.plot_bifurcation(lambda x, r: r * x * (1 - x), parameter_range=(2.5, 3.5), parameter_samples=10, burn_in=10, keep=10, max_iterations=50, show=False)
    with pytest.raises(ValueError, match="initial_state"):
        advanced_plots.plot_bifurcation(lambda x, r: r * x, parameter_range=(0, 1), initial_state=float("nan"), parameter_samples=5, burn_in=1, keep=2, show=False)
    with pytest.raises(ValueError, match="escape"):
        advanced_plots.plot_bifurcation(lambda x, r: r * x, parameter_range=(0, 1), escape=0, parameter_samples=5, burn_in=1, keep=2, show=False)
    with pytest.raises(TypeError, match="callable"):
        advanced_plots.plot_bifurcation("not_callable", parameter_range=(0, 1), parameter_samples=5, burn_in=1, keep=2, show=False)

    def diverging_map(x, r):
        if r > 0.5:
            raise ZeroDivisionError
        return x * 1000.0

    bif = advanced_plots.plot_bifurcation(
        diverging_map, parameter_range=(0.0, 1.0), initial_state=1.0,
        parameter_samples=4, burn_in=0, keep=3, escape=10.0, fig=fig, ax=ax, show=False,
    )
    assert bif is not None
    plt.close(fig)


# ---------------------------------------------------------------------------
# kiwicalc.functions.function & kiwicalc.functions.chain edge branches
# ---------------------------------------------------------------------------

def test_function_and_chain_remaining_edge_branches():
    with pytest.raises(ValueError, match="cannot be empty"):
        kw.Function("f(x,)=x")
    with pytest.raises(ValueError, match="Invalid function name"):
        kw.Function("for(x)=x")
    with pytest.raises(ValueError, match="Invalid function name"):
        kw.Function("__bad(x)=x")

    cond = kw.Function("f(x)=x if x>=0 else -x")
    assert cond(-3) == 3

    def with_optional_kw(x, *, scale=2):
        return x * scale

    wrapped = kw.Function(with_optional_kw)
    assert wrapped.variables == ["x"] and wrapped(4) == 8

    f = kw.Function("f(x,y)=x+1")
    with pytest.warns(DeprecationWarning), pytest.raises(TypeError):
        f["bad"] = "a"
    with pytest.warns(DeprecationWarning), pytest.raises(TypeError):
        f[0:1] = "not_an_iterable_of_names"
    with pytest.warns(DeprecationWarning), pytest.raises(TypeError):
        del f["bad"]
    with pytest.warns(DeprecationWarning):
        del f[1:2]
    assert f.variables == ["x"]

    # is_numerically_equivalent edge branches
    assert kw.Function("f()=5").is_numerically_equivalent("g()=5")
    assert not kw.Function("f()=5").is_numerically_equivalent("g()=6")
    assert kw.Function("f(x)=x==2").is_numerically_equivalent("g(x)=x==2", points=[1, 2, 3])
    assert not kw.Function("f(x)=x==2").is_numerically_equivalent("g(x)=x==3", points=[1, 2, 3])
    assert kw.Function(lambda x: complex(x, 1)).is_numerically_equivalent(lambda x: complex(x, 1), points=[1, 2])
    assert not kw.Function(lambda x: complex(x, 1)).is_numerically_equivalent(lambda x: complex(x, 2), points=[1, 2])
    assert not kw.Function("f(x)=sqrt(x)").is_numerically_equivalent("g(x)=sqrt(x)", points=[-2, -1])
    with pytest.raises(ValueError, match="at least 1"):
        kw.Function("f(x)=x").is_numerically_equivalent("g(x)=x", samples=0)

    # FunctionChain edge branches
    empty_chain = kw.FunctionChain()
    with pytest.raises(ValueError, match="empty"):
        empty_chain.plot(show=False)
    with pytest.raises(ValueError, match="without any variables"):
        kw.FunctionChain("f()=3").plot(show=False)
    with pytest.raises(ValueError, match="one or two variables"):
        kw.FunctionChain("f(x,y,z)=x+y+z").plot(show=False)
    with pytest.raises(TypeError):
        empty_chain.extend("f(x)=x")
    multi_chain = kw.FunctionChain("f(x,y)=x+y", "g(z)=2z")
    with pytest.raises(ValueError, match="must accept exactly 1 variable"):
        multi_chain.execute_indices([1, 0], 3)
