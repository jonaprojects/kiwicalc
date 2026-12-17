"""Regression and symbolic-vs-numerical oracle tests for Phase B calculus contracts."""

import math

import pytest

import kiwicalc as kw


def _central_difference(function, x, h=1e-6):
    return (function(x + h) - function(x - h)) / (2 * h)


def _central_partial(function, point, axis, h=1e-6):
    plus = list(point)
    minus = list(point)
    plus[axis] += h
    minus[axis] -= h
    return (function(*plus) - function(*minus)) / (2 * h)


def test_constant_and_linear_derivatives_preserve_arity_and_fix_linear_newton():
    constant = kw.Function("f(x)=3")
    constant_deriv = constant.derivative()
    assert isinstance(constant_deriv, kw.Function)
    assert constant_deriv.variables == ["x"]
    assert constant_deriv.num_of_variables == 1
    assert constant_deriv(10) == 0

    zero_arg = kw.Function("f()=3")
    zero_arg_deriv = zero_arg.derivative()
    assert isinstance(zero_arg_deriv, kw.Function)
    assert zero_arg_deriv.variables == []
    assert zero_arg_deriv() == 0

    linear = kw.Function("f(x)=2x+1")
    linear_deriv = linear.derivative()
    assert isinstance(linear_deriv, kw.Function)
    assert linear_deriv.variables == ["x"]
    assert linear_deriv.num_of_variables == 1
    assert linear_deriv(5) == 2
    assert linear.newton(5) == pytest.approx(-0.5)
    assert linear.max_and_min() == ([], [])


@pytest.mark.parametrize(
    ("formula", "probe"),
    [
        ("f(x)=3", 2.5),
        ("f(x)=2x+1", 2.5),
        ("f(x)=x^3-4x+7", 1.5),
        ("f(x)=(x^2+1)/(x-1)", 2.5),
        ("f(x)=1/(x^2+1)", 1.25),
        ("f(x)=ln(x^2+1)", 1.5),
        ("f(x)=log(x)", 2.0),
        ("f(x)=log10(x)", 2.5),
        ("f(x)=log2(x)", 3.0),
        ("f(x)=log(x, 3)", 2.5),
        ("f(x)=sin(x^2)+cos(2x)", 0.7),
        ("f(x)=tan(x)", 0.4),
        ("f(x)=asin(x)", 0.4),
        ("f(x)=acos(x)", 0.4),
        ("f(x)=atan(x)", 1.2),
        ("f(x)=sqrt(x^2+1)", 1.7),
        ("f(x)=2^x", 1.3),
        ("f(x)=e^(3x)", 0.5),
        ("f(x)=x^x", 1.5),
        ("f(theta)=theta^2+sin(theta)", 0.8),
    ],
)
def test_univariate_derivative_matches_numerical_finite_difference_oracle(formula, probe):
    function = kw.Function(formula)
    derivative = function.derivative()

    assert isinstance(derivative, kw.Function)
    assert derivative.variables == function.variables
    assert derivative.num_of_variables == 1
    assert derivative(probe) == pytest.approx(_central_difference(function, probe), rel=1e-5, abs=1e-6)


def test_multivariate_partial_derivatives_match_numerical_oracle_and_validate_variables():
    function = kw.Function("f(x,y)=x^2*y+sin(x*y)+ln(y)")

    dx = function.partial_derivative("x")
    dy = function.partial_derivative(("y",))
    dxy = function.partial_derivative(("x", "y"))

    assert isinstance(dx, kw.Function)
    assert dx.variables == ["x", "y"]
    assert dy.variables == ["x", "y"]
    assert dxy.variables == ["x", "y"]

    point = (1.3, 2.1)
    assert dx(*point) == pytest.approx(_central_partial(function, point, axis=0), rel=1e-5, abs=1e-6)
    assert dy(*point) == pytest.approx(_central_partial(function, point, axis=1), rel=1e-5, abs=1e-6)
    assert dxy(*point) == pytest.approx(_central_partial(dx, point, axis=1), rel=1e-5, abs=1e-6)

    univariate = kw.Function("f(x)=x^2")
    assert univariate.partial_derivative("x")(3) == pytest.approx(6)
    with pytest.raises(ValueError, match="Unknown variable"):
        univariate.partial_derivative("y")
    with pytest.raises(ValueError, match="Unknown variable"):
        univariate.partial_derivative(("y",))
    with pytest.raises(ValueError, match="At least one variable"):
        univariate.partial_derivative(())
    with pytest.raises(TypeError):
        univariate.partial_derivative(123)


@pytest.mark.parametrize(
    ("formula", "probe"),
    [
        ("f(x)=3", 2.0),
        ("f(x)=x^2+2x+1", 3.0),
        ("f(theta)=theta^2+3theta", 2.0),
        ("f(x)=1/x", 2.5),
        ("f(x)=sin(2x+1)", 0.6),
        ("f(x)=cos(3x)", 0.4),
        ("f(x)=exp(2x)", 0.5),
        ("f(x)=sqrt(x+1)", 2.0),
    ],
)
def test_integral_returns_function_whose_derivative_matches_original(formula, probe):
    function = kw.Function(formula)
    antiderivative = function.integral()

    assert isinstance(antiderivative, kw.Function)
    assert antiderivative.variables == function.variables
    assert antiderivative.num_of_variables == 1
    assert _central_difference(antiderivative, probe) == pytest.approx(function(probe), rel=1e-5, abs=1e-6)
    if "1/x" not in formula:
        assert antiderivative.derivative()(probe) == pytest.approx(function(probe), rel=1e-6, abs=1e-6)


def test_calculus_rejects_callable_backed_and_invalid_arity_and_incline_raises():
    callable_func = kw.Function(lambda x: x**2)
    with pytest.raises(TypeError):
        callable_func.derivative()
    with pytest.raises(TypeError):
        callable_func.partial_derivative("x")
    with pytest.raises(TypeError):
        callable_func.integral()

    with pytest.raises(ValueError):
        kw.Function("f()=3").integral()

    with pytest.raises(NotImplementedError):
        kw.Function("f(x)=x^2").incline_and_decline()
