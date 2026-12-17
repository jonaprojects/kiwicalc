"""Regression tests for Phase D: deterministic Function equality and FunctionChain compatibility."""

import math

import numpy as np
import pytest

import kiwicalc as kw


def test_function_equality_is_structural_alpha_equivalent_and_deterministic():
    f1 = kw.Function("f(x)=x+1")
    f2 = kw.Function("g(x)=1+x")
    f3 = kw.Function("h(theta)=theta+1")
    f4 = kw.Function("k(x)=x+2")

    assert f1 == f2
    assert f2 == f3
    assert f1 == f3  # transitivity
    assert f1 != f4
    assert f1 == "1+t"
    assert (f1 == "not valid (") is False
    assert (f1 == None) is False  # noqa: E711
    assert (f1 == object()) is False

    # Positional semantics preserved for multivariable functions
    assert kw.Function("f(x,y)=x-y") == kw.Function("g(a,b)=a-b")
    assert kw.Function("f(x,y)=x-y") != kw.Function("g(x,y)=y-x")
    assert kw.Function("f(x,y)=x-y") == kw.Function("g(y,x)=y-x")


def test_function_equality_supports_non_symbolic_formulas_without_executing_code():
    piecewise_a = kw.Function("f(x)=x if x>=0 else -x")
    piecewise_b = kw.Function("g(t)=t if t>=0 else -t")
    piecewise_c = kw.Function("h(x)=x if x>0 else -x")

    assert piecewise_a == piecewise_b
    assert piecewise_a != piecewise_c

    calls = []

    def side_effect(x):
        calls.append(x)
        return x + 1

    wrapped_a = kw.Function(side_effect)
    wrapped_b = kw.Function(side_effect)
    assert wrapped_a == wrapped_b
    assert wrapped_a != kw.Function("f(x)=x+1")
    assert calls == []

    # NumPy ufuncs have no __code__ attribute and must compare cleanly
    assert kw.Function(np.sin) == kw.Function(np.sin)
    assert kw.Function(np.sin) != kw.Function(np.cos)


def test_function_numerical_equivalence_api():
    trig_lhs = kw.Function("f(x)=sin(x)^2+cos(x)^2")
    trig_rhs = kw.Function("g(x)=1")
    assert trig_lhs.is_numerically_equivalent(trig_rhs)
    assert trig_lhs.is_numerically_equivalent(lambda x: 1.0)
    assert not trig_lhs.is_numerically_equivalent("f(x)=2")
    assert not trig_lhs.is_numerically_equivalent("f(x,y)=1")

    multivar = kw.Function("f(x,y)=(x+y)^2")
    assert multivar.is_numerically_equivalent("g(x,y)=x^2+2*x*y+y^2")
    assert not multivar.is_numerically_equivalent("g(x,y)=x^2+y^2")

    # Domain-restricted functions work when points are provided in domain
    log_a = kw.Function("f(x)=ln(x^2)")
    log_b = kw.Function("g(x)=2*ln(x)")
    assert log_a.is_numerically_equivalent(log_b, points=[1.0, 2.0, 3.5])
    assert not log_a.is_numerically_equivalent(log_b, points=[-2.0, -1.0])


def test_function_chain_validates_stage_arities_and_accepts_subchains():
    # Stage 0 may be multivariable; subsequent stages must be univariate
    chain = kw.FunctionChain("f(x,y)=x+y", "g(z)=2z", "h(w)=w-1")
    assert chain(2, 3) == 9

    with pytest.raises(ValueError, match="stage 1 must accept exactly 1 variable"):
        kw.FunctionChain("f(x)=x+1", "g(x,y)=x+y")
    with pytest.raises(ValueError, match="stage 1 must accept exactly 1 variable"):
        kw.FunctionChain("f(x)=x+1", "g()=5")

    # add_function and extend enforce stage arity atomically
    single = kw.FunctionChain("f(x)=x+1")
    with pytest.raises(ValueError, match="stage 1"):
        single.add_function("g(x,y)=x+y")
    with pytest.raises(ValueError, match="stage 2"):
        single.extend(["g(x)=2x", "h(x,y)=x+y"])
    assert len(single) == 1

    # chain() now accepts another FunctionChain (as advertised by its signature)
    subchain = kw.FunctionChain("g(x)=2x", "h(x)=x-3")
    combined = single.chain(subchain)
    assert combined is single
    assert len(combined) == 3
    assert combined(4) == 7

    # execute_reverse validates stage arities before executing
    multi_start = kw.FunctionChain("f(x,y)=x+y", "g(z)=2z")
    with pytest.raises(ValueError, match="execute chain in reverse"):
        multi_start.execute_reverse(3)
