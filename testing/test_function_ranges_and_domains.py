"""Regression tests for Phase C: evaluation, domain singularities, and range contracts."""

import math

import pytest

import kiwicalc as kw


def test_range_drops_consecutive_undefined_values_without_misalignment():
    root = kw.Function("f(x)=sqrt(x)")
    values, results = root.range(-3, 2, 1)

    assert values == [0, 1, 2]
    assert results == pytest.approx([0.0, 1.0, math.sqrt(2)])
    assert None not in results
    assert len(values) == len(results)

    logarithm = kw.Function("f(x)=ln(x)")
    log_values, log_results = logarithm.range(-2, 2, 1, round_results=True)
    assert log_values == [1, 2]
    assert log_results == [0.0, round(math.log(2), 5)]


def test_range_handles_multiple_poles_and_descending_steps():
    rational = kw.Function("f(x)=1/(x*(x-1))")
    values, results = rational.range(-1, 2, 1)
    assert values == [-1, 2]
    assert results == pytest.approx([0.5, 0.5])

    descending_values, descending_results = kw.Function("f(x)=x^2").range(3, 1, -1)
    assert descending_values == [3, 2, 1]
    assert descending_results == [9, 4, 1]
    assert list(kw.Function("f(x)=x^2").range_gen(3, 1, -1)) == [(3, 9), (2, 4), (1, 1)]


def test_range_3d_skips_undefined_points_including_when_rounding():
    surface = kw.Function("f(x,y)=1/(x+y)")
    xs, ys, zs = surface.range_3d(-1, 1, 1, -1, 1, 1, round_results=True)

    assert len(xs) == len(ys) == len(zs) == 6
    assert None not in zs
    for x, y, z in zip(xs, ys, zs):
        assert x + y != 0
        assert z == pytest.approx(round(1 / (x + y), 5))


@pytest.mark.parametrize(
    ("start", "end", "step"),
    [
        (0, 5, 0),
        (0, 5, -1),
        (5, 0, 1),
        (float("nan"), 1, 1),
        (0, float("inf"), 1),
        (0, 1, float("inf")),
    ],
)
def test_range_methods_validate_step_direction_and_finite_bounds(start, end, step):
    f1 = kw.Function("f(x)=x")
    with pytest.raises(ValueError):
        f1.range(start, end, step)
    with pytest.raises(ValueError):
        list(f1.range_gen(start, end, step))

    f2 = kw.Function("f(x,y)=x+y")
    with pytest.raises(ValueError):
        f2.range_3d(start, end, step, 0, 1, 1)
    with pytest.raises(ValueError):
        f2.range_3d(0, 1, 1, start, end, step)


def test_range_methods_validate_arity_and_argument_types():
    with pytest.raises(ValueError, match="1-variable"):
        kw.Function("f(x,y)=x+y").range(0, 1, 1)
    with pytest.raises(ValueError, match="1-variable"):
        kw.Function("f()=3").range(0, 1, 1)
    with pytest.raises(ValueError, match="without variables"):
        list(kw.Function("f()=3").range_gen(0, 1, 1))
    with pytest.raises(ValueError, match="2-variable"):
        kw.Function("f(x)=x").range_3d(0, 1, 1, 0, 1, 1)
    with pytest.raises(ValueError, match="2-variable"):
        kw.Function("f(x,y,z)=x+y+z").range_3d(0, 1, 1, 0, 1, 1)
    with pytest.raises(TypeError):
        kw.Function("f(x)=x").range(True, 2, 1)


def test_compute_value_catches_overflow_and_memory_errors():
    def raise_memory(x):
        raise MemoryError("simulated")

    func = kw.Function(raise_memory)
    with pytest.warns(UserWarning):
        assert func(1) is None
