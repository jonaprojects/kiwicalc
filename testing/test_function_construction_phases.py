import copy
import math

import numpy as np
import pytest

import kiwicalc as kw
from kiwicalc.serialization import object_to_dict


@pytest.mark.parametrize(
    "source",
    [
        "",
        "f(x)=",
        "f(x)=x^",
        "f(x)=x+y",
        "f(x,x)=x",
        "lambda x x+1",
        "a,b=>a+b=>1",
        "not a valid function (",
    ],
)
def test_phase_one_malformed_function_strings_are_rejected(source):
    with pytest.raises(ValueError):
        kw.Function(source)


def test_phase_one_explicit_predicates_are_not_mistaken_for_assignment():
    predicate = kw.Function("x==2")
    assert predicate.variables == ["x"]
    assert predicate(2) is True
    assert predicate(3) is False


def test_phase_two_expression_only_inference_uses_whole_identifiers():
    function = kw.Function("theta^2+2theta+1")
    assert function.variables == ["theta"]
    assert function.function_signature == "f(theta)"
    assert function(3) == 16


def test_phase_two_inference_excludes_functions_constants_and_scientific_notation():
    function = kw.Function("sin(theta)+pi+1e-3")
    assert function.variables == ["theta"]
    assert function(0) == pytest.approx(math.pi + 0.001)


def test_phase_two_inference_preserves_first_appearance_order():
    function = kw.Function("height+2width")
    assert function.variables == ["height", "width"]
    assert function(3, 4) == 11


def test_phase_two_adjacent_letters_are_one_variable_without_explicit_multiplication():
    combined = kw.Function("xy+1")
    separate = kw.Function("x*y+1")
    assert combined.variables == ["xy"]
    assert combined(5) == 6
    assert separate.variables == ["x", "y"]
    assert separate(2, 3) == 7


def named_callable(x, y):
    return x**2 + y


class CallableOffset:
    def __init__(self, offset):
        self.offset = offset

    def __call__(self, value):
        return value + self.offset


def test_phase_three_accepts_named_builtin_and_callable_object_inputs():
    named = kw.Function(named_callable)
    builtin = kw.Function(math.sin)
    instance = kw.Function(CallableOffset(4))
    ufunc = kw.Function(np.sin)

    assert named.variables == ["x", "y"]
    assert named(3, 4) == 13
    assert builtin.variables == ["x"]
    assert builtin(math.pi / 2) == pytest.approx(1)
    assert instance.variables == ["value"]
    assert instance(3) == 7
    assert ufunc.num_of_variables == 1
    assert ufunc(np.array([0, math.pi / 2])).tolist() == pytest.approx([0, 1])


def test_phase_three_callable_copy_is_reliable_and_serialization_is_explicitly_rejected():
    function = kw.Function(named_callable)
    copied = copy.copy(function)
    assert copied is not function
    assert copied(2, 5) == function(2, 5) == 9
    with pytest.raises(TypeError, match="cannot be serialized"):
        function.to_dict()
    with pytest.raises(TypeError, match="cannot be serialized"):
        object_to_dict(function)


def test_phase_three_rejects_callable_shapes_function_cannot_invoke():
    def variadic(*values):
        return sum(values)

    def keyword_only(*, value):
        return value

    with pytest.raises(TypeError, match="Variadic positional"):
        kw.Function(variadic)
    with pytest.raises(TypeError, match="keyword-only"):
        kw.Function(keyword_only)


def test_phase_three_accepts_broader_expression_tree_and_function_copy_inputs():
    x = kw.Var("x")
    expression = (kw.Sin(x) + kw.Cos(x)) / 2
    function = kw.Function(expression)
    copied = kw.Function(function)

    assert function.variables == ["x"]
    assert function(math.pi / 2) == pytest.approx(0.5)
    assert copied is not function
    assert copied(math.pi / 2) == pytest.approx(0.5)


def test_phase_three_accepts_native_symbolic_expressions_with_multichar_variables():
    expression = kw.parse_symbolic("sin(theta)+theta^2")
    function = kw.Function(expression)
    restored = kw.Function.from_dict(function.to_dict())
    assert function.variables == ["theta"]
    assert function(2) == pytest.approx(math.sin(2) + 4)
    assert restored.variables == ["theta"]
    assert restored(2) == pytest.approx(function(2))
