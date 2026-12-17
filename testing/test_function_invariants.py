"""Regression tests for Phase A: Function and FunctionCollection invariants."""

import math

import pytest

import kiwicalc as kw


def test_function_variables_property_returns_copy_not_live_list():
    function = kw.Function("f(x,y)=x+y")
    exposed = function.variables
    exposed.append("z")
    exposed[0] = "mutated"

    assert function.variables == ["x", "y"]
    assert function.num_of_variables == 2
    assert function.function_signature == "f(x,y)"
    assert function(2, 3) == 5


def test_function_slicing_supports_omitted_bounds_and_returns_copy():
    function = kw.Function("f(x,y,z)=x+y+z")
    all_vars = function[:]
    all_vars.append("w")

    assert function[:] == ["x", "y", "z"]
    assert function[:2] == ["x", "y"]
    assert function[1:] == ["y", "z"]
    assert function[-1] == "z"


def test_function_setitem_rebuilds_signature_expression_callable_and_classification():
    function = kw.Function("quad(x)=x^2+2x+1")
    with pytest.warns(DeprecationWarning):
        function[0] = "theta"

    assert function.variables == ["theta"]
    assert function.num_of_variables == 1
    assert function.function_signature == "quad(theta)"
    assert function.function_expression == "theta**2+2theta+1"
    assert function.function_string == "quad(theta)=theta**2+2theta+1"
    assert function.classification is kw.Function.Classification.quadratic
    assert function(3) == 16
    assert kw.Function.from_dict(function.to_dict())(3) == 16


def test_function_setitem_slice_swap_rebuilds_atomically():
    function = kw.Function("f(x,y)=2x+3y")
    with pytest.warns(DeprecationWarning):
        function[0:2] = ["y", "x"]

    assert function.variables == ["y", "x"]
    assert function.function_signature == "f(y,x)"
    assert function.function_expression == "2y+3x"
    assert function(2, 3) == 13


def test_function_setitem_rejects_invalid_or_conflicting_names_without_mutation():
    function = kw.Function("f(x,y)=sin(x)+y")

    for bad_name in ("y", "123", "for", "__secret__", "sin"):
        with pytest.warns(DeprecationWarning), pytest.raises(ValueError):
            function[0] = bad_name
        assert function.variables == ["x", "y"]
        assert function.function_signature == "f(x,y)"
        assert function.function_expression == "sin(x)+y"
        assert function(math.pi / 2, 2) == pytest.approx(3.0)

    with pytest.warns(DeprecationWarning), pytest.raises(TypeError):
        function[0] = 42
    with pytest.warns(DeprecationWarning), pytest.raises(ValueError):
        function[0:1] = ["a", "b"]

    assert function.variables == ["x", "y"]
    assert function.num_of_variables == 2


def test_function_delitem_rebuilds_when_unused_and_rejects_when_referenced():
    referenced = kw.Function("f(x,y)=x+y")
    with pytest.warns(DeprecationWarning), pytest.raises(ValueError):
        del referenced[1]

    assert referenced.variables == ["x", "y"]
    assert referenced.num_of_variables == 2
    assert referenced.function_signature == "f(x,y)"
    assert referenced(2, 3) == 5

    unused = kw.Function("f(x,y)=x^2+1")
    with pytest.warns(DeprecationWarning):
        del unused[1]

    assert unused.variables == ["x"]
    assert unused.num_of_variables == 1
    assert unused.function_signature == "f(x)"
    assert unused.function_string == "f(x)=x**2+1"
    assert unused.classification is kw.Function.Classification.quadratic
    assert unused(3) == 10


def test_callable_backed_function_renaming_preserves_arity_and_rejects_deletion():
    function = kw.Function(lambda x, y: x * 10 + y)
    with pytest.warns(DeprecationWarning):
        function[0] = "tens"

    assert function.variables == ["tens", "y"]
    assert function.num_of_variables == 2
    assert function.function_signature == "f(tens,y)"
    assert function(3, 4) == 34

    with pytest.warns(DeprecationWarning), pytest.raises(TypeError):
        del function[1]

    assert function.variables == ["tens", "y"]
    assert function.num_of_variables == 2
    assert function(3, 4) == 34


def test_function_collection_functions_property_is_copy_on_read():
    collection = kw.FunctionCollection("f(x)=x", "g(x)=x^2")
    exposed = collection.functions
    exposed.append("not a function")
    exposed.clear()

    assert len(collection) == 2
    assert len(collection.functions) == 2
    assert collection.values(3) == [3, 9]


def test_function_collection_validation_is_centralized_and_atomic():
    with pytest.raises(TypeError):
        kw.FunctionCollection(object())
    with pytest.raises(TypeError):
        kw.FunctionCollection("f(x)=x", 123)

    collection = kw.FunctionCollection("f(x)=x")
    with pytest.raises(TypeError):
        collection.add_function(123)
    with pytest.raises(TypeError):
        collection.extend("g(x)=x+1")
    with pytest.raises(TypeError):
        collection.extend(["g(x)=x+1", object()])
    with pytest.raises(ValueError):
        collection.extend(["g(x)=x+1", "bad("])

    assert len(collection) == 1
    assert collection.values(4) == [4]

    collection.add_function(lambda x: x + 2)
    collection.extend(["g(x)=2x", kw.Poly("x^2")])
    assert len(collection) == 4
    assert collection.values(3) == [3, 5, 6, 9]


def test_function_collection_iteration_is_independent_and_reentrant():
    collection = kw.FunctionCollection("f(x)=x", "g(x)=x+1", "h(x)=2x")

    pairs = [(a(2), b(2)) for a in collection for b in collection]
    assert pairs == [
        (2, 2), (2, 3), (2, 4),
        (3, 2), (3, 3), (3, 4),
        (4, 2), (4, 3), (4, 4),
    ]

    first = iter(collection)
    second = iter(collection)
    assert first is not second
    assert next(first)(2) == 2
    assert next(second)(2) == 2
    assert next(first)(2) == 3
    assert next(second)(2) == 3
