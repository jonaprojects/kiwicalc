import builtins
import math

import pytest

import kiwicalc as kw


def test_function_ast_validation_preserves_friendly_multi_argument_syntax():
    function = kw.Function("a,b=>a^2+b")
    assert function(3, 4) == 13
    assert function.function_expression == "a**2+b"


@pytest.mark.parametrize(
    ("expression", "value", "expected"),
    [
        ("sin(x)+cos(x)", math.pi / 2, 1),
        ("ln(x)+log(x,10)", 10, math.log(10) + 1),
        ("sqrt(x)+abs(x-5)", 4, 3),
        ("floor(x)+ceil(x)", 1.25, 3),
    ],
)
def test_validated_functions_retain_registered_math_operations(expression, value, expected):
    assert kw.Function(f"f(x)={expression}")(value) == pytest.approx(expected)


def test_validated_function_supports_predicates_and_conditionals():
    function = kw.to_lambda("x^2 if x>=0 else -x", ("x",))
    assert function(3) == 9
    assert function(-3) == 3


@pytest.mark.parametrize(
    "expression",
    [
        "__import__('os')",
        "open('unsafe.txt','w')",
        "math.sin(x)",
        "x.__class__",
        "[item for item in (1,2,3)]",
        "(lambda value:value)(x)",
    ],
)
def test_to_lambda_rejects_non_mathematical_python_syntax(expression):
    with pytest.raises(ValueError):
        kw.to_lambda(expression, ("x",))


def test_function_validation_occurs_before_constant_classification(monkeypatch):
    calls = []
    monkeypatch.setattr(builtins, "kiwicalc_ast_probe", lambda: calls.append(True), raising=False)
    with pytest.warns(UserWarning):
        function = kw.Function("f(x)=kiwicalc_ast_probe()")
    assert function.lambda_expression is None
    assert calls == []


def test_function_validation_occurs_before_absolute_value_normalization(monkeypatch):
    calls = []
    monkeypatch.setattr(builtins, "kiwicalc_ast_probe", lambda: calls.append(True), raising=False)
    with pytest.raises(ValueError):
        kw.to_lambda("|kiwicalc_ast_probe()|", (), format_abs=True)
    assert calls == []


def test_compiled_function_has_no_python_builtins():
    function = kw.to_lambda("sqrt(x)+pi", ("x",))
    assert function(4) == pytest.approx(2 + math.pi)
    assert function.__globals__["__builtins__"] == {}


def test_to_lambda_rejects_unknown_and_undeclared_names():
    with pytest.raises(ValueError, match="Unknown name"):
        kw.to_lambda("x+y", ("x",))
    with pytest.raises(ValueError, match="Unsupported function call"):
        kw.to_lambda("mystery(x)", ("x",))


@pytest.mark.parametrize("variables", [("not-valid",), ("for",), ("x", "x")])
def test_to_lambda_validates_declared_variable_names(variables):
    with pytest.raises(ValueError):
        kw.to_lambda("1", variables)
