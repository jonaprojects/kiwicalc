import inspect
import json
import subprocess
import sys

import pytest

import kiwicalc as kw
from kiwicalc.equations import symbolic
from kiwicalc.serialization import object_from_dict, object_to_dict


def direct(problem, variable=None, assumptions=None, **options):
    if any(operator in problem for operator in ("<=", ">=", "!=", "<", ">")):
        return kw.solve_inequality(
            problem, variable=variable, assumptions=assumptions, **options,
        )
    if assumptions is not None:
        return kw.solve_equation_assuming(
            problem, assumptions, variable=variable, **options,
        )
    return kw.solve_equation(problem, variable=variable, **options)


def test_friendly_explain_signature_and_exports():
    assert tuple(inspect.signature(kw.explain).parameters) == (
        "problem", "variable", "assumptions", "detail", "trace_limit",
        "solver_options",
    )
    assert {
        "explain", "SolutionExplanation", "ExplanationStep",
        "CandidateCheck", "InequalityState", "available_explainers",
    } <= set(kw.__all__)


def test_registry_covers_every_scalar_solver_and_inequality_rule():
    equation_rules = {rule.identifier for rule in symbolic._SOLVER_RULES}
    inequality_rules = {
        "normalize_inequality", "absolute_value_reduction",
        "radical_reduction", "rational_power_reduction",
        "parameterized_inequality_reduction", "rational_sign_chart",
    }

    assert equation_rules | inequality_rules | {"normalize", "numeric_isolation"} <= set(
        kw.available_explainers()
    )
    assert all(
        set(handlers) == {"standard", "detailed"}
        for handlers in kw.EXPLAINER_REGISTRY.values()
    )


def test_representative_problems_exercise_every_solver_explainer():
    cases = (
        ("(x+1)/(x-2)=0", {}),
        ("sin(2*x)=cos(x)", {}),
        ("x^4-5*x^2+4=0", {}),
        ("x^2-1=0", {}),
        ("(a*x+b)*(x-1)=0", {"variable": "x"}),
        ("a*x^2+b*x+c=0", {"variable": "x"}),
        ("a*x+b=0", {"variable": "x"}),
        ("ln(x)+ln(x-1)=ln(2)", {}),
        ("2^x=3", {}),
        ("abs(2*x-1)=3", {}),
        ("sqrt(x+1)=x-1", {}),
        ("sqrt(x+1)+sqrt(x-1)=3", {}),
        ("ln(2*x+1)=3", {}),
        ("sin(x)=1/3", {}),
        ("cos(x)=x", {"interval": (0, 1)}),
        ("abs(x)>2", {}),
        ("sqrt(x+1)>x-1", {}),
        ("x^(2/3)<=4", {}),
        ("a*x+b>0", {"variable": "x"}),
        ("(x^2-1)/(x-1)>0", {}),
    )
    observed = set()
    for problem, options in cases:
        observed.update(
            step.rule for step in kw.explain(problem, detail="detailed", **options).steps
            if step.rule in kw.EXPLAINER_REGISTRY
        )

    collapsed_internal_rules = {"normalize", "solve_polynomial"}
    assert set(kw.available_explainers()) - collapsed_internal_rules <= observed


@pytest.mark.parametrize(
    ("problem", "variable", "options"),
    (
        ("1=1", "x", {}),
        ("2*x+3=7", None, {}),
        ("x^2-5*x+6=0", None, {}),
        ("x^3-6*x^2+11*x-6=0", None, {}),
        ("x^5-x+1=0", None, {"domain": "complex"}),
        ("(x+1)/(x-2)=0", None, {}),
        ("abs(2*x-1)=3", None, {}),
        ("sqrt(x+1)=x-1", None, {}),
        ("x^(2/3)=4", None, {}),
        ("2^(x+1)=2^4", None, {}),
        ("ln(x)+ln(x-1)=ln(2)", None, {}),
        ("sin(2*x)=1", None, {}),
        ("x^4-5*x^2+4=0", None, {}),
        ("sin(2*x)=cos(x)", None, {}),
        ("a*x^2+b*x+c=0", "x", {}),
        ("cos(x)=x", None, {"interval": (0, 1)}),
    ),
)
@pytest.mark.parametrize("detail", ("standard", "detailed"))
def test_equation_explanations_preserve_solver_answers(
    problem, variable, options, detail,
):
    explanation = kw.explain(
        problem, variable=variable, detail=detail, **options,
    )
    expected = direct(problem, variable=variable, **options)

    assert explanation.solution == expected
    assert explanation.answer == expected.solution_set
    assert explanation.status == expected.status
    if expected.status == "solved":
        assert explanation.steps[-1].after == expected.solution_set
    else:
        assert explanation.steps[-1].after == "unresolved"
    assert explanation.detail == detail
    assert not explanation.truncated
    if detail == "detailed" and len(expected.steps) != 0:
        standard = kw.explain(problem, variable=variable, **options)
        assert len(explanation.steps) >= len(standard.steps)


@pytest.mark.parametrize(
    ("problem", "variable", "assumptions"),
    (
        ("x^2-5*x+6>=0", None, None),
        ("(x^2-1)/(x-1)>0", None, None),
        ("abs(2*x-1)<=3", None, None),
        ("sqrt(x+1)>x-1", None, None),
        ("x^(2/3)<=4", None, None),
        ("a*x+b>0", "x", None),
        ("a*x^2+b*x+c>=0", "x", None),
        ("a*x+b>0", "x", {"a": 2, "b": -4}),
    ),
)
@pytest.mark.parametrize("detail", ("standard", "detailed"))
def test_inequality_explanations_preserve_solver_answers(
    problem, variable, assumptions, detail,
):
    explanation = kw.explain(
        problem, variable=variable, assumptions=assumptions, detail=detail,
    )
    expected = kw.solve_inequality(
        problem, variable=variable, assumptions=assumptions,
    )

    assert explanation.problem_type == "inequality"
    assert isinstance(explanation.problem, kw.InequalityState)
    assert explanation.solution == expected
    assert explanation.steps[-1].after == expected.solution_set


def test_explanation_makes_candidate_filtering_explicit():
    radical = kw.explain("sqrt(x+1)=x-1", detail="detailed")
    logarithmic = kw.explain("ln(x)+ln(x-1)=ln(2)", detail="detailed")

    radical_checks = next(
        step.checks for step in radical.steps if step.rule == "verify_candidates"
    )
    logarithmic_checks = next(
        step.checks for step in logarithmic.steps if step.rule == "verify_candidates"
    )
    assert [(str(check.candidate), check.accepted) for check in radical_checks] == [
        ("0", False), ("3", True),
    ]
    assert [(str(check.candidate), check.accepted) for check in logarithmic_checks] == [
        ("-1", False), ("2", True),
    ]
    assert all(check.reason for check in radical_checks + logarithmic_checks)


def test_detailed_polynomial_steps_are_elementary_and_family_specific():
    linear = kw.explain("2*x+3=7", detail="detailed")
    quadratic = kw.explain("x^2-5*x+6=0", detail="detailed")
    algebraic = kw.explain("x^5-x+1=0", domain="complex", detail="detailed")

    assert {"isolate_linear_term", "divide_linear_coefficient"} <= {
        step.rule for step in linear.steps
    }
    assert {
        "identify_quadratic_coefficients", "compute_discriminant",
        "apply_quadratic_formula",
    } <= {step.rule for step in quadratic.steps}
    assert "recover_polynomial_roots" in {step.rule for step in algebraic.steps}
    assert not any(step.checks for step in algebraic.steps)


def test_linear_explanation_uses_the_natural_algebraic_route():
    explanation = kw.explain("2*x + 3 = 7")
    rendered = explanation.render("text")

    assert "Collect variables and constants on opposite sides" in rendered
    assert "2*x = 4" in rendered
    assert "x = 2" in rendered
    assert "-4 + 2*x = 0" not in rendered
    assert "Solve the polynomial" not in rendered
    assert explanation.solution == kw.solve_equation("2*x + 3 = 7")


def test_explanations_hide_internal_steps_and_remove_redundancy():
    logarithmic = kw.explain("ln(x)+ln(x-1)=ln(2)")
    absolute_inequality = kw.explain("abs(2*x-1)<=3", detail="detailed")

    assert "normalize" not in {step.rule for step in logarithmic.steps}
    assert "2 > 0" not in logarithmic.render("text")
    assert "apply_conditions" not in {step.rule for step in logarithmic.steps}
    assert "rational_sign_chart" not in {
        step.rule for step in absolute_inequality.steps
    }


def test_friendly_absolute_constant_and_fractional_power_formatting():
    absolute = kw.explain("abs(2*x-1)=3")
    identity = kw.explain("1=1", variable="x")
    contradiction = kw.explain("1=2", variable="x")
    unresolved_power = kw.explain("x^(2/3)=4")

    absolute_text = absolute.render("text")
    assert "2*x - 1 = 3 or 2*x - 1 = -3" in absolute_text
    assert absolute_text.endswith("Answer: x in {-1, 2}")
    assert identity.render("text").endswith("x can be any real number")
    assert contradiction.render("text").endswith("Answer: no solution")
    assert "x^(2/3) = 4 -> unresolved" in unresolved_power.render("text")


def test_restrictions_are_introduced_once_and_rejections_are_accurate():
    radical = kw.explain("sqrt(x+1)=x-1")
    text = radical.render("text")
    rejected = next(
        check for step in radical.steps for check in step.checks
        if not check.accepted
    )

    assert text.count("x - 1 >= 0") == 1
    assert text.count("x + 1 >= 0") == 1
    assert rejected.reason == "Rejected because it violates a restriction shown above."


def test_detailed_numeric_explanation_reports_bounded_diagnostics():
    explanation = kw.explain(
        "cos(x)=x", interval=(0, 1), detail="detailed",
    )
    diagnostic = next(
        step for step in explanation.steps
        if step.rule == "report_numerical_diagnostics"
    )

    assert str(explanation.solution.evaluations) in diagnostic.explanation
    assert "normalized residuals" in diagnostic.explanation


def test_conditions_are_structural_and_visible():
    explanation = kw.explain("(x+1)/(x-2)=0")
    condition_step = next(step for step in explanation.steps if step.conditions)

    assert condition_step.conditions == ("x - 2 != 0",)
    assert isinstance(condition_step.assumptions, kw.AssumptionSet)
    assert "x - 2 != 0" in explanation.render("text")


def test_assumption_aware_explanation_matches_assuming_solver():
    explanation = kw.explain(
        "a*x+b=0", variable="x", assumptions="a!=0", detail="detailed",
    )
    expected = kw.solve_equation_assuming(
        "a*x+b=0", "a!=0", variable="x",
    )

    assert explanation.solution == expected
    assert explanation.solution.conditions == ("a!=0",)


def test_expression_pair_and_legacy_equation_inputs_have_answer_parity():
    pair = (symbolic.parse_symbolic("x + 1"), symbolic.ExactNumber(2))
    equation = kw.LinearEquation("2x=4")

    for problem in (pair, equation):
        explanation = kw.explain(problem)
        expected = kw.solve_equation(problem)
        assert explanation.solution == expected
        assert explanation.steps[-1].after == expected.solution_set


def test_unresolved_problem_returns_honest_diagnostic():
    explanation = kw.explain("cos(x)=x", method="symbolic")

    assert explanation.status == "unresolved" and not explanation.complete
    assert explanation.steps[-1].rule == "report_unresolved"
    assert explanation.steps[-1].kind == "diagnostic"
    assert "No supported" in explanation.steps[-1].explanation
    assert "no solutions" not in explanation.render("text")
    assert "Unresolved" in explanation.render("markdown")
    assert r"\varnothing" not in explanation.render("latex")


def test_trace_limit_only_truncates_presentation():
    full = kw.explain("sqrt(x+1)=x-1", detail="detailed")
    limited = kw.explain(
        "sqrt(x+1)=x-1", detail="detailed", trace_limit=2,
    )

    assert limited.solution == full.solution
    assert limited.total_steps == full.total_steps
    assert limited.truncated and len(limited.steps) == 2
    assert limited.steps[-1].rule == "state_answer"


def test_domain_and_interval_filtering_are_explicit_structural_steps():
    explanation = kw.explain("x^2=1", interval=(0, 2), domain="real")
    steps = {step.rule: step for step in explanation.steps}

    assert steps["apply_domain"].conditions == (
        "x is defined in the real domain",
    )
    assert steps["apply_interval"].conditions == ("0 <= x <= 2",)
    assert explanation.answer == kw.FiniteSolutionSet((kw.ExactNumber(1),))

    default_domain = kw.explain("x^2=1")
    assert "apply_domain" not in {step.rule for step in default_domain.steps}


def test_renderers_and_atomic_export_round_trip(tmp_path):
    explanation = kw.explain("x^2-2=0", detail="detailed")
    expected_fragments = {
        "text": "Answer:",
        "markdown": "# Solution",
        "latex": r"\begin{enumerate}",
        "json": '"schema_version": 2',
    }

    for format, fragment in expected_fragments.items():
        rendered = explanation.render(format)
        assert fragment in rendered
        suffix = {"text": ".txt", "markdown": ".md", "latex": ".tex", "json": ".json"}[format]
        target = tmp_path / f"solution{suffix}"
        assert explanation.export(target) == target
        assert target.read_text(encoding="utf-8") == rendered

    restored = kw.SolutionExplanation.from_dict(
        json.loads(explanation.render("json"))
    )
    assert restored == explanation
    assert object_from_dict(object_to_dict(explanation)) == explanation


def test_latex_covers_native_expression_and_solution_set_nodes():
    conditional = kw.explain("a*x^2+b*x+c=0", variable="x", detail="detailed")
    periodic = kw.explain("sin(x)=0")
    rootof = kw.explain("x^5-x+1=0", domain="complex")

    assert r"\sqrt" in conditional.render("latex")
    assert r"\mathbb{Z}" in periodic.render("latex")
    assert r"\operatorname{RootOf}" in rootof.render("latex")


def test_export_controls_and_input_validation(tmp_path):
    explanation = kw.explain("x=1")
    target = tmp_path / "solution.txt"
    explanation.export(target)

    with pytest.raises(FileExistsError):
        explanation.export(target, overwrite=False)
    with pytest.raises(ValueError, match="infer format"):
        explanation.export(tmp_path / "solution.out")
    with pytest.raises(ValueError, match="Unsupported explanation format"):
        explanation.render("pdf")
    with pytest.raises(ValueError, match="detail"):
        kw.explain("x=1", detail="verbose")
    with pytest.raises(ValueError, match="trace_limit"):
        kw.explain("x=1", trace_limit=0)
    with pytest.raises(TypeError, match="systems"):
        kw.explain(("x+y=2", "x-y=0"))
    with pytest.raises(TypeError, match="option"):
        kw.explain("x>0", method="numeric")


def test_model_validation_rejects_malformed_values():
    state = kw.InequalityState(kw.Symbol("x"), ">", kw.ExactNumber(0))
    with pytest.raises(ValueError):
        kw.InequalityState(kw.Symbol("x"), "=", kw.ExactNumber(0))
    with pytest.raises(TypeError):
        kw.CandidateCheck(1, 1, "valid")
    with pytest.raises(ValueError):
        kw.ExplanationStep("Bad rule", "result", "Answer", state, state, "Done")


def test_ordinary_solving_does_not_load_renderers_or_build_explanations():
    code = (
        "import sys, kiwicalc as kw; "
        "assert 'kiwicalc.equations.explanation_renderers' not in sys.modules; "
        "result=kw.solve_equation('x^2=1'); "
        "assert result.steps == (); "
        "assert 'kiwicalc.equations.explanation_renderers' not in sys.modules"
    )
    completed = subprocess.run(
        [sys.executable, "-c", code], check=False, capture_output=True, text=True,
    )
    assert completed.returncode == 0, completed.stderr
