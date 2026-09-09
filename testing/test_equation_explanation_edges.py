from dataclasses import replace
import json

import pytest

import kiwicalc as kw
from kiwicalc.equations import explanation_renderers as renderers
from kiwicalc.equations import explanations as model
from kiwicalc.equations import symbolic as s


def _state():
    return s.EquationState(s.Symbol("x"), s.ExactNumber(1))


def test_structural_model_round_trips_and_validates_every_field():
    x, zero = s.Symbol("x"), s.ExactNumber(0)
    inequality = kw.InequalityState(x, ">=", zero)
    assert str(inequality) == "x >= 0"
    assert kw.InequalityState.from_dict(inequality.to_dict()) == inequality

    with pytest.raises(TypeError, match="sides"):
        kw.InequalityState("x", ">", zero)
    with pytest.raises(ValueError, match="payload"):
        kw.InequalityState.from_dict({"type": "equation"})

    check = kw.CandidateCheck(s.ExactNumber(1), True, "valid", 0)
    assert check.residual == 0.0
    assert kw.CandidateCheck.from_dict(check.to_dict()) == check
    for candidate in (object(), True, float("inf")):
        with pytest.raises(TypeError, match="candidate"):
            kw.CandidateCheck(candidate, True, "valid")
    for reason in ("", None):
        with pytest.raises(ValueError, match="reason"):
            kw.CandidateCheck(1, True, reason)
    for residual in (True, "0", -1, float("nan")):
        with pytest.raises(ValueError, match="residual"):
            kw.CandidateCheck(1, True, "valid", residual)

    step = kw.ExplanationStep(
        "verify_candidate", "verification", "Verify", _state(),
        s.FiniteSolutionSet((s.ExactNumber(1),)), "Substitute.", "x >= 0",
        (check,),
    )
    assert step.conditions == ("x >= 0",)
    assert kw.ExplanationStep.from_dict(step.to_dict()) == step
    minimal = step.to_dict()
    minimal.pop("assumptions")
    minimal.pop("checks")
    assert kw.ExplanationStep.from_dict(minimal).conditions == ()

    invalid_fields = (
        {"rule": "Bad rule"}, {"kind": "unknown"}, {"title": ""},
        {"explanation": ""}, {"before": object()}, {"checks": (1,)},
    )
    for changes in invalid_fields:
        with pytest.raises((TypeError, ValueError)):
            replace(step, **changes)


def test_solution_explanation_validates_contract_and_friendly_proxies():
    explanation = kw.explain("x=1")
    assert explanation.answer == explanation.solution.solution_set
    assert explanation.status == "solved"
    assert explanation.exact and explanation.complete
    assert str(explanation).startswith("Solve: x=1")
    assert explanation.render("TEXT") == explanation.render()

    bad = (
        {"source": ""}, {"problem_type": "system"},
        {"problem": kw.InequalityState(s.Symbol("x"), ">", s.ZERO)},
        {"solution": object()}, {"steps": ()}, {"steps": (object(),)},
        {"detail": "verbose"}, {"total_steps": True},
        {"total_steps": len(explanation.steps) - 1}, {"schema_version": 3},
    )
    for changes in bad:
        with pytest.raises((TypeError, ValueError)):
            replace(explanation, **changes)

    with pytest.raises(TypeError, match="format"):
        explanation.render(1)
    with pytest.raises(TypeError, match="rendering option"):
        explanation.render("text", color=True)


def test_value_codec_covers_all_structural_states():
    values = (
        None,
        _state(),
        kw.InequalityState(s.Symbol("x"), "!=", s.ZERO),
        s.FiniteSolutionSet((s.ExactNumber(1),)),
        s.Symbol("x"),
        "diagnostic text",
    )
    for value in values:
        assert model._value_from_dict(model._value_to_dict(value)) == value
    with pytest.raises(TypeError, match="Unsupported explanation value"):
        model._value_to_dict(1)
    with pytest.raises(ValueError, match="Unknown explanation value"):
        model._value_from_dict({"kind": "future"})

    assert isinstance(model._coerce_raw_value("x < 1"), kw.InequalityState)
    assert model._coerce_raw_value("not a relation") == "not a relation"
    assert model._coerce_raw_value(12) == "12"


def test_latex_formatter_covers_native_nodes_conditions_and_sets():
    x = s.Symbol("long_name")
    assert renderers.expression_latex(s.PI) == r"\pi"
    assert renderers.expression_latex(s.E) == "e"
    assert renderers.expression_latex(s.I) == "i"
    assert renderers.expression_latex(x) == r"\mathrm{long\_name}"
    assert renderers.expression_latex(s.ExactNumber(-2, 3)) == r"-\frac{2}{3}"

    add = s.Add((s.Symbol("x"), s.ExactNumber(-1)))
    quotient = s.Multiply((
        add, s.Power(s.Symbol("y"), s.ExactNumber(-2)),
    ))
    assert r"\left(x - 1\right)" in renderers.expression_latex(quotient)
    assert r"\frac" in renderers.expression_latex(quotient)
    assert renderers.expression_latex(2j) == "2i"
    assert renderers.expression_latex(1-1j) == "1 - i"
    assert renderers.expression_latex(2.5) == "2.5"

    expressions = {
        "sqrt(x)": r"\sqrt",
        "abs(x)": r"\left|",
        "ln(x)": r"\log",
        "log(2,x)": r"\log_{2}",
        "asin(x)": r"\arcsin",
        "acos(x)": r"\arccos",
        "atan(x)": r"\arctan",
    }
    for source, fragment in expressions.items():
        assert fragment in renderers.expression_latex(s.parse_symbolic(source))
        assert renderers.expression_text(s.parse_symbolic(source))
    with pytest.raises(TypeError, match="Cannot render"):
        renderers.expression_latex(object())
    with pytest.raises(TypeError, match="symbolic text"):
        renderers.expression_text(object())

    assert renderers.expression_text(s.ExactNumber(-2, 3)) == "-2/3"
    assert renderers.expression_text(s.Power(s.Symbol("x"), s.ExactNumber(-1))) == "1/x"
    assert renderers.expression_text(s.Power(s.Symbol("x"), s.ExactNumber(-2))) == "1/x^2"
    assert renderers.expression_text(2j) == "2i"
    assert renderers.expression_text(-1j) == "-i"
    assert renderers.expression_text(1+1j) == "1 + i"
    assert renderers.expression_text(1-2j) == "1 - 2i"
    assert renderers.expression_text(2.5) == "2.5"

    double_denominator = s.Multiply((
        s.Power(s.Symbol("x"), s.NEG_ONE),
        s.Power(s.Symbol("y"), s.NEG_ONE),
    ))
    assert renderers.expression_text(double_denominator) == "1/(x*y)"
    negated_sum = s.Multiply((s.NEG_ONE, s.Add((s.Symbol("x"), s.ONE))))
    assert renderers.expression_text(negated_sum) == "-x - 1"

    conditions = (
        s.TruthCondition(True), s.TruthCondition(False),
        s.RelationCondition(s.Symbol("x"), "<=", s.ONE),
        s.DefinedCondition(s.Symbol("x"), "complex"),
        s.BetweenCondition(s.Symbol("x"), s.ZERO, s.ONE, False, True),
        s.CompoundCondition("not", (s.TruthCondition(False),)),
        s.CompoundCondition("and", (s.TruthCondition(True), s.TruthCondition(False))),
        s.CompoundCondition("or", (s.TruthCondition(True), s.TruthCondition(False))),
        s.OpaqueCondition("a_b & c"),
    )
    rendered_conditions = [renderers.condition_latex(item) for item in conditions]
    text_conditions = [renderers.condition_text(item) for item in conditions]
    assert any(r"\mathbb{C}" in item for item in rendered_conditions)
    assert any(r"\neg" in item for item in rendered_conditions)
    assert any(r"\lor" in item for item in rendered_conditions)
    assert "true" in text_conditions and "false" in text_conditions
    assert any("not (" in item for item in text_conditions)
    displayed = s.RelationCondition(s.Symbol("x"), ">", s.ZERO, "x is positive")
    assert renderers.condition_text(displayed) == "x is positive"

    finite = s.FiniteSolutionSet((s.ExactNumber(1),))
    sets = (
        s.EmptySolutionSet(), s.UniversalSolutionSet("real"),
        s.UniversalSolutionSet("complex"),
        finite, s.IntervalSolutionSet(None, s.ONE, False, True),
        s.ParametricSolutionSet("x", s.Symbol("n")),
        s.UnionSolutionSet((finite, s.IntervalSolutionSet(s.ZERO, None))),
        s.ConditionalSolutionSet(finite, ("x >= 0",)),
    )
    for solution_set in sets:
        assert renderers.solution_set_latex(solution_set)
        assert renderers.solution_set_text(solution_set)
    with pytest.raises(TypeError, match="solution set"):
        renderers.solution_set_latex(object())
    with pytest.raises(TypeError, match="solution set"):
        renderers.solution_set_text(object())

    assert renderers.value_latex(None) == ""
    assert "=" in renderers.value_latex(_state())
    assert r"\ne" in renderers.value_latex(
        kw.InequalityState(s.Symbol("x"), "!=", s.ZERO)
    )
    assert r"\left\{" in renderers.value_latex(finite)
    assert r"\&" in renderers.value_latex("a&b")
    assert renderers.value_text(None) == ""
    assert renderers.value_text(s.Symbol("x")) == "x"
    assert renderers.value_text(_state()) == "x = 1"
    assert renderers.value_text(
        kw.InequalityState(s.Symbol("x"), "!=", s.ZERO)
    ) == "x != 0"
    assert renderers.value_text(finite) == "{1}"
    assert renderers.value_text("x=1 or x=-1") == "x = 1 or x = -1"
    assert renderers.value_text("not an equation or branch") == "not an equation or branch"
    assert r"\text{or}" in renderers.value_latex("x=1 or x=-1")
    assert "not an equation" in renderers.value_latex("not an equation or branch")


def test_truncated_rendering_and_export_failure_paths(tmp_path, monkeypatch):
    explanation = kw.explain(
        "sqrt(x+1)=x-1", detail="detailed", trace_limit=1,
    )
    for format in ("text", "markdown", "latex"):
        assert "truncated" in explanation.render(format).lower()

    explicit = tmp_path / "answer.out"
    assert explanation.export(explicit, format="json") == explicit
    assert json.loads(explicit.read_text(encoding="utf-8"))["schema_version"] == 2
    with pytest.raises(TypeError, match="overwrite"):
        explanation.export(tmp_path / "bad.txt", overwrite=1)
    with pytest.raises(FileNotFoundError):
        explanation.export(tmp_path / "missing" / "answer.txt")

    def fail_replace(source, destination):
        raise OSError("replace failed")

    monkeypatch.setattr(model.os, "replace", fail_replace)
    with pytest.raises(OSError, match="replace failed"):
        explanation.export(tmp_path / "atomic.txt")
    assert not list(tmp_path.glob(".atomic.txt.*.tmp"))


def test_facade_rejects_ambiguous_relations_and_trace_controls(monkeypatch):
    with pytest.raises(s.EquationParseError, match="exactly one"):
        kw.explain("0 < x < 1")
    with pytest.raises(s.EquationParseError, match="exactly one"):
        kw.explain("x=1=1")
    with pytest.raises(TypeError, match="tracing"):
        kw.explain("x=1", steps=True)
    with pytest.raises(TypeError, match="trace_limit"):
        kw.explain("x=1", trace_limit=1.5)
    one = kw.explain("x=1", trace_limit=1)
    assert len(one.steps) == 1 and one.steps[-1].rule == "state_answer"

    original = dict(model.EXPLAINER_REGISTRY)
    monkeypatch.delitem(model.EXPLAINER_REGISTRY, "solve_polynomial")
    with pytest.raises(RuntimeError, match="No explanation renderer"):
        kw.explain("x=1")
    model.EXPLAINER_REGISTRY.clear()
    model.EXPLAINER_REGISTRY.update(original)


def test_detailed_polynomial_fallback_and_candidate_helpers():
    raw = s.SolutionStep(
        "solve_polynomial", "unstructured", s.FiniteSolutionSet((s.ONE,)),
        "Solved.",
    )
    generated = model._detailed_explainer(raw, _state(), "x")
    assert len(generated) == 1 and generated[0].rule == "solve_polynomial"

    union = s.UnionSolutionSet((
        s.FiniteSolutionSet((s.ONE,)),
        s.ConditionalSolutionSet(s.FiniteSolutionSet((s.ExactNumber(2),)), ("x > 0",)),
    ))
    assert model._finite_candidates(union) == (s.ONE, s.ExactNumber(2))
    inequality = kw.InequalityState(s.Symbol("x"), ">", s.ZERO)
    assert model._candidate_checks(
        union, union, inequality, "x", s.AssumptionSet(), "real",
    ) == ()


def test_json_schema_v2_is_animation_ready_and_v1_remains_available():
    explanation = kw.explain("2*x+3=7", detail="detailed")
    payload = json.loads(explanation.render("json"))

    assert payload["schema_version"] == 2
    assert payload["schema"] == "kiwicalc.solution-explanation"
    assert payload["capabilities"] == {
        "branch_groups": True,
        "presentation_timing": False,
        "stable_node_ids": True,
        "term_correspondence": True,
        "typed_operations": True,
    }
    assert [step["sequence"] for step in payload["steps"]] == list(
        range(1, len(payload["steps"]) + 1)
    )
    assert [step["id"] for step in payload["steps"]] == [
        f"step-{index:03d}" for index in range(1, len(payload["steps"]) + 1)
    ]
    first = next(
        step for step in payload["steps"]
        if step["operation"]["type"] == "collect_terms"
    )
    assert first["operation"]["type"] == "collect_terms"
    assert "narration" in first and "explanation" not in first
    assert first["transition"]["nodes"]["before"]
    assert first["transition"]["nodes"]["after"]
    assert first["transition"]["correspondence"]
    assert set(first["transition"]["emphasis"]) == {"departing", "arriving"}

    restored = kw.SolutionExplanation.from_dict(payload)
    assert restored == explanation
    assert restored.to_dict() == payload

    legacy = json.loads(explanation.render("json", schema_version=1))
    assert legacy["schema_version"] == 1
    assert "capabilities" not in legacy
    assert "explanation" in legacy["steps"][0]
    legacy_restored = kw.SolutionExplanation.from_dict(legacy)
    assert legacy_restored.schema_version == 1
    assert legacy_restored.solution == explanation.solution


def test_json_schema_v2_marks_branches_and_has_deterministic_ids():
    explanation = kw.explain("abs(x)=2")
    first = json.loads(explanation.render("json"))
    second = json.loads(explanation.render("json"))

    assert first == second
    branch_steps = [step for step in first["steps"] if step["branch"]]
    assert branch_steps
    assert branch_steps[0]["branch"] == {
        "group_id": "branch-001", "mode": "alternatives",
    }
    assert branch_steps[0]["operation"]["creates_branches"] is True


def test_json_schema_version_validation():
    explanation = kw.explain("x=1")
    with pytest.raises(ValueError, match="schema_version"):
        explanation.to_dict(schema_version=3)
    with pytest.raises(ValueError, match="schema_version"):
        explanation.render("json", schema_version=True)
    with pytest.raises(ValueError, match="Unsupported explanation schema"):
        kw.SolutionExplanation.from_dict({"schema_version": 99})
