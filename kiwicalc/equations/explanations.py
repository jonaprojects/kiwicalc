"""Opt-in, renderer-neutral explanations for scalar equations and inequalities.

The ordinary solvers remain authoritative and unchanged.  This module asks a
solver for its established trace, enriches that trace for teaching, and strips
the legacy trace from the returned solution so ``explanation.solution`` has the
same value contract as an ordinary untraced solve.
"""

from dataclasses import dataclass, field
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any, Optional, Tuple
import json
import math
import os
import re

import numpy as np

from kiwicalc.equations import symbolic as _symbolic
from kiwicalc.equations.symbolic import (
    AssumptionSet, ConditionalSolutionSet, EquationSolution, EquationState,
    ExactNumber, FiniteSolutionSet, SolutionSet, SymbolicExpression,
)


_STEP_KINDS = {
    "normalization", "condition", "transformation", "calculation",
    "branch", "verification", "result", "diagnostic",
}
_DETAILS = {"standard", "detailed"}
_FORMATS = {"text", "markdown", "latex", "json"}
_EXTENSIONS = {".txt": "text", ".md": "markdown", ".tex": "latex", ".json": "json"}
_SCHEMA_VERSIONS = {1, 2}


_ANIMATION_OPERATIONS = {
    "isolate_linear_term": "collect_terms",
    "divide_linear_coefficient": "divide_both_sides",
    "recognize_isolated_variable": "read_value",
    "write_quadratic_standard_form": "rearrange",
    "classify_polynomial": "classify",
    "identify_quadratic_coefficients": "identify_coefficients",
    "compute_discriminant": "evaluate",
    "apply_quadratic_formula": "substitute_formula",
    "form_absolute_branches": "split_cases",
    "split_absolute": "split_cases",
    "solve_zero_product": "split_cases",
    "solve_symbolic_quadratic": "split_cases",
    "solve_symbolic_linear": "split_cases",
    "clear_denominators": "multiply_both_sides",
    "combine_logarithms": "combine",
    "invert_exponential": "apply_inverse",
    "invert_logarithm": "apply_inverse",
    "invert_trigonometric": "generate_family",
    "isolate_radical": "isolate_then_power",
    "isolate_additive_radical": "isolate",
    "algebraic_substitution": "substitute",
    "trigonometric_reduction": "rewrite_identity",
    "absolute_value_reduction": "split_cases",
    "radical_reduction": "apply_monotone_operation",
    "rational_power_reduction": "apply_monotone_operation",
    "parameterized_inequality_reduction": "split_cases",
    "rational_sign_chart": "sign_analysis",
    "numeric_isolation": "numerical_search",
    "verify_candidates": "verify",
    "apply_domain": "filter",
    "apply_interval": "filter",
    "apply_conditions": "filter",
    "state_answer": "conclude",
    "report_unresolved": "diagnose",
    "report_numerical_diagnostics": "report",
    "compare_constants": "compare",
}


@dataclass(frozen=True)
class InequalityState:
    """Immutable structural inequality used by explanation steps."""

    left: SymbolicExpression
    operator: str
    right: SymbolicExpression

    def __post_init__(self):
        if not isinstance(self.left, SymbolicExpression) or not isinstance(
            self.right, SymbolicExpression
        ):
            raise TypeError("InequalityState sides must be symbolic expressions")
        if self.operator not in {"<", "<=", ">", ">=", "!="}:
            raise ValueError("InequalityState operator is invalid")

    def __str__(self):
        return f"{self.left} {self.operator} {self.right}"

    def to_dict(self):
        return {
            "type": "inequality",
            "left": self.left.to_dict(),
            "operator": self.operator,
            "right": self.right.to_dict(),
        }

    @classmethod
    def from_dict(cls, data):
        if data.get("type") != "inequality":
            raise ValueError("Invalid inequality-state payload")
        return cls(
            _symbolic.symbolic_from_dict(data["left"]), data["operator"],
            _symbolic.symbolic_from_dict(data["right"]),
        )


@dataclass(frozen=True)
class CandidateCheck:
    """One explicit check against the original problem and its conditions."""

    candidate: Any
    accepted: bool
    reason: str
    residual: Optional[float] = None

    def __post_init__(self):
        if not _symbolic._valid_solution_value(self.candidate):
            raise TypeError("candidate must be a finite numeric or symbolic value")
        if not isinstance(self.accepted, bool):
            raise TypeError("accepted must be boolean")
        if not isinstance(self.reason, str) or not self.reason:
            raise ValueError("candidate-check reason must be nonempty text")
        if self.residual is not None and (
            isinstance(self.residual, (bool, np.bool_))
            or not isinstance(self.residual, (int, float, np.number))
            or not math.isfinite(float(self.residual))
            or float(self.residual) < 0
        ):
            raise ValueError("candidate-check residual must be nonnegative and finite")
        if self.residual is not None:
            object.__setattr__(self, "residual", float(self.residual))

    def to_dict(self):
        return {
            "candidate": _symbolic._encode_value(self.candidate),
            "accepted": self.accepted,
            "reason": self.reason,
            "residual": self.residual,
        }

    @classmethod
    def from_dict(cls, data):
        return cls(
            _symbolic._decode_value(data["candidate"]), data["accepted"],
            data["reason"], data.get("residual"),
        )


def _explanation_value(value):
    if value is None or isinstance(
        value, (str, SymbolicExpression, EquationState, InequalityState, SolutionSet)
    ):
        return value
    raise TypeError(
        "explanation states must be text, symbolic expressions, relations, "
        "solution sets, or None"
    )


@dataclass(frozen=True)
class ExplanationStep:
    """A semantic, renderer-neutral step in a pedagogical derivation."""

    rule: str
    kind: str
    title: str
    before: Any
    after: Any
    explanation: str
    assumptions: AssumptionSet = field(default_factory=AssumptionSet)
    checks: Tuple[CandidateCheck, ...] = ()

    def __post_init__(self):
        if not isinstance(self.rule, str) or not re.fullmatch(
            r"[a-z][a-z0-9_]*", self.rule
        ):
            raise ValueError("explanation rule must use lowercase snake_case")
        if self.kind not in _STEP_KINDS:
            raise ValueError("explanation step kind is invalid")
        if not isinstance(self.title, str) or not self.title:
            raise ValueError("explanation step title must be nonempty text")
        if not isinstance(self.explanation, str) or not self.explanation:
            raise ValueError("explanation step text must be nonempty")
        object.__setattr__(self, "before", _explanation_value(self.before))
        object.__setattr__(self, "after", _explanation_value(self.after))
        object.__setattr__(
            self, "assumptions", _symbolic._normalize_user_assumptions(self.assumptions),
        )
        checks = tuple(self.checks)
        if any(not isinstance(check, CandidateCheck) for check in checks):
            raise TypeError("checks must contain CandidateCheck values")
        object.__setattr__(self, "checks", checks)

    @property
    def conditions(self):
        """Human-readable conditions retained by this step."""
        return self.assumptions.rendered

    def to_dict(self):
        return {
            "rule": self.rule,
            "kind": self.kind,
            "title": self.title,
            "before": _value_to_dict(self.before),
            "after": _value_to_dict(self.after),
            "explanation": self.explanation,
            "assumptions": self.assumptions.to_dict(),
            "checks": [check.to_dict() for check in self.checks],
        }

    @classmethod
    def from_dict(cls, data):
        return cls(
            data["rule"], data["kind"], data["title"],
            _value_from_dict(data.get("before")),
            _value_from_dict(data.get("after")), data["explanation"],
            AssumptionSet.from_dict(data.get("assumptions", {
                "type": "assumptions", "conditions": [],
            })),
            tuple(CandidateCheck.from_dict(item) for item in data.get("checks", ())),
        )


@dataclass(frozen=True)
class SolutionExplanation:
    """A solved result plus an ordered, exportable teaching derivation."""

    source: str
    problem_type: str
    problem: Any
    solution: EquationSolution
    steps: Tuple[ExplanationStep, ...]
    detail: str = "standard"
    total_steps: int = 0
    schema_version: int = 2

    def __post_init__(self):
        if not isinstance(self.source, str) or not self.source:
            raise ValueError("explanation source must be nonempty text")
        if self.problem_type not in {"equation", "inequality"}:
            raise ValueError("problem_type must be 'equation' or 'inequality'")
        expected = EquationState if self.problem_type == "equation" else InequalityState
        if not isinstance(self.problem, expected):
            raise TypeError("problem does not match problem_type")
        if not isinstance(self.solution, EquationSolution):
            raise TypeError("solution must be an EquationSolution")
        steps = tuple(self.steps)
        if not steps or any(not isinstance(step, ExplanationStep) for step in steps):
            raise TypeError("steps must contain at least one ExplanationStep")
        if self.detail not in _DETAILS:
            raise ValueError("detail must be 'standard' or 'detailed'")
        total_steps = self.total_steps or len(steps)
        if isinstance(total_steps, bool) or not isinstance(total_steps, int):
            raise TypeError("total_steps must be an integer")
        if total_steps < len(steps):
            raise ValueError("total_steps cannot be less than saved steps")
        if self.schema_version not in _SCHEMA_VERSIONS:
            raise ValueError("explanation schema_version must be 1 or 2")
        object.__setattr__(self, "steps", steps)
        object.__setattr__(self, "total_steps", total_steps)

    @property
    def answer(self):
        return self.solution.solution_set

    @property
    def status(self):
        return self.solution.status

    @property
    def exact(self):
        return self.solution.exact

    @property
    def complete(self):
        return self.solution.complete

    @property
    def truncated(self):
        return len(self.steps) < self.total_steps

    def __str__(self):
        return self.render("text")

    def render(self, format="text", **options):
        """Render in memory as text, Markdown, embeddable LaTeX, or JSON."""
        if not isinstance(format, str):
            raise TypeError("format must be text")
        format = format.lower()
        if format not in _FORMATS:
            raise ValueError(f"Unsupported explanation format {format!r}")
        from kiwicalc.equations.explanation_renderers import render_explanation
        return render_explanation(self, format, **options)

    def export(self, path, format=None, *, overwrite=True, **options):
        """Atomically export this explanation and return the destination Path."""
        destination = Path(path)
        if not destination.name:
            raise ValueError("path must identify a file")
        if not isinstance(overwrite, bool):
            raise TypeError("overwrite must be boolean")
        if format is None:
            format = _EXTENSIONS.get(destination.suffix.lower())
            if format is None:
                raise ValueError(
                    "Could not infer format; use .txt, .md, .tex, or .json, "
                    "or pass format explicitly"
                )
        if destination.exists() and not overwrite:
            raise FileExistsError(str(destination))
        rendered = self.render(format, **options)
        parent = destination.parent
        if not parent.exists():
            raise FileNotFoundError(str(parent))
        temporary = None
        try:
            with NamedTemporaryFile(
                "w", encoding="utf-8", newline="\n", dir=str(parent),
                prefix=f".{destination.name}.", suffix=".tmp", delete=False,
            ) as handle:
                temporary = Path(handle.name)
                handle.write(rendered)
            os.replace(str(temporary), str(destination))
        finally:
            if temporary is not None and temporary.exists():
                temporary.unlink()
        return destination

    def to_dict(self, schema_version=None):
        """Return deterministic structural JSON data.

        Schema 2 is animation-ready: it adds stable step/node identifiers,
        typed operations, branch groups, term correspondence, and emphasis
        hints.  Pass ``schema_version=1`` when feeding an older consumer.
        """
        version = self.schema_version if schema_version is None else schema_version
        if isinstance(version, bool) or version not in _SCHEMA_VERSIONS:
            raise ValueError("schema_version must be 1 or 2")
        if version == 1:
            return self._to_dict_v1()
        return self._to_dict_v2()

    def _to_dict_v1(self):
        return {
            "schema_version": 1,
            "source": self.source,
            "problem_type": self.problem_type,
            "problem": _value_to_dict(self.problem),
            "solution": self.solution.to_dict(),
            "steps": [step.to_dict() for step in self.steps],
            "detail": self.detail,
            "total_steps": self.total_steps,
        }

    def _to_dict_v2(self):
        steps = []
        branch_number = 0
        for sequence, step in enumerate(self.steps, 1):
            if step.kind == "branch":
                branch_number += 1
                branch = {
                    "group_id": f"branch-{branch_number:03d}",
                    "mode": "alternatives",
                }
            else:
                branch = None
            step_id = f"step-{sequence:03d}"
            before = _value_to_dict(step.before)
            after = _value_to_dict(step.after)
            transition = _animation_transition(step_id, before, after)
            steps.append({
                "id": step_id,
                "sequence": sequence,
                "rule": step.rule,
                "kind": step.kind,
                "operation": {
                    "type": _operation_for_step(step),
                    "reversible": step.kind in {
                        "normalization", "transformation", "branch",
                    },
                    "creates_branches": step.kind == "branch",
                },
                "branch": branch,
                "title": step.title,
                "narration": step.explanation,
                "before": before,
                "after": after,
                "transition": transition,
                "assumptions": step.assumptions.to_dict(),
                "checks": [check.to_dict() for check in step.checks],
            })
        return {
            "schema_version": 2,
            "schema": "kiwicalc.solution-explanation",
            "capabilities": {
                "stable_node_ids": True,
                "term_correspondence": True,
                "typed_operations": True,
                "branch_groups": True,
                "presentation_timing": False,
            },
            "source": self.source,
            "problem_type": self.problem_type,
            "problem": _value_to_dict(self.problem),
            "solution": self.solution.to_dict(),
            "steps": steps,
            "detail": self.detail,
            "total_steps": self.total_steps,
        }

    @classmethod
    def from_dict(cls, data):
        version = data.get("schema_version", 1)
        if version not in _SCHEMA_VERSIONS:
            raise ValueError(f"Unsupported explanation schema version {version!r}")
        return cls(
            data["source"], data["problem_type"],
            _value_from_dict(data["problem"]),
            EquationSolution.from_dict(data["solution"]),
            tuple(_step_from_schema(step, version) for step in data["steps"]),
            data.get("detail", "standard"), data.get("total_steps", 0),
            version,
        )


def _value_to_dict(value):
    if value is None:
        return {"kind": "none"}
    if isinstance(value, EquationState):
        return {
            "kind": "equation", "left": value.left.to_dict(),
            "right": value.right.to_dict(),
        }
    if isinstance(value, InequalityState):
        return {"kind": "inequality", "value": value.to_dict()}
    if isinstance(value, SolutionSet):
        return {"kind": "solution_set", "value": value.to_dict()}
    if isinstance(value, SymbolicExpression):
        return {"kind": "expression", "value": value.to_dict()}
    if isinstance(value, str):
        return {"kind": "text", "value": value}
    raise TypeError(f"Unsupported explanation value {type(value).__name__}")


def _value_from_dict(data):
    kind = data.get("kind")
    if kind == "none":
        return None
    if kind == "equation":
        return EquationState(
            _symbolic.symbolic_from_dict(data["left"]),
            _symbolic.symbolic_from_dict(data["right"]),
        )
    if kind == "inequality":
        return InequalityState.from_dict(data["value"])
    if kind == "solution_set":
        return _symbolic._solution_set_from_dict(data["value"])
    if kind == "expression":
        return _symbolic.symbolic_from_dict(data["value"])
    if kind == "text":
        return data["value"]
    raise ValueError(f"Unknown explanation value kind {kind!r}")


def _step_from_schema(data, version):
    if version == 1:
        return ExplanationStep.from_dict(data)
    legacy = dict(data)
    legacy["explanation"] = legacy.pop("narration")
    return ExplanationStep.from_dict(legacy)


def _operation_for_step(step):
    explicit = _ANIMATION_OPERATIONS.get(step.rule)
    if explicit is not None:
        return explicit
    return {
        "normalization": "rearrange",
        "condition": "filter",
        "transformation": "transform",
        "calculation": "calculate",
        "branch": "split_cases",
        "verification": "verify",
        "result": "conclude",
        "diagnostic": "diagnose",
    }[step.kind]


def _node_type(value):
    if isinstance(value, dict):
        return value.get("type") or value.get("kind") or "object"
    if isinstance(value, list):
        return "sequence"
    return type(value).__name__


def _node_catalog(value, prefix):
    """Index structural nodes by stable JSON-pointer-like paths."""
    nodes = []

    def visit(item, path, parent_path):
        if not isinstance(item, (dict, list)):
            return
        node_id = f"{prefix}:{path}"
        signature = json.dumps(item, sort_keys=True, separators=(",", ":"))
        nodes.append({
            "id": node_id,
            "path": path,
            "parent_path": parent_path,
            "node_type": _node_type(item),
            "signature": signature,
        })
        if isinstance(item, dict):
            for key in sorted(item):
                child = item[key]
                if isinstance(child, (dict, list)):
                    visit(child, f"{path}/{key}", path)
        else:
            for index, child in enumerate(item):
                if isinstance(child, (dict, list)):
                    visit(child, f"{path}/{index}", path)

    visit(value, "", None)
    return nodes


def _animation_transition(step_id, before, after):
    before_nodes = _node_catalog(before, f"{step_id}:before")
    after_nodes = _node_catalog(after, f"{step_id}:after")
    available = {}
    for node in after_nodes:
        available.setdefault(node["signature"], []).append(node)
    correspondence = []
    matched_before = set()
    matched_after = set()
    for old in before_nodes:
        candidates = available.get(old["signature"], [])
        new = next((item for item in candidates if item["id"] not in matched_after), None)
        if new is None:
            continue
        matched_before.add(old["id"])
        matched_after.add(new["id"])
        correspondence.append({
            "from": old["id"], "to": new["id"], "relation": "preserved",
        })

    def visible_changes(nodes, matched):
        matched_paths = {
            node["path"] for node in nodes if node["id"] in matched
        }
        return [
            node["id"] for node in nodes
            if node["id"] not in matched
            and (node["parent_path"] is None or node["parent_path"] in matched_paths)
        ]

    public_before = [
        {key: value for key, value in node.items() if key != "signature"}
        for node in before_nodes
    ]
    public_after = [
        {key: value for key, value in node.items() if key != "signature"}
        for node in after_nodes
    ]
    return {
        "nodes": {"before": public_before, "after": public_after},
        "correspondence": correspondence,
        "emphasis": {
            "departing": visible_changes(before_nodes, matched_before),
            "arriving": visible_changes(after_nodes, matched_after),
        },
    }


_RULE_PRESENTATION = {
    "normalize": ("normalization", "Normalize the equation"),
    "clear_denominators": ("transformation", "Clear denominators"),
    "trigonometric_reduction": ("transformation", "Apply a trigonometric identity"),
    "algebraic_substitution": ("transformation", "Introduce a substitution"),
    "solve_polynomial": ("calculation", "Solve the polynomial"),
    "solve_zero_product": ("branch", "Apply the zero-product property"),
    "solve_symbolic_quadratic": ("branch", "Solve the parameterized quadratic"),
    "solve_symbolic_linear": ("branch", "Solve the parameterized linear equation"),
    "combine_logarithms": ("transformation", "Combine logarithms"),
    "invert_exponential": ("transformation", "Invert the exponential"),
    "split_absolute": ("branch", "Split the absolute-value equation"),
    "isolate_radical": ("transformation", "Isolate and square the radical"),
    "isolate_additive_radical": ("transformation", "Isolate one radical"),
    "invert_logarithm": ("transformation", "Invert the logarithm"),
    "invert_trigonometric": ("branch", "Build the periodic solution family"),
    "numeric_isolation": ("calculation", "Isolate numerical roots"),
    "normalize_inequality": ("normalization", "Normalize the inequality"),
    "absolute_value_reduction": ("branch", "Reduce the absolute value"),
    "radical_reduction": ("transformation", "Reduce the radical inequality"),
    "rational_power_reduction": ("transformation", "Reduce the rational power"),
    "parameterized_inequality_reduction": ("branch", "Partition parameter cases"),
    "rational_sign_chart": ("calculation", "Build the sign chart"),
}


def _absolute_equation_explanation(raw):
    state = raw.before if isinstance(raw.before, EquationState) else None
    if state is None:
        return ()
    if isinstance(state.left, _symbolic.SymbolicFunction) and state.left.name == "abs":
        inside, bound = state.left.arguments[0], state.right
    elif isinstance(state.right, _symbolic.SymbolicFunction) and state.right.name == "abs":
        inside, bound = state.right.arguments[0], state.left
    else:
        return ()
    branches = f"{inside} = {bound} or {inside} = {_symbolic._neg(bound)}"
    assumptions = _relevant_assumptions(raw.assumptions)
    return (
        ExplanationStep(
            "form_absolute_branches", "branch", "Form the two sign branches",
            state, branches,
            "An absolute value equals a nonnegative number when its inside is "
            "either that number or its opposite.",
            assumptions,
        ),
        ExplanationStep(
            raw.rule, "calculation", "Solve both branches", branches,
            _coerce_raw_value(raw.after),
            "Solve each linear branch and combine their solutions.",
            assumptions,
        ),
    )


def _default_explainer(raw, problem, variable):
    if raw.rule == "split_absolute":
        expanded = _absolute_equation_explanation(raw)
        if expanded:
            return expanded
    kind, title = _RULE_PRESENTATION[raw.rule]
    narration = {
        "normalize": "Rewrite the equation in a form suited to the next algebraic step.",
        "solve_polynomial": "Find every exact root of the polynomial.",
        "split_absolute": (
            "Use |u| = c exactly when u = c or u = -c, then solve both branches."
        ),
        "numeric_isolation": (
            "Search the requested interval for every root and refine each one safely."
        ),
        "normalize_inequality": "Substitute known values and simplify the comparison.",
        "absolute_value_reduction": (
            "Replace the absolute-value comparison with its equivalent distance bounds, "
            "then solve those bounds."
        ),
        "radical_reduction": (
            "Require each square root to be defined, then compare squares only where "
            "both sides have the required sign."
        ),
        "rational_power_reduction": (
            "Use the exponent's numerator and denominator to choose sign-safe, "
            "equivalent power comparisons."
        ),
        "rational_sign_chart": (
            "Mark the zeros and excluded denominator values, then determine the sign "
            "on each interval between them."
        ),
        "solve_symbolic_linear": (
            "If the variable coefficient is nonzero, divide by it. If it is zero, "
            "the equation becomes either an identity or a contradiction."
        ),
        "solve_symbolic_quadratic": (
            "When the leading coefficient is nonzero, use the discriminant: a "
            "positive value gives two real roots, zero gives one repeated root, and "
            "a negative value gives no real roots. If the leading coefficient is "
            "zero, continue as a linear or constant equation."
        ),
    }.get(raw.rule, raw.explanation)
    if raw.rule == "algebraic_substitution":
        narration = raw.explanation.replace("_kiwi_u", "u")
    if raw.rule == "parameterized_inequality_reduction":
        narration = _parameterized_inequality_narration(problem, variable)
    return (ExplanationStep(
        raw.rule, kind, title,
        _coerce_raw_value(raw.before), _coerce_raw_value(raw.after),
        narration, _relevant_assumptions(raw.assumptions),
    ),)


def _detailed_explainer(raw, problem, variable):
    basic_steps = _default_explainer(raw, problem, variable)
    if len(basic_steps) > 1:
        return basic_steps
    basic = basic_steps[0]
    detail = _detail_text(raw, variable)
    if detail is None:
        return (basic,)
    return (ExplanationStep(
        basic.rule, basic.kind, basic.title, basic.before, basic.after,
        detail[2], basic.assumptions,
    ),)


def _relevant_assumptions(assumptions):
    assumptions = _symbolic._normalize_user_assumptions(assumptions)
    relevant = []
    for condition in assumptions.conditions:
        if isinstance(condition, _symbolic.OpaqueCondition):
            try:
                condition = _symbolic.parse_condition(str(condition))
            except (TypeError, ValueError):
                pass
        try:
            if condition.evaluate({}) is True:
                continue
        except (ArithmeticError, TypeError, ValueError, OverflowError):
            pass
        relevant.append(condition)
    return AssumptionSet(tuple(relevant))


def _parameterized_inequality_narration(problem, variable):
    if not isinstance(problem, InequalityState):
        return "Split parameter space into cases where each algebraic operation is valid."
    residual = _symbolic._add(problem.left, _symbolic._neg(problem.right))
    polynomial = _symbolic._symbolic_polynomial_coefficients(
        residual, variable, max_degree=2,
    )
    degree = None if polynomial is None else max(polynomial, default=0)
    if degree == 1:
        return (
            "Consider positive, negative, and zero leading coefficients separately: "
            "dividing by a negative coefficient reverses the inequality, while a zero "
            "coefficient removes the variable term. If that leaves a true constant "
            "comparison, every real value works; otherwise there is no solution."
        )
    if degree == 2:
        return (
            "Split by the leading coefficient and discriminant so each branch has a "
            "known parabola direction and number of boundary points."
        )
    return "Evaluate the parameter-only comparison and retain the valid branches."


def _detailed_polynomial_steps(raw, variable):
    state = raw.before if isinstance(raw.before, EquationState) else None
    if state is None:
        return ()
    try:
        parsed = _symbolic._poly_fraction(state.residual, variable)
    except (ArithmeticError, ValueError, _symbolic.UnsupportedExpressionError):
        return ()
    if parsed is None or parsed[1] != {0: _symbolic.Rational(1)}:
        return ()
    polynomial = parsed[0]
    degree = max(polynomial, default=0)
    standard_state = state
    standardization = ()
    if degree == 2:
        display_polynomial = dict(polynomial)
        if display_polynomial[degree] < 0:
            display_polynomial = {
                power: -coefficient
                for power, coefficient in display_polynomial.items()
            }
        standard_state = EquationState(
            _symbolic._polynomial_expression(display_polynomial, variable),
            _symbolic.ZERO,
        )
        if state != standard_state:
            standardization = (ExplanationStep(
                "write_quadratic_standard_form", "transformation",
                "Write the quadratic in standard form", state, standard_state,
                "Collect all terms on one side and use a positive leading "
                "coefficient when convenient.",
                raw.assumptions,
            ),)
        polynomial = display_polynomial
    classification = ExplanationStep(
        "classify_polynomial", "calculation", "Classify the polynomial",
        standard_state, f"Polynomial degree: {degree}",
        "Collect exact coefficients and choose the degree-appropriate exact method.",
        raw.assumptions,
    )
    if degree == 1:
        coefficient = ExactNumber(polynomial[1])
        constant = ExactNumber(polynomial.get(0, 0))
        isolated = EquationState(
            _symbolic._mul(coefficient, _symbolic.Symbol(variable)),
            _symbolic._neg(constant),
        )
        root = _symbolic._mul(
            _symbolic._neg(constant), _symbolic._pow(coefficient, _symbolic.NEG_ONE),
        )
        divided = EquationState(_symbolic.Symbol(variable), root)
        algebra = []
        if state != isolated:
            algebra.append(ExplanationStep(
                "isolate_linear_term", "transformation",
                "Collect variables and constants on opposite sides",
                state, isolated,
                "Add or subtract the same terms on both sides, collecting all "
                "variable terms on one side and all constants on the other.",
                raw.assumptions,
            ))
        if isolated != divided:
            algebra.append(ExplanationStep(
                "divide_linear_coefficient", "calculation", "Divide by the coefficient",
                isolated, divided,
                "Divide both sides by the nonzero coefficient of the target variable.",
                raw.assumptions,
            ))
        if not algebra:
            algebra.append(ExplanationStep(
                "recognize_isolated_variable", "calculation",
                "Recognize the isolated variable", state, divided,
                "The variable is already isolated, so its value can be read directly.",
                raw.assumptions,
            ))
        return (classification, *algebra)
    if degree == 2:
        a = ExactNumber(polynomial[2])
        b = ExactNumber(polynomial.get(1, 0))
        c = ExactNumber(polynomial.get(0, 0))
        discriminant = _symbolic._add(
            _symbolic._pow(b, ExactNumber(2)),
            _symbolic._neg(_symbolic._mul(ExactNumber(4), a, c)),
        )
        return standardization + (
            classification,
            ExplanationStep(
                "identify_quadratic_coefficients", "calculation",
                "Identify the quadratic coefficients", standard_state,
                f"a = {a}, b = {b}, c = {c}",
                "Read the coefficients from a*x^2 + b*x + c = 0.",
                raw.assumptions,
            ),
            ExplanationStep(
                "compute_discriminant", "calculation", "Compute the discriminant",
                f"D = b^2 - 4*a*c", EquationState(_symbolic.Symbol("D"), discriminant),
                "The sign of the discriminant determines the real-root branches.",
                raw.assumptions,
            ),
            ExplanationStep(
                "apply_quadratic_formula", "calculation", "Apply the quadratic formula",
                EquationState(_symbolic.Symbol("D"), discriminant), raw.after,
                "Evaluate both quadratic-formula branches, using +sqrt(D) and "
                "-sqrt(D), then simplify.",
                raw.assumptions,
            ),
        )
    rootof = any(
        isinstance(candidate, _symbolic.RootOf)
        for candidate in _finite_candidates(raw.after)
    )
    method = (
        "No supported elementary factorization covers every root, so retain "
        "the remaining algebraic roots exactly as indexed RootOf values."
        if rootof else
        "Extract exact factors and solve every lower-degree factor, retaining multiplicity."
    )
    return (
        classification,
        ExplanationStep(
            "recover_polynomial_roots", "calculation", "Recover every polynomial root",
            state, raw.after, method, raw.assumptions,
        ),
    )


def _detail_text(raw, variable):
    descriptions = {
        "clear_denominators": (
            "Record excluded denominator values", "Retain every denominator restriction",
            "A denominator may be cleared only while its original zero values remain excluded.",
        ),
        "trigonometric_reduction": (
            "Choose a reducing identity", "Lower the trigonometric degree or angle multiplier",
            "Rewrite multiple-angle terms using the base angle, then collect common "
            "factors so each simpler trigonometric equation can be solved.",
        ),
        "algebraic_substitution": (
            "Identify the repeated expression", "Solve an outer equation, then solve each inner branch",
            "A temporary variable reduces the outer degree; every resulting target is substituted back.",
        ),
        "solve_zero_product": (
            "Identify zero-product branches", "Set each variable-dependent factor equal to zero",
            "A product is zero exactly when at least one factor is zero, so solve "
            "each factor separately and combine the resulting families.",
        ),
        "solve_symbolic_quadratic": (
            "Identify coefficient cases", "Branch on the leading coefficient and discriminant",
            "For a nonzero leading coefficient, split into positive, zero, and "
            "negative discriminant cases. If the leading coefficient is zero, "
            "reduce to the linear, identity, or contradiction case.",
        ),
        "solve_symbolic_linear": (
            "Identify coefficient cases", "Branch on whether the coefficient is zero",
            "Divide only when the variable coefficient is nonzero. When it is zero, "
            "compare the remaining constants to distinguish an identity from a "
            "contradiction.",
        ),
        "combine_logarithms": (
            "Record logarithm domains", "Every logarithm argument must be positive",
            "The product rule is valid only on the retained positive-argument domain.",
        ),
        "invert_exponential": (
            "Check exponential range and base", "Use the matching logarithm",
            "A positive valid base makes exponentiation invertible over the supported real branch.",
        ),
        "split_absolute": (
            "Create sign branches", "Solve the positive and negative equations",
            "Absolute value equality is solved by considering both signs, subject to its nonnegative range.",
        ),
        "isolate_radical": (
            "Record the principal-root condition", "Require the isolated side to be nonnegative",
            "Squaring is safe on the guarded branch; every candidate is checked afterward.",
        ),
        "isolate_additive_radical": (
            "Select one radical", "Move every other term to the opposite side",
            "Only the selected principal square root is squared at this stage.",
        ),
        "invert_logarithm": (
            "Record the logarithm domain", "Apply the matching exponential",
            "The logarithm argument stays in its required domain throughout inversion.",
        ),
        "invert_trigonometric": (
            "Account for periodicity", "Introduce an integer parameter",
            "Inverse trigonometric values give base angles; periodic symmetry supplies the complete family.",
        ),
        "numeric_isolation": (
            "Inspect bounded isolation evidence", "Refine crossings and residual valleys",
            "Adaptive subdivision uses sign-change brackets and tangent-root "
            "evidence, then verifies every approximation.",
        ),
        "absolute_value_reduction": (
            "Partition by the comparison bound", "Use nonnegativity and sign-safe square comparisons",
            "Absolute-value order is reduced without discarding impossible negative-bound cases.",
        ),
        "radical_reduction": (
            "Retain radicand domains", "Compare powers only on sign-safe branches",
            "Principal roots require nonnegative radicands and guarded squaring.",
        ),
        "rational_power_reduction": (
            "Inspect exponent parity", "Apply the real-domain monotonicity rule",
            "Odd and even denominators, negative exponents, and zero exclusions require different branches.",
        ),
        "parameterized_inequality_reduction": (
            "Partition parameter space", "Branch on coefficient signs and discriminants",
            "Each parameter region has one fixed ordering rule and includes all lower-degree degeneracies.",
        ),
        "rational_sign_chart": (
            "Locate critical points", "Order exact zeros and poles and propagate signs",
            "Multiplicity determines whether the sign changes; original poles always remain excluded.",
        ),
    }
    return descriptions.get(raw.rule)


EXPLAINER_REGISTRY = {
    rule: {"standard": _default_explainer, "detailed": _detailed_explainer}
    for rule in _RULE_PRESENTATION
}


def available_explainers():
    """Return stable solver/reduction identifiers supported by the explain API."""
    return tuple(EXPLAINER_REGISTRY)


def _coerce_raw_value(value):
    if isinstance(value, (EquationState, SolutionSet)):
        return value
    if isinstance(value, str):
        try:
            left, operator, right = _symbolic._split_symbolic_inequality(value)
            return InequalityState(left, operator, right)
        except (TypeError, ValueError):
            return value
    return str(value)


def _finite_candidates(solution_set):
    if isinstance(solution_set, FiniteSolutionSet):
        return solution_set.values
    if isinstance(solution_set, ConditionalSolutionSet):
        return _finite_candidates(solution_set.solution_set)
    if isinstance(solution_set, _symbolic.UnionSolutionSet):
        return tuple(
            value for subset in solution_set.sets
            for value in _finite_candidates(subset)
        )
    return ()


def _candidate_checks(raw_solution, final_solution, problem, variable, assumptions,
                      domain):
    if not isinstance(problem, EquationState):
        return ()
    candidates = tuple(dict.fromkeys(_finite_candidates(raw_solution)))
    numeric_candidates = tuple(_symbolic._numeric_value(item) for item in candidates)
    if all(
        item is not None and not isinstance(item, complex)
        for item in numeric_candidates
    ):
        candidates = tuple(
            candidate for _, candidate in sorted(
                zip(numeric_candidates, candidates), key=lambda item: item[0],
            )
        )
    final_candidates = set(_finite_candidates(final_solution))
    checks = []
    for candidate in candidates:
        accepted = candidate in final_candidates
        residual = None
        reason = "The candidate satisfies the original problem and every condition."
        candidate_variables = (
            candidate.variables if isinstance(candidate, SymbolicExpression)
            else frozenset()
        )
        if candidate_variables:
            continue
        if isinstance(candidate, _symbolic.RootOf):
            continue
        if not candidate_variables:
            try:
                _, measured = _symbolic._candidate_valid(
                    problem.left, problem.right, variable, candidate, domain,
                    1e-10, assumptions,
                )
                if math.isfinite(measured):
                    residual = measured
            except (ArithmeticError, TypeError, ValueError, OverflowError):
                pass
        if not accepted:
            numeric_candidate = _symbolic._numeric_value(candidate)
            assignment = {
                variable: candidate if numeric_candidate is None else numeric_candidate,
            }
            failed = []
            for condition in assumptions.conditions:
                try:
                    if condition.evaluate(assignment) is False:
                        failed.append(str(condition))
                except (ArithmeticError, TypeError, ValueError, OverflowError):
                    continue
            if failed:
                reason = "Rejected because it violates a restriction shown above."
            else:
                reason = "Rejected because substitution does not satisfy the original problem."
        checks.append(CandidateCheck(candidate, accepted, reason, residual))
    return tuple(checks)


def _detect_problem(problem):
    if isinstance(problem, str):
        inequality_matches = list(re.finditer(r"<=|>=|!=|<|>", problem))
        if inequality_matches:
            if len(inequality_matches) != 1 or "=" in (
                problem[:inequality_matches[0].start()]
                + problem[inequality_matches[0].end():]
            ):
                raise _symbolic.EquationParseError(
                    "A scalar relation must contain exactly one equation or inequality operator"
                )
            left, operator, right = _symbolic._split_symbolic_inequality(problem)
            return "inequality", InequalityState(left, operator, right)
        left, right = _symbolic._equation_input(problem)
        return "equation", EquationState(left, right)
    if isinstance(problem, (tuple, list)) and all(
        isinstance(item, str) and "=" in item for item in problem
    ):
        raise TypeError(
            "kw.explain() currently supports scalar equations and inequalities, "
            "not equation systems"
        )
    left, right = _symbolic._equation_input(problem)
    return "equation", EquationState(left, right)


def _validate_options(problem_type, options):
    if "steps" in options:
        raise TypeError("kw.explain() manages tracing; do not pass steps")
    allowed = (
        {"domain"}
        if problem_type == "inequality"
        else {
            "domain", "interval", "method", "numeric_fallback",
            "tolerance", "max_iterations",
        }
    )
    unknown = set(options) - allowed
    if unknown:
        names = ", ".join(sorted(unknown))
        raise TypeError(f"Unsupported {problem_type} explanation option(s): {names}")


def _truncate_steps(steps, trace_limit):
    steps = tuple(steps)
    total = len(steps)
    if total <= trace_limit:
        return steps, total
    if trace_limit == 1:
        return (steps[-1],), total
    return steps[:trace_limit - 1] + (steps[-1],), total


def _without_legacy_steps(result):
    """Remove a trace without reparsing its already-structural assumptions."""
    return EquationSolution(
        result.variable, result.solution_set, result.status, result.method,
        result.exact, result.complete, result.assumptions, result.residuals, (),
        result.message, result.evaluations,
    )


def explain(problem, variable=None, *, assumptions=None, detail="standard",
            trace_limit=1000, **solver_options):
    """Solve and explain one scalar equation or inequality.

    Relevant ``solver_options`` are forwarded to the selected solver.  Tracing
    is always opt-in through this facade and never changes the computed answer.
    """
    if detail not in _DETAILS:
        raise ValueError("detail must be 'standard' or 'detailed'")
    if isinstance(trace_limit, bool) or not isinstance(trace_limit, (int, np.integer)):
        raise TypeError("trace_limit must be an integer")
    trace_limit = int(trace_limit)
    if trace_limit <= 0:
        raise ValueError("trace_limit must be positive")
    problem_type, state = _detect_problem(problem)
    _validate_options(problem_type, solver_options)

    if problem_type == "inequality":
        traced = _symbolic.solve_inequality(
            problem, variable=variable, assumptions=assumptions,
            steps=True, **solver_options,
        )
    elif assumptions is None:
        traced = _symbolic.solve_equation(
            problem, variable=variable, steps=True, **solver_options,
        )
    else:
        traced = _symbolic.solve_equation_assuming(
            problem, assumptions, variable=variable, steps=True,
            **solver_options,
        )
    solution = _without_legacy_steps(traced)
    polynomial_expansions = {}
    for index, raw in enumerate(traced.steps):
        if raw.rule != "solve_polynomial":
            continue
        expanded = _detailed_polynomial_steps(raw, solution.variable)
        if expanded:
            polynomial_expansions[index] = expanded
    built = []
    for index, raw in enumerate(traced.steps):
        if raw.rule not in EXPLAINER_REGISTRY:
            raise RuntimeError(f"No explanation renderer is registered for {raw.rule!r}")
        if raw.rule == "normalize":
            continue
        if (
            raw.rule == "normalize_inequality"
            and _coerce_raw_value(raw.before) == _coerce_raw_value(raw.after)
        ):
            continue
        if (
            raw.rule == "rational_sign_chart"
            and index > 0
            and isinstance(traced.steps[index - 1].after, SolutionSet)
            and traced.steps[index - 1].after == raw.after
        ):
            continue
        if index in polynomial_expansions:
            expanded = polynomial_expansions[index]
            visible = expanded if detail == "detailed" else tuple(
                step for step in expanded if step.rule != "classify_polynomial"
            )
            built.extend(visible)
            continue
        built.extend(EXPLAINER_REGISTRY[raw.rule][detail](raw, state, solution.variable))

    if not built and solution.status == "solved":
        if isinstance(solution.solution_set, _symbolic.UniversalSolutionSet):
            narration = (
                "Both sides are identical, so every value in the requested domain "
                "satisfies the equation."
            )
            title = "Recognize an identity"
        else:
            narration = (
                "Both sides are constant and unequal, so no value of the variable "
                "can satisfy the equation."
            )
            title = "Recognize a contradiction"
        built.append(ExplanationStep(
            "compare_constants", "calculation", title, state,
            solution.solution_set, narration,
        ))

    if detail == "detailed" and solution.method in {"numeric", "hybrid"}:
        residual_text = ", ".join(
            f"{value:.6g}" for value in solution.residuals if value is not None
        ) or "not available"
        built.append(ExplanationStep(
            "report_numerical_diagnostics", "calculation",
            "Report numerical diagnostics", solution.solution_set,
            solution.solution_set,
            f"Used {solution.evaluations} function evaluations; normalized residuals: {residual_text}.",
            solution.assumptions,
        ))

    raw_solution = next(
        (step.after for step in reversed(traced.steps) if isinstance(step.after, SolutionSet)),
        solution.solution_set,
    )
    domain = solver_options.get("domain", "real")
    if "domain" in solver_options:
        domain_assumptions = AssumptionSet((
            _symbolic.DefinedCondition(_symbolic.Symbol(solution.variable), domain),
        ))
        built.append(ExplanationStep(
            "apply_domain", "condition", "Apply the requested domain",
            solution.solution_set, solution.solution_set,
            f"Interpret the answer in the requested {domain} domain.",
            domain_assumptions,
        ))
    interval = solver_options.get("interval")
    if interval is not None:
        lower, upper = (_symbolic._coerce(value) for value in interval)
        interval_assumptions = AssumptionSet((
            _symbolic.BetweenCondition(
                _symbolic.Symbol(solution.variable), lower, upper,
            ),
        ))
        built.append(ExplanationStep(
            "apply_interval", "condition", "Apply the requested interval",
            raw_solution, solution.solution_set,
            f"Retain only values in the closed interval [{lower}, {upper}].",
            interval_assumptions,
        ))
    relevant_conditions = _relevant_assumptions(solution.assumptions)
    introduced_conditions = {
        condition for step in built for condition in step.assumptions.conditions
    }
    remaining_conditions = AssumptionSet(tuple(
        condition for condition in relevant_conditions.conditions
        if condition not in introduced_conditions
    ))
    if remaining_conditions:
        built.append(ExplanationStep(
            "apply_conditions", "condition", "Apply the restrictions",
            raw_solution, raw_solution,
            "Keep only values that satisfy each restriction introduced while solving.",
            remaining_conditions,
        ))
    checks = _candidate_checks(
        raw_solution, solution.solution_set, state, solution.variable,
        solution.assumptions, domain,
    )
    if checks or raw_solution != solution.solution_set:
        accepted = sum(check.accepted for check in checks)
        candidate_label = "candidate remains" if accepted == 1 else "candidates remain"
        built.append(ExplanationStep(
            "verify_candidates", "verification", "Verify candidates",
            raw_solution, solution.solution_set,
            f"Substitute candidates into the original problem; "
            f"{accepted} {candidate_label}.",
            relevant_conditions, checks,
        ))

    if solution.status == "unresolved":
        built.append(ExplanationStep(
            "report_unresolved", "diagnostic", "Explain the limitation",
            built[-1].after if built else state, "unresolved",
            solution.message or "No supported complete transformation was found.",
            relevant_conditions,
        ))
    else:
        if isinstance(solution.solution_set, _symbolic.EmptySolutionSet):
            conclusion = "No value satisfies the original problem."
        elif isinstance(solution.solution_set, _symbolic.UniversalSolutionSet):
            conclusion = "Every value in the requested domain satisfies the original problem."
        elif solution.exact:
            conclusion = "These are the exact values that remain after the required checks."
        else:
            conclusion = "These are the verified numerical values found in the requested interval."
        built.append(ExplanationStep(
            "state_answer", "result", "State the verified answer",
            built[-1].after if built else state, solution.solution_set,
            conclusion,
        ))
    saved, total = _truncate_steps(built, trace_limit)
    source = problem if isinstance(problem, str) else str(state)
    return SolutionExplanation(
        source, problem_type, state, solution, saved, detail, total,
    )


__all__ = [
    "InequalityState", "CandidateCheck", "ExplanationStep",
    "SolutionExplanation", "EXPLAINER_REGISTRY", "available_explainers",
    "explain",
]
