"""Lazy renderers for :mod:`kiwicalc.equations.explanations`."""

import json
import numbers
import re

from kiwicalc.equations import symbolic as s
from kiwicalc.equations.explanations import InequalityState


def _escape_latex_text(value):
    replacements = {
        "\\": r"\textbackslash{}", "&": r"\&", "%": r"\%",
        "$": r"\$", "#": r"\#", "_": r"\_", "{": r"\{",
        "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}",
    }
    return "".join(replacements.get(character, character) for character in str(value))


def _symbol(value):
    name = value.name
    if name == "pi":
        return r"\pi"
    if name == "e":
        return "e"
    if name == "i":
        return "i"
    escaped = name.replace("_", r"\_")
    return escaped if len(name) == 1 else rf"\mathrm{{{escaped}}}"


def _term_display_rank(value):
    if isinstance(value, s.ExactNumber):
        return 0
    if isinstance(value, (s.Symbol, s.SymbolicConstant)):
        return 1
    if isinstance(value, s.Power) and isinstance(value.exponent, s.ExactNumber):
        if value.exponent.denominator == 1 and value.exponent.numerator >= 0:
            return value.exponent.numerator * _term_display_rank(value.base)
    if isinstance(value, s.Multiply):
        ranks = tuple(_term_display_rank(item) for item in value.factors)
        return sum(ranks) if all(rank is not None for rank in ranks) else None
    return None


def expression_text(value, parent_precedence=0):
    """Render a symbolic value as unambiguous, readable plain mathematics."""
    if isinstance(value, s.ExactNumber):
        return str(value)
    if isinstance(value, (s.Symbol, s.SymbolicConstant)):
        return value.name
    if isinstance(value, s.Add):
        ranked = tuple((_term_display_rank(term), index, term) for index, term in enumerate(value.terms))
        terms = value.terms
        if all(rank is not None for rank, _, _ in ranked):
            terms = tuple(
                term for _, _, term in sorted(
                    ranked, key=lambda item: (-item[0], item[1]),
                )
            )
        elif any(isinstance(term, s.ExactNumber) for term in terms):
            terms = tuple(
                term for term in terms if not isinstance(term, s.ExactNumber)
            ) + tuple(term for term in terms if isinstance(term, s.ExactNumber))
        parts = []
        for term in terms:
            rendered = expression_text(term, 1)
            if parts and rendered.startswith("-"):
                parts.append("- " + rendered[1:])
            elif parts:
                parts.append("+ " + rendered)
            else:
                parts.append(rendered)
        result = " ".join(parts)
        return f"({result})" if parent_precedence > 1 else result
    if isinstance(value, s.Multiply):
        negative = False
        numerator, numerator_values, denominator = [], [], []
        for factor in value.factors:
            if isinstance(factor, s.ExactNumber) and factor.numerator < 0:
                negative = not negative
                factor = s.ExactNumber(-factor.numerator, factor.denominator)
            if isinstance(factor, s.ExactNumber):
                if factor.numerator != 1:
                    numerator.append(str(factor.numerator))
                    numerator_values.append(s.ExactNumber(factor.numerator))
                if factor.denominator != 1:
                    denominator.append(str(factor.denominator))
                continue
            if (
                isinstance(factor, s.Power)
                and isinstance(factor.exponent, s.ExactNumber)
                and factor.exponent.numerator < 0
            ):
                exponent = s.ExactNumber(
                    -factor.exponent.numerator, factor.exponent.denominator,
                )
                positive = factor.base if exponent == s.ONE else s.Power(
                    factor.base, exponent,
                )
                rendered = expression_text(positive, 2)
                if isinstance(positive, (s.Add, s.Multiply)):
                    rendered = f"({rendered})"
                denominator.append(rendered)
            elif factor != s.ONE:
                numerator.append(expression_text(factor, 2))
                numerator_values.append(factor)
        if (
            negative and not denominator and len(numerator_values) == 1
            and isinstance(numerator_values[0], s.Add)
        ):
            negated = s.Add(tuple(s._neg(term) for term in numerator_values[0].terms))
            return expression_text(negated, parent_precedence)
        top = "*".join(numerator) or "1"
        if denominator:
            bottom = "*".join(denominator)
            if len(denominator) > 1:
                bottom = f"({bottom})"
            result = f"{top}/{bottom}"
        else:
            result = top
        if negative:
            result = "-" + result
        return f"({result})" if parent_precedence > 2 and len(value.factors) > 1 else result
    if isinstance(value, s.Power):
        if isinstance(value.exponent, s.ExactNumber) and value.exponent.numerator < 0:
            exponent = s.ExactNumber(
                -value.exponent.numerator, value.exponent.denominator,
            )
            powered = value.base if exponent == s.ONE else s.Power(value.base, exponent)
            return f"1/{expression_text(powered, 2)}"
        base = expression_text(value.base, 3)
        exponent = expression_text(value.exponent)
        if isinstance(value.exponent, s.ExactNumber) and value.exponent.denominator != 1:
            exponent = f"({exponent})"
        return f"{base}^{exponent}"
    if isinstance(value, s.SymbolicFunction):
        arguments = ", ".join(expression_text(item) for item in value.arguments)
        return f"{value.name}({arguments})"
    if isinstance(value, s.RootOf):
        coefficients = ", ".join(expression_text(item) for item in value.coefficients)
        return f"RootOf(({coefficients}), {value.index})"
    if isinstance(value, numbers.Complex) and not isinstance(value, numbers.Real):
        real, imaginary = float(value.real), float(value.imag)
        real_text = "" if real == 0 else f"{real:g}"
        magnitude = abs(imaginary)
        imaginary_text = "i" if magnitude == 1 else f"{magnitude:g}i"
        if not real_text:
            return ("-" if imaginary < 0 else "") + imaginary_text
        return real_text + (" - " if imaginary < 0 else " + ") + imaginary_text
    if isinstance(value, numbers.Real):
        return str(value)
    raise TypeError(f"Cannot render {type(value).__name__} as symbolic text")


def condition_text(condition):
    if isinstance(condition, s.TruthCondition):
        return "true" if condition.value else "false"
    if isinstance(condition, s.RelationCondition):
        if condition.display:
            return condition.display
        return (
            f"{expression_text(condition.left)} {condition.relation} "
            f"{expression_text(condition.right)}"
        )
    if isinstance(condition, s.DefinedCondition):
        return f"{expression_text(condition.expression)} is {condition.domain}"
    if isinstance(condition, s.BetweenCondition):
        lower = "<=" if condition.lower_closed else "<"
        upper = "<=" if condition.upper_closed else "<"
        return (
            f"{expression_text(condition.lower)} {lower} "
            f"{expression_text(condition.expression)} {upper} "
            f"{expression_text(condition.upper)}"
        )
    if isinstance(condition, s.CompoundCondition):
        if condition.operator == "not":
            return f"not ({condition_text(condition.conditions[0])})"
        joiner = " and " if condition.operator == "and" else " or "
        return joiner.join(condition_text(item) for item in condition.conditions)
    return str(condition)


def solution_set_text(value):
    if isinstance(value, s.EmptySolutionSet):
        return "no solutions"
    if isinstance(value, s.UniversalSolutionSet):
        return "all real numbers" if value.domain == "real" else "all complex numbers"
    if isinstance(value, s.FiniteSolutionSet):
        values = value.values
        numeric = tuple(s._numeric_value(item) for item in values)
        if all(item is not None and not isinstance(item, complex) for item in numeric):
            values = tuple(
                value for _, value in sorted(
                    zip(numeric, values), key=lambda item: item[0],
                )
            )
        return "{" + ", ".join(expression_text(item) for item in values) + "}"
    if isinstance(value, s.IntervalSolutionSet):
        left = "[" if value.lower_closed and value.lower is not None else "("
        right = "]" if value.upper_closed and value.upper is not None else ")"
        lower = "-infinity" if value.lower is None else expression_text(value.lower)
        upper = "infinity" if value.upper is None else expression_text(value.upper)
        return f"{left}{lower}, {upper}{right}"
    if isinstance(value, s.ParametricSolutionSet):
        return (
            f"{value.variable} = {expression_text(value.expression)}, "
            f"{value.parameter} is an integer"
        )
    if isinstance(value, s.UnionSolutionSet):
        separator = "\nor " if any(
            isinstance(item, s.ConditionalSolutionSet) for item in value.sets
        ) else " union "
        return separator.join(solution_set_text(item) for item in value.sets)
    if isinstance(value, s.ConditionalSolutionSet):
        conditions = " and ".join(
            condition_text(item) for item in value.assumptions.conditions
        )
        return f"{solution_set_text(value.solution_set)} if {conditions}"
    raise TypeError(f"Cannot render {type(value).__name__} as a solution set")


def value_text(value):
    if value is None:
        return ""
    if isinstance(value, s.SymbolicExpression):
        return expression_text(value)
    if isinstance(value, s.EquationState):
        return f"{expression_text(value.left)} = {expression_text(value.right)}"
    if isinstance(value, InequalityState):
        return (
            f"{expression_text(value.left)} {value.operator} "
            f"{expression_text(value.right)}"
        )
    if isinstance(value, s.SolutionSet):
        return solution_set_text(value)
    if isinstance(value, str) and " or " in value:
        rendered = []
        for branch in value.split(" or "):
            try:
                left, right = s._split_symbolic_equation(branch)
            except (TypeError, ValueError):
                return value
            rendered.append(
                f"{expression_text(left)} = {expression_text(right)}"
            )
        return " or ".join(rendered)
    return str(value)


def expression_latex(value, parent_precedence=0):
    """Render every native symbolic node as dependency-free LaTeX."""
    if isinstance(value, s.ExactNumber):
        if value.denominator == 1:
            return str(value.numerator)
        sign = "-" if value.numerator < 0 else ""
        return rf"{sign}\frac{{{abs(value.numerator)}}}{{{value.denominator}}}"
    if isinstance(value, (s.Symbol, s.SymbolicConstant)):
        return _symbol(value)
    if isinstance(value, s.Add):
        rendered = " + ".join(expression_latex(term, 1) for term in value.terms)
        rendered = rendered.replace("+ -", "- ")
        return rf"\left({rendered}\right)" if parent_precedence > 1 else rendered
    if isinstance(value, s.Multiply):
        numerator, denominator = [], []
        for factor in value.factors:
            if (
                isinstance(factor, s.Power)
                and isinstance(factor.exponent, s.ExactNumber)
                and factor.exponent.numerator < 0
            ):
                positive = s.Power(
                    factor.base,
                    s.ExactNumber(-factor.exponent.numerator, factor.exponent.denominator),
                )
                denominator.append(expression_latex(positive, 2))
            else:
                numerator.append(expression_latex(factor, 2))
        top = r" \cdot ".join(numerator) or "1"
        if denominator:
            bottom = r" \cdot ".join(denominator)
            rendered = rf"\frac{{{top}}}{{{bottom}}}"
        else:
            rendered = top
        return rf"\left({rendered}\right)" if parent_precedence > 2 and len(value.factors) > 1 else rendered
    if isinstance(value, s.Power):
        base = expression_latex(value.base, 3)
        exponent = expression_latex(value.exponent)
        return rf"{{{base}}}^{{{exponent}}}"
    if isinstance(value, s.SymbolicFunction):
        arguments = tuple(expression_latex(item) for item in value.arguments)
        argument = ", ".join(arguments)
        if value.name == "sqrt":
            return rf"\sqrt{{{argument}}}"
        if value.name == "abs":
            return rf"\left|{argument}\right|"
        if value.name == "log" and len(arguments) == 2:
            return rf"\log_{{{arguments[0]}}}\left({arguments[1]}\right)"
        name = "log" if value.name == "ln" else {
            "asin": "arcsin", "acos": "arccos", "atan": "arctan",
        }.get(value.name, value.name)
        return rf"\{name}\left({argument}\right)"
    if isinstance(value, s.RootOf):
        coefficients = ", ".join(expression_latex(item) for item in value.coefficients)
        return rf"\operatorname{{RootOf}}\left(({coefficients}), {value.index}\right)"
    if isinstance(value, numbers.Complex) and not isinstance(value, numbers.Real):
        real, imaginary = float(value.real), float(value.imag)
        real_text = "" if real == 0 else f"{real:g}"
        magnitude = abs(imaginary)
        imaginary_text = "i" if magnitude == 1 else f"{magnitude:g}i"
        if not real_text:
            return ("-" if imaginary < 0 else "") + imaginary_text
        return real_text + (" - " if imaginary < 0 else " + ") + imaginary_text
    if isinstance(value, numbers.Real):
        return str(value)
    raise TypeError(f"Cannot render {type(value).__name__} as symbolic LaTeX")


def condition_latex(condition):
    if isinstance(condition, s.TruthCondition):
        return r"\mathrm{True}" if condition.value else r"\mathrm{False}"
    if isinstance(condition, s.RelationCondition):
        operator = {"<=": r"\le", ">=": r"\ge", "!=": r"\ne"}.get(
            condition.relation, condition.relation,
        )
        return (
            f"{expression_latex(condition.left)} {operator} "
            f"{expression_latex(condition.right)}"
        )
    if isinstance(condition, s.DefinedCondition):
        field = "R" if condition.domain == "real" else "C"
        return (
            rf"{expression_latex(condition.expression)}\ "
            rf"\text{{is defined over }}\mathbb{{{field}}}"
        )
    if isinstance(condition, s.BetweenCondition):
        lower = r"\le" if condition.lower_closed else "<"
        upper = r"\le" if condition.upper_closed else "<"
        return (
            f"{expression_latex(condition.lower)} {lower} "
            f"{expression_latex(condition.expression)} {upper} "
            f"{expression_latex(condition.upper)}"
        )
    if isinstance(condition, s.CompoundCondition):
        if condition.operator == "not":
            return rf"\neg\left({condition_latex(condition.conditions[0])}\right)"
        joiner = r" \land " if condition.operator == "and" else r" \lor "
        return joiner.join(condition_latex(item) for item in condition.conditions)
    return rf"\text{{{_escape_latex_text(str(condition))}}}"


def solution_set_latex(value):
    if isinstance(value, s.EmptySolutionSet):
        return r"\varnothing"
    if isinstance(value, s.UniversalSolutionSet):
        return r"\mathbb{R}" if value.domain == "real" else r"\mathbb{C}"
    if isinstance(value, s.FiniteSolutionSet):
        return r"\left\{" + ", ".join(expression_latex(item) for item in value.values) + r"\right\}"
    if isinstance(value, s.IntervalSolutionSet):
        left = "[" if value.lower_closed and value.lower is not None else "("
        right = "]" if value.upper_closed and value.upper is not None else ")"
        lower = r"-\infty" if value.lower is None else expression_latex(value.lower)
        upper = r"\infty" if value.upper is None else expression_latex(value.upper)
        return rf"{left}{lower}, {upper}{right}"
    if isinstance(value, s.ParametricSolutionSet):
        return (
            rf"{_escape_latex_text(value.variable)} = "
            rf"{expression_latex(value.expression)},\quad "
            rf"{_escape_latex_text(value.parameter)} \in \mathbb{{Z}}"
        )
    if isinstance(value, s.UnionSolutionSet):
        return r" \cup ".join(solution_set_latex(item) for item in value.sets)
    if isinstance(value, s.ConditionalSolutionSet):
        conditions = r" \land ".join(condition_latex(item) for item in value.assumptions.conditions)
        return rf"\left. {solution_set_latex(value.solution_set)}\ \right|_{{{conditions}}}"
    raise TypeError(f"Cannot render {type(value).__name__} as a solution set")


def value_latex(value):
    if value is None:
        return ""
    if isinstance(value, s.SymbolicExpression):
        return expression_latex(value)
    if isinstance(value, s.EquationState):
        return f"{expression_latex(value.left)} = {expression_latex(value.right)}"
    if isinstance(value, InequalityState):
        operator = {"<=": r"\le", ">=": r"\ge", "!=": r"\ne"}.get(
            value.operator, value.operator,
        )
        return f"{expression_latex(value.left)} {operator} {expression_latex(value.right)}"
    if isinstance(value, s.SolutionSet):
        return solution_set_latex(value)
    if isinstance(value, str) and " or " in value:
        rendered = []
        for branch in value.split(" or "):
            try:
                left, right = s._split_symbolic_equation(branch)
            except (TypeError, ValueError):
                break
            rendered.append(
                f"{expression_latex(left)} = {expression_latex(right)}"
            )
        if len(rendered) == len(value.split(" or ")):
            return r" \quad\text{or}\quad ".join(rendered)
    return rf"\text{{{_escape_latex_text(value)}}}"


def _render_text(explanation):
    lines = [f"Solve: {explanation.source}", ""]
    shown_conditions = set()
    for index, step in enumerate(explanation.steps, 1):
        lines.append(f"{index}. {step.title}")
        lines.append(f"   {step.explanation}")
        if step.before is not None and step.after is not None and step.before != step.after:
            lines.append(f"   {value_text(step.before)} -> {value_text(step.after)}")
        new_conditions = tuple(
            item for item in step.assumptions.conditions
            if item not in shown_conditions
        )
        if new_conditions:
            rendered_conditions = " and ".join(condition_text(item) for item in new_conditions)
            lines.append(f"   Conditions: {rendered_conditions}")
            shown_conditions.update(new_conditions)
        for check in step.checks:
            marker = "accepted" if check.accepted else "rejected"
            residual = (
                f"; residual={check.residual:.6g}"
                if explanation.detail == "detailed" and check.residual is not None
                else ""
            )
            candidate = expression_text(check.candidate)
            lines.append(
                f"   - Candidate {candidate}: {marker}{residual}. {check.reason}"
            )
    if explanation.truncated:
        lines.append(f"Trace truncated: showing {len(explanation.steps)} of {explanation.total_steps} steps.")
    if explanation.status == "unresolved":
        answer = f"{explanation.solution.variable}: unresolved"
    elif isinstance(explanation.answer, s.EmptySolutionSet):
        answer = "no solution"
    elif isinstance(explanation.answer, s.UniversalSolutionSet):
        domain = "real" if explanation.answer.domain == "real" else "complex"
        answer = f"{explanation.solution.variable} can be any {domain} number"
    elif isinstance(explanation.answer, s.ParametricSolutionSet) or (
        isinstance(explanation.answer, s.UnionSolutionSet)
        and all(isinstance(item, s.ParametricSolutionSet) for item in explanation.answer.sets)
    ):
        answer = solution_set_text(explanation.answer)
    else:
        answer = (
            f"{explanation.solution.variable} in "
            f"{solution_set_text(explanation.answer)}"
        )
    lines.extend(("", f"Answer: {answer}"))
    return "\n".join(lines)


def _render_markdown(explanation):
    lines = ["# Solution", "", f"**Problem:** `${explanation.source}`", ""]
    shown_conditions = set()
    for index, step in enumerate(explanation.steps, 1):
        lines.extend((f"{index}. **{step.title}**", "", f"   {step.explanation}"))
        if step.before is not None:
            lines.extend(("", f"   $${value_latex(step.before)}$$"))
        if step.after is not None and step.after != step.before:
            lines.extend(("", f"   $${value_latex(step.after)}$$"))
        new_conditions = tuple(
            item for item in step.assumptions.conditions
            if item not in shown_conditions
        )
        if new_conditions:
            rendered = r" \land ".join(condition_latex(item) for item in new_conditions)
            lines.extend(("", f"   Conditions: ${rendered}$"))
            shown_conditions.update(new_conditions)
        for check in step.checks:
            marker = "Accepted" if check.accepted else "Rejected"
            lines.extend(("", f"   - `${check.candidate}` — {marker}: {check.reason}"))
        lines.append("")
    if explanation.truncated:
        lines.extend((f"> Trace truncated: showing {len(explanation.steps)} of {explanation.total_steps} steps.", ""))
    if explanation.status == "unresolved":
        message = explanation.solution.message or "No complete solution was found."
        lines.extend(("## Answer", "", f"**Unresolved.** {message}"))
    else:
        lines.extend(("## Answer", "", f"$${solution_set_latex(explanation.answer)}$$"))
    return "\n".join(lines)


def _render_latex(explanation):
    lines = [
        r"\textbf{Problem:}\[", value_latex(explanation.problem), r"\]",
        r"\begin{enumerate}",
    ]
    shown_conditions = set()
    for step in explanation.steps:
        lines.append(rf"\item \textbf{{{_escape_latex_text(step.title)}}} {_escape_latex_text(step.explanation)}")
        if step.before is not None:
            lines.append(rf"\[{value_latex(step.before)}\]")
        if step.after is not None and step.after != step.before:
            lines.append(rf"\[\Longrightarrow\quad {value_latex(step.after)}\]")
        new_conditions = tuple(
            item for item in step.assumptions.conditions
            if item not in shown_conditions
        )
        if new_conditions:
            rendered = r" \land ".join(condition_latex(item) for item in new_conditions)
            lines.append(rf"\[\text{{Conditions: }} {rendered}\]")
            shown_conditions.update(new_conditions)
        if step.checks:
            lines.append(r"\begin{itemize}")
            for check in step.checks:
                marker = "accepted" if check.accepted else "rejected"
                rendered_check = _escape_latex_text(
                    marker + ". " + check.reason
                )
                lines.append(
                    rf"\item ${expression_latex(check.candidate)}$: {rendered_check}"
                )
            lines.append(r"\end{itemize}")
    if explanation.truncated:
        lines.append(
            rf"\item \emph{{Trace truncated: showing {len(explanation.steps)} "
            rf"of {explanation.total_steps} steps.}}"
        )
    lines.append(r"\end{enumerate}")
    if explanation.status == "unresolved":
        message = explanation.solution.message or "No complete solution was found."
        lines.append(
            rf"\textbf{{Answer:}} \emph{{Unresolved.}} "
            rf"{_escape_latex_text(message)}"
        )
    else:
        lines.extend((
            r"\textbf{Answer:}\[", solution_set_latex(explanation.answer), r"\]",
        ))
    return "\n".join(lines)


def render_explanation(explanation, format, **options):
    """Dispatch one validated explanation to a deterministic renderer."""
    if format == "json":
        schema_version = options.pop("schema_version", None)
        if options:
            names = ", ".join(sorted(options))
            raise TypeError(f"Unsupported {format} rendering option(s): {names}")
        return json.dumps(
            explanation.to_dict(schema_version=schema_version),
            indent=2, sort_keys=True, ensure_ascii=False,
        )
    if options:
        names = ", ".join(sorted(options))
        raise TypeError(f"Unsupported {format} rendering option(s): {names}")
    if format == "text":
        return _render_text(explanation)
    if format == "markdown":
        return _render_markdown(explanation)
    if format == "latex":
        return _render_latex(explanation)
    raise ValueError(f"Unsupported explanation format {format!r}")


__all__ = [
    "expression_text", "condition_text", "solution_set_text", "value_text",
    "expression_latex", "condition_latex", "solution_set_latex", "value_latex",
    "render_explanation",
]
