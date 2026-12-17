from __future__ import annotations
import ast
import io
import itertools
import math
import random
import json
import keyword
import warnings
import inspect
import re
import tokenize
from enum import Enum
from typing import Union, Tuple, List, Optional, Any, Callable, Iterator, Iterable, Set
import numpy as np
import matplotlib.pyplot as plt

from kiwicalc.core.constants import TRIGONOMETRY_CONSTANTS, MATHEMATICAL_CONSTANTS
from kiwicalc.core.interfaces import IExpression, IPlottable, IScatterable
from kiwicalc.core.utils import (
    clean_from_spaces, extract_coefficient, format_coefficient,
    format_free_number, is_number, is_lambda, round_decimal, to_lambda,
    contains_from_list, decimal_range, apply_on, is_evaluatable, only_numbers_letters,
    format_matplot, format_matplot_function, format_matplot_polynomial,
    _infer_function_variables,
)
from kiwicalc.parsing.parse_expression import split_expression
from kiwicalc.expressions.poly import Poly
from kiwicalc.expressions.mono import Mono
from kiwicalc.expressions.trigonometry import TrigoExprs
from kiwicalc.expressions.log import Log
from kiwicalc.expressions.special import Exponent
from kiwicalc.geometry.points import Point, Point2D, Point3D
from kiwicalc.linalg.matrix import Matrix


_EXPLICIT_FUNCTION_PATTERN = re.compile(
    r'^\s*(?P<name>[A-Za-z_]\w*)\s*\((?P<parameters>[^()]*)\)\s*=(?!=)(?P<expression>.*)$',
    re.DOTALL,
)
_SPACING_SENSITIVE_KEYWORDS = re.compile(r'\b(?:if|else|and|or|not)\b')


def _parameter_names(parameter_text):
    if not parameter_text.strip():
        return []
    parameters = [parameter.strip() for parameter in parameter_text.split(',')]
    if any(not parameter for parameter in parameters):
        raise ValueError('Function parameters cannot be empty')
    return parameters


def _normalized_function_expression(expression):
    expression = expression.strip().replace('^', '**')
    if not expression:
        raise ValueError('A function expression cannot be empty')
    if _SPACING_SENSITIVE_KEYWORDS.search(expression):
        return ' '.join(expression.split())
    return clean_from_spaces(expression)


def _parse_function_string(source):
    source = source.strip()
    if not source:
        raise ValueError('A function string cannot be empty')
    expression_only = False
    if source.startswith('lambda'):
        declaration = source[len('lambda'):]
        if ':' not in declaration:
            raise ValueError("A lambda function string must contain ':'")
        parameter_text, expression = declaration.split(':', maxsplit=1)
        variables = _parameter_names(parameter_text)
        signature = f"f({','.join(variables)})"
    elif '=>' in source:
        if source.count('=>') != 1:
            raise ValueError("A function string may contain only one '=>' separator")
        parameter_text, expression = source.split('=>', maxsplit=1)
        variables = _parameter_names(parameter_text)
        signature = f"f({','.join(variables)})"
    else:
        explicit = _EXPLICIT_FUNCTION_PATTERN.fullmatch(source)
        if explicit is not None:
            name = explicit.group('name')
            if keyword.iskeyword(name) or name.startswith('__'):
                raise ValueError(f'Invalid function name: {name!r}')
            variables = _parameter_names(explicit.group('parameters'))
            signature = f"{name}({','.join(variables)})"
            expression = explicit.group('expression')
        else:
            expression = source
            variables = _infer_function_variables(expression)
            signature = f"f({','.join(variables)})"
            expression_only = True
    display_expression = (
        clean_from_spaces(expression) if expression_only else _normalized_function_expression(expression)
    )
    expression = _normalized_function_expression(expression)
    return signature, expression, variables, display_expression


def _ordered_expression_variables(expression):
    variables = expression.variables
    if isinstance(variables, (set, frozenset)):
        return sorted(variables)
    return list(variables)


def _is_native_symbolic_expression(value):
    from kiwicalc.equations.symbolic import SymbolicExpression
    return isinstance(value, SymbolicExpression)


def _callable_parameter_names(function):
    arity = getattr(function, 'nin', None)
    if isinstance(arity, int) and arity >= 0:
        return [f'x{index + 1}' for index in range(arity)]
    try:
        signature = inspect.signature(function)
    except (TypeError, ValueError) as error:
        raise TypeError('Callable inputs must expose a finite inspectable signature') from error
    positional = []
    for parameter in signature.parameters.values():
        if parameter.kind in (parameter.POSITIONAL_ONLY, parameter.POSITIONAL_OR_KEYWORD):
            positional.append(parameter.name)
        elif parameter.kind is parameter.VAR_POSITIONAL:
            raise TypeError('Variadic positional callables are not supported by Function')
        elif parameter.kind is parameter.KEYWORD_ONLY and parameter.default is parameter.empty:
            raise TypeError('Callables with required keyword-only parameters are not supported by Function')
    return positional


def _canonical_ast_signature(expression, variables):
    from kiwicalc.core.utils import formatted_expression
    formatted = formatted_expression(
        expression,
        variables,
        list(TRIGONOMETRY_CONSTANTS.keys()) + list(MATHEMATICAL_CONSTANTS.keys()),
        format_abs=True,
        format_factorial=True,
    )
    tree = ast.parse(formatted, mode='eval')
    rename_map = {name: f'_arg{index}' for index, name in enumerate(variables)}

    class _AlphaRenamer(ast.NodeTransformer):
        def visit_Name(self, node):
            if isinstance(node.ctx, ast.Load) and node.id in rename_map:
                return ast.copy_location(ast.Name(id=rename_map[node.id], ctx=ast.Load()), node)
            return node

    renamed = _AlphaRenamer().visit(tree)
    return ast.dump(renamed, include_attributes=False)


def _validate_range_spec(start, end, step):
    for name, value in (('start', start), ('end', end), ('step', step)):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError(f'{name} must be a real number, got {type(value).__name__}')
        if not math.isfinite(value):
            raise ValueError(f'{name} must be finite, got {value!r}')
    if step == 0:
        raise ValueError('Range step cannot be zero')
    if start < end and step < 0:
        raise ValueError('Range step must be positive when start < end')
    if start > end and step > 0:
        raise ValueError('Range step must be negative when start > end')


def _iter_range_values(start, end, step):
    _validate_range_spec(start, end, step)
    if step > 0:
        yield from decimal_range(start, end, step)
    else:
        current = start
        while current >= end:
            yield current
            current += step


def _validate_variable_names(variables):
    validated = []
    seen = set()
    for name in variables:
        if not isinstance(name, str):
            raise TypeError('Function variable names must be strings')
        if not name.isidentifier() or keyword.iskeyword(name) or name.startswith('__'):
            raise ValueError(f'Invalid variable name: {name!r}')
        if name in seen:
            raise ValueError(f'Duplicate variable name: {name!r}')
        seen.add(name)
        validated.append(name)
    return tuple(validated)


def _rename_expression_variables(expression, rename_map, target_variables):
    try:
        tokens = list(tokenize.generate_tokens(io.StringIO(expression).readline))
    except (IndentationError, tokenize.TokenError) as error:
        raise ValueError(f'Invalid mathematical expression: {error}') from error
    significant = [
        token for token in tokens
        if token.type not in {
            tokenize.ENCODING, tokenize.ENDMARKER, tokenize.INDENT,
            tokenize.DEDENT, tokenize.NEWLINE, tokenize.NL,
        }
    ]
    replacements = []
    target_set = set(target_variables)
    for index, token in enumerate(significant):
        if token.type != tokenize.NAME or keyword.iskeyword(token.string):
            continue
        previous = significant[index - 1].string if index else None
        following = significant[index + 1].string if index + 1 < len(significant) else None
        if previous == '.' or following == '.':
            continue
        if following == '(':
            if token.string in target_set:
                raise ValueError(
                    f'Variable name {token.string!r} conflicts with a function call in the expression'
                )
            continue
        if token.string in rename_map:
            start_line, start_col = token.start
            end_line, end_col = token.end
            if start_line != 1 or end_line != 1:
                raise ValueError('Multi-line expressions are not supported for variable renaming')
            replacements.append((start_col, end_col, rename_map[token.string]))
    if not replacements:
        return expression
    pieces = []
    cursor = 0
    for start_col, end_col, replacement in replacements:
        pieces.append(expression[cursor:start_col])
        pieces.append(replacement)
        cursor = end_col
    pieces.append(expression[cursor:])
    return ''.join(pieces)

class Function(IPlottable, IScatterable):
    arithmetic_operations = ('+', '-')

    class Classification(Enum):
        linear = (1,)
        quadratic = (2,)
        polynomial = (3,)
        trigonometric = (4,)
        logarithmic = (5,)
        exponent = (6,)
        constant = (7,)
        command = (8,)
        linear_several_parameters = (8,)
        non_linear_several_parameters = (9,)
        exponent_several_parameters = (10,)
        predicate = 11

    def __init__(self, func=None):
        """Create a validated callable function.

        ``func`` may be a formula string, another Function, a legacy or native
        KiwiCalc expression, or a fixed-arity Python callable. Formula strings
        support explicit signatures, ``a,b=>...``, ``lambda a,b:...``, and
        expression-only input whose whole identifier tokens become variables.
        """
        self.__analyzed = None
        self.__source_kind = None
        if isinstance(func, str):
            (self.__func_signature, self.__func_expression, variables,
             display_expression) = _parse_function_string(func)
            self.__variables = tuple(variables)
            self.__func = f'{self.__func_signature}={display_expression}'
            self.__num_of_variables, self.__classification = (len(self.__variables), None)
            self.__lambda_expression = self.__to_lambda()
            self.classify_function()
            self.__source_kind = 'string'
        elif isinstance(func, Function):
            self.__variables = tuple(func.__variables)
            self.__num_of_variables = func.__num_of_variables
            self.__lambda_expression = func.__lambda_expression
            self.__func_expression = func.__func_expression
            self.__func_signature = func.__func_signature
            self.__func = func.__func
            self.__classification = func.__classification
            self.__source_kind = func.__source_kind
        elif isinstance(func, IExpression) or _is_native_symbolic_expression(func):
            self.__variables = tuple(_ordered_expression_variables(func))
            self.__num_of_variables = len(self.__variables)
            expression_text = func.python_syntax()
            self.__func_expression = _normalized_function_expression(expression_text)
            variable_names = ','.join(self.__variables)
            self.__func_signature = f'f({variable_names})'
            self.__func = f'{self.__func_signature}={self.__func_expression}'
            self.__lambda_expression = self.__to_lambda()
            self.__classification = None
            self.classify_function()
            self.__source_kind = 'expression'
        elif callable(func) and not inspect.isclass(func):
            self.__variables = tuple(_callable_parameter_names(func))
            self.__num_of_variables = len(self.__variables)
            self.__lambda_expression = func
            callable_name = getattr(func, '__name__', type(func).__name__)
            self.__func_expression = callable_name
            self.__func_signature = f"f({','.join(self.__variables)})"
            self.__func = f'{self.__func_signature}=<{callable_name}>'
            self.__classification = None
            self.classify_function()
            self.__source_kind = 'callable'
        else:
            raise TypeError(
                f'Function.__init__(). Unexpected type {type(func)}, expected a string, '
                'KiwiCalc expression, Function, or fixed-arity callable'
            )

    @property
    def function_string(self):
        return self.__func

    @property
    def function_signature(self):
        return self.__func_signature

    @property
    def function_expression(self):
        return self.__func_expression

    @property
    def lambda_expression(self):
        return self.__lambda_expression

    @property
    def variables(self):
        return list(self.__variables)

    @property
    def num_of_variables(self):
        return self.__num_of_variables

    def determine_power_role(self):
        found = False
        for variable in self.__variables:
            if f'{variable}**' in self.__func:
                current_index = self.__func_expression.find(f'{variable}**') + len(variable) + 2
                if current_index > len(self.__func_expression):
                    raise ValueError("Invalid syntax: '**' is misplaced in the string. ")
                else:
                    finish_index = current_index + 1
                    while finish_index < len(self.__func_expression) and only_numbers_letters(self.__func_expression[finish_index].strip()):
                        finish_index += 1
                    power = self.__func_expression[current_index:finish_index]
                    found = True
                    break
        if not found:
            return False
        return 'polynomial' if is_number(power) and float(power) > 1 else 'exponent'

    def classify_function(self):
        if '==' in self.__func_expression:
            self.__classification = self.Classification.predicate
        elif contains_from_list(list(TRIGONOMETRY_CONSTANTS.keys()), self.__func_expression):
            self.__classification = self.Classification.trigonometric
        elif re.search(r'\b(?:ln|log|log2|log10)\(', self.__func_expression):
            self.__classification = self.Classification.logarithmic
        elif self.__num_of_variables == 1:
            if f'**{self.__variables[0]}' in self.__func_expression:
                self.__classification = self.Classification.exponent
            elif f'{self.__variables[0]}**2' in self.__func_expression:
                self.__classification = Function.Classification.quadratic
            elif f'{self.__variables[0]}**' in self.__func_expression:
                power_role = self.determine_power_role()
                if power_role == 'polynomial':
                    self.__classification = self.Classification.polynomial
                elif power_role == 'exponent':
                    self.__classification = self.Classification.exponent
                else:
                    self.__classification = self.Classification.linear
            elif is_evaluatable(self.__func_expression):
                self.__classification = Function.Classification.constant
            else:
                self.__classification = Function.Classification.linear
        elif self.__num_of_variables < 1:
            self.__classification = Function.Classification.command
        else:
            power_role = self.determine_power_role()
            if power_role == 'polynomial':
                self.__classification = self.Classification.non_linear_several_parameters
            elif power_role == 'exponent':
                self.__classification = self.Classification.exponent_several_parameters
            else:
                self.__classification = self.Classification.linear_several_parameters

    @property
    def classification(self):
        return self.__classification

    def compute_value(self, *parameters):
        """ getting the result of the function for the specified parameters"""
        if self.__lambda_expression is not None:
            try:
                if len(parameters) == 1:
                    if isinstance(parameters[0], Matrix):
                        matrix_copy = parameters[0].__copy__()
                        matrix_copy.apply_to_all(self.__lambda_expression)
                        return matrix_copy
                return self.__lambda_expression(*parameters)
            except ZeroDivisionError:
                return None
            except ValueError:
                return None
            except (OverflowError, MemoryError):
                warnings.warn(f"The operation on the parameters: '{parameters}' have exceeded python's limitations ( too big )")
                return None
        else:
            warnings.warn("Couldn't compute the expression entered! Check for typos and invalid syntax.Valid working examples: f(x) = x^2 + 8 , g(x,y) = sin(x) + 3sin(y)")
            return None

    def apply_on(self, collection):
        return apply_on(self.lambda_expression, collection)

    def range_gen(self, start: float, end: float, step: float=1) -> Iterator:
        """
        Yields tuples of (x,y) values of the function within the range and interval specified.
        For example, for f(x) = x^2, in the range 2 and 4, and the step of 1, the function will
        yield (2,4), and then (3,9).
        Currently Available only to functions with one variable!

        :param start: the start value
        :param end: the end value
        :param step: the difference between each value
        :return: yields a (value,result) tuple every time
        """
        if self.__num_of_variables > 1:
            warnings.warn('Cannot give the range of functions with more than one variable!')
            return
        if self.__num_of_variables == 0:
            raise ValueError('Cannot compute range for a function without variables')
        for val in _iter_range_values(start, end, step):
            yield (val, self.compute_value(val))

    def toIExpression(self):
        """
        Try to convert the function into an algebraic expression.
        :return: If successful, an algebraic expression will be returned. Otherwise - None
        """
        from kiwicalc.expressions.factory import create
        try:
            my_type = self.__classification
            poly_types = [
                self.Classification.linear,
                self.Classification.quadratic,
                self.Classification.polynomial,
                self.Classification.linear_several_parameters,
                self.Classification.non_linear_several_parameters,
            ]
            if my_type in poly_types:
                return Poly(self.__func_expression)
            elif my_type == self.Classification.trigonometric:
                return TrigoExprs(self.__func_expression)
            elif my_type == self.Classification.logarithmic:
                return Log(self.__func_expression)
            elif my_type in (self.Classification.exponent, self.Classification.exponent_several_parameters):
                base, power = self.__func_expression.split('**', maxsplit=1)
                return Exponent(Poly(base), Poly(power))
            else:
                raise ValueError
        except:
            raise ValueError("Cannot convert the function to an algebraic expression! Either the method is invalid, or it's not supported yet for this feature. Wait for next versions!")
            return None

    def __symbolic_expression(self):
        from kiwicalc.equations.symbolic import parse_symbolic
        return parse_symbolic(self.__func_expression)

    def __validate_partial_variables(self, variables: Union[str, Iterable[str]]) -> List[str]:
        if isinstance(variables, str):
            requested = [variables]
        elif isinstance(variables, Iterable):
            requested = list(variables)
        else:
            raise TypeError('variables must be a variable name or iterable of variable names')
        if not requested:
            raise ValueError('At least one variable is required for partial_derivative()')
        for variable in requested:
            if not isinstance(variable, str):
                raise TypeError('Partial derivative variable names must be strings')
            if variable not in self.__variables:
                raise ValueError(f'Unknown variable {variable!r} for function {self.__func_signature}')
        return requested

    def derivative(self) -> 'Function':
        """Compute the exact symbolic derivative of a 0- or 1-variable Function.

        Always returns a ``Function`` preserving the original signature and arity
        (for example, ``f(x)=3`` differentiates to ``f(x)=0`` and ``f(x)=2x+1``
        differentiates to ``f(x)=2``).
        """
        if self.__source_kind == 'callable':
            raise TypeError('Cannot symbolically differentiate a callable-backed Function')
        num_of_variables = self.__num_of_variables
        if num_of_variables == 0:
            return Function(f'{self.__func_signature}=0')
        if num_of_variables > 1:
            raise ValueError('Use the partial_derivative() method for functions with multiple variables')
        from kiwicalc.equations.symbolic import differentiate_symbolic
        from kiwicalc.parsing.errors import EquationParseError, UnsupportedExpressionError
        try:
            derived = differentiate_symbolic(self.__symbolic_expression(), self.__variables[0])
            return Function(f'{self.__func_signature}={derived.python_syntax()}')
        except (EquationParseError, UnsupportedExpressionError):
            pass
        my_expression = self.toIExpression()
        if my_expression is None or not hasattr(my_expression, 'derivative'):
            raise ValueError(f'Cannot compute symbolic derivative for {self.__func}')
        derived = my_expression.derivative()
        if derived is None:
            raise ValueError(f'Cannot compute symbolic derivative for {self.__func}')
        derived_text = derived.python_syntax() if isinstance(derived, IExpression) else str(derived)
        return Function(f'{self.__func_signature}={derived_text}')

    def partial_derivative(self, variables: Union[str, Iterable[str]]) -> 'Function':
        """Compute the exact symbolic partial derivative with respect to declared variables.

        Validates that every requested variable belongs to this function and returns
        a ``Function`` preserving the original signature and arity.
        """
        if self.__source_kind == 'callable':
            raise TypeError('Cannot symbolically differentiate a callable-backed Function')
        requested = self.__validate_partial_variables(variables)
        from kiwicalc.equations.symbolic import differentiate_symbolic
        from kiwicalc.parsing.errors import EquationParseError, UnsupportedExpressionError
        try:
            derived = self.__symbolic_expression()
            for variable in requested:
                derived = differentiate_symbolic(derived, variable)
            return Function(f'{self.__func_signature}={derived.python_syntax()}')
        except (EquationParseError, UnsupportedExpressionError):
            pass
        my_expression = self.toIExpression()
        if my_expression is None or not hasattr(my_expression, 'partial_derivative'):
            raise ValueError(f'Cannot compute symbolic partial derivative for {self.__func}')
        derived = my_expression.partial_derivative(requested)
        if derived is None:
            raise ValueError(f'Cannot compute symbolic partial derivative for {self.__func}')
        derived_text = derived.python_syntax() if isinstance(derived, IExpression) else str(derived)
        return Function(f'{self.__func_signature}={derived_text}')

    def integral(self) -> 'Function':
        """Compute an exact symbolic antiderivative (without + C) of a 1-variable Function.

        Returns a ``Function`` preserving the original signature and arity.
        """
        if self.__source_kind == 'callable':
            raise TypeError('Cannot symbolically integrate a callable-backed Function')
        num_of_variables = self.__num_of_variables
        if num_of_variables == 0:
            raise ValueError('Cannot integrate a function without variables')
        if num_of_variables > 1:
            raise ValueError('Integrals with multiple variables are not supported yet')
        from kiwicalc.equations.symbolic import integrate_symbolic
        from kiwicalc.parsing.errors import EquationParseError, UnsupportedExpressionError
        try:
            antiderivative = integrate_symbolic(self.__symbolic_expression(), self.__variables[0])
            return Function(f'{self.__func_signature}={antiderivative.python_syntax()}')
        except (EquationParseError, UnsupportedExpressionError):
            pass
        my_expression = self.toIExpression()
        if my_expression is None or not hasattr(my_expression, 'integral'):
            raise NotImplementedError(f'Cannot compute symbolic integral for {self.__func}')
        integrated = my_expression.integral()
        if integrated is None:
            raise NotImplementedError(f'Cannot compute symbolic integral for {self.__func}')
        integrated_text = integrated.python_syntax() if isinstance(integrated, IExpression) else str(integrated)
        return Function(f'{self.__func_signature}={integrated_text}')

    def to_dict(self):
        if self.__source_kind == 'callable':
            raise TypeError('Callable-backed Function objects cannot be serialized; use a string or KiwiCalc expression')
        return {'type': 'function', 'string': self.__func}

    def to_json(self):
        return json.dumps(self.to_dict())

    def export_json(self, path: str):
        with open(path, 'w') as json_file:
            json_file.write(self.to_json())

    @staticmethod
    def from_dict(func_dict: dict):
        return Function(func_dict['string'])

    @staticmethod
    def from_json(json_string: str):
        return Function.from_dict(json.loads(json_string))

    def trapz(self, a: float, b: float, N: int):
        from kiwicalc.numeric.calculus import trapz
        return trapz(self.__lambda_expression, a, b, N)

    def simpson(self, a: float, b: float, N: int):
        from kiwicalc.numeric.calculus import simpson
        return simpson(self.__lambda_expression, a, b, N)

    def reinman(self, a: float, b: float, N: int):
        from kiwicalc.numeric.calculus import reinman
        return reinman(self.__lambda_expression, a, b, N)

    def range(self, start: float, end: float, step: float, round_results: bool=False):
        """
        Fetches all valid (x, f(x)) values of a 1-variable function in the specified range.

        Undefined evaluations (``None``) are omitted while keeping input and output lists
        strictly aligned. Boolean predicate outputs are normalized to ``float``.
        """
        if self.__num_of_variables != 1:
            raise ValueError(f'range() requires a 1-variable function, got {self.__num_of_variables} variables')
        values = []
        results = []
        for raw_x in _iter_range_values(start, end, step):
            x_val = round_decimal(raw_x) if round_results else raw_x
            result = self.compute_value(x_val)
            if result is None:
                continue
            if isinstance(result, bool):
                result = float(result)
            elif round_results and isinstance(result, (int, float)):
                result = round_decimal(result)
            values.append(x_val)
            results.append(result)
        return (values, results)

    def range_3d(self, x_start: float, x_end: float, x_step: float, y_start: float, y_end: float, y_step: float, round_results: bool=False):
        """Fetches all valid (x, y, f(x, y)) points of a 2-variable function over a 2D grid."""
        if self.__num_of_variables != 2:
            raise ValueError(f'range_3d() requires a 2-variable function, got {self.__num_of_variables} variables')
        _validate_range_spec(x_start, x_end, x_step)
        _validate_range_spec(y_start, y_end, y_step)
        x_grid = list(_iter_range_values(x_start, x_end, x_step))
        y_grid = list(_iter_range_values(y_start, y_end, y_step))
        x_values, y_values, z_values = ([], [], [])
        for x in x_grid:
            for y in y_grid:
                z = self.compute_value(x, y)
                if z is None:
                    continue
                if isinstance(z, bool):
                    z = float(z)
                if round_results:
                    x_values.append(round_decimal(x))
                    y_values.append(round_decimal(y))
                    z_values.append(round_decimal(z) if isinstance(z, (int, float)) else z)
                else:
                    x_values.append(x)
                    y_values.append(y)
                    z_values.append(z)
        return (x_values, y_values, z_values)

    def random(self, a: int=1, b: int=10, custom_values=None, as_point=False, as_tuple=False):
        """ returns a random value from the function"""
        if self.num_of_variables == 1:
            random_number = random.randint(a, b) if custom_values is None else custom_values
            if not as_point:
                if as_tuple:
                    return (random_number, self.compute_value(random_number))
                return self.compute_value(random_number)
            return Point2D(random_number, self.compute_value(random_number))
        else:
            values = [random.randint(a, b) for _ in range(self.num_of_variables)] if custom_values is None else list(custom_values)
            if not as_point:
                if as_tuple:
                    return (values, self.compute_value(*values))
                return self.compute_value(*values)
            values.append(self.compute_value(*values))
            if len(values) == 3:
                return Point3D(values[0], values[1], values[2])
            return Point(values)

    def plot(self, start: float=-10, stop: float=10, step: float=0.05, ymin: float=-10, ymax: float=10, text: str=None, others: 'Optional[Iterable[Function]]'=None, fig=None, ax=None, show_axis=True, show=True, formatText=True, values=None):
        """ plots the graph of the function using matplotlib.
        currently operational only for 1 or 2 parameter functions """
        from kiwicalc.plotting.plots import plot_functions, plot_function, plot_function_3d
        if self.__num_of_variables == 1:
            if others is None:
                return plot_function(func=self.lambda_expression, start=start, stop=stop, step=step, ymin=ymin, ymax=ymax, title=text, show_axis=show_axis, show=show, fig=fig, ax=ax, formatText=formatText, values=values)
            else:
                funcs = [func for func in others]
                funcs.append(self)
                return plot_functions(funcs, start=start, stop=stop, step=step, ymin=ymin, ymax=ymax, show_axis=show_axis, title=text, show=show, fig=fig, ax=ax)
        elif self.__num_of_variables == 2:
            return plot_function_3d(given_function=self.lambda_expression, start=start, stop=stop, step=step, fig=fig, ax=ax, show=show)

    def scatter(self, start: float=-3, stop: float=3, step: float=0.3, show_axis=True, show=True, fig=None, ax=None):
        num_of_variables = len(self.__variables)
        if num_of_variables == 1:
            return self.scatter2d(start=start, stop=stop, step=step, show_axis=show_axis, show=show, fig=fig, ax=ax)
        elif num_of_variables == 2:
            return self.scatter3d(start=start, stop=stop, step=step, show=show, fig=fig, ax=ax)
        else:
            raise ValueError(f'Cannot scatter a function with {num_of_variables} variables')

    def scatter3d(self, start: float=-3, stop: float=3, step: float=0.3, xlabel: str='X Values', ylabel: str='Y Values', zlabel: str='Z Values', show=True, fig=None, ax=None, write_labels=True, meshgrid=None, title=''):
        from kiwicalc.plotting.plots import scatter_function_3d
        return scatter_function_3d(func=self.__lambda_expression, start=start, stop=stop, step=step, xlabel=xlabel, ylabel=ylabel, zlabel=zlabel, show=show, fig=fig, ax=ax, write_labels=write_labels, meshgrid=meshgrid, title=title)

    def scatter2d(self, start: float=-15, stop: float=15, step: float=0.3, ymin=-15, ymax=15, show_axis=True, show=True, basic=True, fig=None, ax=None):
        from kiwicalc.plotting.plots import scatter_function
        if basic:
            return scatter_function(self.__lambda_expression, start=start, stop=stop, step=step, ymin=ymin, ymax=ymax, show_axis=show_axis, show=show, fig=fig, ax=ax)
        values, results = self.range(start, stop, step, round_results=True)
        fig, ax = plt.subplots(figsize=(10, 8))
        ax.axis('equal')
        ax.grid(which='both')
        ax.grid(which='minor', alpha=0.2)
        ax.grid(which='major', alpha=0.5)
        if show_axis:
            ax.spines['bottom'].set_position('zero')
            ax.spines['left'].set_position('zero')
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
        plt.title(f'${format_matplot(self.__func)}$', fontsize=14)
        norm = plt.Normalize(-10, 10)
        cmap = plt.cm.RdYlGn
        colors = [-5 for _ in range(len(results))]
        sc = plt.scatter(x=values, y=results, c=colors, s=90, cmap=cmap, norm=norm)
        annotation = ax.annotate('', xy=(0, 0), xytext=(15, 15), textcoords='offset points', bbox=dict(boxstyle='round', fc='w'), arrowprops=dict(arrowstyle='->'))
        annotation.set_visible(False)

        def hover(event):
            vis = annotation.get_visible()
            if event.inaxes == ax:
                cont, ind = sc.contains(event)
                if cont:
                    pos = sc.get_offsets()[ind['ind'][0]]
                    annotation.xy = pos
                    text = f'{(pos[0], pos[1])}'
                    annotation.set_text(text)
                    annotation.get_bbox_patch().set_facecolor(cmap(norm(colors[ind['ind'][0]])))
                    annotation.get_bbox_patch().set_alpha(0.4)
                    annotation.set_visible(True)
                    fig.canvas.draw_idle()
                elif vis:
                    annotation.set_visible(False)
                    fig.canvas.draw_idle()
        fig.canvas.mpl_connect('motion_notify_event', hover)
        plt.ylim(ymin, ymax)
        plt.ylim(ymin, ymax)
        if show:
            plt.show()

    @staticmethod
    def plot_all(*functions, show_axis=True, start=-10, end=10, step=0.01, ymin=-20, ymax=20):
        fig, ax = plt.subplots(figsize=(10, 8))
        ax.axis('equal')
        ax.grid(which='both')
        ax.grid(which='minor', alpha=0.2)
        ax.grid(which='major', alpha=0.5)
        if show_axis:
            ax.spines['bottom'].set_position('zero')
            ax.spines['left'].set_position('zero')
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
        for func_object in functions:
            if isinstance(func_object, str) or is_lambda(func_object):
                func_object = Function(func_object)
            if isinstance(func_object, Function):
                pairs = list(func_object.range_gen(start, end, step))
                values = [value for value, _ in pairs]
                results = [result for _, result in pairs]
                plt.plot(values, results)
            else:
                raise TypeError(f'Invalid type for a function: type {type(func_object)} ')
        plt.ylim(ymin, ymax)
        plt.show()

    def search_roots_in_range(self, val_range: tuple, step=0.01, epsilon=0.01, verbose=True):
        """
        Iterates on the function in a certain range, to find the estimated roots in the range.
        This is not a rather efficient method compared to other root-finding algorithms, however, it should work in
        almost all cases and types of functions, depending on the step of each iteration and the epsilon.

        :param val_range: A tuple with the range which the roots will be searched in. For example, (-50,50)
        :param step: The interval between each X value in the iteration.
        :param epsilon: If y of a point is smaller than epsilon, the corresponding x will be considered a root.
        :return:Returns a list with all of the different roots which were found ( these roots were also rounded ).
        """
        if verbose:
            warnings.warn('The use of this method for finding roots is not recommended!')
        if len(val_range) != 2:
            raise IndexError('The range of values must be an iterable containing 2 items: the minimum value, and the maximum.\nFor example, (0,10) ')
        matching_values = [(value, result) for value, result in self.range_gen(val_range[0], val_range[1], step) if value is not None and result is not None and (abs(result) < epsilon)]
        return [(round_decimal(value), round_decimal(result)) for value, result in matching_values]

    def newton(self, initial_value: float):
        """
        Finds a single root of the function with the Newton-Raphson method.

        :param initial_value: An arbitrary number, preferably close the root.
        :return: The closest root of the function to the given initial value.

        """
        from kiwicalc.numeric.roots import newton_raphson

        if self.__lambda_expression is not None:
            return newton_raphson(self.__lambda_expression, self.derivative().__lambda_expression, initial_value)
        return newton_raphson(self, self.derivative(), initial_value)

    def finite_integral(self, a, b, N: int, method: str='trapz'):
        if not isinstance(method, str):
            raise TypeError(f"Invalid type for param 'method' in method finite_integral() of class Function.Expected type 'str'.")
        method = method.lower()
        if method == 'trapz':
            return self.trapz(a, b, N)
        elif method == 'simpson':
            return self.simpson(a, b, N)
        elif method == 'reinman':
            return self.reinman(a, b, N)
        else:
            raise ValueError(f"Invalid method '{method}'. The available methods are 'trapz' and 'simpson'. ")

    def coefficients(self):
        if self.__classification in (self.Classification.polynomial, self.Classification.quadratic, self.Classification.linear, self.Classification.constant):
            return Poly(self.__func_expression).coefficients()
        else:
            raise ValueError(f"Function's classification ({self.__classification}) doesn't support this feature.")

    def roots(self, epsilon=1e-06, nmax=100000):
        from kiwicalc.numeric.roots import newton_raphson, aberth_method
        return aberth_method(self.__to_lambda(), self.derivative().__to_lambda(), self.coefficients(), epsilon, nmax)

    def max_and_min(self):
        """
        tries to find the max and min points
        """
        from kiwicalc.equations.single import solve_polynomial

        if self.__classification not in (self.Classification.quadratic, self.Classification.polynomial, self.Classification.linear):
            raise NotImplementedError
        first_derivative = self.derivative()
        if (
            not isinstance(first_derivative, Function)
            or first_derivative.num_of_variables == 0
            or first_derivative.classification is self.Classification.constant
        ):
            return ([], [])
        second_derivative = first_derivative.derivative()
        derivative_roots = solve_polynomial(first_derivative.coefficients()) or []
        derivative_roots = (complex(root) for root in derivative_roots if abs(complex(root).imag) < 1e-06)
        max_points, min_points = ([], [])
        for derivative_root in list(derivative_roots):
            value = derivative_root.real
            if isinstance(second_derivative, Function):
                val = second_derivative(value) if second_derivative.num_of_variables else second_derivative()
            else:
                val = second_derivative
            result = round_decimal(self.lambda_expression(value))
            if complex(val).real > 0:
                min_points.append((value, result))
            elif complex(val).real < 0:
                max_points.append((value, result))
        return (max_points, min_points)

    def incline_and_decline(self):
        raise NotImplementedError('incline_and_decline() is not implemented yet')

    def chain(self, other_func: 'Optional[Function,str]'):
        from kiwicalc.functions.chain import FunctionChain
        if isinstance(other_func, Function):
            return FunctionChain(self, other_func)
        else:
            try:
                parsed_function = Function(other_func)
                if parsed_function.lambda_expression is None:
                    raise ValueError(f'Invalid value {other_func} when creating a FunctionChain object')
                return FunctionChain(self, parsed_function)
            except ValueError:
                raise ValueError(f'Invalid value {other_func} when creating a FunctionChain object')
            except TypeError:
                raise TypeError(f'Invalid type {type(other_func)} when creating a FunctionChain object')

    def y_intersection(self):
        """
        Finds the intersection of the function with the y axis

        :return: Returns the y value when x = 0, or None, if function is not defined in x=0, or an error has occurred.
        """
        try:
            return self.compute_value(0)
        except:
            return None

    def __call__(self, *parameters):
        return self.compute_value(*parameters)

    def __str__(self):
        return self.__func

    def __repr__(self):
        return f'Function("{self.__func}")'

    def __getitem__(self, item):
        """
        :param item: a slice object which represents indices range or an int that represent index
        :return: returns the variable name in the index, or the variable names in the indices in case of slicing
        """
        if isinstance(item, slice):
            return list(self.__variables[item])
        elif isinstance(item, int):
            return self.__variables[item]

    def __rebuild_with_variables(self, new_variables, rename_map=None):
        validated_variables = _validate_variable_names(new_variables)
        func_name = self.__func_signature.split('(', 1)[0]
        new_signature = f"{func_name}({','.join(validated_variables)})"
        if self.__source_kind == 'callable':
            if len(validated_variables) != len(self.__variables):
                raise TypeError('Cannot change the number of variables of a callable-backed Function')
            self.__variables = validated_variables
            self.__num_of_variables = len(validated_variables)
            self.__func_signature = new_signature
            self.__func = f'{new_signature}=<{self.__func_expression}>'
            self.__analyzed = None
            self.classify_function()
            return
        new_expression = _rename_expression_variables(
            self.__func_expression,
            rename_map or {},
            validated_variables,
        )
        new_lambda = to_lambda(
            new_expression,
            validated_variables,
            list(TRIGONOMETRY_CONSTANTS.keys()) + list(MATHEMATICAL_CONSTANTS.keys()),
            format_abs=True,
            format_factorial=True,
        )
        self.__variables = validated_variables
        self.__num_of_variables = len(validated_variables)
        self.__func_expression = new_expression
        self.__func_signature = new_signature
        self.__func = f'{new_signature}={new_expression}'
        self.__lambda_expression = new_lambda
        self.__analyzed = None
        self.classify_function()

    def __setitem__(self, key, value):
        warnings.warn(
            'Mutating Function variables via item assignment is deprecated; construct a new Function instead.',
            DeprecationWarning,
            stacklevel=2,
        )
        updated = list(self.__variables)
        if isinstance(key, slice):
            if isinstance(value, (str, bytes)) or not isinstance(value, Iterable):
                raise TypeError('Slice assignment requires an iterable of variable names')
            new_slice = list(value)
            old_slice = updated[key]
            if len(new_slice) != len(old_slice):
                raise ValueError('Cannot change the number of variables via slice assignment')
            updated[key] = new_slice
            rename_map = dict(zip(old_slice, new_slice))
        elif isinstance(key, int):
            old_name = updated[key]
            updated[key] = value
            rename_map = {old_name: value}
        else:
            raise TypeError(f'Function indices must be integers or slices, not {type(key).__name__}')
        self.__rebuild_with_variables(updated, rename_map=rename_map)

    def __delitem__(self, key):
        warnings.warn(
            'Deleting Function variables via item deletion is deprecated; construct a new Function instead.',
            DeprecationWarning,
            stacklevel=2,
        )
        updated = list(self.__variables)
        if isinstance(key, (int, slice)):
            del updated[key]
        else:
            raise TypeError(f'Function indices must be integers or slices, not {type(key).__name__}')
        self.__rebuild_with_variables(updated)

    def __structural_key(self):
        if self.__source_kind == 'callable':
            return ('callable', self.__variables, self.__lambda_expression)
        from kiwicalc.equations.symbolic import Symbol
        from kiwicalc.parsing.errors import EquationParseError, UnsupportedExpressionError
        try:
            symbolic = self.__symbolic_expression()
            substitution = {
                name: Symbol(f'_arg{index}')
                for index, name in enumerate(self.__variables)
            }
            canonical = symbolic.substitute(substitution) if substitution else symbolic
            return ('symbolic', self.__num_of_variables, canonical)
        except (EquationParseError, UnsupportedExpressionError, ValueError):
            return ('ast', self.__num_of_variables, _canonical_ast_signature(self.__func_expression, self.__variables))

    def is_numerically_equivalent(
        self,
        other,
        *,
        points=None,
        start: float = -5.0,
        stop: float = 5.0,
        samples: int = 21,
        rtol: float = 1e-6,
        atol: float = 1e-8,
    ) -> bool:
        """Deterministically test approximate numerical equivalence on sample points."""
        if not isinstance(other, Function):
            other = Function(other)
        if self.__num_of_variables != other.__num_of_variables:
            return False
        if points is not None:
            sample_points = [
                tuple(point) if isinstance(point, (tuple, list)) else (point,)
                for point in points
            ]
        elif self.__num_of_variables == 0:
            sample_points = [()]
        else:
            if samples < 1:
                raise ValueError('samples must be at least 1')
            axis_samples = samples if self.__num_of_variables == 1 else max(2, min(samples, 5))
            grid = np.linspace(start, stop, axis_samples).tolist()
            sample_points = list(itertools.product(grid, repeat=self.__num_of_variables))
        defined_count = 0
        for point in sample_points:
            left = self.compute_value(*point)
            right = other.compute_value(*point)
            if left is None and right is None:
                continue
            if left is None or right is None:
                return False
            defined_count += 1
            if isinstance(left, bool) or isinstance(right, bool):
                if bool(left) != bool(right):
                    return False
            elif isinstance(left, complex) or isinstance(right, complex):
                if not (
                    math.isclose(complex(left).real, complex(right).real, rel_tol=rtol, abs_tol=atol)
                    and math.isclose(complex(left).imag, complex(right).imag, rel_tol=rtol, abs_tol=atol)
                ):
                    return False
            elif not math.isclose(float(left), float(right), rel_tol=rtol, abs_tol=atol):
                return False
        return defined_count > 0

    def __eq__(self, other):
        """Deterministic structural equality between Function objects (or formula strings)."""
        if isinstance(other, str):
            try:
                other = Function(other)
            except (TypeError, ValueError):
                return False
        if not isinstance(other, Function):
            return NotImplemented
        if self.__num_of_variables != other.__num_of_variables:
            return False
        return self.__structural_key() == other.__structural_key()

    def __ne__(self, other):
        result = self.__eq__(other)
        if result is NotImplemented:
            return NotImplemented
        return not result

    def __to_lambda(self):
        """Returns a lambda expression from the function. You should use the lambda_expression property."""
        return to_lambda(self.__func_expression, self.__variables, list(TRIGONOMETRY_CONSTANTS.keys()) + list(MATHEMATICAL_CONSTANTS.keys()), format_abs=True, format_factorial=True)

    def search_intersections(self, other_func, values_range=(-100, 100), step=0.01, precision=0.01):
        """
        Returns the intersections between the current function to another function
        Currently works only in functions with only one parameter ... """
        if isinstance(other_func, str):
            other_func = Function(other_func)
        elif inspect.isfunction(other_func):
            if is_lambda(other_func):
                other_func = Function(other_func)
            else:
                raise TypeError('Cannot perform intersection! only lambda functions are supported so far in this version.')
        if isinstance(other_func, Function):
            intersections = []
            for i in np.arange(values_range[0], values_range[1], step):
                first_result = self.compute_value(i)
                if first_result is None:
                    continue
                first_result = round_decimal(first_result)
                second_result = other_func.compute_value(i)
                if second_result is None:
                    continue
                second_result = round_decimal(second_result)
                if abs(first_result - second_result) <= precision:
                    found = False
                    for x, y in intersections:
                        x_difference = abs(round_decimal(x - i))
                        if x_difference <= precision:
                            found = True
                            break
                    if not found:
                        intersections.append((round_decimal(i), round_decimal((first_result + second_result) / 2)))
            return intersections
        else:
            raise TypeError(f'Invalid type {type(other_func)} for a function. Use types Function ( recommended) or strinstead')

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        del self

    def __copy__(self):
        return Function(func=self)

class FunctionCollection(IPlottable, IScatterable):

    @staticmethod
    def _coerce_function(func, *, gen_copies: bool = False) -> Function:
        if isinstance(func, Function):
            return func.__copy__() if gen_copies else func
        if (
            isinstance(func, (str, IExpression))
            or _is_native_symbolic_expression(func)
            or (callable(func) and not inspect.isclass(func) and not isinstance(func, FunctionCollection))
        ):
            return Function(func)
        raise TypeError(
            f"Invalid type {type(func)}. Allowed types are Function, str, KiwiCalc expression, or fixed-arity callable"
        )

    def __init__(self, *functions, gen_copies=False):
        validated = []
        for func in functions:
            if isinstance(func, FunctionCollection):
                for member in func:
                    validated.append(self._coerce_function(member, gen_copies=gen_copies))
            else:
                validated.append(self._coerce_function(func, gen_copies=gen_copies))
        self._functions = validated

    @property
    def functions(self):
        return list(self._functions)

    @property
    def num_of_functions(self):
        return len(self._functions)

    @property
    def variables(self):
        variables_set = set()
        for func in self._functions:
            variables_set.update(func.variables)
        return variables_set

    @property
    def num_of_variables(self):
        if not self._functions:
            return 0
        return len(self.variables)

    def clear(self):
        self._functions = []

    def is_empty(self):
        return not self._functions

    def add_function(self, func: Union[Function, str]):
        self._functions.append(self._coerce_function(func))

    def extend(self, functions: Iterable[Union[Function, str]]):
        if isinstance(functions, (str, bytes)) or not isinstance(functions, Iterable):
            raise TypeError('extend() expects an iterable of functions, not a single string or non-iterable')
        validated = [self._coerce_function(function) for function in functions]
        self._functions.extend(validated)

    def values(self, *args, **kwargs):
        return [function(*args, **kwargs) for function in self._functions]

    def random_function(self):
        return random.choice(self._functions)

    def random_value(self, a: Union[int, float], b: Union[int, float], mode='int'):
        my_random_function = self.random_function()
        if a > b:
            a, b = (b, a)
        num_of_variables = my_random_function.num_of_variables
        if mode == 'float':
            parameters = [random.uniform(a, b) for _ in range(num_of_variables)]
        elif mode == 'int':
            parameters = [random.randint(a, b) for _ in range(num_of_variables)]
        else:
            raise ValueError(f"invalid mode {mode}: expected 'int' or 'float'")
        return my_random_function(*parameters)

    def derivatives(self):
        if any((func.num_of_variables != 1 for func in self._functions)):
            raise ValueError('All functions must have exactly 1 parameter (For this version)')
        return [func.derivative() for func in self._functions]

    def filter(self, predicate: Callable[[Function], bool]):
        return filter(predicate, self._functions)

    def __len__(self):
        return len(self._functions)

    def __iter__(self) -> Iterator[Function]:
        return iter(tuple(self._functions))

    def __getitem__(self, item):
        selected = self._functions.__getitem__(item)
        if isinstance(item, slice):
            return FunctionCollection(*selected)
        return selected

    def __str__(self):
        return '\n'.join((f'{index + 1}. {function.__str__()}' for index, function in enumerate(self._functions)))

    def to_dict(self):
        return {
            'type': 'function_collection',
            'functions': [function.to_dict() for function in self._functions],
        }

    def to_json(self):
        return json.dumps(self.to_dict())

    @classmethod
    def from_dict(cls, data: dict):
        if not isinstance(data, dict) or 'functions' not in data:
            raise ValueError("Serialized FunctionCollection must be a dict with a 'functions' key")
        return cls(*(Function.from_dict(item) for item in data['functions']))

    @classmethod
    def from_json(cls, json_string: str):
        return cls.from_dict(json.loads(json_string))

    def plot(self, start: float=-10, stop: float=10, step: float=0.01, ymin: float=-10, ymax: float=10, text=None, show_axis=True, show=True, fig=None, ax=None):
        from kiwicalc.plotting.plots import plot_functions
        return plot_functions(self._functions, start, stop, step, ymin, ymax, text, show_axis=show_axis, show=show, fig=fig, ax=ax)

    def scatter(self, start: float=-10, stop: float=10, step: float=0.01, ymin: float=-10, ymax: float=10, text=None, show_axis=True, show=True, fig=None, ax=None):
        from kiwicalc.plotting.plots import scatter_functions
        return scatter_functions(self._functions, start, stop, step, ymin, ymax, text, show_axis=show_axis, show=show, fig=fig, ax=ax)
