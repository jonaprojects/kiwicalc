from __future__ import annotations
from typing import Union, Tuple, List, Optional, Any, Callable, Iterable
from kiwicalc.core.interfaces import IPlottable, IScatterable
from kiwicalc.functions.function import Function, FunctionCollection


class FunctionChain(FunctionCollection):

    @staticmethod
    def _validate_stage_arities(stages: List[Function], start_index: int = 0) -> None:
        for offset, stage in enumerate(stages):
            stage_index = start_index + offset
            if stage_index > 0 and stage.num_of_variables != 1:
                raise ValueError(
                    f'Chained function at stage {stage_index} must accept exactly 1 variable, '
                    f'got {stage.num_of_variables}'
                )

    def __init__(self, *functions, gen_copies: bool = False):
        super(FunctionChain, self).__init__(*functions, gen_copies=gen_copies)
        self._validate_stage_arities(self._functions, start_index=0)

    def add_function(self, func: Union[Function, str]):
        coerced = self._coerce_function(func)
        self._validate_stage_arities([coerced], start_index=len(self._functions))
        self._functions.append(coerced)

    def extend(self, functions: Iterable[Union[Function, str]]):
        if isinstance(functions, (str, bytes)) or not isinstance(functions, Iterable):
            raise TypeError('extend() expects an iterable of functions, not a single string or non-iterable')
        validated = [self._coerce_function(function) for function in functions]
        self._validate_stage_arities(validated, start_index=len(self._functions))
        self._functions.extend(validated)

    def execute_all(self, *args):
        """Execute all of the functions consecutively"""
        if not len(self._functions):
            raise ValueError('Cannot execute an empty FunctionChain object!')
        final_x = self._functions[0](*args)
        for index in range(1, len(self._functions)):
            final_x = self._functions[index](final_x)
        return final_x

    def execute_reverse(self, *args):
        if not len(self._functions):
            raise ValueError('Cannot execute an empty FunctionChain object!')
        for index in range(len(self._functions) - 1):
            if self._functions[index].num_of_variables != 1:
                raise ValueError(
                    f'Cannot execute chain in reverse: stage {index} must accept exactly 1 variable, '
                    f'got {self._functions[index].num_of_variables}'
                )
        final_x = self._functions[-1](*args)
        for index in range(len(self._functions) - 2, -1, -1):
            final_x = self._functions[index](final_x)
        return final_x

    def execute_indices(self, indices, *args):
        if not len(indices):
            raise ValueError('Cannot execute an empty FunctionChain object!')
        final_x = self._functions[indices[0]](*args)
        for index in indices[1:]:
            if self._functions[index].num_of_variables != 1:
                raise ValueError(
                    f'Chained stage at index {index} must accept exactly 1 variable, '
                    f'got {self._functions[index].num_of_variables}'
                )
            final_x = self._functions[index](final_x)
        return final_x

    def __call__(self, *args):
        return self.execute_all(*args)

    def chain(self, func: 'Union[Function, FunctionCollection, FunctionChain, str]'):
        if isinstance(func, FunctionCollection):
            self.extend(func)
        else:
            self.add_function(func)
        return self

    def to_dict(self):
        return {
            'type': 'function_chain',
            'functions': [function.to_dict() for function in self._functions],
        }

    def plot(self, start: float=-10, stop: float=10, step: float=0.01, ymin: float=-10, ymax: float=10, title=None, show_axis=True, show=True, fig=None, ax=None, formatText=False, values=None):
        from kiwicalc.plotting.plots import plot_function, plot_function_3d
        if not self._functions:
            raise ValueError('Cannot plot an empty FunctionChain object')
        num_of_variables = self._functions[0].num_of_variables
        if num_of_variables == 0:
            raise ValueError('Cannot plot functions without any variables')
        elif num_of_variables == 1:
            return plot_function(self.execute_all, start=start, stop=stop, step=step, ymin=ymin, ymax=ymax, title=title, show_axis=show_axis, show=show, fig=fig, ax=ax, formatText=formatText, values=values)
        elif num_of_variables == 2:
            return plot_function_3d(self.execute_all, start=start, stop=stop, step=step, ax=ax, fig=fig, meshgrid=values, show=show)
        else:
            raise ValueError(f'Can only plot functions with one or two variables: found {num_of_variables}')

    def scatter(self, start: float=-10, stop: float=10, step: float=0.01, ymin: float=-10, ymax: float=10, title=None, show_axis=True, show=True, fig=None, ax=None, values=None):
        from kiwicalc.plotting.plots import scatter_function
        return scatter_function(func=self.execute_all, start=start, stop=stop, step=step, ymin=ymin, ymax=ymax, title=title, show_axis=show_axis, show=show, fig=fig, ax=ax, values=values)

    def __getitem__(self, item):
        selected = self._functions.__getitem__(item)
        if isinstance(item, slice):
            return FunctionChain(*selected)
        return selected
