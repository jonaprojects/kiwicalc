"""Demonstrate KiwiCalc's stabilized Function construction paths."""

import math

import kiwicalc as kw


# Phase 1: malformed or undeclared input is rejected during construction.
try:
    kw.Function("f(x)=x+y")
except ValueError as error:
    print("malformed function rejected:", error)

# Phase 2: expression-only input infers whole, ordered identifier names.
trajectory = kw.Function("height+2width")
print("inferred signature:", trajectory.function_signature)
print("trajectory(3, 4):", trajectory(3, 4))

# Phase 3: regular callables and both expression architectures are supported.
def damped_wave(time, decay):
    return math.exp(-decay * time) * math.cos(time)


callable_function = kw.Function(damped_wave)
legacy_function = kw.Function((kw.Sin(kw.Var("x")) + kw.Cos(kw.Var("x"))) / 2)
symbolic_function = kw.Function(kw.parse_symbolic("sin(theta)+theta^2"))

print("callable parameters:", callable_function.variables)
print("damped_wave(1, 0.2):", callable_function(1, 0.2))
print("legacy expression at pi/2:", legacy_function(math.pi / 2))
print("native symbolic expression at 2:", symbolic_function(2))
