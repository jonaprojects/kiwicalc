"""Runnable demonstration of KiwiCalc's validated function compiler."""

import math

import kiwicalc as kw


quadratic = kw.Function("a,b=>a^2+b")
wave = kw.Function("f(x)=sin(x)+cos(x)")
piecewise = kw.to_lambda("x^2 if x>=0 else -x", ("x",))

print("a,b=>a^2+b at (3, 4):", quadratic(3, 4))
print("sin(x)+cos(x) at pi/2:", wave(math.pi / 2))
print("piecewise values:", piecewise(-3), piecewise(3))

try:
    kw.to_lambda("__import__('os').getcwd()", ())
except ValueError as error:
    print("unsafe expression blocked:", error)
