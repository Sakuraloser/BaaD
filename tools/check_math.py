"""Run from project root with python -m tools.check_math."""
from src.collect.harness import execute_tool

config = {"tools":{"backend":"math_calc","max_attempts":1}}
cases = [
    ("calculate","1/3+1/6","1/2",{}), ("simplify","sin(x)^2+cos(x)^2","1",{}),
    ("expand","(x+1)^2","x**2 + 2*x + 1",{}), ("factor","x^2-1","(x - 1)*(x + 1)",{}),
    ("solve","x^2-4","{-2, 2}",{}), ("inequality","x>2","Interval.open(2, oo)",{}),
    ("system","[x+y-3,x-y-1]","{(2, 1)}",{"variables":["x","y"]}),
    ("derivative","x^3","3*x**2",{}), ("integral","2*x","x**2",{}),
    ("definite_integral","x","1/2",{"lower":"0","upper":"1"}),
    ("sum","x","6",{"lower":"1","upper":"3"}), ("limit","sin(x)/x","1",{"point":"0"}),
    ("numeric","1/2","0.500000000000000",{}), ("numeric_root","x-2","2.00000000000000",{"point":"1"}),
    ("gcd","[24,36]","12",{}), ("lcm","[4,6]","12",{}), ("mod","[17,5]","2",{}),
    ("binomial","[5,2]","10",{}), ("factorial","5","120",{}), ("isprime","17","True",{}),
    ("factorint","12","{2: 2, 3: 1}",{}), ("determinant","[[2,0],[0,3]]","6",{}),
    ("inverse","[[2]]","Matrix([[1/2]])",{}), ("rank","[[0]]","0",{}),
    ("eigenvalues","[[2]]","{2: 1}",{})]
for op, expr, expected, extra in cases:
    obs = execute_tool("math_calc", dict(operation=op,expression=expr,**extra), config)
    assert obs["status"]=="ok" and obs["result"]==expected, (op,obs)
assert execute_tool("math_calc",dict(operation="calculate",expression="x.__class__"),config)["status"]!="ok"
print("25 operations and invalid-input test passed")
