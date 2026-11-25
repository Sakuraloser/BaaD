"""Offline math tool. One bounded SymPy worker per request."""
import atexit
import select
import threading
import ast
import json
import os
from pathlib import Path
import re
import subprocess
import sys

NAME = "math_calc"
# Operations sharing an argument signature use one model-visible example.
GROUPS = [
    ("calculate simplify expand factor numeric factorial isprime factorint", {"expression":"7"}),
    ("solve derivative integral", {"expression":"x^2-4","variable":"x"}),
    ("inequality", {"expression":"x>2","variable":"x"}),
    ("system", {"expression":"[x+y-3,x-y-1]","variables":["x","y"]}),
    ("definite_integral sum", {"expression":"x","lower":"1","upper":"4","variable":"x"}),
    ("limit numeric_root", {"expression":"x-1","point":"1","variable":"x"}),
    ("gcd lcm binomial mod", {"expression":"[10,8]"}),
    ("determinant inverse rank eigenvalues", {"expression":"[[1,2],[3,4]]"}),
]
SIGNATURES = {op: fields for names, fields in GROUPS for op in names.split()}
OPS = list(SIGNATURES)
DESCRIPTION = """1. Definition
math_calc is an offline symbolic and numerical calculator for exact arithmetic, large integers, equations, calculus, number theory and matrices.
2. Request contract
Only valid requests in the supported range can run. Use tool_name "math_calc" and choose arguments.operation exactly from the list below. Each JSON object below is a complete arguments example. If no operation helps, answer directly.
3. Supported operations
calculate: Evaluate exact arithmetic, including large integers, products and quotients. {"operation":"calculate","expression":"123456789*987654321"}
simplify: Simplify an equivalent symbolic expression. {"operation":"simplify","expression":"(x+x**2)/(x*sin(y)**2+x*cos(y)**2)"}
expand: Distribute products and expand powers. {"operation":"expand","expression":"y*(x+z)"}
factor: Factor a polynomial. {"operation":"factor","expression":"2*x**5+2*x**4*y+4*x**3+4*x**2*y+2*x+2*y"}
solve: Find the real zeros of one expression. {"operation":"solve","expression":"exp(x)=1"}
inequality: Find the real set satisfying a comparison. {"operation":"inequality","expression":"x**2>=4"}
system: Solve simultaneous zero expressions in the given variable order. {"operation":"system","expression":"[x*y-1,4*x**2+y**2-5]","variables":["x","y"]}
derivative: Differentiate with respect to variable. {"operation":"derivative","expression":"sin(x)"}
integral: Find an antiderivative. {"operation":"integral","expression":"x*y"}
definite_integral: Integrate between lower and upper bounds. {"operation":"definite_integral","expression":"log(x)","lower":"1","upper":"a"}
limit: Compute a limit at point; direction can be +, - or +-. {"operation":"limit","expression":"sin(x)/x","point":"0"}
sum: Sum an expression over inclusive bounds. {"operation":"sum","expression":"2*x-1","lower":"1","upper":"n"}
numeric: Approximate an expression as a decimal. {"operation":"numeric","expression":"pi"}
gcd: Greatest common divisor of two entries. {"operation":"gcd","expression":"[x**2-1,x**2-3*x+2]"}
lcm: Least common multiple of two entries. {"operation":"lcm","expression":"[x**2-1,x**2-3*x+2]"}
binomial: Choose k of n without order: n!/(k!*(n-k)!) for 0<=k<=n. {"operation":"binomial","expression":"[15,8]"}
factorial: Compute n!; counts arrangements of all n distinct items. {"operation":"factorial","expression":"7"}
isprime: Test integer primality. {"operation":"isprime","expression":"13"}
factorint: Return prime factors and their exponents. {"operation":"factorint","expression":"2000"}
mod: Return the remainder of a divided by b. {"operation":"mod","expression":"[5**2,6]"}
determinant: Return a square matrix determinant. {"operation":"determinant","expression":"[[1,2],[3,4]]"}
inverse: Invert a nonsingular square matrix. {"operation":"inverse","expression":"[[1,2],[3,4]]"}
rank: Return matrix rank. {"operation":"rank","expression":"[[1,2,3],[4,5,6],[7,8,9]]"}
eigenvalues: Return eigenvalues with algebraic multiplicities. {"operation":"eigenvalues","expression":"[[0,1,1],[1,0,0],[1,1,1]]"}
numeric_root: Find a numerical root near the initial guess point; other roots may exist. {"operation":"numeric_root","expression":"cos(x)-x","point":"1"}
4. Input and answer requirements
- For calculate, use numbers, variable names and only the four arithmetic operators +, -, *, / and grouping parentheses. No powers, functions, comparisons, lists, or prose in calculate.
- Use specialized operations for other tasks. Their documented syntax applies: powers and supported functions in symbolic expressions, comparisons for inequality, lists for pairs, systems and matrices.
- Multiplication may be explicit or implicit: 4*x or 4x, 2(x+1), (x+1)(x-1). Write x*y explicitly for adjacent variables; xy is one name.
- Use strings for expression and scalar fields, even for list-shaped expressions. Use a JSON array of names for variables.
- Write each equation as lhs-rhs. Put bounds and variables in their own fields. Do not append constraints, LaTeX or natural language to expressions.
- State the requested quantity and constraints in subtask. Verify the result answers the question. Simplify final answers and reduce fractions unless a specific form or approximation is requested. Keep exact values by default."""

def validate(args):
    op = args.get("operation")
    if not isinstance(op,str) or op not in SIGNATURES:
        raise ValueError(f"Unknown operation {op!r}. Choose from: " + ", ".join(OPS))
    fields = set(SIGNATURES[op])
    allowed = fields | {"operation"}
    if op == "limit":
        allowed.add("direction")
    missing = (fields - {"variable"}) - args.keys()
    extra = args.keys() - allowed
    if missing or extra:
        raise ValueError(f"{op}: missing {sorted(missing)}, unexpected {sorted(extra)}; example: {SIGNATURES[op]}")
    for key in fields & args.keys():
        value = args[key]
        if key == "variables":
            if not isinstance(value,list) or not value or not all(isinstance(v,str) for v in value):
                raise ValueError("variables must be a nonempty list of variable names")
        elif not isinstance(value,str) or not value.strip():
            raise ValueError(f"{key} must be a nonempty string")
    if "direction" in args and args["direction"] not in ("+", "-", "+-"):
        raise ValueError("direction must be +, -, or +-")

PARAMETERS = {"type":"object", "properties":{
    "operation":{"type":"string","enum":OPS}, "expression":{"type":"string"},
    "variable":{"type":"string"}, "variables":{"type":"array","items":{"type":"string"}},
    **{k:{"type":"string"} for k in ("lower","upper","point")},
    "direction":{"type":"string","enum":["+","-","+-"]}},
    "required":["operation","expression"], "additionalProperties":False}


_worker = None
_lock = threading.Lock()


def _stop():
    global _worker
    if _worker is not None:
        _worker.kill()
        _worker.wait()
        _worker.stdin.close()
        _worker.stdout.close()
        _worker = None


atexit.register(_stop)


def _receive(timeout):
    if not select.select([_worker.stdout], [], [], timeout)[0]:
        raise subprocess.TimeoutExpired(_worker.args, timeout)
    line = _worker.stdout.readline()
    if not line:
        raise RuntimeError("math worker exited before replying")
    return json.loads(line)


def run(**args):
    global _worker
    validate(args)
    payload = json.dumps(args)
    if len(payload) > 8192:
        raise ValueError("request too large")
    with _lock:
        try:
            if _worker is None or _worker.poll() is not None:
                _stop()
                executable = Path.home() / "miniconda3/envs/baas/bin/python"
                _worker = subprocess.Popen([str(executable), "-I", __file__],
                    stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
                    env={**os.environ, "OPENBLAS_NUM_THREADS":"1", "OMP_NUM_THREADS":"1"})
                if _receive(90) != {"ready": True}:
                    raise RuntimeError("math worker failed startup")
            _worker.stdin.write(payload + "\n")
            _worker.stdin.flush()
            reply = _receive(float(os.environ.get("BAAS_MATH_WALL_TIMEOUT", "12")))
        except BaseException:
            _stop()
            raise
    if "error" in reply:
        raise ValueError(reply["error"])
    return reply["result"]


def compute(operation, expression, variable="x", variables=None, lower=None, upper=None,
            point=None, direction="+-"):
    import sympy as s
    import operator
    functions = {k:getattr(s,k) for k in
                 "sqrt sin cos tan asin acos atan exp log Abs floor ceiling".split()}
    arithmetic = {ast.Add:operator.add, ast.Sub:operator.sub, ast.Mult:operator.mul,
                  ast.Div:operator.truediv, ast.Pow:operator.pow, ast.Mod:operator.mod}

    def symbol(name):
        if not re.fullmatch("[a-zA-Z][a-zA-Z0-9]{0,15}", name) or name in ("pi","E","oo"):
            raise ValueError("invalid variable")
        return s.Symbol(name, real=True)

    def parse(text):
        if not isinstance(text,str) or len(text)>2048:
            raise ValueError("expected a short expression string")
        import io
        import tokenize
        tokens = []
        previous = None
        try:
            for item in tokenize.generate_tokens(io.StringIO(text.replace("^", "**")).readline):
                kind, value = item.type, item.string
                if operation == "calculate" and kind == tokenize.OP and value not in ("+", "-", "*", "/", "(", ")"):
                    raise ValueError("calculate allows only + - * / and parentheses")
                if previous:
                    pk, pv = previous
                    implicit = ((pk == tokenize.NUMBER or pv == ")") and (kind == tokenize.NAME or value == "(")
                                or pk == tokenize.NAME and len(pv) == 1 and value == "(")
                    if implicit:
                        tokens.append((tokenize.OP, "*"))
                    elif operation == "calculate" and pk == tokenize.NAME and value == "(":
                        raise ValueError("calculate does not accept function calls")
                tokens.append((kind, value))
                previous = kind, value
        except tokenize.TokenError as exc:
            raise ValueError("Invalid expression: " + str(exc)) from exc
        source = tokenize.untokenize(tokens)

        try:
            tree = ast.parse(source, mode="eval")
        except SyntaxError as exc:
            terms = re.findall(r"(?<![\w.])([0-9]+)([A-Za-z]+)\b", source)
            if terms:
                hints = ", ".join(f"{n}{v} -> {n}*{v}" for n, v in terms)
                raise ValueError("Use explicit multiplication: " + hints) from exc
            raise
        if len(list(ast.walk(tree))) > 256:
            raise ValueError("expression too large")

        def visit(n):
            if isinstance(n,ast.Constant) and type(n.value) in (int,float):
                return s.Rational(ast.get_source_segment(source,n))
            if isinstance(n,ast.Name):
                constants = {"pi":s.pi,"E":s.E,"oo":s.oo}
                return constants[n.id] if n.id in constants else symbol(n.id)
            if isinstance(n,ast.UnaryOp) and isinstance(n.op,(ast.UAdd,ast.USub)):
                v = visit(n.operand)
                return -v if isinstance(n.op,ast.USub) else v
            if isinstance(n,ast.BinOp) and type(n.op) in arithmetic:
                return arithmetic[type(n.op)](visit(n.left),visit(n.right))
            if isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id in functions and not n.keywords:
                return functions[n.func.id](*(visit(a) for a in n.args))
            if isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id not in functions:
                raise ValueError(f"Unsupported expression function {n.func.id!r}. Available: " + ", ".join(functions))
            if isinstance(n,ast.List):
                return [visit(a) for a in n.elts]
            if isinstance(n,ast.Compare) and len(n.ops)==1:
                rel = {ast.Lt:s.Lt,ast.Gt:s.Gt,ast.LtE:s.Le,ast.GtE:s.Ge,ast.Eq:s.Eq}
                return rel[type(n.ops[0])](visit(n.left),visit(n.comparators[0]))
            raise ValueError("unsupported expression syntax")
        return visit(tree.body)

    x = symbol(variable)
    a = parse(expression)
    unary = {"calculate":s.simplify,"simplify":s.simplify,"factor":s.factor,"expand":s.expand,
             "numeric":s.N,"factorial":s.factorial,"isprime":s.isprime,"factorint":s.factorint}
    if operation in unary:
        return unary[operation](a)
    binary = {"gcd":s.gcd,"lcm":s.lcm,"binomial":s.binomial,"mod":s.Mod}
    if operation in binary and isinstance(a,list) and len(a)==2:
        return binary[operation](*a)
    handlers = {
        "solve":lambda:s.solveset(a,x,domain=s.S.Reals),
        "system":lambda:s.nonlinsolve(a,[symbol(v) for v in variables]),
        "inequality":lambda:s.solve_univariate_inequality(a,x,relational=False),
        "derivative":lambda:s.diff(a,x),"integral":lambda:s.integrate(a,x),
        "definite_integral":lambda:s.integrate(a,(x,parse(lower),parse(upper))),
        "sum":lambda:s.summation(a,(x,parse(lower),parse(upper))),
        "limit":lambda:s.limit(a,x,parse(point),dir=direction),
        "numeric_root":lambda:s.nsolve(a,x,parse(point)),
        "determinant":lambda:s.Matrix(a).det(),"inverse":lambda:s.Matrix(a).inv(),
        "rank":lambda:s.Matrix(a).rank(),"eigenvalues":lambda:s.Matrix(a).eigenvals()}
    return handlers[operation]()


if __name__ == "__main__":
    import resource
    resource.setrlimit(resource.RLIMIT_AS,(1024**3,1024**3))
    import sympy
    print(json.dumps({"ready": True}), flush=True)
    for line in sys.stdin:
        try:
            result = str(compute(**json.loads(line)))
            if len(result) > 8192:
                raise ValueError("result exceeds output limit")
            reply = {"result": result}
        except Exception as exc:
            reply = {"error": str(exc)[:300] or type(exc).__name__}
        print(json.dumps(reply), flush=True)
