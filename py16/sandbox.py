"""
py16.sandbox
============
M3 - the strict machine: restricted execution for cart CODE STRINGS.

Trust boundary (explicit)
-------------------------
SANDBOXED - code strings from cartridges, i.e. untrusted content:

  * ``.p16`` / ``.pdf`` cart code strings, loaded through
    ``cart_runtime._load_cart_file()`` -> ``code_editor.execute_code()``
  * code typed/pasted into the F6 code editor and run with F9 (including
    external files pulled into the editor buffer)

NOT sandboxed - standalone ``.py`` cart files executed as normal Python
programs (``py16 run cart.py``, ``python cart.py``, ``runpy``): those are
programs the user chose to run, exactly like any other script.

Every sandboxed code string passes a static AST whitelist plus a runtime
restricted-``__builtins__`` namespace before it can execute:

  * no ``import`` / ``from-import`` statements at all - the ``py16`` API
    (``py16`` itself and every ``py16.__all__`` name except the
    engine-internal ``run``/``step``) is pre-injected into the cart
    namespace, so no import is needed
  * no ``async`` constructs (``async def``/``for``/``with``, ``await``)
  * names and attributes starting with ``__`` are rejected (exceptions:
    ``__name__`` and ``__file__``, which the engine itself injects as
    cart metadata). This blocks ``__import__``, ``__class__``,
    ``__subclasses__``, ``__globals__`` and friends.
  * interpreter-internal frame/generator/traceback attributes
    (``gi_frame``, ``f_globals``, ``tb_frame``, ...) are rejected
  * every load of an unbound name is rejected at compile time: legal
    names are module bindings, the safe-builtins allowlist and the
    injected py16 API - ``open``, ``eval``, ``exec``, ``compile``,
    ``getattr``, ``globals``, ``locals`` etc. are simply not in the set

Failure mode: FAIL-CLOSED AND LOUD. A rejected cart raises
:class:`CartSecurityError` naming the offending construct, before any of
its code has run.

This is a first barrier against accidental or malicious carts, NOT a
hardened security boundary: ``while True`` loops, memory growth and the
file semantics of the documented ``save_cart``/``load_cart`` API are not
restricted. True isolation (subprocess per cart) is future work.
"""

import ast
import builtins

__all__ = [
    "CartSecurityError",
    "SAFE_BUILTINS",
    "check_cart_code",
    "compile_cart_code",
    "build_cart_globals",
    "instantiate_cart_code",
    "api_names",
]


class CartSecurityError(Exception):
    """A cart code string violated the strict-cart rules (M3).

    Raised before any of the cart's code runs. The message names the
    offending construct and its line. Rejected carts fail closed: the
    engine keeps its previous state and shows/raises the error loudly.
    """


# ----------------------------------------------------------------------
# safe builtins (deliberate allowlist)
# ----------------------------------------------------------------------
# The starter set (range, len, min, max, abs, int, float, str, list,
# dict, tuple, set, bool, enumerate, zip, round, sorted, sum, print) plus
# additions the wiki-example cart surface forced (all, any, isinstance,
# type and the exception classes below) and a few plain conveniences.
# True/False/None are literals in Python 3, not builtins.
# Deliberately absent: open, eval, exec, compile, input, __import__,
# getattr/setattr/delattr, globals/locals, vars, dir, breakpoint, help,
# exit/quit, super, object, memoryview, ...
SAFE_BUILTIN_NAMES = frozenset({
    # starter set
    "range", "len", "min", "max", "abs", "int", "float", "str",
    "list", "dict", "tuple", "set", "bool", "enumerate", "zip",
    "round", "sorted", "sum", "print",
    # forced by the wiki-example cart surface
    "all", "any", "isinstance", "type",
    # plain conveniences
    "chr", "ord", "pow", "divmod", "map", "filter", "reversed",
    "next", "iter", "frozenset", "callable", "hash",
    # exception classes carts may raise / catch
    "Exception", "ArithmeticError", "AssertionError", "AttributeError",
    "IndexError", "KeyError", "NameError", "NotImplementedError",
    "OSError", "OverflowError", "RecursionError", "RuntimeError",
    "StopIteration", "TimeoutError", "TypeError", "ValueError",
    "ZeroDivisionError",
})
SAFE_BUILTINS = {name: getattr(builtins, name) for name in SAFE_BUILTIN_NAMES}

# Names the engine itself injects as cart metadata (code_editor/
# build_cart_globals) - the only dunder names cart code may reference.
_DUNDER_EXEMPT_NAMES = frozenset({"__name__", "__file__"})

# Plain (non-dunder) names the engine injects alongside the API names:
# the CartAPI facade itself.
_INJECTED_NAMES = frozenset({"py16"})

# Engine-internal driving primitives: the host (CLI, tests, agents) uses
# them; a cart is DRIVEN by init/update/draw and must not re-enter the
# frame loop. Deliberately NOT part of the injected cart API.
_ENGINE_INTERNAL_NAMES = frozenset({"run", "step"})

# Interpreter internals reachable via non-dunder attributes (generators,
# frames, tracebacks). e.g. `(x for x in []).gi_frame.f_globals['open']`
# would otherwise be a breakout. Cheap to block, blocks the known escapes.
_FORBIDDEN_ATTRS = frozenset({
    "gi_frame", "gi_code", "gi_yieldfrom", "gi_running", "gi_yieldfrom",
    "cr_frame", "cr_code", "ag_frame", "ag_code",
    "tb_frame", "tb_next", "tb_lasti",
    "f_back", "f_globals", "f_builtins", "f_locals", "f_code",
    "func_globals",
})


# ----------------------------------------------------------------------
# AST whitelist
# ----------------------------------------------------------------------
# Node types allowed in cart code (compared by class name so unknown
# future syntax is fail-closed). Blocked with a specific message below.
_ALLOWED_NODES = frozenset({
    # statements
    "Module", "FunctionDef", "ClassDef", "Return", "Delete", "Assign",
    "AugAssign", "AnnAssign", "For", "While", "If", "With", "Match",
    "Raise", "Try", "Assert", "Global", "Nonlocal", "Expr", "Pass",
    "Break", "Continue",
    # expressions
    "BoolOp", "NamedExpr", "BinOp", "UnaryOp", "Lambda", "IfExp",
    "Dict", "Set", "ListComp", "SetComp", "DictComp", "GeneratorExp",
    "Yield", "YieldFrom", "Compare", "Call", "FormattedValue",
    "JoinedStr", "Constant", "Attribute", "Subscript", "Starred",
    "Name", "List", "Tuple", "Slice",
    # operators, contexts, helpers
    "And", "Or", "Add", "Sub", "Mult", "MatMult", "Div", "Mod", "Pow",
    "LShift", "RShift", "BitOr", "BitXor", "BitAnd", "FloorDiv",
    "Invert", "Not", "UAdd", "USub",
    "Eq", "NotEq", "Lt", "LtE", "Gt", "GtE", "Is", "IsNot", "In",
    "NotIn", "Load", "Store", "Del",
    "comprehension", "ExceptHandler", "arguments", "arg", "keyword",
    "alias", "withitem",
    # match patterns
    "match_case", "MatchValue", "MatchSingleton", "MatchSequence",
    "MatchMapping", "MatchClass", "MatchStar", "MatchAs", "MatchOr",
})

_BLOCKED_NODES = {
    "Import":            "import statements",
    "ImportFrom":        "import statements",
    "AsyncFunctionDef":  "'async def'",
    "AsyncFor":          "'async for'",
    "AsyncWith":         "'async with'",
    "Await":             "'await'",
    "TryStar":           "'except*'",
    "TypeAlias":         "'type' aliases",
}


# ----------------------------------------------------------------------
# API names (lazy: py16 imports this module transitively)
# ----------------------------------------------------------------------
_API_CACHE = None


def api_names():
    """The sandboxed py16 API surface: py16.__all__ minus run/step."""
    global _API_CACHE
    if _API_CACHE is None:
        import py16
        _API_CACHE = frozenset(
            n for n in py16.__all__ if n not in _ENGINE_INTERNAL_NAMES)
    return _API_CACHE


# ----------------------------------------------------------------------
# static checks
# ----------------------------------------------------------------------
def _fail(filename, node, msg):
    lineno = getattr(node, "lineno", "?")
    raise CartSecurityError(f"{filename}:{lineno}: {msg}")


def _check_identifier(filename, node, ident, what):
    if ident is None:
        return
    if ident.startswith("__") and ident not in _DUNDER_EXEMPT_NAMES:
        _fail(filename, node,
              f"dunder {what} '{ident}' is not allowed in cart code")


def _collect_bindings(tree):
    """Union of every name bound anywhere in the tree.

    Over-approximates scoping on purpose (a name bound in one scope is
    'known' in all of them): fail-closed for anything never bound at all,
    without needing full scope analysis.
    """
    bound = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            if isinstance(node.ctx, (ast.Store, ast.Del)):
                bound.add(node.id)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef,
                               ast.ClassDef)):
            bound.add(node.name)
        elif isinstance(node, ast.arg):
            bound.add(node.arg)
        elif isinstance(node, (ast.Global, ast.Nonlocal)):
            bound.update(node.names)
        elif isinstance(node, ast.ExceptHandler) and node.name:
            bound.add(node.name)
        elif isinstance(node, ast.Import):
            for a in node.names:
                bound.add(a.asname or a.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            for a in node.names:
                bound.add(a.asname or a.name)
        elif isinstance(node, ast.MatchAs) and node.name:
            bound.add(node.name)
        elif isinstance(node, ast.MatchStar) and node.name:
            bound.add(node.name)
        elif isinstance(node, ast.MatchMapping) and node.rest:
            bound.add(node.rest)
    return bound


def check_cart_code(source, filename="<cart>", *, _compat_imports=False):
    """Validate a cart code string against the M3 whitelist.

    Returns the parsed ``ast.Module`` on success; raises ``SyntaxError``
    for invalid Python and ``CartSecurityError`` for forbidden
    constructs (naming the construct and its line).

    ``_compat_imports=True`` is the whitelist-compat mode used by the
    tests that verify the wiki-example cart surface fits the sandbox:
    import statements are registered as name bindings instead of being
    rejected. The engine never uses it.
    """
    tree = ast.parse(source, filename)  # SyntaxError propagates
    lines = source.splitlines()
    bound = _collect_bindings(tree)
    allowed_names = (bound | SAFE_BUILTIN_NAMES | api_names()
                     | _DUNDER_EXEMPT_NAMES | _INJECTED_NAMES)

    for node in ast.walk(tree):
        ntype = type(node).__name__

        # 1. blocked constructs
        if ntype in _BLOCKED_NODES:
            if _compat_imports and ntype in ("Import", "ImportFrom"):
                continue
            src = (lines[node.lineno - 1].strip()
                   if getattr(node, "lineno", None) and lines else "")
            _fail(filename, node,
                  f"{_BLOCKED_NODES[ntype]} are not allowed in cart code"
                  + (f" (found: {src!r})" if src else ""))

        # 2. unknown syntax is fail-closed
        if ntype not in _ALLOWED_NODES:
            _fail(filename, node,
                  f"syntax '{ntype}' is not part of the cart language")

        # 3. identifier policy (dunders) and name policy
        if isinstance(node, ast.Name):
            _check_identifier(filename, node, node.id, "name")
            if isinstance(node.ctx, ast.Load) and node.id not in allowed_names:
                if node.id in _ENGINE_INTERNAL_NAMES:
                    _fail(filename, node,
                          f"name '{node.id}' is engine-internal and not"
                          " available inside cart code")
                _fail(filename, node,
                      f"name '{node.id}' is not part of the cart API"
                      " (no imports, file IO or OS access inside carts)")
        elif isinstance(node, ast.Attribute):
            _check_identifier(filename, node, node.attr, "attribute")
            if node.attr in _FORBIDDEN_ATTRS:
                _fail(filename, node,
                      f"attribute '{node.attr}' (interpreter internals)"
                      " is not allowed in cart code")
        elif isinstance(node, ast.Dict):
            # Dunder string keys would smuggle dunder methods into
            # type(name, bases, dict) class construction - block them
            # (the names/attrs policy only sees identifiers, not strings).
            for key in node.keys:
                if (isinstance(key, ast.Constant)
                        and isinstance(key.value, str)
                        and key.value.startswith("__")):
                    _fail(filename, key,
                          f"dunder dict key {key.value!r} is not allowed"
                          " in cart code")
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef,
                               ast.ClassDef)):
            _check_identifier(filename, node, node.name, "name")
        elif isinstance(node, ast.arg):
            _check_identifier(filename, node, node.arg, "argument name")
        elif isinstance(node, (ast.Global, ast.Nonlocal)):
            for nm in node.names:
                _check_identifier(filename, node, nm, "name")
        elif isinstance(node, ast.ExceptHandler):
            _check_identifier(filename, node, node.name, "name")
        elif isinstance(node, ast.keyword):
            _check_identifier(filename, node, node.arg, "keyword name")
        elif isinstance(node, (ast.MatchAs, ast.MatchStar)):
            _check_identifier(filename, node, node.name, "name")
        elif isinstance(node, ast.MatchMapping):
            _check_identifier(filename, node, node.rest, "name")

    return tree


def compile_cart_code(source, filename="<cart>", *, _compat_imports=False):
    """check_cart_code() + compile() -> code object ready for exec()."""
    tree = check_cart_code(source, filename,
                           _compat_imports=_compat_imports)
    return compile(tree, filename, "exec")


# ----------------------------------------------------------------------
# runtime namespace
# ----------------------------------------------------------------------
class CartAPI:
    """Restricted facade of the py16 module exposed to cart code.

    Exposes exactly the sandboxed API names (api_names()); ``run`` and
    ``step`` raise CartSecurityError (engine-internal), other unknown
    attributes raise AttributeError. Dunder access is blocked by the
    static check before this object is ever reached.
    """
    __slots__ = ("_module", "_allowed")

    def __init__(self, module, allowed):
        self._module = module
        self._allowed = frozenset(allowed)

    def __getattr__(self, name):
        if name in _ENGINE_INTERNAL_NAMES:
            raise CartSecurityError(
                f"py16.{name} is engine-internal and not available inside"
                " cart code (the engine drives init/update/draw)")
        if name.startswith("__"):
            raise CartSecurityError(
                f"dunder attribute 'py16.{name}' is not available inside"
                " cart code")
        if name in self._allowed:
            return getattr(self._module, name)
        raise AttributeError(f"py16 has no cart API attribute {name!r}")

    def __dir__(self):
        return sorted(self._allowed)


def build_cart_globals(filename="<cart>"):
    """The exec() namespace for sandboxed cart code strings.

    Contains: ``__name__``/``__file__`` (cart metadata), a ``CartAPI``
    facade as ``py16``, every sandboxed API name injected bare (so no
    ``import py16`` is needed), and the safe-builtins allowlist as
    ``__builtins__``. No ``__import__``, no ``open``, no ``eval``.
    """
    import py16
    names = api_names()
    g = {
        "__name__": "__cart__",
        "__file__": filename,
        "__builtins__": dict(SAFE_BUILTINS),
        "py16": CartAPI(py16, names),
    }
    for name in names:
        g[name] = getattr(py16, name)
    return g


def instantiate_cart_code(source, filename="<cart>"):
    """Sandboxed re-execution of a cart code string (M4 code rebind).

    Same strict machine as ``code_editor.execute_code()`` -
    ``compile_cart_code`` (static AST whitelist, fail-closed) plus the
    restricted ``build_cart_globals`` namespace - but WITHOUT calling
    ``init()``: a snapshot restore rebinds update/draw/init without
    boot side effects. Returns the cart globals dict so the caller can
    extract the ``update``/``draw``/``init`` callables.

    Raises :class:`CartSecurityError` before any code runs when the
    string violates the whitelist.
    """
    compiled = compile_cart_code(source, filename)
    cart_globals = build_cart_globals(filename)
    exec(compiled, cart_globals)
    return cart_globals
