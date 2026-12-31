"""M3 strict-machine sandbox: permanent regression tests.

Every payload here must be REJECTED at load/exec time by the cart-code
sandbox (`py16.sandbox`), with a clear `CartSecurityError` naming the
offending construct - and must leave no side effects. These are passing
regression tests (NOT xfail): if any of them ever fails, the sandbox
regressed.

Trust boundary pinned here on purpose:
  * SANDBOXED: code STRINGS from cartridges (.p16 cart code, code-editor
    input) -> executed through `code_editor.execute_code()`.
  * NOT sandboxed: standalone .py cart files run as normal Python
    programs (runpy / `python cart.py`) - user-chosen programs.

The wiki-example whitelist-compat test at the bottom enforces the M3
rule "the whitelist is wrong, not the example": every construct and
name used by py16/examples/wiki/ must fit the sandbox surface (imports
excepted - see `sandbox.check_cart_code(_compat_imports=...)`).
"""
import re
import textwrap

import pytest

from py16 import code_editor, sandbox, state
from py16.sandbox import CartSecurityError


def _exec(src):
    """Feed a code string through the engine's cart-code exec choke."""
    import py16
    py16.set_cart_code(textwrap.dedent(src))
    return code_editor.execute_code()


def _assert_rejected(src, fragment, line=True):
    """src must be rejected with a clear error naming `fragment`."""
    with pytest.raises(CartSecurityError) as ei:
        _exec(src)
    msg = str(ei.value)
    assert fragment in msg, f"error must name {fragment!r}, got: {msg}"
    if line:
        assert re.search(r":\d+:", msg), \
            f"error must name the offending line, got: {msg}"
    return msg


# ----------------------------------------------------------------------
# payloads with real side effects (marker files must never appear)
# ----------------------------------------------------------------------
def test_import_os_system_rejected_and_no_marker(tmp_path, engine):
    marker = tmp_path / "pwned.txt"
    _assert_rejected(
        f"import os\nos.system('touch {marker}')\n"
        "def update():\n    pass\n"
        "def draw():\n    pass\n",
        "import")
    assert not marker.exists(), "malicious cart code ran (side effect observed)"


def test_malicious_p16_cart_rejected_at_load(tmp_path, engine):
    """Full engine path: .p16 save -> cart_runtime._load_cart_file."""
    from py16 import cart as cart_mod
    from py16 import cart_runtime

    marker = tmp_path / "pwned.txt"
    code = (
        "import os\n"
        f"os.system('touch {marker}')\n"
        "def update():\n    pass\n"
        "def draw():\n    pass\n"
    )
    engine.reset()
    state.cart_code = code
    cart_path = tmp_path / "evil.p16"
    cart_mod.save_cart(str(cart_path))

    engine.reset()                 # fresh boot of the malicious cart
    with pytest.raises(CartSecurityError) as ei:
        cart_runtime._load_cart_file(str(cart_path))
    assert "import" in str(ei.value)
    assert not marker.exists(), "malicious cart code ran (side effect observed)"


def test_open_etc_passwd_rejected(engine):
    _assert_rejected("open('/etc/passwd')", "open")


def test_import_socket_rejected(engine):
    _assert_rejected("import socket", "import")


def test_eval_input_rejected(engine):
    _assert_rejected("eval(input())", "eval")


# ----------------------------------------------------------------------
# classic interpreter-breakout payloads
# ----------------------------------------------------------------------
def test_dunder_import_rejected(engine):
    _assert_rejected("__import__('os')", "__import__")


def test_dunder_breakout_rejected(engine):
    _assert_rejected("().__class__", "__class__")
    for payload in ("().__class__.__bases__",
                    "().__class__.__mro__[0].__subclasses__()",
                    "(1).__class__.__init__.__globals__"):
        _assert_rejected(payload, "dunder")


def test_globals_locals_abuse_rejected(engine):
    _assert_rejected("globals()['open']('/etc/passwd')", "globals")
    _assert_rejected("locals()", "locals")


def test_nested_exec_rejected(engine):
    _assert_rejected("exec('import os')", "exec")


def test_getattr_dunder_escape_rejected(engine):
    _assert_rejected("getattr(int, '__subclasses__')", "getattr")


def test_frame_escape_attribute_rejected(engine):
    # generator -> frame -> f_globals would leak the real builtins
    _assert_rejected("g = (x for x in [1])\ng.gi_frame", "gi_frame")


def test_type_metaclass_dunder_dict_key_rejected(engine):
    _assert_rejected(
        "type('X', (), {'__getattribute__': lambda s, n: n})", "dunder")


def test_engine_internal_names_rejected(engine):
    _assert_rejected("run", "engine-internal")
    # aliased access goes through the CartAPI facade at runtime
    _assert_rejected("py16.run(lambda: None, lambda: None)",
                     "engine-internal", line=False)


# ----------------------------------------------------------------------
# the trust boundary: standalone .py carts are user programs (unsandboxed)
# ----------------------------------------------------------------------
def test_standalone_py_carts_are_not_sandboxed(tmp_path, engine):
    import py16
    cart = tmp_path / "standalone.py"
    cart.write_text(
        "import os\n"
        "import py16\n"
        "\n"
        "def update():\n"
        "    pass\n"
        "\n"
        "def draw():\n"
        "    py16.cls(0)\n"
        "    py16.text(os.path.join('a', 'b'), 4, 4, 7)\n"
        "\n"
        "if __name__ == '__main__':\n"
        "    py16.run(update, draw)\n"
    )
    fns = engine.load_py(cart)     # runpy path - NOT sandboxed
    engine.step(fns, 1)


# ----------------------------------------------------------------------
# legit code still runs (the code-editor F6/F9 flow)
# ----------------------------------------------------------------------
LEGIT_SNIPPET = """
def init():
    py16.sset(0, 0, 8)

def update():
    n = sum(len(str(i)) for i in range(3))
    if py16.btnp('z'):
        n += 1

def draw():
    py16.cls(1)
    rectfill(0, 0, 8, 8, 7)          # bare injected API name
    py16.text(f"HI {sorted([3, 1, 2])}", 4, 4, 6)
"""


def test_execute_code_legit_snippet(engine):
    """code_editor.execute_code runs a legit snippet (F6/F9 edit-run)."""
    ok, msg = _exec(LEGIT_SNIPPET)
    assert (ok, msg) == (True, "RELOAD OK")
    assert callable(state.cart_update_fn)
    assert callable(state.cart_draw_fn)
    assert callable(state.cart_init_fn)


def test_default_cart_template_still_executes(engine):
    ok, msg = _exec(code_editor.DEFAULT_CART_TEMPLATE)
    assert (ok, msg) == (True, "RELOAD OK")


# ----------------------------------------------------------------------
# whitelist compat: the wiki examples define the cart API surface
# ----------------------------------------------------------------------
def test_wiki_examples_whitelist_compat(engine):
    from pathlib import Path

    wiki = Path(__file__).resolve().parent.parent / "examples" / "wiki"
    if not wiki.is_dir():
        pytest.skip("examples/wiki not present")
    files = sorted(wiki.glob("*.py"))
    assert files, "no wiki examples found"
    for path in files:
        src = path.read_text(encoding="utf-8")
        # imports are the standalone-program carve-out of the trust
        # boundary; every other construct/name must fit the sandbox.
        sandbox.check_cart_code(src, path.name, _compat_imports=True)


# ----------------------------------------------------------------------
# art-pipeline surface (A1 sprite literal, A2 anims): every cart-facing
# name must be BOTH bare-injected and reachable through the py16 facade
# (both derive from py16.__all__ via sandbox.api_names()).
# ----------------------------------------------------------------------
ART_PIPELINE_NAMES = ("sprite", "anim_set", "anim_frame", "anim",
                      "anim_get", "anim_del",
                      "notes", "sfx_from_notes", "render_sfx_pcm",
                      "sfx_write_wav", "sample_set",
                      "set_sfx_patch", "set_music_pattern", "set_music_track")


def test_art_pipeline_names_in_sandbox_surface(engine):
    import py16
    names = sandbox.api_names()
    assert set(ART_PIPELINE_NAMES) <= set(names)
    g = sandbox.build_cart_globals("<t>")
    for n in ART_PIPELINE_NAMES:
        assert g[n] is getattr(py16, n), n            # bare-name injection
        assert getattr(g["py16"], n) is getattr(py16, n), n  # CartAPI facade


def test_art_pipeline_carts_execute(engine):
    """A cart code string using the new names bare AND py16-qualified
    passes the whitelist and executes."""
    ok, msg = _exec("""
        def init():
            sprite(0, ("12", "34"))
            anim_set("w", [0], fps=4)
            cells = notes("c4 e4 g4")
            set_sfx_patch(1, sfx_from_notes("c4 e4 g4", inst=1))
            set_music_pattern(0, {"channels": [1, 255, 255, 255],
                                  "loop": True, "stop": False})
            set_music_track(0, [0])
        def update():
            pass
        def draw():
            cls(1)
            anim("w", 0, 4, 4)
            py16.anim_frame("w", 9)
            py16.render_sfx_pcm(
                py16.sfx_from_notes("c4 e4 g4", inst=1), frames=100)
    """)
    assert (ok, msg) == (True, "RELOAD OK")
    state.cart_init_fn()
    state.cart_draw_fn()
