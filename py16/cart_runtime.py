"""
py16.cart_runtime
=================
Cart-Switch at runtime. Zwei Mechaniken:

  run_cart(path)   - Reset: old cart is discarded, new cart runs
  push_cart(path)  - Stack: old cart is remembered, new runs "on top"
  pop_cart()       - vom Stack back zum vorherigen Cart
  cart_stack_depth() - How many carts are on the stack?

Carts on the stack buffer their complete engine state (sprite sheet,
map, flags, SFX, music, code, code-editor state). This allows a
mini-game or menu to be its own cart that returns with pop_cart()
back zum callden Cart kommt.
"""

import copy
import os
import io

from . import state

# ----------------------------------------------------------------------
# STATE INIT
# ----------------------------------------------------------------------

def _ensure_state():
    if not hasattr(state, "cart_stack"):
        state.cart_stack = []          # list of snapshots
        state.next_cart_action = None  # ("run"|"push"|"pop", path)

# ----------------------------------------------------------------------
# SNAPSHOT (M4: serializable machine state)
# ----------------------------------------------------------------------

def _snapshot_engine():
    """Serializable snapshot of the complete machine state (M4).

    Internal helper for the push_cart() stack and the public
    py16.snapshot(). The dict holds NO live pygame.Surfaces and NO
    callables: the sprite sheet/screen travel as base64 RGB bytes and
    the cart's functions as their rebindable code string. Full field
    inventory + documented exclusions: see py16.snapstate."""
    from . import snapstate
    return snapstate.capture()

def _restore_engine(snap):
    """Restore engine state from a _snapshot_engine() snapshot.

    The cart code string is re-bound first, THROUGH THE M3 SANDBOXED
    path (sandbox.instantiate_cart_code; fail-closed on
    CartSecurityError, engine state untouched), then the machine state
    is applied. See py16.snapstate.apply()."""
    from . import snapstate
    snapstate.apply(snap)


def snapshot():
    """Public M4 API: full cross-run-observable machine state as a
    JSON-safe dict (`snapshot_version`: 1, append-only data contract).

    No live Surfaces or callables; `json.loads(json.dumps(snap)) == snap`
    and `json.dumps(snap, sort_keys=True)` is byte-stable. Includes the
    push_cart stack (key "cart_stack"). Field inventory and documented
    exclusions: py16.snapstate module docstring."""
    _ensure_state()
    from . import snapstate
    snap = snapstate.capture()
    snap["cart_stack"] = [copy.deepcopy(e) for e in state.cart_stack]
    return snap


def restore(snap):
    """Public M4 API: reconstruct everything captured by snapshot().

    Rebuilds the sprite-sheet/screen surfaces from bytes and re-executes
    sandbox-zone cart code strings through the M3 strict machine (so a
    restored cart obeys the same trust boundary; fail-closed: a rejected
    code string raises CartSecurityError and leaves the engine state
    untouched). init() is deliberately NOT called - the snapshot's state
    is authoritative; hosts wanting boot semantics call init() before
    restore(). Restoring into a fresh boot continues the machine as if
    uninterrupted (frame_count, RNG, particles, tracker phase, ...)."""
    _ensure_state()
    from . import snapstate
    stack = copy.deepcopy(snap.get("cart_stack", []))
    snapstate.apply(snap)     # fail-closed: nothing applied on error
    state.cart_stack = stack

# ----------------------------------------------------------------------
# DEFER MECHANISM
# ----------------------------------------------------------------------
# The calls run_cart(path) etc. only set a flag that is checked in
# main loop between Frames ausgewertet wird. Sonst kaem es zu
# would arise (cart calling itself in update).

def _request(action, path=None):
    _ensure_state()
    state.next_cart_action = (action, path)

def run_cart(path):
    """Discards den currentn Cart und startet path frisch.
    Reset semantics: stack is cleared, old engine state lost."""
    _request("run", path)

def push_cart(path):
    """Pushes current cart onto the stack and starts path on top.
    Mit pop_cart() kommt man back."""
    _request("push", path)

def pop_cart():
    """Beendet currentn Cart und kehrt zum darunterliegenden back.
    Does nothing if the stack is empty."""
    _request("pop", None)

def cart_stack_depth():
    _ensure_state()
    return len(state.cart_stack)

def current_cart_file():
    """Path of currently running cart (or None when in BIOS)."""
    return getattr(state, "cart_code_file", None)

# ----------------------------------------------------------------------
# EXECUTION (called by core.run() each frame)
# ----------------------------------------------------------------------

def process_pending_actions():
    """In der main loop between Frames called.
    Returns True if a cart switch happened."""
    _ensure_state()
    if state.next_cart_action is None:
        return False

    action, path = state.next_cart_action
    state.next_cart_action = None

    try:
        if action == "run":
            _do_run(path)
        elif action == "push":
            _do_push(path)
        elif action == "pop":
            _do_pop()
    except Exception as e:
        # Store the error visibly for the render loop instead of just printing.
        # Im fullscreen ist der Print sonst nicht zu sehen.
        import traceback
        tb = traceback.format_exc(limit=3)
        state.cart_load_error = {
            "action": action,
            "path":   path,
            "msg":    str(e),
            "trace":  tb,
        }
        print(f"Cart switch failed ({action} {path}): {e}")
        # Engine stays in old state but doesn't automatically go to BIOS
    return True

def _load_cart_file(path):
    """Loads einen Cart (.p16 oder .pdf), kompiliert seinen Code,
    sets update_fn/draw_fn/init_fn in state."""
    if not path or not os.path.exists(path):
        raise FileNotFoundError(f"Cart not found: {path}")
    from .cart import load_cart
    from . import code_editor
    # The editor buffer must exist before loading: execute_code() runs it.
    code_editor._ensure_state()
    ok = load_cart(path)
    if not ok:
        raise RuntimeError(f"Cart load failed: {path}")

    # Compile code and call init()
    code_editor.state.cart_code_file = path
    ok2, msg = code_editor.execute_code()
    if not ok2:
        raise RuntimeError(f"Cart code error: {msg}")

def _do_run(path):
    """Reset variant: clear stack, new cart from scratch."""
    state.cart_stack.clear()
    _load_cart_file(path)
    state.editor_mode = None
    state.bios_active = False

def _do_push(path):
    """Push-Variante: alten Stand sichern, neuen load."""
    snap = _snapshot_engine()
    _load_cart_file(path)
    state.cart_stack.append(snap)
    state.editor_mode = None
    state.bios_active = False

def _do_pop():
    """Pop-Variante: zum vorherigen Cart back."""
    if not state.cart_stack:
        # Nothing to pop - stay here
        return
    snap = state.cart_stack.pop()
    _restore_engine(snap)
    state.editor_mode = None
    state.bios_active = False
