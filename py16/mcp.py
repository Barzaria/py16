"""
py16.mcp
========
M5 - MCP server / agent control surface for the py-16 engine.

Two layers on one single-threaded stdio loop (newline-delimited JSON-RPC
2.0: one request object per line in, one response object per line out):

1. **Luna-contract methods** (the differentiator) - direct JSON-RPC
   method calls with plain JSON params:

   - ``boot(cart_path)``          init engine headless + load a cart + init()
   - ``step(n=1)``                advance n frames (py16.step())
   - ``screenshot(path=None)``    base64 PNG of state.screen (256x224)
   - ``state_get(path)``          dotted-path read of live engine/cart state
   - ``state_set(path, value)``   dotted-path write (documented open surface)
   - ``input_inject(buttons, frames=1)``  hold buttons for the next N steps
   - ``reset()``                  fresh engine state, cart unloaded
   - ``snapshot()``               wrap py16.snapshot() (M4 machine state)
   - ``restore(snap)``            wrap py16.restore(snap)
   - ``cart_save(path=None)``     save the booted cart (.p16 + sheet.png)
   - ``sfx_set(patch_id, patch)`` replace an SFX patch (dict/notes_text)
   - ``music_set(kind, id, data)`` write a music pattern or track
   - ``sfx_render_preview(patch_id, path)`` patch -> WAV (mixer-free)
   - ``sample_set(slot, path)``   load a .ogg/.wav sample (slot 0..15)
   - ``art_generate(prompt, style="sprite", frames=1, seed=0,
     out_dir=None, backend="auto")``  SD art -> frames + sheet +
     .p16img (py16.artgen)
   - ``sprite_set(sprite_id, grid, colors=None)`` paint a cel from a grid literal
   - ``sprite_fill(sprite_id, color_index=0)`` fill an 8x8 cel, one palette color
   - ``sheet_import_png(path, quantize=True)`` quantize a PNG into the sheet
   - ``sheet_export_png(path)``   write the sprite sheet as an RGB PNG
   - ``anim_set(name, frames, fps=8, loop="loop")`` define a named animation

2. **MCP protocol layer** so real MCP clients can connect over stdio:
   ``initialize``, ``tools/list`` (the 20 methods above as tools with
   inputSchema), ``tools/call`` (dispatches to the same functions),
   ``notifications/initialized`` (accepted silently), ``ping``.

Transport rules: stdout is the protocol channel and carries ONLY
response JSON objects, one per line (everything else - engine prints,
logs - is diverted to stderr while the server runs). Malformed input
never crashes the server: parse failures and unknown methods produce
JSON-RPC errors (-32700 / -32600 / -32601 / -32602 / -32603, plus
-32000 for application errors) and the loop keeps going.

Run as ``python -m py16 mcp`` (headless: SDL dummy drivers are forced
before pygame loads; no window, no real gamepads). Local tool: no auth.

The full contract table, the state path policy and a worked example
session: docs/agent_api.md.
"""

import os

# Headless first: must be set BEFORE pygame is imported anywhere, and
# the pygame import banner must never hit stdout (protocol channel).
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

import json
import sys

# ----------------------------------------------------------------------
# JSON-RPC 2.0 error codes
# ----------------------------------------------------------------------
PARSE_ERROR = -32700
INVALID_REQUEST = -32600
METHOD_NOT_FOUND = -32601
INVALID_PARAMS = -32602
INTERNAL_ERROR = -32603
APP_ERROR = -32000

JSONRPC = "2.0"
MCP_PROTOCOL_VERSION = "2024-11-05"

STEP_MAX = 100_000            # sanity cap for one step(n) call
INJECT_FRAMES_MAX = 100_000   # sanity cap for one input_inject call

_MISSING = object()


class McpError(Exception):
    """Application-level failure surfaced as a JSON-RPC error."""

    def __init__(self, message, code=APP_ERROR):
        super().__init__(message)
        self.message = str(message)
        self.code = int(code)


def _log(*args):
    """Server-side logging: NEVER stdout (that is the protocol)."""
    print(*args, file=sys.stderr)


# ----------------------------------------------------------------------
# session (module-level singleton: one engine, one loaded cart)
# ----------------------------------------------------------------------
class _Session:
    def __init__(self):
        self.cart_path = None
        self.cart_kind = None          # "py" | "engine" | None
        self.init_fn = None
        self.update_fn = None
        self.draw_fn = None
        self.cart_globals = None       # live namespace of the loaded cart
        self.injections = []           # [{"codes": set[int], "frames": int}]
        self.key_pins = {}             # {keycode: bool} state_set("keys.X") pins
        self.booted = False


_session = _Session()


# ----------------------------------------------------------------------
# engine bring-up / reset (mirrors tests/conftest.py reset, minus pytest)
# ----------------------------------------------------------------------
def _ensure_pygame():
    import pygame
    if pygame.get_init():
        return
    # Same mono mixer contract as tests/conftest.py (16-bit mono buffers).
    pygame.mixer.pre_init(frequency=44100, size=-16, channels=1, buffer=512)
    pygame.init()
    if pygame.mixer.get_init() is None:
        try:
            pygame.mixer.init(frequency=44100, size=-16, channels=1, buffer=512)
        except pygame.error:
            pass
    # Dummy driver: no window ever appears; this only brings SDL up.
    pygame.display.set_mode((256, 224))


def _reset_engine():
    """Fresh minimal engine state (no window, no config writes)."""
    import pygame
    from py16 import particles, samples, state, tracker
    from py16.core import PALETTE

    state.screen = pygame.Surface((256, 224))
    state.screen.fill((0, 0, 0))
    state.sprite_sheet = pygame.Surface((256, 256))
    state.sprite_sheet.fill(PALETTE[0])
    state.sprite_sheet.set_colorkey(PALETTE[0])

    state.map_data = [[0] * 128 for _ in range(128)]
    state.map_layers = [[[0] * 128 for _ in range(128)] for _ in range(3)]
    state.sprite_flags = [0] * 1024

    state.pal_remap = list(range(256))
    state.transparent = {0}
    state.cam_x = 0
    state.cam_y = 0
    state.clip_rect = None
    state.frame_count = 0
    state.blend_mode = "normal"
    state.blend_alpha = 128
    state.font_cache = {}
    state.sfx_cache = {}
    state.keys = {}
    state.keys_prev = {}
    state.sound_enabled = pygame.mixer.get_init() is not None

    for attr in ("sfx_patches", "music_patterns", "music_tracks",
                 "audio_channels", "music_playing", "note_sound_cache",
                 "samples", "sample_play_cache"):
        if hasattr(state, attr):
            delattr(state, attr)
    tracker.init_tracker_state()
    samples.init_state()
    particles.particles_clear()
    state.particles_next_slot = 0

    state.cart_code = ""
    state.cart_code_file = None
    state.cart_meta = {}
    state.cart_code_sandboxed = True

    for attr in ("ce_lines", "ce_cur_row", "ce_cur_col", "ce_dirty",
                 "cart_update_fn", "cart_draw_fn", "cart_init_fn",
                 "viewport_clip", "cart_load_error", "bios_active",
                 "cart_stack", "next_cart_action"):
        if hasattr(state, attr):
            delattr(state, attr)

    state.controller_poll_enabled = False
    state.bios_active = False
    state.editor_mode = None


def _clear_session():
    _session.cart_path = None
    _session.cart_kind = None
    _session.init_fn = None
    _session.update_fn = None
    _session.draw_fn = None
    _session.cart_globals = None
    _session.injections = []
    _session.key_pins = {}
    _session.booted = False


def _frame_count():
    from py16 import state
    return int(getattr(state, "frame_count", 0))


def _require_booted():
    from py16 import state
    if not (_session.booted or getattr(state, "cart_draw_fn", None)):
        raise McpError("no cart loaded - call boot() first")


# ----------------------------------------------------------------------
# button names (input.KEYMAP + console-style aliases)
# ----------------------------------------------------------------------
def _keymap():
    from py16.input import KEYMAP
    return KEYMAP


def _button_aliases():
    return {"start": "enter", "select": "space"}


def _normalize_button(name):
    if not isinstance(name, str):
        raise McpError(f"button name must be a string, got {type(name).__name__}",
                       INVALID_PARAMS)
    n = name.strip().lower()
    n = _button_aliases().get(n, n)
    keymap = _keymap()
    if n not in keymap:
        valid = sorted(set(keymap) | set(_button_aliases()))
        raise McpError(f"unknown button {name!r}; valid: {', '.join(valid)}",
                       INVALID_PARAMS)
    return n


def _apply_injections():
    """Hold injected buttons for this frame, then count it down.

    The friendly key universe is rewritten every frame: queued
    input_inject() holds win over nothing, and state_set("keys.X") pins
    override injections for their button (pin = host-owned)."""
    from py16 import state
    held = set()
    for inj in _session.injections:
        held |= inj["codes"]
    keys = getattr(state, "keys", None)
    if keys is not None:
        for code in _keymap().values():
            if code in _session.key_pins:
                keys[code] = _session.key_pins[code]
            else:
                keys[code] = code in held
    keep = []
    for inj in _session.injections:
        inj["frames"] -= 1
        if inj["frames"] > 0:
            keep.append(inj)
    _session.injections = keep


# ----------------------------------------------------------------------
# JSON-safe value codec (reads normalize; writes validate)
# ----------------------------------------------------------------------
def _jsonify(v, depth=0):
    """Normalize a value to JSON-safe form. Raises McpError for
    surfaces/callables/modules: those are not state values."""
    import math
    if depth > 12:
        raise McpError("state value nests deeper than 12 levels", INVALID_PARAMS)
    if v is None or isinstance(v, (bool, int)):
        return v
    if isinstance(v, float):
        return v if math.isfinite(v) else 0.0
    if isinstance(v, str):
        return v
    if isinstance(v, (list, tuple)):
        return [_jsonify(x, depth + 1) for x in v]
    if isinstance(v, dict):
        return {str(k): _jsonify(x, depth + 1) for k, x in v.items()}
    if isinstance(v, (set, frozenset)):
        return sorted(str(x) for x in v)
    raise McpError(
        f"value is not JSON-safe ({type(v).__name__}); live surfaces, "
        f"callables and modules are not readable as state", INVALID_PARAMS)


def _is_protected(v):
    """Callables / modules / pygame surfaces must never be clobbered."""
    import types
    if callable(v) or isinstance(v, types.ModuleType):
        return True
    try:
        import pygame
        if isinstance(v, pygame.Surface):
            return True
    except Exception:
        pass
    return False


# ----------------------------------------------------------------------
# dotted-path state access
# ----------------------------------------------------------------------
# Friendly aliases -> real py16.state attribute segments. Everything
# else resolves as: `cart.*` -> the loaded cart's live globals;
# `keys`/`keys_prev` -> friendly button names; plain dotted paths ->
# py16.state attributes, dict keys and list indices.
_ALIASES = {
    "camera.x": ("cam_x",),
    "camera.y": ("cam_y",),
    "camera.clip": ("clip_rect",),
    "mouse.x": ("mouse_x",),
    "mouse.y": ("mouse_y",),
    "mouse.btn": ("mouse_btn",),
    "mouse.buttons": ("mouse_btn",),
}
_ALIAS_ROOTS = ("camera", "mouse", "screen")

# Engine-internal state roots that state_set() refuses (documented in
# docs/agent_api.md): live surfaces/caches, host instrumentation, cart
# identity, per-frame-regenerated input sets, editor/protocol plumbing.
_SET_DENIED_ROOTS = {
    "screen", "sprite_sheet", "clock", "font_cache", "sfx_cache",
    "note_sound_cache", "sample_play_cache", "frame_hook",
    "controller_poll_enabled", "max_frames",
    "cart_update_fn", "cart_draw_fn", "cart_init_fn",
    "cart_code", "cart_code_file", "cart_code_sandboxed", "cart_meta",
    "cart_stack", "next_cart_action", "cart_load_error",
    "controllers", "controller_to_player", "controller_is_gamepad",
    "gamepad_btn_state", "gamepad_btn_state_prev",
    "player_btn_state", "player_btn_state_prev",
    "editor_mode", "text_input", "text_input_seen", "dropped_files",
    "rec_active", "rec_frame_count", "rec_frames",
    "ce_lines", "ce_cur_row", "ce_cur_col", "ce_dirty", "ce_sel_anchor",
    "ce_last_mtime", "ce_status", "ce_status_color",
    "bios_active", "display_scale", "display_w", "display_h",
    "particles_next_slot",
}


def _split_path(path):
    if not isinstance(path, str) or not path.strip():
        raise McpError("path must be a non-empty string", INVALID_PARAMS)
    segs = path.split(".")
    if any(not s for s in segs):
        raise McpError(f"bad state path {path!r} (empty segment)", INVALID_PARAMS)
    if any(s.startswith("_") for s in segs):
        raise McpError(f"bad state path {path!r} (private/dunder segments "
                       f"are not accessible)", INVALID_PARAMS)
    return segs


def _cart_globals_or_raise():
    g = _session.cart_globals
    if g is None:
        from py16 import state
        fn = getattr(state, "cart_draw_fn", None)
        if fn is not None:
            g = getattr(fn, "__globals__", None)
    if g is None:
        raise McpError("no cart loaded - cart.* paths need a booted cart")
    return g


def _is_int_seg(seg):
    try:
        int(seg)
        return True
    except (TypeError, ValueError):
        return False


def _step_into(obj, seg, path):
    if isinstance(obj, dict):
        if seg in obj:
            return obj[seg]
        if _is_int_seg(seg):
            k = int(seg)
            if k in obj:
                return obj[k]
        raise McpError(f"unknown state path {path!r} (no key {seg!r})",
                       INVALID_PARAMS)
    if isinstance(obj, (list, tuple)):
        if not _is_int_seg(seg):
            raise McpError(f"unknown state path {path!r} "
                           f"({seg!r} is not a list index)", INVALID_PARAMS)
        i = int(seg)
        if not -len(obj) <= i < len(obj):
            raise McpError(f"unknown state path {path!r} (index {i} out of "
                           f"range, len {len(obj)})", INVALID_PARAMS)
        return obj[i]
    if hasattr(obj, seg):
        return getattr(obj, seg)
    raise McpError(f"unknown state path {path!r} (no {seg!r} on "
                   f"{type(obj).__name__})", INVALID_PARAMS)


def _keys_view(d):
    """state.keys-style dict -> friendly {button: held} view."""
    out = {name: bool(d.get(code, False)) for name, code in _keymap().items()}
    for k, v in d.items():
        if k not in _keymap().values():
            out[f"key_{int(k)}"] = bool(v)
    return out


def _key_seg(seg):
    n = _normalize_button(seg)          # aliases + KEYMAP names
    return _keymap()[n]


def _resolve_root(path):
    """Map a dotted path to (root_object, remaining_segments).

    Handles the alias table, the cart.* namespace and the friendly
    keys/keys_prev views; everything else roots at py16.state."""
    segs = _split_path(path)
    if path in _ALIASES:
        from py16 import state as st
        return st, list(_ALIASES[path])
    first = segs[0]
    if first in _ALIAS_ROOTS and path not in _ALIASES:
        if first == "screen":
            raise McpError("state.screen is a live surface - use screenshot() "
                           "for pixels, or screen.width/screen.height",
                           INVALID_PARAMS)
        usable = sorted(k for k in _ALIASES if k.startswith(first + "."))
        raise McpError(f"{path!r} is not a state path; {first}.* aliases: "
                       f"{', '.join(usable)}", INVALID_PARAMS)
    if first == "cart":
        if len(segs) == 1:
            return _cart_globals_or_raise(), []
        return _cart_globals_or_raise(), segs[1:]
    if first in ("keys", "keys_prev"):
        from py16 import state as st
        d = getattr(st, first)
        if len(segs) == 1:
            return _KEYS_SENTINEL, [first]
        return d, [_key_seg(segs[1])] + segs[2:]
    from py16 import state as st
    return st, segs


class _KeysView:
    """Sentinel root: get() renders the friendly keys mapping."""


_KEYS_SENTINEL = _KeysView()


def state_get(path):
    """Read a value from live engine/cart state by dotted path.

    Common paths: `frame_count`, `camera.x`, `camera.y`, `keys`, `keys.up`,
    `mouse.x`, `blend_mode`, `cam_x`, `map_data.<y>.<x>`, and `cart.<name>`
    for the loaded cart's live globals (e.g. pong: `cart.score`,
    `cart.bx`). `cart` alone lists the cart's JSON-safe globals.
    Returns {"ok", "path", "value"}; values are JSON-safe (non-finite
    floats normalize to 0.0)."""
    root, segs = _resolve_root(path)
    if root is _KEYS_SENTINEL:
        from py16 import state as st
        return {"ok": True, "path": path,
                "value": _keys_view(getattr(st, segs[0]))}
    if not segs:
        # bare `cart` -> introspect the cart's JSON-safe globals
        if path == "cart":
            g = _cart_globals_or_raise()
            out = {}
            for k in sorted(g):
                if k.startswith("_"):
                    continue
                try:
                    out[k] = _jsonify(g[k])
                except McpError:
                    continue            # skip functions/modules/surfaces
            return {"ok": True, "path": path, "value": out}
        raise McpError(f"state path {path!r} resolves to a container - use "
                       f"{path}.<member> (or `cart` to list cart globals)",
                       INVALID_PARAMS)
    value = root
    for seg in segs:
        value = _step_into(value, seg, path)
    return {"ok": True, "path": path, "value": _jsonify(value)}


def _resolve_set_target(path):
    """Return (container, key) for the final segment of path.

    Enforces the documented state_set policy: engine-internal roots are
    denied, private segments are denied, callables/modules/surfaces are
    never overwritten, and root-level engine attributes must already
    exist (no inventing engine internals)."""
    root, segs = _resolve_root(path)
    if root is _KEYS_SENTINEL:
        raise McpError(f"set individual buttons, e.g. {path}.up "
                       f"(or use input_inject)", INVALID_PARAMS)
    if not segs:
        raise McpError(f"state path {path!r} resolves to a container",
                       INVALID_PARAMS)
    first = path.split(".")[0]
    if first in _SET_DENIED_ROOTS:
        raise McpError(f"state_set: {first!r} is engine-internal and not "
                       f"settable (see docs/agent_api.md for the policy)",
                       INVALID_PARAMS)
    container = root
    for seg in segs[:-1]:
        container = _step_into(container, seg, path)
    key = segs[-1]
    if isinstance(container, dict):
        if key in container:
            pass
        elif _is_int_seg(key) and int(key) in container:
            key = int(key)
        elif isinstance(root, dict):
            pass                    # cart globals / map-like: new keys OK
        else:
            pass                    # other dicts (e.g. keys view): new key OK
    elif isinstance(container, (list, tuple)):
        if isinstance(container, tuple):
            raise McpError(f"state_set: {path!r} lands in a tuple "
                           f"(immutable)", INVALID_PARAMS)
        if not _is_int_seg(key):
            raise McpError(f"state_set: {path!r} ({key!r} is not a list "
                           f"index)", INVALID_PARAMS)
        key = int(key)
        if not 0 <= key < len(container):
            raise McpError(f"state_set: index {key} out of range "
                           f"(len {len(container)}); lists do not grow",
                           INVALID_PARAMS)
    else:
        # attribute container: only existing attributes, never dunders
        if not hasattr(container, key):
            raise McpError(f"state_set: unknown state path {path!r} "
                           f"(no {key!r} on {type(container).__name__})",
                           INVALID_PARAMS)
    return container, key


def state_set(path, value):
    """Write a value into live engine/cart state by dotted path.

    Documented open surface with safety rails (see docs/agent_api.md):
    JSON-safe values only; private/dunder segments denied; callables,
    modules and surfaces never overwritten; engine-internal roots
    (screen, sprite_sheet, caches, cart fns, frame_hook, ...) denied;
    root-level engine attributes must already exist. `cart.*` writes go
    to the loaded cart's live globals (e.g. `cart.score` = [5, 0]).
    `keys.<button>` takes true/false (a PIN that survives step() and
    overrides input_inject) or null (unpin). Returns {"ok", "path",
    "value"} (the normalized value written)."""
    norm = _jsonify(value)             # validate + normalize first
    if isinstance(path, str) and path.startswith("keys."):
        return _pin_key(path, norm)
    container, key = _resolve_set_target(path)
    old = container.get(key) if isinstance(container, dict) \
        else getattr(container, key, None) if not isinstance(container, list) \
        else container[key]
    if _is_protected(old):
        raise McpError(f"state_set: refusing to overwrite {path!r} "
                       f"({type(old).__name__} - callables/modules/surfaces "
                       f"are not state)", INVALID_PARAMS)
    if isinstance(container, dict):
        container[key] = norm
    elif isinstance(container, list):
        container[key] = norm
    else:
        setattr(container, key, norm)
    return {"ok": True, "path": path, "value": norm}


def _pin_key(path, norm):
    """keys.<button> = true/false pins that button (survives step(),
    overrides input_inject); null unpins it."""
    from py16 import state
    name = path.split(".", 1)[1]
    code = _key_seg(name)              # validates name (aliases accepted)
    if norm is None:
        _session.key_pins.pop(code, None)
        applied = False
    elif isinstance(norm, bool):
        _session.key_pins[code] = norm
        applied = norm
    else:
        raise McpError(f"state_set: {path!r} takes true/false (pin) or "
                       f"null (unpin), not {type(norm).__name__}",
                       INVALID_PARAMS)
    keys = getattr(state, "keys", None)
    if keys is not None:
        keys[code] = applied
    return {"ok": True, "path": path, "value": norm}


# ----------------------------------------------------------------------
# Luna-contract methods
# ----------------------------------------------------------------------
def reset():
    """Fresh engine state, cart unloaded (frame_count = 0)."""
    _ensure_pygame()
    _reset_engine()
    _clear_session()
    return {"ok": True, "frame_count": 0}


def boot(cart_path):
    """Init the engine headless and boot a cart.

    .py carts run via runpy with py16.run() intercepted to capture their
    init/update/draw (like scripts/snapshot_determinism_proof.py); .p16/
    .pdf engine carts load through cart_runtime (M3 sandboxed). init() is
    called as part of boot. Returns {"ok", "cart", "cart_type",
    "frame_count"}."""
    if not isinstance(cart_path, str) or not cart_path.strip():
        raise McpError("boot: cart_path must be a non-empty string",
                       INVALID_PARAMS)
    path = os.path.abspath(cart_path)
    if not os.path.exists(path):
        raise McpError(f"boot: cart not found: {path}")
    _ensure_pygame()
    _reset_engine()
    _clear_session()

    lower = path.lower()
    if lower.endswith((".p16", ".pdf")):
        _boot_engine_cart(path)
        kind = "engine"
    else:
        _boot_py_cart(path)
        kind = "py"

    _session.cart_path = path
    _session.cart_kind = kind
    _session.booted = True
    return {"ok": True, "cart": path, "cart_type": kind,
            "frame_count": _frame_count()}


def _boot_py_cart(path):
    """runpy-with-captured-fns boot (proof-script mechanics)."""
    import runpy
    import py16
    from py16 import core, state

    captured = {}

    def _capture(update_func=None, draw_func=None, init_func=None, **_kw):
        captured["init"] = init_func
        captured["update"] = update_func
        captured["draw"] = draw_func

    old_py_run, old_core_run = py16.run, core.run
    py16.run = _capture
    core.run = _capture
    try:
        runpy.run_path(path, run_name="__main__")
    except SystemExit:
        pass
    except Exception as e:
        raise McpError(f"boot: cart raised during load: "
                       f"{type(e).__name__}: {e}")
    finally:
        py16.run = old_py_run
        core.run = old_core_run

    draw = captured.get("draw")
    if not callable(draw):
        raise McpError("boot: cart never called py16.run(update, draw, ...)")
    update = captured.get("update")
    init = captured.get("init")

    # Host-driven external .py: code stays OUT of the sandbox zone so
    # snapshot/restore never re-execs it (the live fns keep running).
    try:
        with open(path, "r", encoding="utf-8") as f:
            state.cart_code = f.read()
    except OSError:
        state.cart_code = ""
    state.cart_code_file = path
    state.cart_code_sandboxed = False
    state.cart_update_fn = update
    state.cart_draw_fn = draw
    state.cart_init_fn = init

    _session.init_fn = init if callable(init) else None
    _session.update_fn = update
    _session.draw_fn = draw
    _session.cart_globals = draw.__globals__

    if _session.init_fn is not None:
        try:
            _session.init_fn()
        except Exception as e:
            raise McpError(f"boot: cart init() raised: {type(e).__name__}: {e}")


def _boot_engine_cart(path):
    """Engine-cart boot through cart_runtime (M3 sandbox + init())."""
    from py16 import cart_runtime, code_editor, state

    code_editor._ensure_state()
    try:
        cart_runtime._load_cart_file(path)
    except Exception as e:
        raise McpError(f"boot: cart load failed: {type(e).__name__}: {e}")

    update = getattr(state, "cart_update_fn", None)
    draw = getattr(state, "cart_draw_fn", None)
    if not callable(draw):
        raise McpError("boot: cart has no draw() after load")
    _session.init_fn = getattr(state, "cart_init_fn", None)
    _session.update_fn = update
    _session.draw_fn = draw
    _session.cart_globals = draw.__globals__
    # init() already ran inside execute_code() - do not double-call.


def step(n=1):
    """Advance n frames via py16.step() (n <= 100000).

    Returns {"ok", "frames", "frame_count", "running"}; `running` turns
    False as soon as a frame signals quit (window close / ESC /
    QuitRequested), and the loop stops early."""
    _require_booted()
    if isinstance(n, bool) or not isinstance(n, int):
        raise McpError(f"step: n must be an integer, got {type(n).__name__}",
                       INVALID_PARAMS)
    if not 0 <= n <= STEP_MAX:
        raise McpError(f"step: n must be 0..{STEP_MAX}", INVALID_PARAMS)

    from py16 import core
    before = _frame_count()
    running = True
    for _ in range(n):
        _apply_injections()
        running = bool(core.step())
        if not running:
            break
    return {"ok": True, "frames": _frame_count() - before,
            "frame_count": _frame_count(), "running": running}


def screenshot(path=None):
    """Base64 PNG of the 256x224 logic screen; optional `path` also
    saves the PNG to disk. Returns {"ok", "width", "height",
    "frame_count", "png_base64"} (png_base64 decodes to \\x89PNG...)."""
    import base64
    import io
    import pygame
    from py16 import state

    screen = getattr(state, "screen", None)
    if screen is None:
        raise McpError("screenshot: no screen (call boot() or reset() first)")
    buf = io.BytesIO()
    pygame.image.save(screen, buf, "mcp.png")
    if path:
        try:
            pygame.image.save(screen, path)
        except Exception as e:
            raise McpError(f"screenshot: cannot write {path!r}: {e}")
    return {"ok": True, "width": screen.get_width(),
            "height": screen.get_height(), "frame_count": _frame_count(),
            "png_base64": base64.b64encode(buf.getvalue()).decode("ascii")}


def input_inject(buttons, frames=1):
    """Hold buttons for the next `frames` step() calls (default 1).

    `buttons` is one name or a list: up/down/left/right/z/x/a/s/w/d/q/e/
    space/enter/shift (aliases: start=enter, select=space). Overlapping
    injections stack; released automatically afterwards. Returns
    {"ok", "buttons", "frames"}."""
    _require_booted()
    if isinstance(buttons, str):
        buttons = [buttons]
    if not isinstance(buttons, (list, tuple)) or not buttons:
        raise McpError("input_inject: buttons must be a name or non-empty "
                       "list of names", INVALID_PARAMS)
    if isinstance(frames, bool) or not isinstance(frames, int):
        raise McpError(f"input_inject: frames must be an integer, got "
                       f"{type(frames).__name__}", INVALID_PARAMS)
    if not 1 <= frames <= INJECT_FRAMES_MAX:
        raise McpError(f"input_inject: frames must be 1..{INJECT_FRAMES_MAX}",
                       INVALID_PARAMS)
    names = [_normalize_button(b) for b in buttons]
    codes = {_keymap()[n] for n in names}
    _session.injections.append({"codes": codes, "frames": frames})
    return {"ok": True, "buttons": names, "frames": frames}


def snapshot():
    """Full machine state as a JSON-safe dict (M4 py16.snapshot()).

    Returns {"ok", "snapshot": {...}} - the snapshot is the exact M4
    data contract (snapshot_version 1, JSON round-trip safe)."""
    _ensure_pygame()
    from py16 import state
    if getattr(state, "screen", None) is None:
        _reset_engine()
    import py16
    snap = py16.snapshot()
    return {"ok": True, "snapshot": snap}


def restore(snap):
    """Restore machine state from a snapshot (M4 py16.restore()).

    `snap` is a dict previously returned by snapshot(). Machine state
    (frame_count, RNG, palette, sprites, maps, camera, input, tracker,
    particles, screen) is restored exactly; init() is NOT called. A
    host-driven .py cart keeps its live functions/globals (re-bound
    here, the documented M4 pass-through); sandboxed engine carts
    re-exec their code string. Pending input_inject() calls are
    cleared. Returns {"ok", "frame_count"}."""
    if not isinstance(snap, dict):
        raise McpError("restore: snap must be the object returned by "
                       "snapshot()", INVALID_PARAMS)
    if "snapshot_version" not in snap:
        raise McpError("restore: snap has no snapshot_version field",
                       INVALID_PARAMS)
    _ensure_pygame()
    import py16
    from py16 import state
    if getattr(state, "screen", None) is None:
        _reset_engine()
    try:
        py16.restore(snap)
    except Exception as e:
        raise McpError(f"restore: {type(e).__name__}: {e}")

    # Host-driven .py cart: restore() cleared the engine-side bindings
    # (sandboxed=False code is never re-exec'd) - re-supply the live
    # fns so the SAME cart namespace continues (M4 documented model).
    if _session.cart_kind == "py" and _session.draw_fn is not None:
        state.cart_update_fn = _session.update_fn
        state.cart_draw_fn = _session.draw_fn
        state.cart_init_fn = _session.init_fn
    elif getattr(state, "cart_draw_fn", None) is not None and \
            _session.cart_globals is None:
        _session.cart_globals = state.cart_draw_fn.__globals__

    _session.injections = []
    _session.key_pins = {}
    return {"ok": True, "frame_count": _frame_count()}


# ----------------------------------------------------------------------
# cart / audio authoring tools (F5 save, SFX+music data, WAV previews)
# ----------------------------------------------------------------------
def _want_int(tool, name, value, lo, hi):
    """Tool-boundary integer validation (bools are not ints here)."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise McpError(f"{tool}: {name} must be an integer, got "
                       f"{type(value).__name__}", INVALID_PARAMS)
    if not lo <= value <= hi:
        raise McpError(f"{tool}: {name} must be {lo}..{hi}", INVALID_PARAMS)
    return value


def _want_number(tool, name, value, lo, hi):
    """Tool-boundary number validation (bools are not numbers here)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise McpError(f"{tool}: {name} must be a number, got "
                       f"{type(value).__name__}", INVALID_PARAMS)
    if not lo <= value <= hi:
        raise McpError(f"{tool}: {name} must be {lo}..{hi}", INVALID_PARAMS)
    return value


def _want_ref(tool, name, value, hi):
    """An id 0..hi, or the 255 'empty' marker (SFX_EMPTY / NOTE_EMPTY)."""
    v = _want_int(tool, name, value, 0, 255)
    if v > hi and v != 255:
        raise McpError(f"{tool}: {name} must be 0..{hi} (or 255 = empty)",
                       INVALID_PARAMS)
    return v


def _want_path(tool, path):
    if not isinstance(path, str) or not path.strip():
        raise McpError(f"{tool}: path must be a non-empty string",
                       INVALID_PARAMS)
    return os.path.abspath(os.path.expanduser(path))


def _ensure_audio_tables():
    """Live tracker/samples data for the authoring tools. Standalone-
    friendly like snapshot(): bootstrap a fresh engine if nothing has
    run yet; a booted session's data is edited in place."""
    _ensure_pygame()
    from py16 import state
    if getattr(state, "screen", None) is None:
        _reset_engine()
    from py16 import samples, tracker
    tracker.init_tracker_state()
    samples.init_state()


def cart_save(path=None):
    """Save the currently booted cart via cart.save_cart: a .p16 JSON
    cart plus the <name>.sheet.png sidecar.

    `path` is the destination; the default mirrors the engine's F5
    logic (core._derive_cart_save_path): beside the cart source with the
    extension replaced by .p16, or <carts_dir>/untitled.p16 for carts
    without a file. Returns {"ok", "path"} (resolved absolute path)."""
    _require_booted()
    from py16 import cart as _cart
    if path is None:
        from py16 import core
        out = os.path.abspath(core._derive_cart_save_path(".p16"))
    else:
        out = _want_path("cart_save", path)
    try:
        _cart.save_cart(out)
    except Exception as e:
        raise McpError(f"cart_save: cannot write {out!r}: {e}")
    return {"ok": True, "path": out}


_SFX_PATCH_FIELDS = ("speed", "loop_start", "loop_end", "attack_ms",
                     "decay_ms", "sustain", "release_ms", "pulse_width",
                     "notes")
_SFX_ENV_FIELDS = ("attack_ms", "decay_ms", "sustain", "release_ms",
                   "pulse_width", "loop_start", "loop_end")


def _validated_sfx_patch(patch):
    """Validate + normalize a full SFX patch dict against the
    make_empty_sfx() schema (py16.sfx_data): speed 1..32, loop_start
    0..31, loop_end 0..32, attack_ms 0..200, decay_ms 0..500, sustain
    0.0..1.0, release_ms 0..500, pulse_width 0.0..1.0, and exactly
    NOTES_PER_SFX note cells of [note 0..63|255, inst 0..23, vol 0..7,
    fx 0..7]. Missing fields take make_empty_sfx() defaults; cells
    normalize to tuples (the engine's live representation)."""
    from py16 import sfx_data
    if not isinstance(patch, dict):
        raise McpError("sfx_set: patch must be an object", INVALID_PARAMS)
    unknown = [k for k in patch if k not in _SFX_PATCH_FIELDS]
    if unknown:
        raise McpError(f"sfx_set: unknown patch field(s): "
                       f"{', '.join(sorted(map(str, unknown)))}",
                       INVALID_PARAMS)
    out = sfx_data.make_empty_sfx()
    out["speed"] = _want_int("sfx_set", "speed",
                            patch.get("speed", out["speed"]), 1, 32)
    out["loop_start"] = _want_int("sfx_set", "loop_start",
                                 patch.get("loop_start", out["loop_start"]),
                                 0, 31)
    out["loop_end"] = _want_int("sfx_set", "loop_end",
                               patch.get("loop_end", out["loop_end"]), 0, 32)
    out["attack_ms"] = _want_int("sfx_set", "attack_ms",
                                patch.get("attack_ms", out["attack_ms"]),
                                0, 200)
    out["decay_ms"] = _want_int("sfx_set", "decay_ms",
                               patch.get("decay_ms", out["decay_ms"]), 0, 500)
    out["sustain"] = _want_number("sfx_set", "sustain",
                                 patch.get("sustain", out["sustain"]),
                                 0.0, 1.0)
    out["release_ms"] = _want_int("sfx_set", "release_ms",
                                 patch.get("release_ms", out["release_ms"]),
                                 0, 500)
    out["pulse_width"] = _want_number("sfx_set", "pulse_width",
                                     patch.get("pulse_width",
                                               out["pulse_width"]), 0.0, 1.0)
    if "notes" in patch:
        cells = patch["notes"]
        if not isinstance(cells, (list, tuple)) or \
                len(cells) != sfx_data.NOTES_PER_SFX:
            raise McpError(f"sfx_set: notes must be a list of "
                           f"{sfx_data.NOTES_PER_SFX} cells of "
                           f"[note, inst, vol, fx]", INVALID_PARAMS)
        norm = []
        for i, cell in enumerate(cells):
            if not isinstance(cell, (list, tuple)) or len(cell) != 4:
                raise McpError(f"sfx_set: notes[{i}] must be "
                               f"[note, inst, vol, fx]", INVALID_PARAMS)
            norm.append((
                _want_ref("sfx_set", f"notes[{i}].note", cell[0], 63),
                _want_int("sfx_set", f"notes[{i}].inst", cell[1], 0,
                          sfx_data.INST_SAMPLE_LAST),
                _want_int("sfx_set", f"notes[{i}].vol", cell[2], 0, 7),
                _want_int("sfx_set", f"notes[{i}].fx", cell[3], 0, 7),
            ))
        out["notes"] = norm
    return out


def _patch_from_notes_text(spec):
    """Expand a {notes_text, inst?, vol?, speed?, envelope?...} authoring
    object through sfx_data.sfx_from_notes() into a full patch."""
    from py16 import sfx_data
    allowed = {"notes_text", "inst", "vol", "speed"} | set(_SFX_ENV_FIELDS)
    unknown = [k for k in spec if k not in allowed]
    if unknown:
        raise McpError(f"sfx_set: unknown patch field(s): "
                       f"{', '.join(sorted(map(str, unknown)))}",
                       INVALID_PARAMS)
    text = spec["notes_text"]
    if not isinstance(text, str):
        raise McpError("sfx_set: notes_text must be a string", INVALID_PARAMS)
    args = {}
    for k in ("inst", "vol", "speed"):
        if k in spec:
            args[k] = spec[k]
    env = {k: spec[k] for k in _SFX_ENV_FIELDS if k in spec}
    try:
        return sfx_data.sfx_from_notes(text, **args, **env)
    except ValueError as e:
        raise McpError(f"sfx_set: {e}", INVALID_PARAMS)


def sfx_set(patch_id, patch):
    """Replace SFX patch `patch_id` (0..63) in the live tracker data.

    `patch` is either a full patch object (validated against the
    make_empty_sfx() schema: 32 note cells of [note, inst, vol, fx] plus
    speed/loop/envelope fields) or an object carrying `notes_text` (a
    note string for sfx_data.notes()) plus optional inst/vol/speed/
    envelope fields, expanded via sfx_data.sfx_from_notes(). Returns
    {"ok": true}."""
    _ensure_audio_tables()
    pid = _want_int("sfx_set", "patch_id", patch_id, 0, 63)
    if not isinstance(patch, dict):
        raise McpError("sfx_set: patch must be an object", INVALID_PARAMS)
    if "notes_text" in patch and "notes" in patch:
        raise McpError("sfx_set: patch must carry either `notes` or "
                       "`notes_text`, not both", INVALID_PARAMS)
    if "notes_text" in patch:
        built = _patch_from_notes_text(patch)
    elif "notes" in patch:
        built = patch
    else:
        raise McpError("sfx_set: patch must carry either `notes` (full "
                       "patch object) or `notes_text` (note string)",
                       INVALID_PARAMS)
    from py16 import state
    state.sfx_patches[pid] = _validated_sfx_patch(built)
    # No cache purge - the F3 SFX editor (editors_audio) does none
    # either: state.sfx_cache / state.note_sound_cache are keyed by
    # synthesis parameters, so a replaced patch only ever produces new
    # cache keys (its sounds rebuild on demand), never a stale Sound.
    return {"ok": True}


def music_set(kind, id, data):
    """Write one music slot in the live tracker data.

    kind "pattern": id 0..63, data = {"channels": [4 ints, each an SFX
    patch id 0..63 or 255 = empty], "loop": bool, "stop": bool}.
    kind "track": id 0..7, data = a list of pattern ids (ints 0..63).
    Returns {"ok": true}."""
    _ensure_audio_tables()
    from py16 import state, sfx_data
    if kind == "pattern":
        pid = _want_int("music_set", "id", id, 0, sfx_data.NUM_PATTERNS - 1)
        if not isinstance(data, dict):
            raise McpError("music_set: pattern data must be an object "
                           "{channels, loop, stop}", INVALID_PARAMS)
        unknown = [k for k in data if k not in ("channels", "loop", "stop")]
        if unknown:
            raise McpError(f"music_set: unknown pattern field(s): "
                           f"{', '.join(sorted(map(str, unknown)))}",
                           INVALID_PARAMS)
        chans = data.get("channels")
        if not isinstance(chans, (list, tuple)) or \
                len(chans) != sfx_data.CHANNELS_PER_PAT:
            raise McpError(f"music_set: channels must be a list of "
                           f"{sfx_data.CHANNELS_PER_PAT} SFX ids (0..63 or "
                           f"{sfx_data.SFX_EMPTY} = empty)", INVALID_PARAMS)
        flags = {}
        for flag in ("loop", "stop"):
            v = data.get(flag, False)
            if not isinstance(v, bool):
                raise McpError(f"music_set: {flag} must be true or false",
                               INVALID_PARAMS)
            flags[flag] = v
        state.music_patterns[pid] = {
            "channels": [_want_ref("music_set", f"channels[{i}]", c,
                                   sfx_data.NUM_SFX - 1)
                         for i, c in enumerate(chans)],
            "loop": flags["loop"],
            "stop": flags["stop"],
        }
        return {"ok": True}
    if kind == "track":
        tid = _want_int("music_set", "id", id, 0, sfx_data.NUM_TRACKS - 1)
        if not isinstance(data, (list, tuple)):
            raise McpError("music_set: track data must be a list of "
                           "pattern ids (ints 0..63)", INVALID_PARAMS)
        state.music_tracks[tid] = [
            _want_int("music_set", f"data[{i}]", p, 0,
                      sfx_data.NUM_PATTERNS - 1)
            for i, p in enumerate(data)]
        return {"ok": True}
    raise McpError("music_set: kind must be \"pattern\" (id 0..63) or "
                   "\"track\" (id 0..7)", INVALID_PARAMS)


def sfx_render_preview(patch_id, path):
    """Render SFX patch `patch_id` (0..63) to a WAV file at `path`
    (44100 Hz, mono, 16-bit) via tracker.sfx_write_wav - no mixer
    involvement, so it works under the SDL dummy drivers. Returns
    {"ok", "path"} (resolved absolute path)."""
    _ensure_audio_tables()
    from py16 import state, tracker
    pid = _want_int("sfx_render_preview", "patch_id", patch_id, 0, 63)
    out = _want_path("sfx_render_preview", path)
    try:
        tracker.sfx_write_wav(state.sfx_patches[pid], out)
    except (OSError, ValueError) as e:
        raise McpError(f"sfx_render_preview: cannot write {out!r}: {e}")
    return {"ok": True, "path": out}


def sample_set(slot, path):
    """Load an audio sample (.ogg/.wav, <= 256 KB) into sample slot
    0..15 via samples.sample_set (the slot's pitch-shifted Sound cache
    is purged there). Returns {"ok", "slot", "path", "name", "format",
    "base_note"}."""
    _ensure_audio_tables()
    from py16 import samples
    s = _want_int("sample_set", "slot", slot, 0, samples.NUM_SAMPLES - 1)
    src = _want_path("sample_set", path)
    try:
        info = samples.sample_set(s, src)
    except FileNotFoundError:
        raise McpError(f"sample_set: file not found: {src}")
    except ValueError as e:
        raise McpError(f"sample_set: {e}", INVALID_PARAMS)
    return {"ok": True, "slot": s, "path": src,
            "name": info.get("name", ""),
            "format": info.get("format"),
            "base_note": info.get("base_note")}


# ----------------------------------------------------------------------
# asset generation (local SD art via py16.artgen -> file artifacts)
# ----------------------------------------------------------------------
def art_generate(prompt, style="sprite", frames=1, seed=0, out_dir=None,
                 backend="auto"):
    """Generate stable-diffusion art at the sprite-sheet seam through
    the artgen pipeline (bg-removal -> grid-snap -> quantize).

    `style` is "sprite" (16x16 psd16 props), "hero" (64x64 sdxl) or
    "icon" (psd16, 32x32 .p16img); `frames` 1..32 renders a
    reproducible batch (frame i derives from seed+i); `seed` is a
    non-negative integer (the diffusion driver rejects negatives). `backend` is "fake" (deterministic placeholder art for
    CI/smoke), "subprocess" (scripts/art_sd_driver.py in the
    PY16_SD_VENV venv), "server" is not in this tool's enum (use
    'auto' with PY16_SD_SERVER for the LAN server path) or "auto"
    (a configured SD server first - env PY16_SD_SERVER, detected via
    py16.artserver - then the subprocess when available, else a loud
    error naming both setup options - never a silent fallback to fake
    art). Artifacts land in a deterministic
    art_<16-hex> subdirectory of `out_dir` (default ~/.py16/art/; the
    sha256 covers prompt|style|frames|seed, re-runs overwrite):
    frame_%02d.png candidates (0-based), sheet.png (256x256, cels
    row-major from slot 0) and, for style "icon", icon.p16img.
    Returns {"ok", "model", "size", "frames", "sheet", "p16img"} with
    absolute paths (p16img null except for "icon"). Writes files only -
    no engine state, works without a booted cart."""
    import hashlib

    from py16 import artgen

    if not isinstance(prompt, str) or not prompt.strip():
        raise McpError("art_generate: prompt must be a non-empty string",
                       INVALID_PARAMS)
    if not isinstance(style, str) or style not in artgen.STYLES:
        raise McpError("art_generate: style must be one of: "
                       + ", ".join(sorted(artgen.STYLES)), INVALID_PARAMS)
    frames = _want_int("art_generate", "frames", frames, 1, 32)
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise McpError(f"art_generate: seed must be an integer, got "
                       f"{type(seed).__name__}", INVALID_PARAMS)
    if seed < 0:
        raise McpError(f"art_generate: seed must be >= 0, got {seed}",
                       INVALID_PARAMS)
    if out_dir is not None and (not isinstance(out_dir, str)
                                or not out_dir.strip()):
        raise McpError("art_generate: out_dir must be a non-empty string "
                       "or null", INVALID_PARAMS)
    if not isinstance(backend, str) or \
            backend not in ("auto", "fake", "subprocess"):
        raise McpError('art_generate: backend must be "auto", "fake" or '
                       '"subprocess"', INVALID_PARAMS)

    if backend == "fake":
        be = artgen.FakeBackend()
    else:
        be = None
        if backend == "auto":
            # a configured SD server (PY16_SD_SERVER, reachable) is an
            # equal, preferred option before the local driver path
            server_url = os.environ.get("PY16_SD_SERVER") or ""
            if server_url and artgen.detect_server(server_url):
                try:
                    be = artgen.ServerBackend(server_url)
                except RuntimeError as e:
                    raise McpError(f"art_generate: SD server error: {e}")
        if be is None:
            be = artgen.SubprocessBackend()
            if not be.available():
                # docs/agent_api.md policy: fail loudly, never a silent
                # fallback to fake art - agents must know when they got
                # no real art.
                raise McpError(
                    "art_generate: SD backend unavailable.\n"
                    + artgen.NO_BACKEND_MESSAGE
                    + "\n'auto' never silently falls back to fake art: "
                    "agents must know when they got no real art")

    spec = artgen.STYLES[style]
    model, size = spec["model"], spec["size"]
    request = {"model": model, "prompt": prompt, "negative": "",
               "width": size, "height": size, "frames": frames,
               "seed": seed, "steps": 32, "cfg": 1.5, "anchor": "none"}
    root = (os.path.abspath(os.path.expanduser(out_dir))
            if out_dir is not None
            else os.path.abspath(os.path.expanduser("~/.py16/art")))
    tag = hashlib.sha256(
        f"{prompt}|{style}|{frames}|{seed}".encode("utf-8")).hexdigest()[:16]
    sub = os.path.join(root, f"art_{tag}")
    try:
        os.makedirs(sub, exist_ok=True)
    except OSError as e:
        raise McpError(f"art_generate: cannot write {sub!r}: {e}")
    try:
        cand = artgen.generate(request, backend=be)
    except McpError:
        raise
    except Exception as e:
        raise McpError(f"art_generate: generation failed: {e}")
    if len(cand) != frames:
        raise McpError(f"art_generate: generation failed: backend "
                       f"returned {len(cand)} frames, expected {frames}")
    measured = cand[0].size[0] if cand else size
    frame_paths = []
    sheet_path = os.path.join(sub, "sheet.png")
    icon_path = None
    try:
        for i, img in enumerate(cand):
            fp = os.path.join(sub, "frame_%02d.png" % i)
            img.save(fp)
            frame_paths.append(fp)
        artgen.write_sheet_png(cand, sheet_path, sprite_start=0)
        if style == "icon":
            icon_path = os.path.join(sub, "icon.p16img")
            artgen.write_p16img(cand[0], icon_path)
    except McpError:
        raise
    except Exception as e:
        raise McpError(f"art_generate: cannot write {sub!r}: {e}")
    return {"ok": True, "model": model, "size": measured,
            "frames": frame_paths, "sheet": sheet_path,
            "p16img": icon_path}


# ----------------------------------------------------------------------
# art pipeline tools (sprite literals, sheet PNG I/O, named anims)
# ----------------------------------------------------------------------
def _ensure_art_tables():
    """Live sprite-sheet / anims data for the art tools. Standalone-
    friendly like _ensure_audio_tables(): bootstrap a fresh engine if
    nothing has run yet; a booted session's data is edited in place."""
    _ensure_pygame()
    from py16 import state
    if getattr(state, "screen", None) is None:
        _reset_engine()
    from py16 import anims
    anims._table()          # lazily create state.anims (never wipes)


def sprite_set(sprite_id, grid, colors=None):
    """Paint sprite `sprite_id`'s cel from a character-grid literal
    (sprites.sprite): `grid` is an array of equal-length row strings or
    one whitespace/newline-split string, one char per pixel ('.' keeps
    the existing pixel); `colors` maps char -> palette index 0..255
    (default: hex digits 0-9/a-f -> palette 0-15). Grids up to 64x64
    spill across adjacent slots; the literal validates before writing.
    Returns {"ok", "sprite_id"}."""
    _ensure_art_tables()
    sid = _want_int("sprite_set", "sprite_id", sprite_id, 0, 1023)
    if not isinstance(grid, (str, list, tuple)):
        raise McpError(f"sprite_set: grid must be a string or an array of "
                       f"row strings, got {type(grid).__name__}",
                       INVALID_PARAMS)
    if colors is not None and not isinstance(colors, dict):
        raise McpError("sprite_set: colors must be an object of char -> "
                       "palette index", INVALID_PARAMS)
    from py16 import sprites
    try:
        sid = sprites.sprite(sid, grid, colors)
    except ValueError as e:
        raise McpError(f"sprite_set: {e}", INVALID_PARAMS)
    return {"ok": True, "sprite_id": sid}


def sprite_fill(sprite_id, color_index=0):
    """Fill sprite `sprite_id`'s 8x8 cel with palette `color_index`
    (0..255) via sset at its sheet slot ((id%32)*8, (id//32)*8).
    Returns {"ok", "sprite_id"}."""
    _ensure_art_tables()
    sid = _want_int("sprite_fill", "sprite_id", sprite_id, 0, 1023)
    ci = _want_int("sprite_fill", "color_index", color_index, 0, 255)
    from py16 import sprites
    from py16.core import SPRITES_PER_ROW, SPRITE_PIX
    sx = (sid % SPRITES_PER_ROW) * SPRITE_PIX
    sy = (sid // SPRITES_PER_ROW) * SPRITE_PIX
    for y in range(SPRITE_PIX):
        for x in range(SPRITE_PIX):
            sprites.sset(sx + x, sy + y, ci)
    return {"ok": True, "sprite_id": sid}


def sheet_import_png(path, quantize=True):
    """Import a PNG into the 256x256 sprite sheet via
    sprites.load_spritesheet, quantizing every pixel onto the effective
    palette (factory colors + pal_rgb deltas). quantize=false is
    refused: verbatim (unquantized) import is the domain of the
    <cart>.sheet.png sidecar (cart_save / sheet_export_png round-trip
    it exactly). Returns {"ok", "width", "height"} (the imported region:
    the source clipped to the sheet). Missing file -> app error."""
    _ensure_art_tables()
    src = _want_path("sheet_import_png", path)
    if not isinstance(quantize, bool):
        raise McpError("sheet_import_png: quantize must be true or false",
                       INVALID_PARAMS)
    if not quantize:
        raise McpError("sheet_import_png: quantize=false is refused - "
                       "verbatim (unquantized) import is the domain of "
                       "the <cart>.sheet.png sidecar (cart_save / "
                       "sheet_export_png round-trip it exactly)",
                       INVALID_PARAMS)
    if not os.path.exists(src):
        raise McpError(f"sheet_import_png: file not found: {src}")
    import pygame
    try:
        img = pygame.image.load(src)     # decode first for clear errors
    except Exception as e:
        raise McpError(f"sheet_import_png: cannot load {src!r}: {e}")
    from py16 import sprites
    from py16.core import SHEET_SIZE
    w = min(img.get_width(), SHEET_SIZE)
    h = min(img.get_height(), SHEET_SIZE)
    sprites.load_spritesheet(src)      # quantized onto the effective palette
    return {"ok": True, "width": w, "height": h}


def sheet_export_png(path):
    """Write the current 256x256 sprite sheet as an RGB PNG at `path`
    through the exact save_cart sidecar writer (pygame.image.save of the
    live sheet), so exports match <cart>.sheet.png byte-identically.
    Returns {"ok", "path"} (resolved absolute path)."""
    _ensure_art_tables()
    out = _want_path("sheet_export_png", path)
    import pygame
    from py16 import state
    try:
        # cart._write_sheet_sidecar's exact call (the save_cart
        # <name>.sheet.png writer): exports match sidecars byte-identically.
        pygame.image.save(state.sprite_sheet, out)
    except Exception as e:
        raise McpError(f"sheet_export_png: cannot write {out!r}: {e}")
    return {"ok": True, "path": out}


def anim_set(name, frames, fps=8, loop="loop"):
    """Define (or replace) the named frame animation `name`
    (anims.anim_set): `frames` is a non-empty list of sprite ids
    0..1023, `fps` a number > 0 (stored as frame_ms = round(1000/fps)),
    `loop` is "loop"/"once"/"pingpong". Read back via
    state_get("anims"). Returns {"ok", "name"}."""
    _ensure_art_tables()
    if isinstance(fps, bool) or not isinstance(fps, (int, float)):
        raise McpError(f"anim_set: fps must be a number, got "
                       f"{type(fps).__name__}", INVALID_PARAMS)
    from py16 import anims
    try:
        anims.anim_set(name, frames, fps=fps, loop=loop)
    except ValueError as e:
        raise McpError(f"anim_set: {e}", INVALID_PARAMS)
    return {"ok": True, "name": name}


# ----------------------------------------------------------------------
# MCP protocol layer
# ----------------------------------------------------------------------
def _tool_specs():
    return [
        {"name": "boot",
         "description": "Init the py-16 engine headless and boot a cart "
                        "(.py script or .p16/.pdf engine cart), calling its "
                        "init(). Resets any previous session.",
         "inputSchema": {
             "type": "object",
             "properties": {"cart_path": {"type": "string",
                                          "description": "path to the cart file"}},
             "required": ["cart_path"]}},
        {"name": "step",
         "description": "Advance the engine n frames (default 1, max "
                        "100000). Returns frame_count and a running flag.",
         "inputSchema": {
             "type": "object",
             "properties": {"n": {"type": "integer", "default": 1,
                                  "minimum": 0, "maximum": 100000}}}},
        {"name": "screenshot",
         "description": "Capture the current 256x224 frame as a base64 PNG. "
                        "Optionally also save it to a file.",
         "inputSchema": {
             "type": "object",
             "properties": {"path": {"type": "string",
                                     "description": "optional file to also save the PNG to"}}}},
        {"name": "state_get",
         "description": "Read live engine/cart state by dotted path "
                        "(frame_count, camera.x, keys, cart.score, ...).",
         "inputSchema": {
             "type": "object",
             "properties": {"path": {"type": "string"}},
             "required": ["path"]}},
        {"name": "state_set",
         "description": "Write live engine/cart state by dotted path. "
                        "JSON-safe values only; engine internals refused.",
         "inputSchema": {
             "type": "object",
             "properties": {"path": {"type": "string"},
                            "value": {}},
             "required": ["path", "value"]}},
        {"name": "input_inject",
         "description": "Hold buttons (up/down/left/right/z/x/a/s/w/d/q/e/"
                        "space/enter/shift; start/select alias enter/space) "
                        "for the next `frames` step() calls.",
         "inputSchema": {
             "type": "object",
             "properties": {
                 "buttons": {"description": "button name or list of names",
                             "oneOf": [{"type": "string"},
                                       {"type": "array", "items": {"type": "string"}}]},
                 "frames": {"type": "integer", "default": 1,
                            "minimum": 1, "maximum": 100000}},
             "required": ["buttons"]}},
        {"name": "reset",
         "description": "Fresh engine state, cart unloaded (frame_count = 0).",
         "inputSchema": {"type": "object", "properties": {}}},
        {"name": "snapshot",
         "description": "Capture the full machine state as a JSON-safe "
                        "snapshot (M4 data contract).",
         "inputSchema": {"type": "object", "properties": {}}},
        {"name": "restore",
         "description": "Restore machine state from a snapshot; the cart "
                        "keeps running (init() is not called).",
         "inputSchema": {
             "type": "object",
             "properties": {"snap": {"type": "object",
                                     "description": "snapshot object from snapshot()"}},
             "required": ["snap"]}},
        {"name": "cart_save",
         "description": "Save the currently booted cart as a .p16 JSON "
                        "cart + <name>.sheet.png sidecar (cart.save_cart). "
                        "Default destination mirrors the engine's F5 logic "
                        "(beside the cart source, else "
                        "~/.py16/carts/untitled.p16).",
         "inputSchema": {
             "type": "object",
             "properties": {"path": {"type": "string",
                                     "description": "optional destination (.p16)"}}}},
        {"name": "sfx_set",
         "description": "Replace SFX patch 0..63. `patch` is a full patch "
                        "object (32 note cells of [note, inst, vol, fx] + "
                        "speed/loop/envelope fields) or {notes_text, inst?, "
                        "vol?, speed?, envelope...} expanded via "
                        "sfx_data.sfx_from_notes().",
         "inputSchema": {
             "type": "object",
             "properties": {"patch_id": {"type": "integer",
                                         "minimum": 0, "maximum": 63},
                            "patch": {"type": "object"}},
             "required": ["patch_id", "patch"]}},
        {"name": "music_set",
         "description": "Write music data: kind \"pattern\" -> id 0..63, "
                        "data {channels: 4x SFX id 0..63|255, loop: bool, "
                        "stop: bool}; kind \"track\" -> id 0..7, data = "
                        "list of pattern ids 0..63.",
         "inputSchema": {
             "type": "object",
             "properties": {"kind": {"type": "string",
                                     "enum": ["pattern", "track"]},
                            "id": {"type": "integer",
                                   "minimum": 0, "maximum": 63},
                            "data": {}},
             "required": ["kind", "id", "data"]}},
        {"name": "sfx_render_preview",
         "description": "Render SFX patch 0..63 to a WAV file (44100 Hz, "
                        "mono, 16-bit) via tracker.sfx_write_wav (no mixer "
                        "involvement).",
         "inputSchema": {
             "type": "object",
             "properties": {"patch_id": {"type": "integer",
                                         "minimum": 0, "maximum": 63},
                            "path": {"type": "string",
                                     "description": "destination .wav file"}},
             "required": ["patch_id", "path"]}},
        {"name": "sample_set",
         "description": "Load a .ogg/.wav sample (<= 256 KB) into sample "
                        "slot 0..15 (samples.sample_set).",
         "inputSchema": {
             "type": "object",
             "properties": {"slot": {"type": "integer",
                                     "minimum": 0, "maximum": 15},
                            "path": {"type": "string",
                                     "description": "source .ogg/.wav file"}},
             "required": ["slot", "path"]}},
        {"name": "art_generate",
         "description": "Generate local stable-diffusion art at the "
                        "sprite-sheet seam (py16.artgen: bg-removal -> "
                        "grid-snap -> quantize). Artifacts land in a "
                        "deterministic art_<8-hex> dir under out_dir "
                        "(default ~/.py16/art/): frame PNGs + 256x256 "
                        "sheet.png (cels row-major from slot 0) + "
                        "icon.p16img for style 'icon'. backend 'fake' = "
                        "deterministic placeholder art (CI/smoke); "
                        "'auto' fails loudly (never a silent fallback "
                        "to fake art) when no SD backend is present.",
         "inputSchema": {
             "type": "object",
             "properties": {
                 "prompt": {"type": "string",
                            "description": "what to draw (non-empty)"},
                 "style": {"type": "string",
                           "enum": ["sprite", "hero", "icon"],
                           "default": "sprite"},
                 "frames": {"type": "integer", "default": 1,
                            "minimum": 1, "maximum": 32},
                 "seed": {"type": "integer", "default": 0,
                          "description": "batch seed (frame i uses "
                                        "seed+i)"},
                 "out_dir": {"type": "string",
                             "description": "artifact root (default "
                                            "~/.py16/art/)"},
                 "backend": {"type": "string",
                             "enum": ["auto", "fake", "subprocess"],
                             "default": "auto"}},
             "required": ["prompt"]}},
        {"name": "sprite_set",
         "description": "Paint a sprite cel from a character-grid literal "
                        "(sprites.sprite): grid = array of equal-length row "
                        "strings (or one whitespace/newline-split string), "
                        "one char per pixel ('.' keeps the existing pixel); "
                        "colors maps char -> palette index 0..255 (default: "
                        "hex digits 0-9/a-f -> palette 0-15). Grids up to "
                        "64x64 spill across adjacent slots; validates before "
                        "writing.",
         "inputSchema": {
             "type": "object",
             "properties": {
                 "sprite_id": {"type": "integer",
                               "minimum": 0, "maximum": 1023},
                 "grid": {"description": "row strings: array of strings, or "
                                         "one whitespace/newline-split string",
                          "oneOf": [{"type": "string"},
                                    {"type": "array",
                                     "items": {"type": "string"}}]},
                 "colors": {"type": "object",
                            "description": "char -> palette index 0..255 "
                                          "(replaces the default map)"}},
             "required": ["sprite_id", "grid"]}},
        {"name": "sprite_fill",
         "description": "Fill a sprite's 8x8 cel with one palette color "
                        "0..255 at its sheet slot ((id%32)*8, (id//32)*8) - "
                        "the clear/clobber helper for sprite_set.",
         "inputSchema": {
             "type": "object",
             "properties": {"sprite_id": {"type": "integer",
                                          "minimum": 0, "maximum": 1023},
                            "color_index": {"type": "integer",
                                            "minimum": 0, "maximum": 255,
                                            "default": 0}},
             "required": ["sprite_id"]}},
        {"name": "sheet_import_png",
         "description": "Quantize a PNG onto the effective palette into the "
                        "256x256 sprite sheet (sprites.load_spritesheet). "
                        "quantize=false is refused: verbatim (unquantized) "
                        "import is the domain of the <cart>.sheet.png "
                        "sidecar (cart_save / sheet_export_png round-trip it "
                        "exactly).",
         "inputSchema": {
             "type": "object",
             "properties": {"path": {"type": "string",
                                     "description": "source .png file"},
                            "quantize": {"type": "boolean", "default": True}},
             "required": ["path"]}},
        {"name": "sheet_export_png",
         "description": "Write the current 256x256 sprite sheet as an RGB "
                        "PNG - byte-identical to the save_cart "
                        "<name>.sheet.png sidecar (same writer), "
                        "re-importable via sheet_import_png.",
         "inputSchema": {
             "type": "object",
             "properties": {"path": {"type": "string",
                                     "description": "destination .png file"}},
             "required": ["path"]}},
        {"name": "anim_set",
         "description": "Define (or replace) a named frame animation: "
                        "frames = sprite ids 0..1023, fps > 0 (stored as "
                        "frame_ms = round(1000/fps)), loop = \"loop\" | "
                        "\"once\" | \"pingpong\" (anims.anim_set). Read back "
                        "via state_get(\"anims\").",
         "inputSchema": {
             "type": "object",
             "properties": {"name": {"type": "string"},
                            "frames": {"type": "array",
                                       "items": {"type": "integer",
                                                 "minimum": 0,
                                                 "maximum": 1023}},
                            "fps": {"type": "number", "default": 8},
                            "loop": {"type": "string",
                                     "enum": ["loop", "once", "pingpong"],
                                     "default": "loop"}},
             "required": ["name", "frames"]}},
    ]


_METHODS = {
    "boot": boot,
    "step": step,
    "screenshot": screenshot,
    "state_get": state_get,
    "state_set": state_set,
    "input_inject": input_inject,
    "reset": reset,
    "snapshot": snapshot,
    "restore": restore,
    "cart_save": cart_save,
    "sfx_set": sfx_set,
    "music_set": music_set,
    "sfx_render_preview": sfx_render_preview,
    "sample_set": sample_set,
    "art_generate": art_generate,
    "sprite_set": sprite_set,
    "sprite_fill": sprite_fill,
    "sheet_import_png": sheet_import_png,
    "sheet_export_png": sheet_export_png,
    "anim_set": anim_set,
}


def _mcp_initialize(params):
    # Spec-conformant negotiation: respond with the protocol version WE
    # support (a client that cannot support it disconnects; conformant
    # clients fall back to it).
    return {
        "protocolVersion": MCP_PROTOCOL_VERSION,
        "capabilities": {"tools": {}},
        "serverInfo": {"name": "py16", "version": _server_version()},
    }


def _server_version():
    mod = sys.modules.get("py16")
    return getattr(mod, "__version__", None) or "unknown"


def _mcp_tools_call(params):
    if not isinstance(params, dict):
        raise McpError("tools/call: params must be an object", INVALID_PARAMS)
    name = params.get("name")
    fn = _METHODS.get(name) if isinstance(name, str) else None
    if fn is None:
        raise McpError(f"tools/call: unknown tool {name!r}", INVALID_PARAMS)
    args = params.get("arguments") or {}
    if not isinstance(args, dict):
        raise McpError("tools/call: arguments must be an object",
                       INVALID_PARAMS)
    try:
        result = fn(**args)
    except McpError as e:
        return {"content": [{"type": "text", "text": e.message}],
                "isError": True}
    except TypeError as e:
        return {"content": [{"type": "text", "text": f"invalid arguments: {e}"}],
                "isError": True}
    except Exception as e:
        return {"content": [{"type": "text",
                             "text": f"{type(e).__name__}: {e}"}],
                "isError": True}
    return {"content": [{"type": "text", "text": json.dumps(result)}],
            "isError": False}


def _dispatch(method, params):
    """Dispatch one request; returns the `result` object (may raise
    McpError)."""
    if method == "initialize":
        return _mcp_initialize(params if isinstance(params, dict) else {})
    if method == "tools/list":
        return {"tools": _tool_specs()}
    if method == "tools/call":
        return _mcp_tools_call(params)
    if method == "ping":
        return {}
    if method.startswith("notifications/"):
        return {}              # MCP notifications: accepted, never answered
    fn = _METHODS.get(method)
    if fn is None:
        raise McpError(f"unknown method {method!r}", METHOD_NOT_FOUND)
    if params is None:
        return fn()
    if isinstance(params, list):
        return fn(*params)
    if isinstance(params, dict):
        try:
            return fn(**params)
        except TypeError as e:
            raise McpError(f"invalid params for {method!r}: {e}",
                           INVALID_PARAMS)
    raise McpError("params must be an array, object or null", INVALID_PARAMS)


def _handle_line(line):
    """One protocol line in -> one response line out (or None for
    notifications). Never raises."""
    rid = None
    try:
        try:
            msg = json.loads(line)
        except Exception:
            return _err(None, PARSE_ERROR, "parse error: invalid JSON")
        if not isinstance(msg, dict):
            return _err(None, INVALID_REQUEST,
                        "invalid request: expected a JSON object (one "
                        "request per line; batches are not supported)")
        raw_id = msg.get("id", _MISSING)
        if raw_id is not _MISSING and (
                raw_id is None or isinstance(raw_id, (str, int))):
            rid = raw_id
        method = msg.get("method")
        if not isinstance(method, str):
            return _err(rid, INVALID_REQUEST,
                        "invalid request: 'method' must be a string")
        if raw_id is _MISSING:
            # notification: dispatch silently, never respond (spec)
            try:
                _dispatch(method, msg.get("params"))
            except Exception as e:
                _log(f"mcp: notification {method!r} failed: {e}")
            return None
        result = _dispatch(method, msg.get("params"))
        return _ok(rid, result)
    except McpError as e:
        return _err(rid, e.code, e.message)
    except Exception as e:                       # never crash the loop
        return _err(rid, INTERNAL_ERROR,
                    f"internal error: {type(e).__name__}: {e}")


def _ok(rid, result):
    return json.dumps({"jsonrpc": JSONRPC, "id": rid, "result": result})


def _err(rid, code, message):
    return json.dumps({"jsonrpc": JSONRPC, "id": rid,
                       "error": {"code": code, "message": message}})


# ----------------------------------------------------------------------
# stdio server + CLI entry
# ----------------------------------------------------------------------
def serve(stdin=None, stdout=None):
    """Single-threaded newline-delimited JSON-RPC loop.

    stdout is the protocol channel: while the server runs, sys.stdout is
    diverted to stderr so engine/cart prints can never corrupt it."""
    real_out = stdout if stdout is not None else sys.stdout
    if stdout is None:
        sys.stdout = sys.stderr
    # The server is headless by contract: force dummy drivers before the
    # engine ever initializes a display (set_mode reads these at init).
    os.environ["SDL_VIDEODRIVER"] = "dummy"
    os.environ["SDL_AUDIODRIVER"] = "dummy"
    _log(f"py16 mcp server ready (json-rpc 2.0 over stdio, "
         f"mcp protocol {MCP_PROTOCOL_VERSION})")
    try:
        for line in (stdin or sys.stdin):
            resp = _handle_line(line)
            if resp is not None:
                real_out.write(resp + "\n")
                real_out.flush()
    except BrokenPipeError:
        return 0
    except KeyboardInterrupt:
        return 0
    return 0


def main(argv=None):
    """CLI entry for `python -m py16 mcp`."""
    argv = list(sys.argv[1:] if argv is None else argv)
    if any(a in ("--help", "-h") for a in argv):
        print(__doc__)
        return 0
    if argv:
        print(f"py16 mcp: unknown option {argv[0]!r} (try --help)",
              file=sys.stderr)
        return 2
    return serve()
