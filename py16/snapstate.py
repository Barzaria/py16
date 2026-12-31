"""
py16.snapstate
==============
M4 - serializable machine-state snapshots (save states).

`capture()` returns the full cross-run-observable machine state as a
JSON-safe dict (no live ``pygame.Surface``, no callables);
`apply(snap)` reconstructs everything into the current engine, rebuilding
the sprite-sheet and screen surfaces from base64 RGB bytes.

The public API is ``py16.snapshot()`` / ``py16.restore(snap)`` (see
``cart_runtime``, which adds the cart-stack bookkeeping).
``cart_runtime._snapshot_engine()`` / ``_restore_engine()`` are the
internal helpers built on this module.

Data contract
-------------
``snapshot_version`` is **append-only**: version 1 fields never change
meaning; new fields may only be appended additively and decoders must
default a missing key (``anims``, A2, is such an addition: snapshots
captured before it decode it as {}).

Round-trip guarantee: ``json.loads(json.dumps(snap)) == snap`` and
``json.dumps(snap, sort_keys=True)`` is byte-stable. capture() enforces
this by normalizing the assembled dict through ``json.loads(json.dumps(
..., allow_nan=False))`` - tuples become lists, non-serializable state
raises TypeError/ValueError loudly instead of silently corrupting the
contract.

FIELD INVENTORY (snapshot_version 1)
------------------------------------
================  =========================================================
key               contents
================  =========================================================
snapshot_version  int (=1)
frame_count       int - cumulative frame counter (t()); preserved exactly
rng               {"version": int, "state": [625 ints], "gauss_next":
                  float|null} - the shared stdlib random stream
                  (mathx.rnd / particles / scanline jitter)
palette           {"base": [[r,g,b] x 256] (core.PALETTE - includes any
                  pal_rgb() custom entries, M6 A3+),
                  "remap": [int x 256] (pal() remap),
                  "transparent": [int...] sorted (palt() set),
                  "sheet_colorkey": [r,g,b]|null (effective sprite-sheet
                  colorkey, so multi-entry palt() sets render exactly)}
sprites           {"sheet_b64": base64 of 256x256x3 RGB bytes (or null),
                  "flags": [int x 1024] (fset/fget)}
map               {"data": [[int x 128] x 128] (layer 0),
                  "layers": [3 x 128x128] (layers 1..3, state.map_layers)}
camera            {"x", "y", "clip": [x,y,w,h]|null, "screen_clip":
                  [x,y,w,h]|null} - camera() + clip() (screen_clip = the
                  effective clip resolved on the screen surface,
                  None = full screen)
blend             {"mode": str, "alpha": int} - blend_mode()
viewport          {"layout", "rects", "cameras", "active", "clip"} -
                  splitscreen state (affects camera/clip resolution)
input             {"keys", "keys_prev": [[keycode, bool]...] sorted,
                  "mouse_x", "mouse_y",
                  "mouse_btn", "mouse_btn_prev": [bool x 3],
                  "gamepad", "gamepad_prev": [str...] sorted held names,
                  "player_btns", "player_btns_prev": [per-player [str...]]}
tracker           {"sfx_patches": [64 patches; notes as
                  [[note,inst,vol,fx] x 32]],
                  "music_patterns": [64 {"channels":[4], "loop","stop"}],
                  "music_tracks": [8 x [pattern ids]],
                  "audio_channels": [8 x null|{"sfx_id","note_pos",
                  "frame_in_note","is_music","current_note",
                  "prev_note_value"}] - sequencer phase,
                  "music_playing": null|{"track_id","pattern_seq"}}
samples           [16 x {"name","data","format","base_note"}] -
                  samples.serialize_for_cart() (PCM is re-decoded)
anims             {name: {"frames": [sprite id], "frame_ms": int,
                  "loop": "loop"|"once"|"pingpong"}, ...} - the
                  py16.anims table (A2); key may be MISSING in
                  snapshots captured before A2 (decode as {})
particles         {"next_slot", "alive": [bool x 2000], "rows":
                  [[slot, [12 floats]], ...]} - live particles exactly
cart              {"code": str (cart code string), "code_file": str|null,
                  "sandboxed": bool (provenance: True = cartridge/editor
                  code string -> re-executed through the M3 strict machine
                  on restore; False = external .py the host drives),
                  "meta": dict (cart_meta)}
screen_b64        base64 of 256x224x3 RGB bytes (or null)
cart_stack        [engine snapshots...] - ONLY in py16.snapshot() output
                  (the push_cart stack); stack entries are plain engine
                  snapshots without this key
================  =========================================================

EXCLUDED STATE (deterministic reset or documented host-side pass-through)
------------------------------------------------------------------------
* Derived caches of live pygame objects - ``font_cache``, ``sfx_cache``,
  ``note_sound_cache``, ``sample_play_cache``: CLEARED on restore and
  rebuilt lazily from the restored parameters (the generators are pure
  functions of their cache keys, so the rebuilt sounds/glyphs are
  identical).
* M6 A2 z-band priority claim masks (``state.fg_claim``,
  ``state.pri_claim``): per-frame RENDER SCRATCH derived from the
  frame's draw calls, keyed to the screen surface - a restore rebuilds
  the screen, which drops them; the restored run re-derives them from
  its own draw calls (like font_cache). Sprite priority FLAGS are plain
  sprite flags and ARE captured (``sprites.flags``).
* ``state.pal_custom``: a read-only mirror of the pal_rgb() deltas for
  agents (state_get); the rendered colors live in ``palette.base``.
  apply() rebuilds the mirror from the restored base.
* Cart-local Python globals (variables carts define at top level): NOT
  machine state and not JSON-serializable in general. Restore re-executes
  sandbox-zone code strings (see cart.sandboxed), which restarts them at
  their top-level values; a host-driven .py cart keeps its own functions
  and globals (the host re-supplies update/draw). Carts that need durable
  gameplay state should keep it in the machine state the snapshot covers.
* Host instrumentation - ``state.frame_hook``, ``state.controller_poll_enabled``,
  ``state.max_frames``: host-side run control; restore() leaves them
  untouched (a hashing hook set by the driver survives a restore).
* Environment - ``state.sound_enabled``, ``state.clock``, display scale/
  size: capability/config of the host, not game state.
* Hardware bindings - ``state.controllers``, ``controller_to_player``,
  ``controller_is_gamepad``: live joystick handles; the logical button
  state IS captured.
* Transient UI/flow - editor state (``editor_mode``, ``ce_*``,
  ``edit_*``), BIOS state, recording state, ``cart_load_error``,
  ``text_input``, ``dropped_files``: untouched by restore (a headless/
  agent run never enters these modes). ``state.next_cart_action`` (the
  deferred cart-switch request) is reset to None deterministically.
* Window/event queue: keyboard/mouse logical state is captured, but a
  windowed run re-polls real hardware every core.step() frame anyway.
"""

import base64
import json
import math

from . import state

SNAPSHOT_VERSION = 1


# ----------------------------------------------------------------------
# small encoders
# ----------------------------------------------------------------------
def _b64_surface_rgb(surf):
    """base64 of a surface's raw RGB bytes (lossless), or None."""
    if surf is None:
        return None
    import pygame
    return base64.b64encode(
        pygame.image.tobytes(surf, "RGB")).decode("ascii")


def _surface_from_b64(data, size):
    """Rebuild a plain engine surface from _b64_surface_rgb() bytes."""
    import pygame
    if data is None:
        surf = pygame.Surface(size)
        surf.fill((0, 0, 0))
        return surf
    raw = base64.b64decode(data)
    tmp = pygame.image.frombytes(raw, size, "RGB")
    surf = pygame.Surface(size)
    surf.blit(tmp, (0, 0))
    return surf


def _fin(f):
    """Finite float for the JSON contract (NaN/Inf cannot round-trip
    with ==, so they are normalized to 0.0)."""
    f = float(f)
    return f if math.isfinite(f) else 0.0


def _key_pairs(d):
    """state.keys-style dict -> sorted [[key, bool], ...] (JSON-safe)."""
    return sorted(([int(k), bool(v)] for k, v in d.items()),
                  key=lambda kv: kv[0])


def _str_list(s):
    """set of str -> sorted list (input button sets)."""
    return sorted(str(x) for x in s)


# ----------------------------------------------------------------------
# rng (mathx: the shared stdlib random stream)
# ----------------------------------------------------------------------
def _enc_rng():
    from . import mathx
    ver, internal, gauss = mathx.get_rng_state()
    return {
        "version": int(ver),
        "state": [int(x) for x in internal],
        "gauss_next": None if gauss is None else _fin(gauss),
    }


def _dec_rng(enc):
    from . import mathx
    mathx.set_rng_state(
        (int(enc["version"]),
         tuple(int(x) for x in enc["state"]),
         None if enc["gauss_next"] is None else float(enc["gauss_next"])))


# ----------------------------------------------------------------------
# tracker data
# ----------------------------------------------------------------------
_TRACKER_PATCH_KEYS = ("speed", "loop_start", "loop_end",
                       "attack_ms", "decay_ms", "sustain",
                       "release_ms", "pulse_width")


def _enc_sfx_patch(p):
    enc = {k: p[k] for k in _TRACKER_PATCH_KEYS if k in p}
    for k, v in p.items():
        if k != "notes" and k not in enc:
            enc[k] = v                      # forward-compat extra keys
    enc["notes"] = [[int(v) for v in cell] for cell in p["notes"]]
    return enc


def _dec_sfx_patch(enc):
    p = {k: v for k, v in enc.items() if k != "notes"}
    p["notes"] = [tuple(int(v) for v in cell) for cell in enc["notes"]]
    return p


def _enc_pattern(p):
    return {**{k: v for k, v in p.items() if k != "channels"},
            "channels": [int(c) for c in p["channels"]]}


def _enc_channel(ch):
    if ch is None:
        return None
    return {
        "sfx_id":           int(ch["sfx_id"]),
        "note_pos":         int(ch["note_pos"]),
        "frame_in_note":    int(ch["frame_in_note"]),
        "is_music":         bool(ch["is_music"]),
        "current_note":     (None if ch["current_note"] is None
                             else [int(v) for v in ch["current_note"]]),
        "prev_note_value":  int(ch["prev_note_value"]),
    }


def _dec_channel(enc):
    if enc is None:
        return None
    return {
        "sfx_id":           int(enc["sfx_id"]),
        "note_pos":         int(enc["note_pos"]),
        "frame_in_note":    int(enc["frame_in_note"]),
        "is_music":         bool(enc["is_music"]),
        "current_note":     (None if enc["current_note"] is None
                             else tuple(int(v) for v in enc["current_note"])),
        "prev_note_value":  int(enc["prev_note_value"]),
    }


# ----------------------------------------------------------------------
# anims (A2: named frame animations)
# ----------------------------------------------------------------------
def _enc_anims():
    from . import anims
    return anims.serialize_for_cart()


def _dec_anims(enc):
    from . import anims
    anims.restore_from_cart(enc)


# ----------------------------------------------------------------------
# capture
# ----------------------------------------------------------------------
def capture():
    """Full machine state as a JSON-safe dict (see module docstring for
    the field inventory). Pure: no engine state is modified."""
    from . import particles, samples, tracker
    from .core import PALETTE, WIDTH, HEIGHT

    tracker.init_tracker_state()
    samples.init_state()

    sheet = getattr(state, "sprite_sheet", None)
    screen = getattr(state, "screen", None)
    pal_remap = list(getattr(state, "pal_remap", list(range(256))))
    transparent = set(getattr(state, "transparent", {0}))
    colorkey = sheet.get_colorkey() if sheet is not None else None
    clip = state.clip_rect
    screen_clip = screen.get_clip() if screen is not None else None
    full_clip = (0, 0, WIDTH, HEIGHT)
    if screen_clip is not None and tuple(screen_clip) == full_clip:
        screen_clip = None

    snap = {
        "snapshot_version": SNAPSHOT_VERSION,
        "frame_count":   int(getattr(state, "frame_count", 0)),
        "rng":           _enc_rng(),
        "palette": {
            "base":          [[int(v) for v in c] for c in PALETTE],
            "remap":         [int(v) for v in pal_remap],
            "transparent":   sorted(int(v) for v in transparent),
            "sheet_colorkey": (None if colorkey is None
                               else [int(v) for v in colorkey[:3]]),
        },
        "sprites": {
            "sheet_b64": _b64_surface_rgb(sheet),
            "flags":     [int(v) for v in (state.sprite_flags or [])],
        },
        "map": {
            "data":   [list(row) for row in (state.map_data or [])],
            "layers": [[list(row) for row in layer]
                       for layer in (getattr(state, "map_layers", None) or [])],
        },
        "camera": {
            "x":    int(getattr(state, "cam_x", 0)),
            "y":    int(getattr(state, "cam_y", 0)),
            "clip": (None if clip is None else [int(v) for v in clip]),
            # effective clip ON the screen surface (user clip x viewport
            # clip resolved); None = full screen
            "screen_clip": (None if screen_clip is None
                            else [int(v) for v in screen_clip]),
        },
        "blend": {
            "mode":  str(getattr(state, "blend_mode", "normal")),
            "alpha": int(getattr(state, "blend_alpha", 128)),
        },
        "viewport": {
            "layout":  str(getattr(state, "viewport_layout", "full")),
            "rects":   [[int(v) for v in r]
                        for r in getattr(state, "viewport_rects", [(0, 0, WIDTH, HEIGHT)])],
            "cameras": [[int(v) for v in c]
                        for c in getattr(state, "viewport_cameras", [(0, 0)] * 5)],
            "active":  int(getattr(state, "active_viewport", 0)),
            "clip":    (None if getattr(state, "viewport_clip", None) is None
                        else [int(v) for v in state.viewport_clip]),
        },
        "input": {
            "keys":           _key_pairs(getattr(state, "keys", {})),
            "keys_prev":      _key_pairs(getattr(state, "keys_prev", {})),
            "mouse_x":        int(getattr(state, "mouse_x", 0)),
            "mouse_y":        int(getattr(state, "mouse_y", 0)),
            "mouse_btn":      [bool(b) for b in getattr(state, "mouse_btn", [False] * 3)],
            "mouse_btn_prev": [bool(b) for b in getattr(state, "mouse_btn_prev", [False] * 3)],
            "gamepad":        _str_list(getattr(state, "gamepad_btn_state", set())),
            "gamepad_prev":   _str_list(getattr(state, "gamepad_btn_state_prev", set())),
            "player_btns":      [_str_list(s) for s in
                                 getattr(state, "player_btn_state", [set()] * 4)],
            "player_btns_prev": [_str_list(s) for s in
                                 getattr(state, "player_btn_state_prev", [set()] * 4)],
        },
        "tracker": {
            "sfx_patches":    [_enc_sfx_patch(p) for p in state.sfx_patches],
            "music_patterns": [_enc_pattern(p) for p in state.music_patterns],
            "music_tracks":   [[int(i) for i in t] for t in state.music_tracks],
            "audio_channels": [_enc_channel(c) for c in state.audio_channels],
            "music_playing":  (None if state.music_playing is None
                               else {"track_id": int(state.music_playing["track_id"]),
                                     "pattern_seq": int(state.music_playing["pattern_seq"])}),
        },
        "samples":    samples.serialize_for_cart(),
        "anims":      _enc_anims(),
        "particles":  particles.serialize_state(),
        "cart": {
            "code":       getattr(state, "cart_code", "") or "",
            "code_file":  getattr(state, "cart_code_file", None),
            "sandboxed":  bool(getattr(state, "cart_code_sandboxed", True)),
            "meta":       dict(getattr(state, "cart_meta", {}) or {}),
        },
        "screen_b64": _b64_surface_rgb(screen),
    }

    # Normalize through JSON: guarantees the round-trip contract by
    # construction (tuples -> lists, non-serializable state fails loud).
    return json.loads(json.dumps(snap, allow_nan=False))


# ----------------------------------------------------------------------
# apply
# ----------------------------------------------------------------------
def _rebind_cart_code(cart):
    """Re-establish the cart identity + code bindings (M4 rebind).

    Sandbox-zone code strings (cartridge/editor code, cart["sandboxed"])
    are re-executed THROUGH THE M3 STRICT MACHINE
    (sandbox.instantiate_cart_code = compile_cart_code +
    build_cart_globals + exec; fail-closed on CartSecurityError) and bind
    update/draw/init. init() is deliberately NOT called: the snapshot's
    state is authoritative and the host calls init() when it wants boot
    semantics.

    Host-driven code (external .py loaded via set_code_file,
    cart["sandboxed"] False) or empty code: the engine-side bindings are
    cleared so step()/run() fall back to the caller-supplied functions.
    """
    from . import code_editor, sandbox

    code = cart.get("code") or ""
    sandboxed = bool(cart.get("sandboxed", True))

    # Rebind FIRST (fail-closed: on rejection the engine state is still
    # untouched), commit to state only after success.
    if code and sandboxed:
        g = sandbox.instantiate_cart_code(
            code, cart.get("code_file") or "<cart>")
        update_fn = g.get("update")
        draw_fn = g.get("draw")
        init_fn = g.get("init")
        if not callable(update_fn) or not callable(draw_fn):
            raise RuntimeError("snapshot cart code needs update() and draw()")
    else:
        # Host-driven code (external .py loaded via set_code_file,
        # cart["sandboxed"] False) or empty code: the engine-side
        # bindings are cleared so step()/run() fall back to the
        # caller-supplied functions.
        update_fn = draw_fn = init_fn = None

    state.cart_code = code
    state.cart_code_file = cart.get("code_file")
    state.cart_meta = dict(cart.get("meta") or {})
    state.cart_code_sandboxed = sandboxed
    state.cart_update_fn = update_fn
    state.cart_draw_fn = draw_fn
    state.cart_init_fn = init_fn

    # Keep the code-editor buffer in sync (same as cart_runtime always did).
    if hasattr(state, "ce_lines"):
        state.ce_lines = code_editor._text_to_lines(code or "")
        state.ce_cur_row = 0
        state.ce_cur_col = 0
        state.ce_sel_anchor = None
        state.ce_dirty = False


def apply(snap):
    """Reconstruct the machine state captured by capture().

    Order matters: the cart code is re-bound FIRST (so a rejected code
    string fails closed with the engine state untouched), then every
    captured field is applied - snapshot state always wins over
    whatever the re-executed code's top level did.
    """
    from . import core, particles, samples, tracker
    from .core import PALETTE, SHEET_SIZE, WIDTH, HEIGHT

    ver = int(snap.get("snapshot_version", 0))
    if ver > SNAPSHOT_VERSION:
        raise ValueError(
            f"snapshot_version {ver} is newer than this engine's "
            f"supported version {SNAPSHOT_VERSION}")

    # 1) cart identity + code rebind (fail-closed before any state changes)
    _rebind_cart_code(snap["cart"])

    # 2) counters + RNG
    state.frame_count = int(snap["frame_count"])
    _dec_rng(snap["rng"])

    # 3) palette (mutate the shared PALETTE list in place: every module
    # holds a reference to that same list object)
    base = snap["palette"]["base"]
    if len(base) != len(PALETTE):
        raise ValueError("palette.base must have 256 entries")
    for i, c in enumerate(base):
        PALETTE[i] = (int(c[0]), int(c[1]), int(c[2]))
    state.pal_remap = [int(v) for v in snap["palette"]["remap"]]
    state.transparent = set(int(v) for v in snap["palette"]["transparent"])
    # M6 A3+: rebuild the pal_custom read mirror from the restored base.
    from .core import DEFAULT_PALETTE
    state.pal_custom = {
        i: [int(v) for v in PALETTE[i]]
        for i in range(len(PALETTE))
        if tuple(PALETTE[i]) != tuple(DEFAULT_PALETTE[i])
    }

    # 4) sprite sheet (rebuilt from bytes) + flags
    sheet = _surface_from_b64(snap["sprites"]["sheet_b64"],
                              (SHEET_SIZE, SHEET_SIZE))
    colorkey = snap["palette"]["sheet_colorkey"]
    sheet.set_colorkey(None if colorkey is None
                       else tuple(int(v) for v in colorkey))
    state.sprite_sheet = sheet
    state.sprite_flags = [int(v) for v in snap["sprites"]["flags"]]

    # 5) maps (layer 0 + layers 1..3)
    state.map_data = [list(row) for row in snap["map"]["data"]]
    state.map_layers = [[list(row) for row in layer]
                        for layer in snap["map"]["layers"]]

    # 6) camera / clip / blend
    state.cam_x = int(snap["camera"]["x"])
    state.cam_y = int(snap["camera"]["y"])
    state.clip_rect = (None if snap["camera"]["clip"] is None
                       else tuple(int(v) for v in snap["camera"]["clip"]))
    screen_clip = (None if snap["camera"].get("screen_clip") is None
                   else tuple(int(v) for v in snap["camera"]["screen_clip"]))
    state.blend_mode = snap["blend"]["mode"]
    state.blend_alpha = int(snap["blend"]["alpha"])

    # 7) splitscreen viewport state
    vp = snap["viewport"]
    state.viewport_layout = vp["layout"]
    state.viewport_rects = [tuple(int(v) for v in r) for r in vp["rects"]]
    state.viewport_cameras = [tuple(int(v) for v in c) for c in vp["cameras"]]
    state.active_viewport = int(vp["active"])
    state.viewport_clip = (None if vp["clip"] is None
                           else tuple(int(v) for v in vp["clip"]))

    # 8) input (logical state; a windowed run re-polls hardware each frame)
    inp = snap["input"]
    state.keys = {int(k): bool(v) for k, v in inp["keys"]}
    state.keys_prev = {int(k): bool(v) for k, v in inp["keys_prev"]}
    state.mouse_x = int(inp["mouse_x"])
    state.mouse_y = int(inp["mouse_y"])
    state.mouse_btn = [bool(b) for b in inp["mouse_btn"]]
    state.mouse_btn_prev = [bool(b) for b in inp["mouse_btn_prev"]]
    state.gamepad_btn_state = set(inp["gamepad"])
    state.gamepad_btn_state_prev = set(inp["gamepad_prev"])
    state.player_btn_state = [set(s) for s in inp["player_btns"]]
    state.player_btn_state_prev = [set(s) for s in inp["player_btns_prev"]]

    # 9) tracker / sequencer state
    tr = snap["tracker"]
    state.sfx_patches = [_dec_sfx_patch(p) for p in tr["sfx_patches"]]
    state.music_patterns = [_enc_pattern(p) for p in tr["music_patterns"]]
    state.music_tracks = [list(t) for t in tr["music_tracks"]]
    state.audio_channels = [_dec_channel(c) for c in tr["audio_channels"]]
    state.music_fade = None   # transient fade ramp is never captured
    state.music_playing = (None if tr["music_playing"] is None
                           else {"track_id": int(tr["music_playing"]["track_id"]),
                                 "pattern_seq": int(tr["music_playing"]["pattern_seq"])})

    # 10) samples (PCM re-decoded deterministically; play cache cleared)
    slots = list(snap["samples"])
    while len(slots) < samples.NUM_SAMPLES:
        slots.append(samples.make_empty_sample_slot())
    samples.restore_from_cart(slots[:samples.NUM_SAMPLES])

    # 10b) anims (A2; .get: snapshots before A2 have no "anims" key)
    _dec_anims(snap.get("anims"))

    # 11) particles
    particles.restore_state(snap["particles"])

    # 12) screen pixels + surface clip (user clip x viewport clip resolved)
    screen = _surface_from_b64(snap["screen_b64"], (WIDTH, HEIGHT))
    state.screen = screen
    screen.set_clip(screen_clip)   # None = full screen

    # 13) deterministic resets for excluded state (see module docstring)
    state.font_cache = {}
    state.sfx_cache = {}
    state.note_sound_cache = {}
    state.sample_play_cache = {}
    state.next_cart_action = None
