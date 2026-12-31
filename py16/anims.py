"""
py16.anims
==========
A2 (art pipeline): named frame animations over sprite ids.

state.anims maps a name to one animation entry (plain data):

    {"frames": [sprite_id, ...], "frame_ms": int,
     "loop": "loop" | "once" | "pingpong"}

  * ``anim_set(name, frames, fps=8, loop="loop", frame_ms=None)`` define
  * ``anim_frame(name, tick) -> sprite_id`` resolve one frame
  * ``anim(name, tick, x, y)`` draw the resolved frame (spr() wrapper)
  * ``anim_get(name)`` / ``anim_del(name)`` inspect / remove

``tick`` is the caller's frame counter (the engine runs 60 FPS);
``frame_ms`` is stored metadata for game code (how long one frame is
shown). The entries are serialized under the additive top-level
``"anims"`` key in .p16 carts (py16.cart) and captured in snapshots
(py16.snapstate); old carts/snapshots without the key decode as {}.
"""

from . import state
from .sprites import spr

LOOP_MODES = ("loop", "once", "pingpong")
MAX_FRAME_ID = 1023


def init_state():
    """Reset: no animations defined (mirrors tracker.init_tracker_state)."""
    state.anims = {}


def _table():
    """state.anims dict, lazily created (reset paths may drop it)."""
    table = getattr(state, "anims", None)
    if table is None:
        table = {}
        state.anims = table
    return table


def _lookup(name):
    """One entry by name; unknown names raise KeyError (engine style:
    ValueError-family errors name the offending value)."""
    entry = _table().get(name)
    if entry is None:
        raise KeyError(f"unknown anim {name!r} (define it with anim_set)")
    return entry


# ----------------------------------------------------------------------
# define / resolve / draw
# ----------------------------------------------------------------------
def anim_set(name, frames, fps=8, loop="loop", frame_ms=None):
    """Define (or replace) the animation ``name``.

    frames: non-empty list of sprite ids 0..1023. fps>0 gives
    frame_ms = round(1000/fps); frame_ms= is the mutually exclusive
    alternative and wins when both are passed. loop is one of
    "loop" | "once" | "pingpong". Returns None.
    """
    if not isinstance(name, str) or not name:
        raise ValueError(f"anim name must be a non-empty str, got {name!r}")
    if loop not in LOOP_MODES:
        raise ValueError(f"loop must be one of {LOOP_MODES}, got {loop!r}")
    if isinstance(frames, (str, bytes)) or not isinstance(frames, (list, tuple)):
        raise ValueError(f"frames must be a list of sprite ids, got {frames!r}")
    ids = []
    for f in frames:
        if isinstance(f, bool) or not isinstance(f, int):
            raise ValueError(f"frames must be ints 0..{MAX_FRAME_ID}, got {f!r}")
        i = f
        if not 0 <= i <= MAX_FRAME_ID:
            raise ValueError(f"frames must be ints 0..{MAX_FRAME_ID}, got {i}")
        ids.append(i)
    if not ids:
        raise ValueError("frames must not be empty")
    if frame_ms is not None:
        try:
            ms = int(frame_ms)
        except (TypeError, ValueError):
            raise ValueError(f"frame_ms must be an int, got {frame_ms!r}")
        if ms <= 0:
            raise ValueError(f"frame_ms must be > 0, got {ms}")
    else:
        try:
            rate = float(fps)
        except (TypeError, ValueError):
            raise ValueError(f"fps must be a number > 0, got {fps!r}")
        if not rate > 0:
            raise ValueError(f"fps must be > 0, got {fps!r}")
        ms = max(1, int(round(1000.0 / rate)))
    _table()[name] = {"frames": ids, "frame_ms": ms, "loop": loop}


def anim_frame(name, tick):
    """Resolve one frame of ``name`` for frame counter ``tick``.

    loop     -> frames[tick % n]
    once     -> frames[min(max(tick, 0), n-1)]   (clamped at both ends)
    pingpong -> triangle wave 0,1,...,n-1,n-2,...,1 repeating.
    """
    entry = _lookup(name)
    frames = entry["frames"]
    n = len(frames)
    t = int(tick)
    mode = entry["loop"]
    if mode == "loop":
        return frames[t % n]
    if mode == "once":
        return frames[min(max(t, 0), n - 1)]
    # pingpong: period 2n-2; a single frame degenerates to always itself
    if n == 1:
        return frames[0]
    period = 2 * n - 2
    i = t % period
    return frames[i if i < n else period - i]


def anim(name, tick, x, y):
    """Draw the frame resolved for (name, tick) at (x, y) via spr().
    Returns the resolved sprite id."""
    sid = anim_frame(name, tick)
    spr(sid, x, y)
    return sid


# ----------------------------------------------------------------------
# inspect / remove
# ----------------------------------------------------------------------
def anim_get(name):
    """A copy of the entry {"frames", "frame_ms", "loop"} (safe to
    mutate). Unknown names raise KeyError."""
    entry = _lookup(name)
    return {"frames": list(entry["frames"]),
            "frame_ms": int(entry["frame_ms"]),
            "loop": str(entry["loop"])}


def anim_del(name):
    """Remove an animation. Missing names are ignored (no error):
    deletes are idempotent, so reset/cleanup code needs no guards."""
    _table().pop(name, None)


# ----------------------------------------------------------------------
# serialization (cart "anims" key / snapshot "anims" section)
# ----------------------------------------------------------------------
def serialize_for_cart():
    """state.anims as a JSON-safe dict (copy)."""
    return {name: {"frames": [int(f) for f in e["frames"]],
                   "frame_ms": int(e["frame_ms"]),
                   "loop": str(e["loop"])}
            for name, e in _table().items()}


def _normalize_entry(e):
    """One entry -> canonical form, strict (raises on malformed data)."""
    frames = [int(f) for f in (e.get("frames") or [])]
    if not frames or any(not 0 <= f <= MAX_FRAME_ID for f in frames):
        raise ValueError("bad frames")
    ms = int(e.get("frame_ms", 125))
    if ms <= 0:
        raise ValueError("bad frame_ms")
    loop = e.get("loop", "loop")
    if loop not in LOOP_MODES:
        raise ValueError("bad loop")
    return {"frames": frames, "frame_ms": ms, "loop": loop}


def restore_from_cart(data):
    """Rebuild state.anims from cart/snapshot data. None/missing -> {}
    (old carts and snapshots load fine); malformed entries are skipped
    (the cart loader is forgiving, like the sfx/samples restores)."""
    table = {}
    if isinstance(data, dict):
        for name, e in data.items():
            if not isinstance(e, dict):
                continue
            try:
                table[name] = _normalize_entry(e)
            except (AttributeError, TypeError, ValueError):
                continue
    state.anims = table
