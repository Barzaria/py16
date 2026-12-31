"""M4 (C3) serializable state snapshots - regression tests.

Beyond the contract test (test_contract_agent_api.py::test_m4_snapshot)
these pin the snapshot DATA CONTRACT itself:
  * JSON round-trip equality + byte-stable sorted dumps,
  * the documented field inventory (py16.snapstate),
  * the "no live Surfaces / no callables" rule,
  * exact restore into a fresh engine (snapshot -> restore -> snapshot),
  * frame_count + RNG continuity across restore,
  * the M3-sandboxed code rebind (working fns, init() NOT auto-called,
    malicious code rejected fail-closed),
  * particle system capture/restore,
  * documented exclusions (host instrumentation untouched, caches
    cleared),
  * the M4 cart-visibility decision: snapshot/restore are part of the
    sandboxed cart API surface (save-states inside carts).
"""
import base64
import hashlib
import json

import pytest

import py16
from py16 import state
from py16.sandbox import CartSecurityError, api_names

RND_CART = """
import py16

def update():
    pass

def draw():
    py16.cls(0)
    py16.rectfill(0, 0, 256, 224, int(py16.rnd(256)))

if __name__ == '__main__':
    py16.run(update, draw)
"""

SANDBOXED_CART = (
    "def init():\n"
    "    print('INIT-RAN')\n"
    "def update():\n"
    "    pass\n"
    "def draw():\n"
    "    py16.cls(5)\n"
)

MALICIOUS_CART = (
    "import os\n"
    "os.system('touch /tmp/m4-pwned')\n"
    "def update():\n"
    "    pass\n"
    "def draw():\n"
    "    pass\n"
)

REQUIRED_TOP = {
    "snapshot_version", "frame_count", "rng", "palette", "sprites",
    "map", "camera", "blend", "viewport", "input", "tracker", "samples",
    "anims", "particles", "cart", "screen_b64", "cart_stack",
}
JSON_TYPES = (dict, list, str, int, float, bool, type(None))


def _boot_rnd(engine, tmp_path, frames=3):
    cart = tmp_path / "rnd.py"
    cart.write_text(RND_CART)
    fns = engine.boot(cart)
    engine.step(fns, frames)
    return fns


def _walk(node, path):
    """Assert every value in the snapshot is a plain JSON type."""
    assert isinstance(node, JSON_TYPES), f"{path}: live object {type(node)}"
    if isinstance(node, dict):
        for k, v in node.items():
            assert isinstance(k, str), f"{path}: non-str key {k!r}"
            _walk(v, f"{path}/{k}")
    elif isinstance(node, list):
        for i, v in enumerate(node):
            _walk(v, f"{path}[{i}]")


# ----------------------------------------------------------------------
# JSON contract
# ----------------------------------------------------------------------
def test_json_roundtrip_and_byte_stable(engine, tmp_path):
    _boot_rnd(engine, tmp_path)
    snap = py16.snapshot()
    # round-trip identity (the contract)
    assert json.loads(json.dumps(snap)) == snap
    # capture is pure: a second capture equals the first
    assert py16.snapshot() == snap
    # byte-stable across two dumps of the same snapshot
    d1 = json.dumps(snap, sort_keys=True)
    d2 = json.dumps(snap, sort_keys=True)
    assert d1 == d2
    assert (hashlib.sha256(d1.encode("utf-8")).hexdigest()
            == hashlib.sha256(d2.encode("utf-8")).hexdigest())


def test_no_live_objects(engine, tmp_path):
    _boot_rnd(engine, tmp_path)
    snap = py16.snapshot()
    _walk(snap, "")
    # and the explicit headline rule
    import pygame
    assert not any(isinstance(v, pygame.Surface) for v in snap.values())


# ----------------------------------------------------------------------
# field inventory
# ----------------------------------------------------------------------
def test_field_inventory(engine):
    engine.reset()
    snap = py16.snapshot()
    assert snap["snapshot_version"] == 1
    assert REQUIRED_TOP <= set(snap), REQUIRED_TOP - set(snap)

    assert set(snap["rng"]) == {"version", "state", "gauss_next"}
    assert len(snap["rng"]["state"]) == 625

    assert {"base", "remap", "transparent", "sheet_colorkey"} <= set(snap["palette"])
    assert len(snap["palette"]["base"]) == 256
    assert len(snap["palette"]["remap"]) == 256

    assert {"sheet_b64", "flags"} <= set(snap["sprites"])
    assert len(snap["sprites"]["flags"]) == 1024

    assert {"data", "layers"} <= set(snap["map"])
    assert len(snap["map"]["data"]) == 128
    assert len(snap["map"]["data"][0]) == 128
    assert len(snap["map"]["layers"]) == 3          # layers 1..3

    assert {"x", "y", "clip", "screen_clip"} <= set(snap["camera"])
    assert {"mode", "alpha"} <= set(snap["blend"])
    assert {"layout", "rects", "cameras", "active", "clip"} <= set(snap["viewport"])

    assert {"keys", "keys_prev", "mouse_x", "mouse_y", "mouse_btn",
            "mouse_btn_prev", "gamepad", "gamepad_prev",
            "player_btns", "player_btns_prev"} <= set(snap["input"])

    assert {"sfx_patches", "music_patterns", "music_tracks",
            "audio_channels", "music_playing"} <= set(snap["tracker"])
    assert len(snap["tracker"]["audio_channels"]) == 8

    assert len(snap["samples"]) == 16
    assert isinstance(snap["anims"], dict)          # A2: name -> entry
    assert {"next_slot", "alive", "rows"} <= set(snap["particles"])
    assert len(snap["particles"]["alive"]) == 2000

    assert {"code", "code_file", "sandboxed", "meta"} <= set(snap["cart"])
    assert isinstance(snap["cart_stack"], list)

    # screen + sprite-sheet pixel payloads (raw RGB bytes, base64)
    assert len(base64.b64decode(snap["screen_b64"])) == 256 * 224 * 3
    assert len(base64.b64decode(snap["sprites"]["sheet_b64"])) == 256 * 256 * 3


# ----------------------------------------------------------------------
# restore correctness
# ----------------------------------------------------------------------
def test_restore_state_roundtrip(engine, tmp_path):
    """snapshot -> fresh engine -> restore -> snapshot == original."""
    _boot_rnd(engine, tmp_path)
    snap = py16.snapshot()
    engine.reset()
    py16.restore(snap)
    assert py16.snapshot() == snap


def test_frame_count_and_rng_continuity(engine, tmp_path):
    _boot_rnd(engine, tmp_path, frames=5)
    snap = py16.snapshot()
    assert snap["frame_count"] == 5
    after = [py16.rnd(1000) for _ in range(5)]    # perturb the RNG

    engine.reset()
    fns = engine.load_py(tmp_path / "rnd.py")
    py16.restore(snap)
    assert state.frame_count == 5                 # preserved exactly
    again = [py16.rnd(1000) for _ in range(5)]
    assert again == after                         # RNG stream continued


def test_particles_restored(engine):
    engine.reset()
    py16.seed(3)
    for i in range(10):
        py16.particle(i * 3.0, 40.0, vx=1.5, vy=-0.25,
                      life=60, color=8, drag=0.98)
    n = py16.particles_count()
    assert n == 10
    snap = py16.snapshot()

    py16.particles_clear()
    assert py16.particles_count() == 0

    py16.restore(snap)
    assert py16.particles_count() == n
    assert py16.snapshot() == snap                # exact float data


# ----------------------------------------------------------------------
# code rebind (M3 sandbox consistency)
# ----------------------------------------------------------------------
def test_restore_rebinds_sandboxed_code(engine, capsys):
    engine.reset()
    state.cart_code = SANDBOXED_CART
    state.cart_code_sandboxed = True
    snap = py16.snapshot()

    engine.reset()
    py16.restore(snap)
    # update/draw/init re-bound from the code string through the sandbox
    assert callable(state.cart_update_fn)
    assert callable(state.cart_draw_fn)
    assert callable(state.cart_init_fn)
    assert state.cart_code == SANDBOXED_CART
    # the rebound draw() really works
    state.cart_draw_fn()
    assert tuple(state.screen.get_at((2, 2))[:3]) == py16.PALETTE[5]
    # init() is bound but NOT auto-called (restore is a state op)
    assert "INIT-RAN" not in capsys.readouterr().out
    state.cart_init_fn()
    assert "INIT-RAN" in capsys.readouterr().out


def test_restore_rejects_malicious_code_fail_closed(engine):
    engine.reset()
    snap = py16.snapshot()
    snap["cart"]["code"] = MALICIOUS_CART
    snap["cart"]["sandboxed"] = True
    state.frame_count = 42

    with pytest.raises(CartSecurityError):
        py16.restore(snap)
    # fail closed: the engine state is untouched
    assert state.frame_count == 42


# ----------------------------------------------------------------------
# documented exclusions + cart visibility
# ----------------------------------------------------------------------
def test_host_instrumentation_and_caches(engine):
    engine.reset()
    state.font_cache[("A", 7)] = object()         # cache fill (live-ish)
    state.frame_hook = lambda: None
    state.controller_poll_enabled = False
    snap = py16.snapshot()

    py16.restore(snap)
    assert state.frame_hook is not None           # host hook survives
    assert state.controller_poll_enabled is False
    assert state.font_cache == {}                 # caches cleared
    assert state.sfx_cache == {}
    assert state.next_cart_action is None         # flow control reset
    state.frame_hook = None
    state.controller_poll_enabled = True


def test_snapshot_restore_cart_visible():
    """M4 decision: snapshot/restore are pure state ops and ARE part of
    the sandboxed cart API (carts get save-states), like save_cart/
    load_cart already are."""
    names = api_names()
    assert {"snapshot", "restore"} <= set(names)


# ----------------------------------------------------------------------
# A2 anims: snapshot/restore keeps the anims table continuous
# ----------------------------------------------------------------------
def test_anims_survive_snapshot_restore(engine):
    from py16 import anims
    anims.init_state()
    try:
        anims.anim_set("walk", [2, 4, 6], fps=8)
        anims.anim_set("wave", [1, 2], loop="pingpong", frame_ms=125)
        snap = py16.snapshot()
        assert snap["anims"]["walk"] == {"frames": [2, 4, 6],
                                        "frame_ms": 125, "loop": "loop"}

        anims.init_state()
        assert state.anims == {}
        py16.restore(snap)
        assert state.anims == {
            "walk": {"frames": [2, 4, 6], "frame_ms": 125, "loop": "loop"},
            "wave": {"frames": [1, 2], "frame_ms": 125, "loop": "pingpong"},
        }
        assert py16.snapshot() == snap             # exact round-trip
    finally:
        anims.init_state()


def test_snapshot_without_anims_key_restores_empty(engine):
    """Pre-A2 snapshots (no "anims" key) restore fine, decoding as {}."""
    from py16 import anims
    anims.init_state()
    try:
        anims.anim_set("ghost", [1])
        snap = py16.snapshot()
        del snap["anims"]
        py16.restore(snap)
        assert state.anims == {}
    finally:
        anims.init_state()
