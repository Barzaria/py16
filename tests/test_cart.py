"""Unit tests for py16.cart - save_cart -> load_cart round-trip."""
import copy
import json

import pytest

from py16 import state
from py16 import cart
from py16.sfx_data import (
    make_empty_sfx, make_empty_pattern, NOTES_PER_SFX, CHANNELS_PER_PAT,
    SFX_EMPTY,
)


def _build_small_state(engine):
    """A few map tiles (layers 0 and 2), flags, sfx, patterns, code."""
    from py16.maps import mset, fset

    mset(0, 0, 5, layer=0)
    mset(10, 20, 7, layer=0)
    mset(3, 4, 9, layer=2)          # layer 1 stays empty (serializes as None)
    fset(3, 2, True)
    fset(3, 5, True)
    fset(64, 0, True)

    state.sfx_patches[0] = dict(
        make_empty_sfx(),
        speed=3, loop_start=1, loop_end=4,
        notes=[(12, 3, 2, 1)] * NOTES_PER_SFX,
    )
    state.music_patterns[1] = dict(
        make_empty_pattern(),
        channels=[0] + [SFX_EMPTY] * (CHANNELS_PER_PAT - 1),
        loop=True,
    )
    state.music_tracks[2] = [1, 1, 2]
    state.cart_code = "def update():\n    pass\n\ndef draw():\n    pass\n"


def _snapshot_state():
    return {
        "map": copy.deepcopy(state.map_data),
        "map_layers": copy.deepcopy(state.map_layers),
        "flags": copy.deepcopy(state.sprite_flags),
        "sfx": copy.deepcopy(state.sfx_patches),
        "patterns": copy.deepcopy(state.music_patterns),
        "tracks": copy.deepcopy(state.music_tracks),
        "code": state.cart_code,
    }


def test_cart_roundtrip_state_equal(engine, tmp_path):
    _build_small_state(engine)
    expected = _snapshot_state()

    out = tmp_path / "cart.p16"
    cart.save_cart(str(out))
    assert out.exists()

    engine.reset()                                    # wipe all state
    assert state.cart_code == ""
    assert all(v == 0 for row in state.map_data for v in row)

    assert cart.load_cart(str(out)) is True

    loaded = _snapshot_state()
    assert loaded["map"] == expected["map"]
    assert loaded["map_layers"] == expected["map_layers"]
    assert loaded["flags"] == expected["flags"]
    assert loaded["sfx"] == expected["sfx"]
    assert loaded["patterns"] == expected["patterns"]
    assert loaded["tracks"] == expected["tracks"]
    assert loaded["code"] == expected["code"]


def test_cart_roundtrip_sfx_notes_stay_tuples(engine, tmp_path):
    _build_small_state(engine)
    out = tmp_path / "cart.p16"
    cart.save_cart(str(out))
    engine.reset()
    cart.load_cart(str(out))
    notes = state.sfx_patches[0]["notes"]
    assert notes == [(12, 3, 2, 1)] * NOTES_PER_SFX
    assert all(isinstance(n, tuple) for n in notes)


def test_cart_file_is_json_with_sheet(engine, tmp_path):
    _build_small_state(engine)
    out = tmp_path / "cart.p16"
    cart.save_cart(str(out))
    data = json.loads(out.read_text())
    assert data["version"] == 3
    assert data["engine"] == "py-16"
    assert data["width"] == 256 and data["height"] == 256
    assert isinstance(data["sheet"], str) and len(data["sheet"]) > 0
    assert data["code"].startswith("def update()")


def test_load_missing_cart_returns_false(engine, tmp_path):
    assert cart.load_cart(str(tmp_path / "missing.p16")) is False


# ----------------------------------------------------------------------
# A2 anims: additive "anims" key + legacy carts without it
# ----------------------------------------------------------------------
def _clean_anims():
    from py16 import anims
    anims.init_state()


def test_cart_roundtrip_anims(engine, tmp_path):
    from py16 import anims
    _clean_anims()
    try:
        anims.anim_set("walk", [2, 4, 6], fps=8)
        anims.anim_set("jump", [7], frame_ms=50, loop="once")
        anims.anim_set("wave", [1, 2], loop="pingpong", frame_ms=125)
        out = tmp_path / "anims.p16"
        cart.save_cart(str(out))

        _clean_anims()
        assert state.anims == {}
        assert cart.load_cart(str(out)) is True
        assert state.anims == {
            "walk": {"frames": [2, 4, 6], "frame_ms": 125, "loop": "loop"},
            "jump": {"frames": [7], "frame_ms": 50, "loop": "once"},
            "wave": {"frames": [1, 2], "frame_ms": 125, "loop": "pingpong"},
        }
    finally:
        _clean_anims()


def test_cart_legacy_dict_without_anims_loads_as_empty(engine, tmp_path):
    """A pre-A2 cart (no "anims" key) loads fine and resets anims to {}."""
    from py16 import anims
    _clean_anims()
    try:
        anims.anim_set("ghost", [1])
        out = tmp_path / "mod.p16"
        cart.save_cart(str(out))
        data = json.loads(out.read_text())
        assert "anims" in data                      # new carts always carry it
        del data["anims"]                           # ... old ones do not
        legacy = tmp_path / "legacy.p16"
        legacy.write_text(json.dumps(data))

        assert cart.load_cart(str(legacy)) is True
        assert state.anims == {}
    finally:
        _clean_anims()


def test_cart_loader_reads_known_keys_only(engine, tmp_path):
    """Old-engine safety: loaders index known keys only, so additive
    keys ("anims" on old engines, unknown future keys on this one) are
    ignored instead of breaking the load."""
    from py16 import anims
    _clean_anims()
    try:
        out = tmp_path / "future.p16"
        cart.save_cart(str(out))
        data = json.loads(out.read_text())
        data["anims"] = {"a": {"frames": [1], "frame_ms": 10,
                               "loop": "loop"}}
        data["future_field"] = {"x": 1}
        fwd = tmp_path / "future2.p16"
        fwd.write_text(json.dumps(data))

        assert cart.load_cart(str(fwd)) is True     # unknown key ignored
        assert state.anims == {"a": {"frames": [1], "frame_ms": 10,
                                    "loop": "loop"}}
    finally:
        _clean_anims()
