"""A2 anims (py16.anims) - regression tests.

Cycle math for all three loop modes over a full period (incl. tick=0
and len(frames) == 1 / == 2 edges), anim_set validation, anim() pixel
drawing through the conftest engine fixture, anim_get/anim_del, and the
export surface (full sandbox wiring: tests/test_sandbox.py).
"""
import pygame
import pytest

import py16
from py16 import anims, state
from py16.core import PALETTE


@pytest.fixture(autouse=True)
def _anims_guard():
    """state.anims is not covered by conftest's engine reset - keep it
    from leaking into or out of these tests."""
    anims.init_state()
    yield
    anims.init_state()


def _frames(name, ticks):
    return [anims.anim_frame(name, t) for t in ticks]


# ----------------------------------------------------------------------
# anim_set: defaults + fps/frame_ms resolution
# ----------------------------------------------------------------------
def test_anim_set_defaults(engine):
    ret = anims.anim_set("walk", [2, 4, 6])
    assert ret is None
    assert state.anims["walk"] == {"frames": [2, 4, 6], "frame_ms": 125,
                                  "loop": "loop"}


def test_anim_set_fps_to_frame_ms(engine):
    anims.anim_set("a", [1], fps=4)
    assert state.anims["a"]["frame_ms"] == 250
    anims.anim_set("b", [1], fps=8)
    assert state.anims["b"]["frame_ms"] == 125


def test_anim_set_frame_ms_wins_over_fps(engine):
    anims.anim_set("a", [1], fps=1000, frame_ms=250)
    assert state.anims["a"]["frame_ms"] == 250
    anims.anim_set("b", [1], frame_ms=50)         # fps default is ignored
    assert state.anims["b"]["frame_ms"] == 50


def test_anim_set_replaces_existing(engine):
    anims.anim_set("a", [1])
    anims.anim_set("a", [2, 3], loop="once")
    assert state.anims["a"] == {"frames": [2, 3], "frame_ms": 125,
                               "loop": "once"}


# ----------------------------------------------------------------------
# cycle math: loop
# ----------------------------------------------------------------------
def test_loop_full_period(engine):
    anims.anim_set("a", [10, 11, 12])
    assert _frames("a", range(0, 7)) == [10, 11, 12, 10, 11, 12, 10]
    assert anims.anim_frame("a", 0) == 10          # tick=0 -> first frame


def test_loop_two_frames(engine):
    anims.anim_set("a", [10, 11])
    assert _frames("a", range(5)) == [10, 11, 10, 11, 10]


def test_loop_single_frame(engine):
    anims.anim_set("a", [7])
    assert _frames("a", range(4)) == [7, 7, 7, 7]


# ----------------------------------------------------------------------
# cycle math: once
# ----------------------------------------------------------------------
def test_once_full_period(engine):
    anims.anim_set("a", [10, 11, 12], loop="once")
    assert _frames("a", range(6)) == [10, 11, 12, 12, 12, 12]
    assert anims.anim_frame("a", 0) == 10          # tick=0 -> first frame


def test_once_two_frames(engine):
    anims.anim_set("a", [10, 11], loop="once")
    assert _frames("a", range(4)) == [10, 11, 11, 11]


def test_once_single_frame(engine):
    anims.anim_set("a", [7], loop="once")
    assert _frames("a", range(4)) == [7, 7, 7, 7]


def test_once_clamps_negative_ticks(engine):
    anims.anim_set("a", [10, 11, 12], loop="once")
    assert anims.anim_frame("a", -5) == 10


# ----------------------------------------------------------------------
# cycle math: pingpong
# ----------------------------------------------------------------------
def test_pingpong_full_period(engine):
    anims.anim_set("a", [10, 11, 12], loop="pingpong")
    # triangle wave: 0,1,...,n-1,n-2,...,1 repeating (period 2n-2 = 4)
    assert _frames("a", range(0, 9)) == [10, 11, 12, 11,
                                        10, 11, 12, 11, 10]
    assert anims.anim_frame("a", 0) == 10          # tick=0 -> first frame


def test_pingpong_two_frames(engine):
    anims.anim_set("a", [10, 11], loop="pingpong")
    assert _frames("a", range(5)) == [10, 11, 10, 11, 10]


def test_pingpong_single_frame(engine):
    anims.anim_set("a", [7], loop="pingpong")
    assert _frames("a", range(4)) == [7, 7, 7, 7]


# ----------------------------------------------------------------------
# validation
# ----------------------------------------------------------------------
def test_anim_set_validation_errors(engine):
    bad_calls = [
        dict(name="", frames=[1]),                 # empty name
        dict(name=5, frames=[1]),                  # non-str name
        dict(name="a", frames=[]),                 # empty frames
        dict(name="a", frames="12"),               # frames as str
        dict(name="a", frames=None),               # frames not a list
        dict(name="a", frames=[1, -1]),            # negative sprite id
        dict(name="a", frames=[1024]),             # sprite id too large
        dict(name="a", frames=["x"]),              # non-int frame
        dict(name="a", frames=[1], loop="spin"),   # unknown loop mode
        dict(name="a", frames=[1], fps=0),         # fps must be > 0
        dict(name="a", frames=[1], fps=-2),
        dict(name="a", frames=[1], fps="fast"),
        dict(name="a", frames=[1], frame_ms=0),    # frame_ms must be > 0
        dict(name="a", frames=[1], frame_ms=-1),
        dict(name="a", frames=[1], frame_ms="x"),
    ]
    for kwargs in bad_calls:
        with pytest.raises(ValueError):
            anims.anim_set(**kwargs)
        assert state.anims == {}, kwargs


def test_unknown_anim_raises_key_error(engine):
    with pytest.raises(KeyError):
        anims.anim_frame("nope", 0)
    with pytest.raises(KeyError):
        anims.anim_get("nope")
    with pytest.raises(KeyError):
        anims.anim("nope", 0, 0, 0)


# ----------------------------------------------------------------------
# anim_get / anim_del
# ----------------------------------------------------------------------
def test_anim_get_returns_copy(engine):
    anims.anim_set("a", [2, 4], frame_ms=60, loop="once")
    got = anims.anim_get("a")
    assert got == {"frames": [2, 4], "frame_ms": 60, "loop": "once"}
    got["frames"].append(999)
    got["loop"] = "loop"
    assert anims.anim_get("a") == {"frames": [2, 4], "frame_ms": 60,
                                   "loop": "once"}


def test_anim_del_removes_and_ignores_missing(engine):
    anims.anim_set("a", [1])
    anims.anim_del("a")
    assert "a" not in state.anims
    anims.anim_del("missing")                      # no error on missing


# ----------------------------------------------------------------------
# anim() draws the resolved frame's pixels
# ----------------------------------------------------------------------
def _fill_sprite(sprite_id, color_idx):
    from py16.sprites import sset
    sx = (sprite_id % 32) * 8
    sy = (sprite_id // 32) * 8
    for y in range(8):
        for x in range(8):
            sset(sx + x, sy + y, color_idx)


def test_anim_draws_resolved_frame(engine):
    _fill_sprite(3, 8)          # solid red
    _fill_sprite(7, 12)         # solid blue
    anims.anim_set("w", [3, 7])

    assert anims.anim("w", 0, 10, 20) == 3
    assert tuple(state.screen.get_at((10, 20))[:3]) == PALETTE[8]
    assert tuple(state.screen.get_at((17, 27))[:3]) == PALETTE[8]

    assert anims.anim("w", 1, 40, 50) == 7
    assert tuple(state.screen.get_at((40, 50))[:3]) == PALETTE[12]
    assert tuple(state.screen.get_at((47, 57))[:3]) == PALETTE[12]

    assert anims.anim("w", 2, 10, 20) == 3         # loop wraps
    assert tuple(state.screen.get_at((10, 20))[:3]) == PALETTE[8]


def test_anim_draw_respects_camera(engine):
    from py16.graphics import camera
    _fill_sprite(3, 8)
    anims.anim_set("w", [3])
    camera(2, 3)
    anims.anim("w", 0, 10, 20)
    camera(0, 0)
    assert tuple(state.screen.get_at((8, 17))[:3]) == PALETTE[8]


# ----------------------------------------------------------------------
# export surface (full sandbox wiring: tests/test_sandbox.py)
# ----------------------------------------------------------------------
def test_anims_exported():
    for name in ("anim_set", "anim_frame", "anim", "anim_get", "anim_del"):
        assert name in py16.__all__
        assert callable(getattr(py16, name))


# ------------------------------------------------- review fixes (D2 hardening)

def test_restore_skips_non_dict_entries(engine):
    """Malformed (non-dict) entries are skipped without dropping valid
    ones (review finding 5: AttributeError used to kill the whole table)."""
    anims.restore_from_cart({
        "good": {"frames": [1, 2], "frame_ms": 100, "loop": "loop"},
        "bad": 5,
        "bad2": "nope",
        "bad3": {"frames": [9999], "frame_ms": 100},   # ValueError path
        "good2": {"frames": [3], "frame_ms": 50, "loop": "once"},
    })
    assert set(state.anims) == {"good", "good2"}
    assert state.anims["good"]["frames"] == [1, 2]


def test_anim_set_rejects_non_int_frames(engine):
    """No silent float/bool truncation (review finding 7)."""
    with pytest.raises(ValueError, match="frames"):
        anims.anim_set("a", [1.9])
    with pytest.raises(ValueError, match="frames"):
        anims.anim_set("a", [True])
    with pytest.raises(ValueError, match="frames"):
        anims.anim_set("a", ["2"])
