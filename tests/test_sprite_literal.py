"""A1 sprite literal (py16.sprite) - regression tests.

Covers the char-grid cel painter: the default hex color map
(case-insensitive), custom colors maps, the '.' skip char, 8x8 and
16x16 grids at slot 0 and nonzero slots (16x16 spills right/down across
adjacent slots), the inline return value, and every documented
ValueError (ragged rows, unknown chars, grids beyond the 256x256 sheet).
"""
import pygame
import pytest

import py16
from py16 import state
from py16.core import PALETTE


def _sheet_rgb(x, y):
    return tuple(state.sprite_sheet.get_at((x, y))[:3])


def _slot_origin(sid):
    return (sid % 32) * 8, (sid // 32) * 8


# ----------------------------------------------------------------------
# default hex color map
# ----------------------------------------------------------------------
def test_default_hex_map_case_insensitive(engine):
    sid = py16.sprite(0, ("0123456789abcdef", "0123456789ABCDEF"))
    assert sid == 0
    for x in range(16):
        assert _sheet_rgb(x, 0) == PALETTE[x]           # lowercase row
        assert _sheet_rgb(x, 1) == PALETTE[x]           # uppercase row


def test_default_map_grid_as_single_string(engine):
    # one string: rows split on whitespace/newlines
    py16.sprite(1, "12 34")
    assert _sheet_rgb(8, 0) == PALETTE[1]
    assert _sheet_rgb(9, 0) == PALETTE[2]
    assert _sheet_rgb(8, 1) == PALETTE[3]
    assert _sheet_rgb(9, 1) == PALETTE[4]
    py16.sprite(1, "56\n78")
    assert _sheet_rgb(8, 0) == PALETTE[5]
    assert _sheet_rgb(9, 1) == PALETTE[8]


# ----------------------------------------------------------------------
# custom colors map + '.' skip
# ----------------------------------------------------------------------
def test_custom_colors_map(engine):
    py16.sprite(0, ("#+", "o."), colors={"#": 8, "+": 12, "o": 200})
    assert _sheet_rgb(0, 0) == PALETTE[8]
    assert _sheet_rgb(1, 0) == PALETTE[12]
    assert _sheet_rgb(0, 1) == PALETTE[200]


def test_custom_map_replaces_default_and_dot_still_skips(engine):
    # '7' is a hex digit but NOT in the custom map -> error; '.' is
    # always the skip char, even with a custom map.
    with pytest.raises(ValueError):
        py16.sprite(0, ("7",), colors={"#": 8})
    state.sprite_sheet.set_at((0, 0), PALETTE[8])
    py16.sprite(0, (".",), colors={"#": 8})
    assert _sheet_rgb(0, 0) == PALETTE[8]


def test_dot_skip_preserves_previous_pixel(engine):
    # pre-paint the cel with a sentinel color, then paint a grid whose
    # '.' pixels must survive
    for y in range(8):
        for x in range(8):
            state.sprite_sheet.set_at((x, y), PALETTE[8])
    py16.sprite(0, ("0.", ".."))
    assert _sheet_rgb(0, 0) == PALETTE[0]        # written
    assert _sheet_rgb(1, 0) == PALETTE[8]        # skipped: kept
    assert _sheet_rgb(0, 1) == PALETTE[8]        # skipped: kept
    assert _sheet_rgb(1, 1) == PALETTE[8]        # skipped: kept


# ----------------------------------------------------------------------
# slot placement + spill
# ----------------------------------------------------------------------
def test_8x8_at_slot_zero_and_nonzero_slot(engine):
    # slot 0 -> sheet (0, 0)
    py16.sprite(0, tuple("88888888" for _ in range(8)))
    assert _sheet_rgb(0, 0) == PALETTE[8]
    assert _sheet_rgb(7, 7) == PALETTE[8]
    assert _sheet_rgb(8, 0) != PALETTE[8]

    # slot 5 -> sheet (40, 0)
    py16.sprite(5, tuple("cccccccc" for _ in range(8)))
    sx, sy = _slot_origin(5)
    assert (sx, sy) == (40, 0)
    assert _sheet_rgb(sx, sy) == PALETTE[12]
    assert _sheet_rgb(sx + 7, sy + 7) == PALETTE[12]
    assert _sheet_rgb(sx - 1, sy) != PALETTE[12]
    assert _sheet_rgb(sx + 8, sy) != PALETTE[12]


def test_16x16_at_slot_zero_and_nonzero_slot(engine):
    # slot 0: 16x16 spills into slots 0, 1, 32, 33
    py16.sprite(0, tuple("a" * 16 for _ in range(16)))
    assert _sheet_rgb(0, 0) == PALETTE[10]
    assert _sheet_rgb(15, 15) == PALETTE[10]
    assert _sheet_rgb(16, 0) != PALETTE[10]     # beyond the cel

    # slot 2 -> sheet (16, 0): spills into slots 2, 3, 34, 35
    py16.sprite(2, tuple("c" * 16 for _ in range(16)))
    sx, sy = _slot_origin(2)
    assert (sx, sy) == (16, 0)
    assert _sheet_rgb(sx, sy) == PALETTE[12]
    assert _sheet_rgb(sx + 15, sy + 15) == PALETTE[12]
    assert _sheet_rgb(sx + 16, sy) != PALETTE[12]


def test_returns_sid_usable_inline(engine):
    sid = py16.sprite(12, ("7",))
    assert sid == 12
    py16.spr(py16.sprite(13, ("8",)), 0, 0)     # inline form works
    assert _sheet_rgb(_slot_origin(13)[0], _slot_origin(13)[1]) == PALETTE[8]


def test_max_64x64_grid_at_slot_zero(engine):
    py16.sprite(0, tuple("7" * 64 for _ in range(64)))
    assert _sheet_rgb(0, 0) == PALETTE[7]
    assert _sheet_rgb(63, 63) == PALETTE[7]


# ----------------------------------------------------------------------
# validation errors
# ----------------------------------------------------------------------
def test_error_ragged_rows(engine):
    with pytest.raises(ValueError, match="ragged"):
        py16.sprite(0, ("123", "12"))
    with pytest.raises(ValueError, match="ragged"):
        py16.sprite(0, "123 12")


def test_error_char_not_in_colors(engine):
    with pytest.raises(ValueError, match="not in the colors map"):
        py16.sprite(0, ("12z",))
    with pytest.raises(ValueError, match="not in the colors map"):
        py16.sprite(0, ("#x",), colors={"#": 8})


def test_error_grid_beyond_sheet(engine):
    # slot 1023 sits at sheet (248, 248): 16x16 would spill off-sheet
    with pytest.raises(ValueError, match="beyond"):
        py16.sprite(1023, tuple("1" * 16 for _ in range(16)))
    # a slot whose row spills down off the sheet
    with pytest.raises(ValueError, match="beyond"):
        py16.sprite(1023, tuple("1" * 8 for _ in range(16)))


def test_error_empty_grid_and_bad_shapes(engine):
    with pytest.raises(ValueError, match="empty"):
        py16.sprite(0, ())
    with pytest.raises(ValueError, match="empty"):
        py16.sprite(0, "")
    with pytest.raises(ValueError):
        py16.sprite(0, ("",))
    with pytest.raises(ValueError):
        py16.sprite(0, 123)
    with pytest.raises(ValueError):
        py16.sprite(0, (1, 2))


def test_error_bad_sprite_id(engine):
    with pytest.raises(ValueError):
        py16.sprite(1024, ("1",))
    with pytest.raises(ValueError):
        py16.sprite(-1, ("1",))
    with pytest.raises(ValueError):
        py16.sprite(None, ("1",))


def test_error_oversized_grid(engine):
    with pytest.raises(ValueError, match="64"):
        py16.sprite(0, tuple("1" * 65 for _ in range(65)))


def test_error_bad_colors_map(engine):
    with pytest.raises(ValueError):
        py16.sprite(0, ("1",), colors={"##": 8})
    with pytest.raises(ValueError):
        py16.sprite(0, ("1",), colors={"#": 256})
    with pytest.raises(ValueError):
        py16.sprite(0, ("1",), colors={"#": "red"})
    with pytest.raises(ValueError):
        py16.sprite(0, ("1",), colors=["#"])


# ----------------------------------------------------------------------
# export surface (full sandbox wiring: tests/test_sandbox.py)
# ----------------------------------------------------------------------
def test_sprite_exported():
    assert "sprite" in py16.__all__
    assert callable(py16.sprite)


def test_sprite_rejects_non_int_sid(engine):
    """No silent float/bool truncation of the sprite id
    (review finding 7: int() coercion hid sprite(12.9) -> 12)."""
    with pytest.raises(ValueError, match="sprite id"):
        py16.sprite(12.9, ("11", "11"))
    with pytest.raises(ValueError, match="sprite id"):
        py16.sprite(True, ("11", "11"))
    with pytest.raises(ValueError, match="sprite id"):
        py16.sprite("2", ("11", "11"))
