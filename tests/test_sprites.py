"""Unit tests for py16.sprites - sprite sheet pixel round-trip."""
import pygame

from py16 import state
from py16.core import PALETTE, SHEET_SIZE
from py16.sprites import sset, sget


# Palette entries whose RGB is unique in the 256-color table (so the
# nearest-color lookup in sget() must return the same index).
UNIQUE_INDICES = [1, 3, 8, 12, 31]


def test_sset_sget_roundtrip(engine):
    for i, idx in enumerate(UNIQUE_INDICES):
        x, y = i * 3 + 1, i * 5 + 2
        sset(x, y, idx)
        assert sget(x, y) == idx


def test_sset_writes_palette_rgb(engine):
    sset(0, 0, 8)
    r, g, b = state.sprite_sheet.get_at((0, 0))[:3]
    assert (r, g, b) == PALETTE[8]


def test_sget_untouched_pixel_is_zero(engine):
    # sheet is filled with PALETTE[0]; index 0 must be reported
    assert sget(100, 100) == 0


def test_sset_overwrites(engine):
    sset(0, 0, 8)
    sset(0, 0, 12)
    assert sget(0, 0) == 12


def test_sset_masks_color_index(engine):
    sset(4, 4, 8 + 256)           # & 0xFF before palette lookup
    assert sget(4, 4) == 8


def test_bounds_are_safe(engine):
    sset(-1, 0, 5)                # no crash, no effect
    sset(0, SHEET_SIZE, 5)
    sset(SHEET_SIZE, 0, 5)
    assert sget(-1, 0) == 0
    assert sget(SHEET_SIZE, 0) == 0
    assert sget(300, 300) == 0
