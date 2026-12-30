"""Unit tests for py16.graphics - palette remap, transparency, blending,
camera/clip state, and one tiny render check."""
import pygame
import pytest

from py16 import state
from py16.core import PALETTE, color_rgb, WIDTH, HEIGHT
from py16 import graphics


# ------------------------------------------------------------------- pal
def test_pal_remaps_index(engine):
    graphics.pal(1, 2)
    assert state.pal_remap[1] == 2
    assert color_rgb(1) == PALETTE[2]
    # other entries untouched
    assert state.pal_remap[2] == 2
    assert color_rgb(2) == PALETTE[2]


def test_pal_masks_indices(engine):
    graphics.pal(256 + 3, 5)       # c0 masked with 0xFF
    assert state.pal_remap[3] == 5
    graphics.pal(7, 300)           # c1 masked with 0xFF
    assert state.pal_remap[7] == 300 & 0xFF


def test_pal_reset(engine):
    graphics.pal(4, 9)
    graphics.pal()
    assert state.pal_remap == list(range(256))


def test_pal_clears_font_cache(engine):
    state.font_cache[("A", 7)] = object()
    graphics.pal(1, 2)
    assert state.font_cache == {}


# ------------------------------------------------------------------ palt
def test_palt_add_and_remove(engine):
    graphics.palt(3, True)
    assert 3 in state.transparent
    graphics.palt(3, False)
    assert 3 not in state.transparent


def test_palt_reset_is_only_zero(engine):
    graphics.palt(5, True)
    graphics.palt()
    assert state.transparent == {0}


def test_palt_empty_clears_colorkey(engine):
    graphics.palt(0, False)
    assert state.transparent == set()
    assert state.sprite_sheet.get_colorkey() is None


# ------------------------------------------------------------- blend_mode
def test_blend_mode_state(engine):
    graphics.blend_mode("add")
    assert state.blend_mode == "add"
    graphics.blend_mode("sub")
    assert state.blend_mode == "sub"
    graphics.blend_mode("alpha", 200)
    assert state.blend_mode == "alpha"
    assert state.blend_alpha == 200


def test_blend_mode_rejects_unknown(engine):
    graphics.blend_mode("add")
    graphics.blend_mode("bogus")
    assert state.blend_mode == "add"


def test_blend_mode_clamps_alpha(engine):
    graphics.blend_mode("alpha", 300)
    assert state.blend_alpha == 255
    graphics.blend_mode("alpha", -5)
    assert state.blend_alpha == 0
    graphics.blend_mode()          # default resets to normal
    assert state.blend_mode == "normal"


# ------------------------------------------------------- camera and clip
def test_camera_state(engine):
    graphics.camera(5, 7)
    assert (state.cam_x, state.cam_y) == (5, 7)
    graphics.camera()              # reset
    assert (state.cam_x, state.cam_y) == (0, 0)


def test_camera_truncates_to_int(engine):
    graphics.camera(1.9, -2.9)
    assert (state.cam_x, state.cam_y) == (1, -2)


def test_clip_state(engine):
    graphics.clip(1, 2, 30, 40)
    assert state.clip_rect == (1, 2, 30, 40)
    assert state.screen.get_clip() == pygame.Rect(1, 2, 30, 40)
    graphics.clip()                # reset
    assert state.clip_rect is None
    assert state.screen.get_clip() == pygame.Rect(0, 0, WIDTH, HEIGHT)


# ------------------------------------------------------------ render check
def test_rectfill_fills_screen_surface(engine):
    graphics.rectfill(10, 20, 4, 4, 8)
    arr = pygame.surfarray.array3d(state.screen)
    assert tuple(arr[10, 20]) == PALETTE[8]
    assert tuple(arr[13, 23]) == PALETTE[8]
    # just outside the rect: still background black
    assert tuple(arr[9, 20]) == (0, 0, 0)
    assert tuple(arr[14, 24]) == (0, 0, 0)


def test_rectfill_respects_camera(engine):
    graphics.camera(10, 20)
    graphics.rectfill(10, 20, 4, 4, 8)   # world (10,20) -> screen (0,0)
    arr = pygame.surfarray.array3d(state.screen)
    assert tuple(arr[0, 0]) == PALETTE[8]
    assert tuple(arr[3, 3]) == PALETTE[8]
    assert tuple(arr[4, 4]) == (0, 0, 0)


def test_rectfill_respects_pal_remapped_color(engine):
    graphics.pal(8, 12)            # color 8 drawn as palette entry 12
    graphics.rectfill(0, 0, 2, 2, 8)
    arr = pygame.surfarray.array3d(state.screen)
    assert tuple(arr[0, 0]) == PALETTE[12]
