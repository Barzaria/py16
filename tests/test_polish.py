"""M6 spec-polish edge cases (A2 priority, A3+ pal_rgb, D1 sheet).

Regression/edge coverage on top of the flipped contract tests in
test_contract_agent_api.py: priority call-order independence (all
orders), layer 1/3 band placement, multiple priority sprites, the
"non-users are unchanged" guarantee, pal_rgb edge indices / clamping /
sget duplicate semantics / snapshot coverage, and the diffable sheet
sidecar round-trip + loader precedence.
"""
import json

import pygame
import pytest

import py16
from py16 import state
from py16.core import PALETTE, DEFAULT_PALETTE


# ----------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------
def _fill_sprite(sprite_id, color_idx):
    """Paint one 8x8 sprite cel solid."""
    from py16.sprites import sset
    sx = (sprite_id % 32) * 8
    sy = (sprite_id // 32) * 8
    for y in range(8):
        for x in range(8):
            sset(sx + x, sy + y, color_idx)


def _paint_scene_sprites():
    _fill_sprite(1, 8)      # solid red    -> fg (layer 2/3) tile
    _fill_sprite(2, 12)     # solid blue   -> priority sprite
    _fill_sprite(3, 10)     # solid yellow -> bg (layer 0/1) tile


def _arr():
    return pygame.surfarray.array3d(state.screen)


def _px(arr, x, y):
    return tuple(arr[x, y])


@pytest.fixture(autouse=True)
def _palette_guard():
    """Keep pal_rgb() mutations from leaking into other test modules
    (this file runs before test_samples/test_sandbox/test_snapshot/
    test_sprites)."""
    saved = list(PALETTE)
    saved_custom = dict(getattr(state, "pal_custom", {}) or {})
    yield
    for i, c in enumerate(saved):
        PALETTE[i] = c
    state.pal_custom = saved_custom


# ----------------------------------------------------------------------
# A2 - priority call orders
# ----------------------------------------------------------------------
_ORDERS = {
    # name: how the frame is composed (fg = layer-2 red tile, bg =
    # layer-0 yellow tiles, pri = priority sprite 2 at (0,0) and (8,0))
    "sprites_last":  ("bg", "fg", "pri"),
    "sprites_middle": ("bg", "pri", "fg"),
    "sprites_first": ("pri", "bg", "fg"),
}


def _compose(order, bg=0, fg=2):
    from py16.maps import mset, draw_map
    from py16.sprites import spr
    from py16.graphics import cls

    mset(0, 0, 3, layer=bg)
    mset(1, 0, 3, layer=bg)
    mset(0, 0, 1, layer=fg)

    cls(0)
    for step in order:
        if step == "bg":
            draw_map(0, 0, 0, 0, 2, 1, layer=bg)
        elif step == "fg":
            draw_map(0, 0, 0, 0, 1, 1, layer=fg)
        else:
            spr(2, 0, 0)     # fully covered by fg -> must stay red
            spr(2, 8, 0)     # over bg only        -> must be blue


@pytest.mark.parametrize("order", ["sprites_last", "sprites_middle",
                                   "sprites_first"])
def test_priority_call_order_same_pixels(engine, order):
    """M6 A2: over layer 0, under layer 2, in EVERY call order."""
    _paint_scene_sprites()
    py16.fset(2, 7, True)
    _compose(_ORDERS[order])
    arr = _arr()
    assert _px(arr, 2, 2) == PALETTE[8], \
        f"{order}: priority sprite drew OVER layer 2"
    assert _px(arr, 10, 2) == PALETTE[12], \
        f"{order}: priority sprite did not draw OVER layer 0"


def test_priority_all_orders_identical_screen(engine):
    """All three call orders must produce byte-identical frames."""
    hashes = []
    for name in ("sprites_last", "sprites_middle", "sprites_first"):
        engine.reset()
        _paint_scene_sprites()
        py16.fset(2, 7, True)
        _compose(_ORDERS[name])
        hashes.append(engine.hash_screen())
    assert hashes[0] == hashes[1] == hashes[2], \
        f"call orders diverged: {dict(zip(_ORDERS, hashes))}"


# ----------------------------------------------------------------------
# A2 - layers 1 and 3
# ----------------------------------------------------------------------
def test_priority_over_layer1_under_layer3(engine):
    """Layer 1 behaves like layer 0 (priority sprite over it); layer 3
    behaves like layer 2 (priority sprite under it)."""
    _paint_scene_sprites()
    py16.fset(2, 7, True)
    from py16.maps import mset, draw_map
    from py16.sprites import spr
    from py16.graphics import cls

    # scene 1: layer 1 bg + layer 3 fg, sprite drawn LAST
    mset(0, 0, 3, layer=1)    # yellow at x 0..15 on layer 1
    mset(0, 0, 1, layer=3)    # red at x 0..7 on layer 3
    cls(0)
    draw_map(0, 0, 0, 0, 2, 1, layer=1)
    draw_map(0, 0, 0, 0, 1, 1, layer=3)
    spr(2, 0, 0)
    spr(2, 8, 0)
    arr = _arr()
    assert _px(arr, 2, 2) == PALETTE[8], "priority sprite drew OVER layer 3"
    assert _px(arr, 10, 2) == PALETTE[12], "priority sprite under layer 1"

    # scene 2: same, sprite FIRST
    cls(0)
    spr(2, 0, 0)
    spr(2, 8, 0)
    draw_map(0, 0, 0, 0, 2, 1, layer=1)
    draw_map(0, 0, 0, 0, 1, 1, layer=3)
    arr = _arr()
    assert _px(arr, 2, 2) == PALETTE[8], "sprite-first: OVER layer 3"
    assert _px(arr, 10, 2) == PALETTE[12], "sprite-first: under layer 1"


# ----------------------------------------------------------------------
# A2 - multiple priority sprites
# ----------------------------------------------------------------------
def test_two_priority_sprites_call_order_in_band(engine):
    """Two priority sprites share the band: the later spr() wins the
    overlap; both stay under the foreground."""
    _fill_sprite(1, 8)     # red    -> fg tile at x 0..7
    _fill_sprite(2, 12)    # blue   -> priority A at (8,0): x 8..15
    _fill_sprite(4, 10)    # yellow -> priority B at (12,0): x 12..19
    py16.fset(2, 7, True)
    py16.fset(4, 7, True)
    from py16.maps import mset, draw_map
    from py16.sprites import spr
    from py16.graphics import cls

    mset(0, 0, 1, layer=2)     # red fg tile at x 0..7

    # B first, then A: A wins the overlap x 12..15
    cls(0)
    draw_map(0, 0, 0, 0, 1, 1, layer=2)
    spr(4, 12, 0)              # yellow x 12..19
    spr(2, 8, 0)               # blue   x 8..15 (drawn later)
    arr = _arr()
    assert _px(arr, 2, 2) == PALETTE[8], "fg tile not on top"
    assert _px(arr, 10, 2) == PALETTE[12], "A's own pixels"
    assert _px(arr, 13, 2) == PALETTE[12], "later priority sprite must win"
    assert _px(arr, 17, 2) == PALETTE[10], "B keeps pixels A did not cover"

    # A first, then B: B wins the overlap
    cls(0)
    draw_map(0, 0, 0, 0, 1, 1, layer=2)
    spr(2, 8, 0)               # blue   x 8..15
    spr(4, 12, 0)              # yellow x 12..19 (drawn later)
    arr = _arr()
    assert _px(arr, 2, 2) == PALETTE[8], "fg tile not on top"
    assert _px(arr, 10, 2) == PALETTE[12], "A keeps pixels B did not cover"
    assert _px(arr, 13, 2) == PALETTE[10], "later priority sprite must win"


# ----------------------------------------------------------------------
# A2 - non-users of bit 7 unchanged
# ----------------------------------------------------------------------
def test_plain_sprite_stays_immediate_mode(engine):
    """A sprite WITHOUT bit 7 drawn after draw_map(2) still covers it
    (immediate-mode semantics preserved)."""
    _fill_sprite(1, 8)     # red -> fg tile
    _fill_sprite(2, 12)    # blue -> plain sprite (no flag!)
    from py16.maps import mset, draw_map
    from py16.sprites import spr
    from py16.graphics import cls

    mset(0, 0, 1, layer=2)
    cls(0)
    draw_map(0, 0, 0, 0, 1, 1, layer=2)
    spr(2, 0, 0)               # NO bit 7: immediate, covers the fg tile
    arr = _arr()
    assert _px(arr, 2, 2) == PALETTE[12], \
        "plain sprite must draw OVER layer 2 (immediate mode)"


def test_claims_reset_on_cls(engine):
    """The z-claims are per-frame: cls() clears them, so a priority
    sprite may paint over a spot the foreground covered before cls()."""
    _fill_sprite(1, 8)
    _fill_sprite(2, 12)
    py16.fset(2, 7, True)
    from py16.maps import mset, draw_map
    from py16.sprites import spr
    from py16.graphics import cls

    mset(0, 0, 1, layer=2)
    cls(0)
    draw_map(0, 0, 0, 0, 1, 1, layer=2)
    spr(2, 0, 0)               # excluded -> stays red
    assert _px(_arr(), 2, 2) == PALETTE[8]

    cls(0)                     # new frame: claims gone
    spr(2, 0, 0)               # may paint now
    assert _px(_arr(), 2, 2) == PALETTE[12], \
        "cls() must reset the priority claims"


# ----------------------------------------------------------------------
# A3+ - pal_rgb
# ----------------------------------------------------------------------
def test_pal_rgb_edge_indices(engine):
    """Entries 0 and 255 render exactly; out-of-range channels clamp."""
    from py16.graphics import cls, rectfill, pal_rgb

    pal_rgb(0, 10, 20, 30)
    pal_rgb(255, 1, 2, 3)
    pal_rgb(5, 300, -20, 128)      # clamps to (255, 0, 128)
    cls(7)
    rectfill(0, 0, 8, 8, 0)
    rectfill(8, 0, 8, 8, 255)
    rectfill(16, 0, 8, 8, 5)
    arr = _arr()
    assert _px(arr, 2, 2) == (10, 20, 30)
    assert _px(arr, 10, 2) == (1, 2, 3)
    assert _px(arr, 18, 2) == (255, 0, 128)


def test_pal_rgb_sget_duplicate_semantics(engine):
    """Documented semantics: sget resolves against the live palette
    (base + pal_rgb), lowest index wins on duplicate RGBs."""
    from py16.sprites import sset, sget
    from py16.graphics import pal_rgb

    pal_rgb(5, 200, 30, 40)        # unique custom color
    sset(3, 3, 5)
    assert sget(3, 3) == 5, "unique pal_rgb color must round-trip"

    pal_rgb(6, 200, 30, 40)        # duplicate of entry 5
    sset(4, 4, 6)
    assert sget(4, 4) == 5, \
        "duplicate RGB must resolve to the LOWEST index (documented)"


def test_pal_rgb_snapshot_coverage(engine):
    """pal_rgb state is snapstate-covered via palette.base; the
    pal_custom read mirror works through state_get."""
    from py16.graphics import pal_rgb, rectfill, cls

    pal_rgb(5, 200, 30, 40)
    py16.fset(3, 7, True)          # priority flag is a plain sprite flag
    snap = py16.snapshot()

    # wreck the state, then restore
    PALETTE[5] = (1, 1, 1)
    py16.fset(3, 7, False)
    py16.restore(snap)

    assert tuple(PALETTE[5]) == (200, 30, 40), \
        "palette.base must restore pal_rgb entries"
    assert py16.fget(3, 7) is True, "sprites.flags must restore bit 7"

    cls(0)
    rectfill(0, 0, 8, 8, 5)
    assert _px(_arr(), 2, 2) == (200, 30, 40)

    # state_get sees the custom entries (M5 state-path surface)
    from py16 import mcp
    got = mcp.state_get("pal_custom")
    val = got["value"]
    entry = val.get("5", val.get(5))
    assert got["ok"] and entry == [200, 30, 40], got


def test_pal_single_arg_resets_entry(engine):
    """pal(c0) with one argument resets that remap entry (was: crash)."""
    from py16.graphics import pal, color_rgb

    pal(5, 8)                      # entry 5 renders as entry 8
    assert color_rgb(5) == PALETTE[8]
    pal(5)                         # single-arg: identity again
    assert color_rgb(5) == PALETTE[5]


# ----------------------------------------------------------------------
# D1 - diffable sheet sidecar
# ----------------------------------------------------------------------
def _sheet_rgb():
    return pygame.surfarray.array3d(state.sprite_sheet).copy()


def test_sheet_sidecar_roundtrip_exact(engine, tmp_path):
    """save_cart writes game.sheet.png; loading it restores the sheet
    pixel-exact (PNG is preferred when present)."""
    from py16 import cart as cart_mod

    _paint_scene_sprites()
    expected = _sheet_rgb()

    out = tmp_path / "game.p16"
    cart_mod.save_cart(str(out))
    side = tmp_path / "game.sheet.png"
    assert side.exists(), "no sheet.png sidecar next to the cart"

    # sidecar content == the live sheet, pixel for pixel
    img = pygame.image.load(str(side))
    import numpy as np
    assert np.array_equal(pygame.surfarray.array3d(img), expected), \
        "sidecar PNG does not match the sprite sheet"

    engine.reset()
    assert cart_mod.load_cart(str(out)) is True
    assert _sheet_rgb().tolist() == expected.tolist(), \
        "sheet did not round-trip through the sidecar"


def test_sheet_base64_only_still_loads(engine, tmp_path):
    """MILESTONES D1: base64-only carts still load (no sidecar)."""
    from py16 import cart as cart_mod

    _paint_scene_sprites()
    expected = _sheet_rgb()

    out = tmp_path / "game.p16"
    cart_mod.save_cart(str(out))
    (tmp_path / "game.sheet.png").unlink()      # base64-only cart

    engine.reset()
    assert cart_mod.load_cart(str(out)) is True
    assert _sheet_rgb().tolist() == expected.tolist(), \
        "base64-only cart must load the sheet exactly"


def test_sheet_png_preferred_over_base64(engine, tmp_path):
    """Loader precedence (documented): the sidecar PNG wins when both
    exist - it is the human-editable artifact."""
    from py16 import cart as cart_mod

    _fill_sprite(2, 12)
    out = tmp_path / "game.p16"
    cart_mod.save_cart(str(out))

    # human edit: paint one sheet pixel white in the PNG
    side = tmp_path / "game.sheet.png"
    img = pygame.image.load(str(side))
    img.set_at((50, 50), (255, 255, 255))
    pygame.image.save(img, str(side))

    engine.reset()
    assert cart_mod.load_cart(str(out)) is True
    assert _sheet_rgb()[50, 50].tolist() == [255, 255, 255], \
        "PNG sidecar must be preferred over the embedded base64 sheet"


def test_sheet_corrupt_sidecar_falls_back_to_base64(engine, tmp_path):
    """A broken sidecar must not brick the cart: fall back to base64."""
    from py16 import cart as cart_mod

    _paint_scene_sprites()
    expected = _sheet_rgb()
    out = tmp_path / "game.p16"
    cart_mod.save_cart(str(out))
    (tmp_path / "game.sheet.png").write_bytes(b"not a png")

    engine.reset()
    assert cart_mod.load_cart(str(out)) is True
    assert _sheet_rgb().tolist() == expected.tolist()


def test_cart_persists_pal_rgb(engine, tmp_path):
    """The cart JSON carries the pal_rgb deltas and re-applies them on
    load."""
    from py16 import cart as cart_mod
    from py16.graphics import pal_rgb

    pal_rgb(9, 11, 22, 33)
    out = tmp_path / "game.p16"
    cart_mod.save_cart(str(out))

    data = json.loads(out.read_text())
    assert [9, 11, 22, 33] in data.get("pal_rgb", []), \
        f"pal_rgb delta missing from cart JSON: {data.get('pal_rgb')}"

    # wipe the customization, then load
    PALETTE[9] = DEFAULT_PALETTE[9]
    state.pal_custom = {}
    assert cart_mod.load_cart(str(out)) is True
    assert tuple(PALETTE[9]) == (11, 22, 33), \
        "load must re-apply the cart's pal_rgb entries"
