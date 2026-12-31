#!/usr/bin/env python
"""Build the A3 PNG-import demo cart: PNG -> load_spritesheet -> cart.

Reproducible worked example for docs/modding.md ("PNG import"). Run
from the clone root (headless - dummy SDL drivers, no display needed):

    .venv/bin/python examples/modding/make_png_import_demo.py

What it does (a DATA-FIRST cart: the code string has no init(), so no
boot ever re-sprays the sheet - the imported pixels are live data):

  1. hand-write a schema-v3 .p16 carrying a tiny sandboxed code string
     (update/draw only - never touches sheet/map/flags);
  2. boot it through the real cart path (load_cart + execute_code);
  3. set a custom palette entry with pal_rgb (A3: PNG quantization
     resolves against the EFFECTIVE palette - factory + pal_rgb deltas);
  4. quantize a generated PNG into the sprite sheet with load_spritesheet
     (exact palette colors, off-palette colors, one custom-palette color);
  5. save_cart() -> examples/modding/png_import_demo.p16 (+ the
     png_import_demo.sheet.png sidecar);
  6. round-trip checks: reload the cart (sheet sidecar + pal_rgb
     restored), re-import the same PNG into a fresh sheet (byte-identical
     to the cart's sheet), and numpy/python quantization parity.
"""
import base64
import json
import os
import sys

# Headless before any pygame import.
os.environ["SDL_VIDEODRIVER"] = "dummy"
os.environ["SDL_AUDIODRIVER"] = "dummy"
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

HERE = os.path.dirname(os.path.abspath(__file__))
CLONE_ROOT = os.path.dirname(os.path.dirname(HERE))
if CLONE_ROOT not in sys.path:            # import the real package, not a stub
    sys.path.insert(0, CLONE_ROOT)

import pygame                            # noqa: E402
from PIL import Image                    # noqa: E402

from py16 import anims                   # noqa: E402
from py16 import cart as cart_mod        # noqa: E402
from py16 import cart_runtime            # noqa: E402
from py16 import code_editor             # noqa: E402
from py16 import samples, sprites, tracker   # noqa: E402
from py16 import state                   # noqa: E402
from py16.core import DEFAULT_PALETTE    # noqa: E402
from py16.sandbox import check_cart_code # noqa: E402

SOURCE = os.path.join(HERE, "png_import_source.png")
DEMO = os.path.join(HERE, "png_import_demo.p16")

# ----------------------------------------------------------------------
# the cart's code string: data-first - draw-only logic, no init()
# (imports are not part of the cart language: the py16 API is injected)
# ----------------------------------------------------------------------
CODE = """def update():
    pass

def draw():
    cls(0)
    spr(1, 120, 100, 2, 2)
    text("PNG IMPORT DEMO", 4, 4, 7)
"""

# custom palette entry 5 (A3: effective-palette quantization demo)
PAL_EDITS = [(5, (12, 34, 56))]

# source-PNG layout (64x32, sub-256 -> placed at the sheet origin):
#   (0..15,  0..15) exact factory color of entry 8
#   (16..31, 0..15) exact factory color of entry 3
#   (32..47, 0..15) off-palette color -> must quantize to entry 8
#   (48..63, 0..15) custom-palette color -> must quantize to entry 5
#   (0..63, 16..31) checker of entries 12 / 7
OFF_PALETTE_NEAR_8 = (250, 10, 70)
CUSTOM_PAL_COLOR = (13, 33, 55)


# ----------------------------------------------------------------------
# minimal headless engine state (like tests/conftest.py, standalone)
# ----------------------------------------------------------------------
def reset_engine():
    from py16.core import PALETTE
    pygame.init()
    state.screen = pygame.Surface((256, 224))
    state.screen.fill((0, 0, 0))
    state.sprite_sheet = pygame.Surface((256, 256))
    state.sprite_sheet.fill(PALETTE[0])
    state.map_data = [[0] * 128 for _ in range(128)]
    state.map_layers = [[[0] * 128 for _ in range(128)] for _ in range(3)]
    state.sprite_flags = [0] * 1024
    state.pal_remap = list(range(256))
    state.transparent = {0}
    state.cam_x = state.cam_y = 0
    state.clip_rect = None
    state.frame_count = 0
    state.blend_mode = "normal"
    state.blend_alpha = 128
    state.font_cache = {}
    state.cart_code = ""
    state.cart_code_file = None
    state.cart_meta = {}
    anims.init_state()
    for attr in ("ce_lines", "cart_update_fn", "cart_draw_fn",
                 "cart_init_fn", "cart_stack", "next_cart_action"):
        if hasattr(state, attr):
            delattr(state, attr)
    try:
        tracker.init_tracker_state()
        samples.init_state()
    except Exception:
        pass     # mixer mismatch is harmless for data-only work


def build_source_png():
    """The import source: factory colors, one off-palette color and one
    custom-palette color (written with PIL, like the modding docs)."""
    img = Image.new("RGB", (64, 32))
    px = img.load()
    c8 = tuple(DEFAULT_PALETTE[8])
    c3 = tuple(DEFAULT_PALETTE[3])
    c12 = tuple(DEFAULT_PALETTE[12])
    c7 = tuple(DEFAULT_PALETTE[7])
    for y in range(16):
        for x in range(64):
            if x < 16:
                px[x, y] = c8
            elif x < 32:
                px[x, y] = c3
            elif x < 48:
                px[x, y] = OFF_PALETTE_NEAR_8
            else:
                px[x, y] = CUSTOM_PAL_COLOR
    for y in range(16, 32):
        for x in range(64):
            px[x, y] = c12 if (x + y) % 2 == 0 else c7
    img.save(SOURCE)
    return img


def expected_quantized():
    """The sheet pixels load_spritesheet must produce at the origin."""
    from py16.core import PALETTE
    exp = {}
    for y in range(16):
        for x in range(64):
            if x < 16:
                exp[(x, y)] = tuple(PALETTE[8])
            elif x < 32:
                exp[(x, y)] = tuple(PALETTE[3])
            elif x < 48:
                exp[(x, y)] = tuple(PALETTE[8])       # nearest to 8
            else:
                exp[(x, y)] = tuple(PALETTE[5])       # the custom entry
    for y in range(16, 32):
        for x in range(64):
            exp[(x, y)] = (tuple(PALETTE[12]) if (x + y) % 2 == 0
                           else tuple(PALETTE[7]))
    return exp


def sheet_rgb(x, y):
    return tuple(state.sprite_sheet.get_at((x, y))[:3])


def main():
    # 0. the code string must fit the cart language (no imports needed).
    check_cart_code(CODE, "<png_import_demo>")

    # 1. hand-written schema-v3 cart (data empty; this demo IMPORTS it).
    reset_engine()
    tmp = os.path.join(HERE, ".build_base.p16")
    with open(tmp, "w") as f:
        json.dump({
            "version": 3, "engine": "py-16", "width": 256, "height": 256,
            "sheet": base64.b64encode(bytes(256 * 256)).decode("ascii"),
            "map": [[0] * 128 for _ in range(128)],
            "map_layers": [None, None, None],
            "flags": [0] * 1024,
            "sfx": [], "patterns": [], "tracks": [], "samples": [],
            "code": CODE, "code_file": None, "meta": {}, "pal_rgb": [],
        }, f)

    # 2. boot through the real cart path: load + sandboxed exec (no
    #    init() - the code string is data-first and never repaints).
    cart_runtime._load_cart_file(tmp)
    state.cart_code_file = None            # self-contained demo carts
    os.remove(tmp)

    # 3. custom palette FIRST - quantization must follow it (A3).
    from py16.graphics import pal_rgb
    for i, (r, g, b) in PAL_EDITS:
        pal_rgb(i, r, g, b)
        print(f"pal_rgb [{i}] = {(r, g, b)} "
              f"(factory was {tuple(DEFAULT_PALETTE[i])})")

    # 4. PNG -> sprite sheet (quantized onto the effective palette).
    build_source_png()
    sprites.load_spritesheet(SOURCE)
    exp = expected_quantized()
    bad = [(p, sheet_rgb(*p), rgb) for p, rgb in exp.items()
           if sheet_rgb(*p) != rgb]
    assert not bad, f"quantization mismatch (first 3): {bad[:3]}"
    print(f"imported {SOURCE} -> sheet origin 64x32 quantized "
          f"({len(exp)} px verified)")
    print(f"  custom-palette px (48, 0): source {CUSTOM_PAL_COLOR} -> "
          f"sheet {sheet_rgb(48, 0)} (entry 5)")

    # 5. a bit of map/flags data so this is a real cart, then save.
    from py16.maps import fset, mset
    mset(15, 13, 1, layer=0)               # draw the imported cel
    fset(1, 0, True)                       # bit 0: solid (game-defined)
    cart_mod.save_cart(DEMO)

    # ------------------------------------------------------------------
    # 6. round-trip checks (fresh engine, real loader)
    # ------------------------------------------------------------------
    reset_engine()
    assert cart_mod.load_cart(DEMO) is True

    # pal_rgb deltas restored BEFORE the sheet decodes
    from py16.core import PALETTE
    assert tuple(PALETTE[5]) == (12, 34, 56), PALETTE[5]
    print("cart round-trip: pal_rgb delta restored")

    # sheet sidecar loads verbatim: identical to the quantized import
    bad = [(p, sheet_rgb(*p), rgb) for p, rgb in exp.items()
           if sheet_rgb(*p) != rgb]
    assert not bad, f"cart sheet mismatch (first 3): {bad[:3]}"
    side = cart_mod.sheet_sidecar_path(DEMO)
    assert os.path.exists(side), "sheet.png sidecar missing"
    print(f"cart round-trip: sheet pixels identical ({side})")

    # re-importing the same PNG must reproduce the cart's sheet exactly
    saved = pygame.image.tobytes(state.sprite_sheet, "RGB")
    state.sprite_sheet.fill(PALETTE[0])
    sprites.load_spritesheet(SOURCE)
    assert pygame.image.tobytes(state.sprite_sheet, "RGB") == saved
    print("cart round-trip: PNG re-import == cart sheet (byte-identical)")

    # numpy/python quantization parity on the same source image
    img = pygame.image.load(SOURCE)
    state.sprite_sheet.fill(PALETTE[0])
    sprites._load_python(img)
    py_bytes = pygame.image.tobytes(state.sprite_sheet, "RGB")
    state.sprite_sheet.fill(PALETTE[0])
    sprites._load_numpy(img)
    np_bytes = pygame.image.tobytes(state.sprite_sheet, "RGB")
    assert py_bytes == np_bytes, "numpy/python quantization parity broken"
    print("parity: _load_python and _load_numpy quantize identically")

    # cart JSON sanity: additive anims key present, code unchanged
    with open(DEMO) as f:
        data = json.load(f)
    assert data["version"] == 3
    assert data["anims"] == {}
    assert data["code"] == CODE
    assert [e[0] for e in data["pal_rgb"]] == [i for i, _ in PAL_EDITS]
    print("cart JSON: schema v3, 'anims' additive key present, "
          "code string unchanged")
    print(f"OK: {os.path.basename(DEMO)} is a pure data-first PNG-import "
          f"cart (sheet imported from {os.path.basename(SOURCE)})")


if __name__ == "__main__":
    main()
