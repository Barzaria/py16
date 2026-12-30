#!/usr/bin/env python
"""Build the D2 data-only mod demo: layered_rpg -> TOXIC CAVERNS.

Reproducible worked example for docs/modding.md. Run from the clone root:

    .venv/bin/python examples/modding/make_toxic_caverns.py

What it does (NO cart logic is ever changed - the code string in both
carts is byte-identical, copied verbatim from examples/wiki/layered_rpg.py
minus its `import py16` line, which the cart machine does not have: the
py16 API is injected into cart code, imports are rejected by the M3
sandbox - see docs/cart_api.md):

  1. hand-write a schema-v3 .p16 carrying that code string (JSON by hand);
  2. boot it through the real cart path (load_cart + execute_code + init(),
     which sprays the game's stock tiles/map/flags);
  3. `save_cart()` -> examples/modding/vanilla.p16 (+ vanilla.sheet.png
     sidecar) - the unmodded base cart;
  4. apply DATA EDITS ONLY to produce examples/modding/toxic_caverns.p16
     (+ toxic_caverns.sheet.png):
       - pal_rgb entries in the cart JSON   (palette conversion)
       - sheet.png pixels via PIL           (tile retexture/repalette)
       - map_layers cells in the cart JSON  (level tweaks)
       - flags bytes in the cart JSON       (collision tweak)
     before -> after for every edit is printed below and listed in
     examples/modding/README.md.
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

from py16 import cart as cart_mod        # noqa: E402
from py16 import cart_runtime            # noqa: E402
from py16 import code_editor             # noqa: E402
from py16 import samples, tracker        # noqa: E402
from py16 import state                   # noqa: E402
from py16.core import DEFAULT_PALETTE    # noqa: E402
from py16.sandbox import check_cart_code  # noqa: E402

SRC = os.path.join(CLONE_ROOT, "examples", "wiki", "layered_rpg.py")
VANILLA = os.path.join(HERE, "vanilla.p16")
TOXIC = os.path.join(HERE, "toxic_caverns.p16")

# ----------------------------------------------------------------------
# the cart's code string: layered_rpg logic, import line dropped (the
# cart machine injects the py16 API; imports are not part of the cart
# language). init()/update()/draw() bodies are verbatim.
# ----------------------------------------------------------------------
CODE = open(SRC).read().replace("import py16\n", "", 1)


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
    for attr in ("ce_lines", "cart_update_fn", "cart_draw_fn",
                 "cart_init_fn", "cart_stack", "next_cart_action"):
        if hasattr(state, attr):
            delattr(state, attr)
    try:
        tracker.init_tracker_state()
        samples.init_state()
    except Exception:
        pass     # mixer mismatch is harmless for data-only work


def main():
    # 0. the code string must fit the cart language (minus imports).
    check_cart_code(CODE, "<toxic_caverns>")
    assert CODE.startswith("x = y = 0"), "unexpected code string"

    # 1. hand-written schema-v3 cart (data mostly empty; init() fills it).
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

    # 2. boot through the real cart path: load + sandboxed exec + init().
    cart_runtime._load_cart_file(tmp)
    state.cart_code_file = None            # self-contained demo carts

    # 3. engine save_cart -> the vanilla base cart + sheet.png sidecar.
    cart_mod.save_cart(VANILLA)
    os.remove(tmp)
    with open(VANILLA) as f:
        vanilla = json.load(f)

    # ------------------------------------------------------------------
    # 4. DATA EDITS ONLY  (vanilla -> toxic_caverns)
    # ------------------------------------------------------------------
    toxic = json.loads(json.dumps(vanilla))     # deep copy

    # -- edit 1: pal_rgb palette conversion (cart JSON) -----------------
    # [index, r, g, b] entries; index -> factory color -> toxic color
    PAL_EDITS = [
        (0,  (16, 8, 32)),     # bg/void      black      -> deep void purple
        (3,  (8, 56, 52)),     # floor tile   dk-green   -> dark toxic teal
        (4,  (160, 170, 30)),  # bridge tile  brown      -> sickly yellow
        (5,  (40, 230, 90)),   # wall tile    dk-grey    -> toxic green
        (7,  (190, 255, 170)), # text         white      -> pale acid
        (8,  (130, 25, 60)),   # locked exit  red        -> dark crimson
        (10, (235, 255, 60)),  # coins        yellow     -> acid yellow
        (11, (225, 50, 170)),  # decor/exit   green      -> toxic magenta
        (12, (255, 70, 150)),  # player       blue       -> hot pink
    ]
    toxic["pal_rgb"] = [[i, r, g, b] for i, (r, g, b) in PAL_EDITS]
    print("pal_rgb edits (index: factory -> toxic):")
    for i, (r, g, b) in PAL_EDITS:
        print(f"  [{i:3d}] {tuple(DEFAULT_PALETTE[i])} -> {(r, g, b)}")

    # -- edit 2: map tweaks (cart JSON) --------------------------------
    # map_layers[1] = layer 2 (decor tiles, id 3);  map_layers[2] = layer 3
    # (bridge tiles, id 4).  Vanilla decor cells: (tx+ty)%19==0;  vanilla
    # bridge cells: tx 22..26 at ty 15.
    spore_cells = [(26, 17), (27, 17), (28, 17), (26, 18), (27, 18)]
    for tx, ty in spore_cells:
        assert toxic["map_layers"][1][ty][tx] == 0, (tx, ty)
        toxic["map_layers"][1][ty][tx] = 3      # decor tile id
    bridge_extra = [(20, 15), (21, 15), (27, 15), (28, 15), (29, 15)]
    for tx, ty in bridge_extra:
        assert toxic["map_layers"][2][ty][tx] == 0, (tx, ty)
        toxic["map_layers"][2][ty][tx] = 4      # bridge tile id
    print(f"map edits: layer2 decor id3 at {spore_cells};"
          f" layer3 bridge id4 at {bridge_extra} (all were 0)")

    # -- edit 3: flags tweak (cart JSON) -------------------------------
    # flags[0] bit 0: the game's blocked() resolves empty layer-1 cells
    # through fget(0, 0) - set it and the void becomes solid (the player
    # is pinned at spawn; one byte back to 0 restores free roaming).
    assert toxic["flags"][0] == 0
    toxic["flags"][0] |= 1
    print("flags edit: flags[0] 0 -> 1 (bit 0: solid-void collision)")

    with open(TOXIC, "w") as f:
        json.dump(toxic, f)

    # -- edit 4: sheet.png retexture/repalette (PIL) --------------------
    # Cels 1..4 are the game's tiles: floor(1) wall(2) decor(3) bridge(4).
    # Repaint them into the toxic palette + a grain texture.  Note: this
    # game's init() re-sprays these four cels flat from the palette each
    # boot, so at runtime the base colors below are what you see (they
    # equal the pal_rgb entries above); the grain is carried by the PNG
    # artifact.  See docs/modding.md "code-first carts".
    img = Image.open(cart_mod.sheet_sidecar_path(VANILLA)).convert("RGB")
    px = img.load()
    def cel(x0, base, grain_fn):
        before = [px[x0 + x, y] for y in range(8) for x in range(8)]
        for y in range(8):
            for x in range(8):
                px[x0 + x, y] = grain_fn(x, y)
        after = [px[x0 + x, y] for y in range(8) for x in range(8)]
        return before, after

    grains = {}
    grains[1] = cel(8, (8, 56, 52),
                    lambda x, y: (16, 78, 70) if (x * 3 + y * 5) % 7 == 0
                    else (8, 56, 52))                       # floor crackle
    grains[2] = cel(16, (40, 230, 90),
                    lambda x, y: (22, 140, 55)
                    if (y % 4 == 3 or (x + 2 * (y // 4)) % 4 == 0)
                    else (40, 230, 90))                     # wall brick
    grains[3] = cel(24, (225, 50, 170),
                    lambda x, y: (255, 160, 235)
                    if (x, y) in {(1, 1), (5, 2), (3, 4), (6, 6), (0, 5)}
                    else (225, 50, 170))                    # decor sparkle
    grains[4] = cel(32, (160, 170, 30),
                    lambda x, y: (70, 74, 12) if (x + y) % 4 < 2
                    else (160, 170, 30))                    # bridge hazard
    img.save(cart_mod.sheet_sidecar_path(TOXIC))
    print("sheet.png edits (cel: flat before -> grain after):")
    for sid, (before, after) in grains.items():
        b0, a0 = before[0], after[0]
        print(f"  cel {sid} (x {(sid % 32) * 8}..{(sid % 32) * 8 + 7}):"
              f" flat {b0} -> textured, base {a0}")

    # ------------------------------------------------------------------
    # invariants of a data-only mod
    # ------------------------------------------------------------------
    with open(VANILLA) as f, open(TOXIC) as f2:
        v, t = json.load(f), json.load(f2)
    assert v["code"] == t["code"] == CODE, "code strings must be identical"
    diffs = sorted(k for k in v if json.dumps(v[k], sort_keys=True)
                   != json.dumps(t[k], sort_keys=True))
    print("cart JSON fields that differ:", diffs)
    assert diffs == ["flags", "map_layers", "pal_rgb"], diffs
    print("OK: vanilla.p16 -> toxic_caverns.p16 is a pure data diff"
          " (code byte-identical)")


if __name__ == "__main__":
    main()
