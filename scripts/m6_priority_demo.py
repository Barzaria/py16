#!/usr/bin/env python3
"""M6 A2 sprite-priority demo (acceptance artifact).

Composes one scene three ways - priority sprite drawn LAST, MIDDLE and
FIRST relative to the map draws - and shows the final pixels are the
same in every call order:

  layer 0 tiles (yellow) at x 0..15      <- background band
  priority sprite (blue, flag bit 7) at (0,0) and (8,0)
  layer 2 tile (red) at x 0..7           <- foreground band

Checked pixels (hand golden):

  (2, 2)  = red   (PALETTE[8])   -- priority sprite UNDER layer 2
  (10, 2) = blue  (PALETTE[12])  -- priority sprite OVER layer 0

Run (from the project root):

    .venv/bin/python py16/scripts/m6_priority_demo.py
"""
import os

os.environ["SDL_VIDEODRIVER"] = "dummy"
os.environ["SDL_AUDIODRIVER"] = "dummy"
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

import hashlib
import sys
from pathlib import Path

_HERE = Path(__file__).resolve()
_CLONE_ROOT = _HERE.parent.parent                 # the py16 git clone
sys.path.insert(0, str(_CLONE_ROOT))              # real py16 package
sys.path.insert(0, str(_CLONE_ROOT / "tests"))    # conftest.Harness

import conftest                                    # noqa: E402  (path pin)
from conftest import Harness                       # noqa: E402

import pygame                                      # noqa: E402
import py16                                        # noqa: E402
from py16 import state                             # noqa: E402
from py16.core import PALETTE                      # noqa: E402
from py16.maps import mset, draw_map               # noqa: E402
from py16.sprites import spr, sset                 # noqa: E402
from py16.graphics import cls                      # noqa: E402


def _fill_sprite(sprite_id, color_idx):
    sx, sy = (sprite_id % 32) * 8, (sprite_id // 32) * 8
    for y in range(8):
        for x in range(8):
            sset(sx + x, sy + y, color_idx)


ORDERS = {
    "sprite LAST   (layer0, layer2, sprite)": ["bg", "fg", "pri"],
    "sprite MIDDLE (layer0, sprite, layer2)": ["bg", "pri", "fg"],
    "sprite FIRST  (sprite, layer0, layer2)": ["pri", "bg", "fg"],
}


def compose(order):
    _fill_sprite(1, 8)      # solid red    -> layer 2 tile
    _fill_sprite(2, 12)     # solid blue   -> priority sprite
    _fill_sprite(3, 10)     # solid yellow -> layer 0 tiles
    py16.fset(2, 7, True)   # the priority flag (bit 7)

    mset(0, 0, 3, layer=0)  # yellow tiles at x 0..15
    mset(1, 0, 3, layer=0)
    mset(0, 0, 1, layer=2)  # red tile at x 0..7

    cls(0)
    for step in order:
        if step == "bg":
            draw_map(0, 0, 0, 0, 2, 1, layer=0)
        elif step == "fg":
            draw_map(0, 0, 0, 0, 1, 1, layer=2)
        else:
            spr(2, 0, 0)    # drawn anywhere: must stay UNDER layer 2
            spr(2, 8, 0)    # ...and OVER layer 0 where layer 2 is blank


def main():
    h = Harness()
    results = {}
    for label, order in ORDERS.items():
        h.reset()
        compose(order)
        arr = pygame.surfarray.array3d(state.screen)
        p_fg = tuple(int(v) for v in arr[2, 2])   # inside the layer-2 tile
        p_bg = tuple(int(v) for v in arr[10, 2])  # over layer 0, layer 2 blank
        digest = h.hash_screen()
        results[label] = (p_fg, p_bg, digest)
        print(label)
        print(f"  pixel (2, 2)  = {p_fg}  expect red  {PALETTE[8]}")
        print(f"  pixel (10, 2) = {p_bg}  expect blue {PALETTE[12]}")
        ok = (p_fg == PALETTE[8]) and (p_bg == PALETTE[12])
        print(f"  pixels correct: {'yes' if ok else 'NO'}")
        print(f"  frame sha256  : {digest}")

    digests = {d for _, _, d in results.values()}
    same = len(digests) == 1
    print(f"\nall call orders identical: {'yes' if same else 'NO'}")
    return 0 if same else 1


if __name__ == "__main__":
    sys.exit(main())
