"""RED contract suite for the py16 adoption milestones (MILESTONES.md).

Each test = one future capability, marked xfail(strict=True) with the
milestone id in the reason: `xfail[<id>]: <one line spec>`.
They MUST fail today (a pass would be reported as an error by strict
xfail) and each flips green when its milestone lands.

M2 note: the engine's only seeding surface today is the stdlib global
`random` (mathx.rnd/particles draw from it) - two seeded runs would be
identical and the strict xfail would trip. The contract therefore seeds
through the documented M2 API `py16.seed(n)`, falling back to the
unseeded baseline the milestone plan records ("two runs today may DIFFER").
"""
import importlib
import os
import random
import subprocess
import sys

import pygame
import pytest

import py16
from py16 import state


# ----------------------------------------------------------------------
# shared helpers
# ----------------------------------------------------------------------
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

CLOCK_CART = """
import py16

def update():
    pass

def draw():
    py16.cls(0)
    py16.rectfill(py16.t() % 200, 0, 40, 224, 12)

if __name__ == '__main__':
    py16.run(update, draw)
"""


def _write_cart(tmp_path, name, source):
    p = tmp_path / name
    p.write_text(source)
    return p


def _apply_seed(seed):
    """Seed through the M2 contract API if it exists (see module docstring)."""
    seed_fn = getattr(py16, "seed", None)
    if callable(seed_fn):
        seed_fn(seed)


def _fill_sprite(sprite_id, color_idx):
    """Paint one 8x8 sprite cel solid."""
    from py16.sprites import sset
    sx = (sprite_id % 32) * 8
    sy = (sprite_id // 32) * 8
    for y in range(8):
        for x in range(8):
            sset(sx + x, sy + y, color_idx)


# ----------------------------------------------------------------------
# M1 - headless CLI
# ----------------------------------------------------------------------
@pytest.mark.xfail(
    strict=True,
    reason="xfail[M1-headless-cli]: `py16 run <cart> --headless --frames N"
           " --screenshot out.png` exits 0 and writes a PNG, no window")
def test_m1_headless_cli(tmp_path):
    cart = _write_cart(tmp_path, "cart.py", RND_CART)
    shot = tmp_path / "shot.png"
    env = dict(os.environ,
               SDL_VIDEODRIVER="dummy", SDL_AUDIODRIVER="dummy",
               HOME=str(tmp_path), USERPROFILE=str(tmp_path),
               PYGAME_HIDE_SUPPORT_PROMPT="1")
    proc = subprocess.run(
        [sys.executable, "-m", "py16", "run", str(cart),
         "--headless", "--frames", "60", "--screenshot", str(shot)],
        capture_output=True, text=True, timeout=120,
        cwd=str(tmp_path), env=env)
    assert proc.returncode == 0, (proc.stdout + proc.stderr)[-500:]
    assert shot.exists(), "--screenshot did not write a file"
    assert shot.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n", "not a PNG"


# ----------------------------------------------------------------------
# M2 - determinism
# ----------------------------------------------------------------------
@pytest.mark.xfail(
    strict=True,
    reason="xfail[M2-determinism]: same cart + same py16.seed() -> identical"
           " per-frame hash sequences across two runs")
def test_m2_determinism(tmp_path, engine):
    cart = _write_cart(tmp_path, "rnd_cart.py", RND_CART)
    n_frames = 24

    def run_once(seed):
        engine.reset()
        _apply_seed(seed)          # M2 API; no-op today (unseeded baseline)
        fns = engine.load_py(cart)
        return engine.step(fns, n_frames)

    random.seed(0)                 # pin today's unseeded baseline
    first = run_once(16)
    second = run_once(16)
    assert first == second, (
        "two runs with the same seed produced different hash sequences")


# ----------------------------------------------------------------------
# M3 - sandbox
# ----------------------------------------------------------------------
@pytest.mark.xfail(
    strict=True,
    reason="xfail[M3-sandbox]: carts with `import os`/os.system/open(...)"
           " are rejected at load/exec time")
def test_m3_sandbox(tmp_path, engine):
    from py16 import cart as cart_mod
    from py16 import cart_runtime

    marker = tmp_path / "pwned.txt"
    code = (
        "import os\n"
        f"os.system('touch {marker}')\n"
        "def update():\n    pass\n"
        "def draw():\n    pass\n"
    )
    engine.reset()
    state.cart_code = code
    cart_path = tmp_path / "evil.p16"
    cart_mod.save_cart(str(cart_path))

    engine.reset()                 # fresh boot of the malicious cart
    rejected = False
    try:
        cart_runtime._load_cart_file(str(cart_path))
    except Exception:
        rejected = True            # rejected at load/exec (e.g. RuntimeError)

    assert rejected, "malicious cart was loaded and executed without rejection"
    assert not marker.exists(), "malicious cart code ran (side effect observed)"


# ----------------------------------------------------------------------
# M4 - snapshots
# ----------------------------------------------------------------------
@pytest.mark.xfail(
    strict=True,
    reason="xfail[M4-snapshot]: py16.snapshot()/restore() exist; a snapshot"
           " at frame N restored into a fresh boot reproduces the"
           " continuous-run hash sequence")
def test_m4_snapshot(tmp_path, engine):
    assert callable(getattr(py16, "snapshot", None)), \
        "py16.snapshot() does not exist yet"
    assert callable(getattr(py16, "restore", None)), \
        "py16.restore() does not exist yet"

    cart = _write_cart(tmp_path, "clock_cart.py", CLOCK_CART)
    n, m = 8, 8

    fns = engine.boot(cart)            # fresh boot #1: continuous run
    full = engine.step(fns, n + m)

    fns = engine.boot(cart)            # fresh boot #2: snapshot at frame N
    engine.step(fns, n)
    snap = py16.snapshot()

    engine.reset()                     # fresh boot #3: restore + run M
    fns = engine.load_py(cart)
    if fns.get("init"):
        fns["init"]()
    py16.restore(snap)
    tail = engine.step(fns, m)
    assert tail == full[n:], (
        "restored run diverged from the continuous run")


# ----------------------------------------------------------------------
# M5 - MCP server surface
# ----------------------------------------------------------------------
MCP_METHODS = ("boot", "step", "screenshot", "state_get", "state_set",
               "input_inject", "snapshot", "restore")


@pytest.mark.xfail(
    strict=True,
    reason="xfail[M5-mcp]: `py16 mcp` / py16.mcp exposes boot, step,"
           " screenshot, state_get, state_set, input_inject, snapshot,"
           " restore over JSON-RPC")
def test_m5_mcp(tmp_path):
    try:
        mod = importlib.import_module("py16.mcp")
    except ImportError:
        mod = None
    if mod is not None:
        missing = [n for n in MCP_METHODS
                   if not callable(getattr(mod, n, None))]
        assert not missing, f"py16.mcp is missing methods: {missing}"
        return
    # fallback: the `py16 mcp` subcommand must exist and exit 0 on --help
    env = dict(os.environ, SDL_VIDEODRIVER="dummy", SDL_AUDIODRIVER="dummy",
               HOME=str(tmp_path), USERPROFILE=str(tmp_path),
               PYGAME_HIDE_SUPPORT_PROMPT="1")
    proc = subprocess.run(
        [sys.executable, "-m", "py16", "mcp", "--help"],
        capture_output=True, text=True, timeout=60,
        cwd=str(tmp_path), env=env)
    assert proc.returncode == 0, (
        "neither a py16.mcp module nor a `py16 mcp` subcommand exists")


# ----------------------------------------------------------------------
# M6 - sprite priority
# ----------------------------------------------------------------------
@pytest.mark.xfail(
    strict=True,
    reason="xfail[M6-priority]: fset(sprite, 7, True) draws that sprite"
           " UNDER layer 2 but OVER layer 0 regardless of call order")
def test_m6_priority(engine):
    from py16.maps import mset, draw_map
    from py16.sprites import spr
    from py16.graphics import cls
    from py16.core import PALETTE

    _fill_sprite(1, 8)             # solid red   -> layer 2 tile
    _fill_sprite(2, 12)            # solid blue  -> priority sprite
    _fill_sprite(3, 10)            # solid yellow -> layer 0 tile

    mset(0, 0, 3, layer=0)         # yellow tiles at x 0..15
    mset(1, 0, 3, layer=0)
    mset(0, 0, 1, layer=2)         # red tile at x 0..7

    fset = py16.fset
    fset(2, 7, True)               # the priority flag (bit 7)

    cls(0)
    draw_map(0, 0, 0, 0, 2, 1, layer=0)
    draw_map(0, 0, 0, 0, 1, 1, layer=2)
    spr(2, 0, 0)                   # drawn LAST: must still land under layer 2
    spr(2, 8, 0)                   # over layer 0 where layer 2 is blank

    arr = pygame.surfarray.array3d(state.screen)
    assert tuple(arr[2, 2]) == PALETTE[8], \
        "priority sprite drew OVER layer 2"
    assert tuple(arr[10, 2]) == PALETTE[12], \
        "priority sprite did not draw OVER layer 0"


# ----------------------------------------------------------------------
# M6 - custom RGB palette entry
# ----------------------------------------------------------------------
@pytest.mark.xfail(
    strict=True,
    reason="xfail[M6-pal-rgb]: pal_rgb(i, r, g, b) makes palette entry i"
           " render as exactly (r, g, b)")
def test_m6_pal_rgb(engine):
    from py16.graphics import cls, rectfill

    pal_rgb = getattr(py16, "pal_rgb", None)
    assert callable(pal_rgb), "py16.pal_rgb() does not exist yet"
    pal_rgb(5, 200, 30, 40)
    cls(0)
    rectfill(0, 0, 8, 8, 5)
    arr = pygame.surfarray.array3d(state.screen)
    assert tuple(arr[2, 2]) == (200, 30, 40), (
        f"palette entry 5 rendered as {tuple(arr[2, 2])}, not (200, 30, 40)")


# ----------------------------------------------------------------------
# M6 - diffable sprite sheet
# ----------------------------------------------------------------------
@pytest.mark.xfail(
    strict=True,
    reason="xfail[M6-diffable-sheet]: save_cart emits a diffable sheet.png"
           " (or RLE file) next to the .p16 base64 blob")
def test_m6_diffable_sheet(tmp_path, engine):
    from py16 import cart as cart_mod

    engine.reset()
    out = tmp_path / "cart.p16"
    cart_mod.save_cart(str(out))
    artifacts = [p for p in tmp_path.iterdir()
                 if p.suffix.lower() in (".png", ".rle")]
    assert artifacts, (
        "save_cart emitted no diffable sheet artifact next to the cart")
