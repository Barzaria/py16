#!/usr/bin/env python3
"""M4 save-state determinism proof (acceptance artifact).

Proves that a snapshot at frame 60 restored into a fresh engine boot
continues the machine exactly: per-frame screen hashes 60..119 of the
restored 60-frame run are compared against a continuous 120-frame run
(same cart, seed 7).

Two scenarios:

  1. rnd cart + the contract-test choreography (fresh cart load + init()
     + restore): the strictest form - everything the run needs comes
     from the snapshot itself. The rnd cart is stateless as a program,
     so machine state (frame_count, RNG stream) is the whole story.

  2. space_shooter + a fresh ENGINE boot re-driving the same live cart
     namespace: proves machine-state continuity (frame_count, RNG,
     palette, sprites, maps, camera, input, particles, tracker phase,
     screen) for a real game. Cart-local Python globals are outside the
     snapshot contract (see py16.snapstate "EXCLUDED STATE"): the
     script deliberately keeps the cart's namespace alive instead of
     re-loading the module, which is the documented way to continue a
     stateful .py cart across a restore.

Also prints the JSON data-contract proof: json.loads(json.dumps(snap))
== snap, and the sha256 of json.dumps(snap, sort_keys=True) twice
(byte-stability).

Run (from the project root):

    .venv/bin/python py16/scripts/snapshot_determinism_proof.py

Exit code 0 = all comparisons identical.
"""
import os

# Headless first: before pygame/py16 is imported anywhere.
os.environ["SDL_VIDEODRIVER"] = "dummy"
os.environ["SDL_AUDIODRIVER"] = "dummy"
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

import hashlib
import json
import sys
import tempfile
from pathlib import Path

_HERE = Path(__file__).resolve()
_CLONE_ROOT = _HERE.parent.parent                 # the py16 git clone
sys.path.insert(0, str(_CLONE_ROOT))              # real py16 package
sys.path.insert(0, str(_CLONE_ROOT / "tests"))    # conftest.Harness

import conftest                                    # noqa: E402  (path pin)
from conftest import Harness                       # noqa: E402

import pygame                                      # noqa: E402
import py16                                        # noqa: E402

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

SEED = 7
TOTAL_FRAMES = 120
SNAP_AT = 60


def _init_pygame():
    # Same mixer contract as tests/conftest.py (mono 16-bit buffers).
    pygame.mixer.pre_init(frequency=44100, size=-16, channels=1, buffer=512)
    pygame.init()
    if pygame.mixer.get_init() is None:
        try:
            pygame.mixer.init(frequency=44100, size=-16, channels=1,
                              buffer=512)
        except pygame.error:
            pass


def _fresh(h):
    """Deterministic fresh engine: conftest reset + particle system
    wiped (the harness reset predates the M4 particle capture and does
    not touch it - leftover particles would poison the next run)."""
    from py16 import particles, state as st
    h.reset()
    particles.particles_clear()
    st.particles_next_slot = 0


def _compare(full, tail, label):
    """Compare tail (frames SNAP_AT..TOTAL_FRAMES-1) per frame."""
    ok = 0
    for i, (a, b) in enumerate(zip(full[SNAP_AT:], tail)):
        match = a == b
        ok += match
        print(f"  frame {SNAP_AT + i:3d}: {'MATCH  ' if match else 'DIVERGE'} "
              f"continuous={a[:16]}... restored={b[:16]}...")
    n = len(tail)
    print(f"  {label}: {ok}/{n} per-frame hashes identical")
    return ok == n == len(full[SNAP_AT:])


def _json_contract(snap):
    print("json round-trip : "
          + ("ok (json.loads(json.dumps(snap)) == snap)"
             if json.loads(json.dumps(snap)) == snap else "FAILED"))
    d1 = json.dumps(snap, sort_keys=True)
    d2 = json.dumps(snap, sort_keys=True)
    h1 = hashlib.sha256(d1.encode("utf-8")).hexdigest()
    h2 = hashlib.sha256(d2.encode("utf-8")).hexdigest()
    print(f"json dumps sha256 (sort_keys, 1st): {h1}")
    print(f"json dumps sha256 (sort_keys, 2nd): {h2}")
    print(f"byte-stable     : {'yes' if d1 == d2 else 'NO'}")
    return d1 == d2 and h1 == h2


def scenario_rnd_cart():
    print("--- scenario 1: rnd cart, contract choreography ---")
    print("    (fresh cart load + init() + restore; the snapshot alone "
          "carries the run)")
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "rnd_cart.py"
        path.write_text(RND_CART)
        h = Harness()

        _fresh(h)
        py16.seed(SEED)
        fns = h.load_py(path)
        full = h.step(fns, TOTAL_FRAMES)          # continuous run

        _fresh(h)
        py16.seed(SEED)
        fns = h.load_py(path)
        h.step(fns, SNAP_AT)
        snap = py16.snapshot()
        print(f"snapshot        : taken at frame_count = {snap['frame_count']}")

        _fresh(h)                                  # fresh boot #3
        fns = h.load_py(path)
        if fns.get("init"):
            fns["init"]()
        py16.restore(snap)                         # no reseed: snap carries RNG
        tail = h.step(fns, TOTAL_FRAMES - SNAP_AT)
    return full, tail, snap


def scenario_space_shooter():
    print("--- scenario 2: space_shooter, fresh ENGINE boot ---")
    print("    (same live cart namespace re-driven: cart-local Python")
    print("     globals are outside the snapshot contract, see "
          "py16.snapstate)")
    cart = _CLONE_ROOT / "examples" / "wiki" / "space_shooter.py"
    h = Harness()

    _fresh(h)
    py16.seed(SEED)
    fns = h.load_py(cart)
    if fns.get("init"):
        fns["init"]()
    full = h.step(fns, TOTAL_FRAMES)               # continuous run

    _fresh(h)
    py16.seed(SEED)
    fns_b = h.load_py(cart)
    if fns_b.get("init"):
        fns_b["init"]()
    h.step(fns_b, SNAP_AT)
    snap = py16.snapshot()

    _fresh(h)                                      # fresh engine boot
    py16.restore(snap)                             # machine state back
    tail = h.step(fns_b, TOTAL_FRAMES - SNAP_AT)   # same namespace continues
    return full, tail, snap


def main():
    _init_pygame()
    print("=== py16 M4 save-state determinism proof ===")
    print(f"seed {SEED}, {TOTAL_FRAMES} frames, snapshot at frame {SNAP_AT}")

    ok = True

    full, tail, snap = scenario_rnd_cart()
    ok &= _json_contract(snap)
    ok &= _compare(full, tail, "rnd cart  ")
    print()

    full2, tail2, _ = scenario_space_shooter()
    ok &= _compare(full2, tail2, "shooter   ")
    print()

    print("RESULT: " + ("PASS - restored run matches the continuous run "
                        "exactly" if ok else "FAIL"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
