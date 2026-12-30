#!/usr/bin/env python3
"""frame_hash - run a py-16 cart headless and hash its frames.

Boots a cart (a Python cart like examples/wiki/*.py, or an engine cart
.p16/.pdf) with the same mechanics as tools/wiki_examples.py:_child:
no window, dummy SDL audio/video, seeded random input, N frames, then
prints a sha256 hash of the final screen surface's pixel bytes.

Usage
-----
  python tools/frame_hash.py CART [--frames N] [--per-frame] [--screenshot out.png]

Output
------
  final-hash <sha256hex>            always printed on success
  <sha256hex>  (one per line)       with --per-frame, one hash per frame
  --screenshot out.png              saves the last cart frame as PNG

Exit codes: 0 ok / 1 cart error or incomplete run / 2 usage error.

The hash covers the 256x224 logic screen via pygame.image.tobytes(..., "RGB").
Two runs of the same cart MAY differ today: carts calling py16.rnd() use
unseeded randomness (the documented M2-determinism red baseline). The
injected input IS seeded (random.Random(16)) like wiki_examples._child.
"""
import os

# Headless first: must be set BEFORE pygame/py16 is imported anywhere.
os.environ["SDL_VIDEODRIVER"] = "dummy"
os.environ["SDL_AUDIODRIVER"] = "dummy"
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

import argparse
import hashlib
import random
import runpy
import sys
import tempfile
import traceback


# --------------------------------------------------------------- hashing
def _screen_hash(pygame, state):
    """sha256 over the logic screen's raw RGB pixel bytes."""
    return hashlib.sha256(pygame.image.tobytes(state.screen, "RGB")).hexdigest()


# ------------------------------------------------------------- headless
def _run_headless(cart_path, frames, per_frame, screenshot):
    """Boot and run one cart for N frames; returns (hashes, errors)."""
    import pygame
    import py16
    from py16 import core, state, cart_runtime

    hashes = []
    errors = []
    counters = {"update": 0}
    keys = [pygame.K_UP, pygame.K_DOWN, pygame.K_LEFT, pygame.K_RIGHT,
            pygame.K_z, pygame.K_x, pygame.K_a, pygame.K_s, pygame.K_w,
            pygame.K_d, pygame.K_q, pygame.K_e, pygame.K_SPACE,
            pygame.K_RETURN, pygame.K_LSHIFT]
    rng = random.Random(16)          # seeded input, like wiki_examples._child

    def record(where):
        msg = traceback.format_exc().strip().splitlines()[-1]
        errors.append(f"{where}: {msg}")

    def inject_input():
        counters["update"] += 1
        if counters["update"] % 10 == 1:      # hold a new random key set
            for k in keys:
                state.keys[k] = rng.random() < 0.3

    def after_draw():
        hashes.append(_screen_hash(pygame, state))
        if per_frame:
            print(hashes[-1], flush=True)
        if len(hashes) >= frames:
            if screenshot and state.screen is not None:
                pygame.image.save(state.screen, screenshot)
            pygame.event.post(pygame.event.Event(pygame.QUIT))
            return
        if errors:                            # fail fast on first cart error
            pygame.event.post(pygame.event.Event(pygame.QUIT))

    def wrap_fn(fn, kind):
        if kind == "update":
            def w_update(*a, **kw):
                inject_input()
                try:
                    return fn(*a, **kw)
                except Exception:
                    record("update")
                    pygame.event.post(pygame.event.Event(pygame.QUIT))
                    raise
            return w_update

        def w_draw(*a, **kw):
            try:
                return fn(*a, **kw)
            except Exception:
                record("draw")
                raise
            finally:
                after_draw()
        return w_draw

    real_run = core.run

    def fake_run(update_func=None, draw_func=None, init_func=None):
        pygame.init()
        # safety net: quit even if draw is never called (BIOS fallback)
        pygame.time.set_timer(pygame.QUIT, max(5000, frames * 40), 1)
        return real_run(wrap_fn(update_func, "update") if update_func else None,
                        wrap_fn(draw_func, "draw") if draw_func else None,
                        init_func)

    # For engine carts (.p16/.pdf): wrap the functions the loader binds
    # into state, so counting/hashing also works for that path.
    orig_load = cart_runtime._load_cart_file

    def load_wrap(path):
        try:
            orig_load(path)
        except Exception:
            record("cart-load")
            pygame.event.post(pygame.event.Event(pygame.QUIT))
            raise
        for attr, kind in (("cart_update_fn", "update"),
                           ("cart_draw_fn", "draw")):
            fn = getattr(state, attr, None)
            if fn is not None:
                setattr(state, attr, wrap_fn(fn, kind))

    cart_runtime._load_cart_file = load_wrap
    py16.run = fake_run
    core.run = fake_run

    try:
        if cart_path.lower().endswith((".p16", ".pdf")):
            py16.run_cart(cart_path)
            py16.run()
        else:
            runpy.run_path(cart_path, run_name="__main__")
    except SystemExit:
        pass
    except Exception:
        record("module")
    return hashes, errors


# ------------------------------------------------------------------ cli
def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Run a py-16 cart headless and hash its frames.")
    ap.add_argument("cart", help="Python cart (.py) or engine cart (.p16/.pdf)")
    ap.add_argument("--frames", type=int, default=300,
                    help="number of frames to run (default 300)")
    ap.add_argument("--per-frame", action="store_true",
                    help="print one sha256 hash per frame")
    ap.add_argument("--screenshot", metavar="OUT.PNG",
                    help="save the last cart frame as a PNG")
    args = ap.parse_args(argv)

    if args.frames < 1:
        print("frame-hash: --frames must be >= 1", file=sys.stderr)
        return 2
    cart = os.path.abspath(args.cart)
    if not os.path.exists(cart):
        print(f"frame-hash: cart not found: {cart}", file=sys.stderr)
        return 2
    shot = os.path.abspath(args.screenshot) if args.screenshot else None

    # Isolate config/cache writes to a temp HOME (like wiki_examples._child).
    with tempfile.TemporaryDirectory() as tmp:
        os.environ["HOME"] = tmp
        os.environ["USERPROFILE"] = tmp
        hashes, errors = _run_headless(cart, args.frames,
                                       args.per_frame, shot)

    if errors:
        for e in errors:
            print(f"frame-hash: cart error: {e}", file=sys.stderr)
        return 1
    if not hashes:
        print("frame-hash: cart never produced a frame "
              "(py16.run() not called, or console fell back to the BIOS)",
              file=sys.stderr)
        return 1
    if len(hashes) < args.frames:
        print(f"frame-hash: stopped after {len(hashes)} of "
              f"{args.frames} frames", file=sys.stderr)
        return 1

    print(f"final-hash {hashes[-1]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
