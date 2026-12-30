"""Shared pytest setup for the py16 test suite.

Sets dummy SDL drivers BEFORE any pygame import (module-level, before test
collection imports pygame/py16) and provides:
  - pygame_session: session-scoped pygame + mono mixer init
  - engine: function-scoped minimal engine state + a Harness with
    reset()/load_py()/boot()/step()/hash_screen() helpers for headless
    in-process cart runs.
"""
import os
import sys

# Must happen before anything imports pygame.
os.environ["SDL_VIDEODRIVER"] = "dummy"
os.environ["SDL_AUDIODRIVER"] = "dummy"
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

# --- package resolution -------------------------------------------------
# `python -m pytest` from the project root puts the project root on
# sys.path; the git clone directory `py16/` (no __init__.py) would then
# shadow the editable install as a namespace stub (py16.__file__ is None,
# py16.__all__ missing, attribute lookups fail). Put the clone root at
# the front of sys.path so `import py16` finds the real package at
# py16/py16/. If such a stub was already imported, drop it.
_CLONE_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _CLONE_ROOT not in sys.path:
    sys.path.insert(0, _CLONE_ROOT)
_stub = sys.modules.get("py16")
if _stub is not None and getattr(_stub, "__file__", None) is None:
    del sys.modules["py16"]

import hashlib

import pytest


# ----------------------------------------------------------------------
# engine state reset (mirrors core._init_engine(), minus window/config)
# ----------------------------------------------------------------------
def _reset_engine_state():
    import pygame
    from py16 import state, samples, tracker

    state.screen = pygame.Surface((256, 224))
    state.screen.fill((0, 0, 0))
    state.sprite_sheet = pygame.Surface((256, 256))
    from py16.core import PALETTE
    state.sprite_sheet.fill(PALETTE[0])
    state.sprite_sheet.set_colorkey(PALETTE[0])

    state.map_data = [[0] * 128 for _ in range(128)]
    state.map_layers = [[[0] * 128 for _ in range(128)] for _ in range(3)]
    state.sprite_flags = [0] * 1024

    state.pal_remap = list(range(256))
    state.transparent = {0}
    state.cam_x = 0
    state.cam_y = 0
    state.clip_rect = None
    state.frame_count = 0
    state.blend_mode = "normal"
    state.blend_alpha = 128
    state.font_cache = {}
    state.sfx_cache = {}
    state.keys = {}
    state.keys_prev = {}
    state.sound_enabled = pygame.mixer.get_init() is not None

    # Authentic tracker/samples state construction (fresh each test).
    for attr in ("sfx_patches", "music_patterns", "music_tracks",
                 "audio_channels", "music_playing", "note_sound_cache",
                 "samples", "sample_play_cache"):
        if hasattr(state, attr):
            delattr(state, attr)
    tracker.init_tracker_state()
    samples.init_state()

    state.cart_code = ""
    state.cart_code_file = None
    state.cart_meta = {}

    # Drop editor / cart-runtime / splitscreen leftovers.
    for attr in ("ce_lines", "ce_cur_row", "ce_cur_col", "ce_dirty",
                 "cart_update_fn", "cart_draw_fn", "cart_init_fn",
                 "viewport_clip", "cart_load_error", "bios_active",
                 "cart_stack", "next_cart_action"):
        if hasattr(state, attr):
            delattr(state, attr)


class Harness:
    """Headless in-process cart runner (boot mechanics like
    tools/wiki_examples.py:_child, but pumped frame by frame)."""

    def reset(self):
        _reset_engine_state()

    def hash_screen(self):
        import pygame
        from py16 import state
        return hashlib.sha256(
            pygame.image.tobytes(state.screen, "RGB")).hexdigest()

    def load_py(self, path):
        """Run a .py cart with py16.run() stubbed; return its fns."""
        import runpy
        import py16
        from py16 import core

        captured = {}

        def capture(update_func=None, draw_func=None, init_func=None):
            captured["init"] = init_func
            captured["update"] = update_func
            captured["draw"] = draw_func

        old_py_run, old_core_run = py16.run, core.run
        py16.run = capture
        core.run = capture
        try:
            runpy.run_path(str(path), run_name="__main__")
        finally:
            py16.run = old_py_run
            core.run = old_core_run
        if not callable(captured.get("draw")):
            raise RuntimeError(f"{path} never called py16.run()")
        return captured

    def boot(self, path):
        """Fresh engine + cart load + init()."""
        self.reset()
        fns = self.load_py(path)
        if fns.get("init"):
            fns["init"]()
        return fns

    def step(self, fns, n):
        """Run n frames (update+draw), return per-frame hashes."""
        from py16 import state
        hashes = []
        for _ in range(n):
            if fns.get("update"):
                fns["update"]()
            fns["draw"]()
            hashes.append(self.hash_screen())
            state.frame_count += 1
        return hashes


# ----------------------------------------------------------------------
# fixtures
# ----------------------------------------------------------------------
@pytest.fixture(scope="session")
def pygame_session():
    import pygame
    # audio.py builds mono 16-bit 44100 Hz buffers for Sound(buffer=...):
    # pre_init BEFORE pygame.init() so the mixer really opens mono (an
    # explicit mixer.init() after pygame.init() is silently ignored and
    # would leave a stereo mixer misreading those mono buffers).
    pygame.mixer.pre_init(frequency=44100, size=-16, channels=1, buffer=512)
    pygame.init()
    if pygame.mixer.get_init() is None:
        try:
            pygame.mixer.init(frequency=44100, size=-16, channels=1, buffer=512)
        except pygame.error:
            pass
    yield
    pygame.quit()


@pytest.fixture()
def engine(pygame_session):
    h = Harness()
    h.reset()
    return h
