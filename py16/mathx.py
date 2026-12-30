"""
py16.mathx
==========
Mathe-Helfer und Engine-Helfer (Frame-Counter, FPS, RNG-Seeding).
'mathx' weil 'math' bereits Standardbibliothek .

Determinism (M2): `rnd()` draws from the stdlib global `random` stream,
which is also the stream the particles API and scanlines' unseeded
jitter use. `seed(n)` seeds that shared stream; two runs of the same
cart with the same seed and the same input produce identical frames.
`get_rng_state()` / `set_rng_state()` expose the stream state for
snapshots (M4).
"""

import math
import random

from . import state

def seed(n=None):
    """Seed every RNG the engine/cart API uses: mathx.rnd(), the
    particles API and scanlines' unseeded jitter all draw from the
    shared stdlib global `random` stream (audio noise and seeded
    scanline jitter use their own deterministic per-call RNGs and need
    no seeding). Same n -> same frame sequence."""
    random.seed(n)

def get_rng_state():
    """Current engine RNG state (picklable; for snapshots / restore)."""
    return random.getstate()

def set_rng_state(rng_state):
    """Restore a state captured with get_rng_state()."""
    random.setstate(rng_state)

def rnd(max_val=1.0): return random.uniform(0, max_val)
def flr(val):         return math.floor(val)
def ceil(val):        return math.ceil(val)
def abs_(val):        return abs(val)
def mid(a, b, c):     return sorted((a, b, c))[1]
def sin(val):         return math.sin(val)
def cos(val):         return math.cos(val)
def atan2(y, x):      return math.atan2(y, x)
def sqrt(val):        return math.sqrt(val)

def t():
    """Frames seit Start."""
    return state.frame_count

def fps():
    """Current FPS (Mittel ueber die letzten Frames)."""
    return state.clock.get_fps() if state.clock else 0
