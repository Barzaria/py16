"""Unit tests for py16.mathx - pure math helpers + frame counter."""
import math

import pytest

from py16 import mathx
from py16 import state


# ---------------------------------------------------------------- flr/ceil
def test_flr_floors_toward_negative_infinity():
    assert mathx.flr(2.7) == 2
    assert mathx.flr(2.0) == 2
    assert mathx.flr(-0.5) == -1
    assert mathx.flr(-2.0) == -2


def test_flr_returns_int():
    assert isinstance(mathx.flr(2.7), int)


def test_ceil_ceils_toward_positive_infinity():
    assert mathx.ceil(2.1) == 3
    assert mathx.ceil(2.0) == 2
    assert mathx.ceil(-1.5) == -1


def test_abs_():
    assert mathx.abs_(-3) == 3
    assert mathx.abs_(3) == 3
    assert mathx.abs_(0) == 0


# ------------------------------------------------------------------- mid
def test_mid_returns_median():
    assert mathx.mid(1, 5, 3) == 3
    assert mathx.mid(5, 1, 3) == 3
    assert mathx.mid(3, 5, 1) == 3


def test_mid_is_order_independent():
    import itertools
    for perm in itertools.permutations((1, 2, 3)):
        assert mathx.mid(*perm) == 2


def test_mid_with_duplicates():
    assert mathx.mid(2, 2, 5) == 2
    assert mathx.mid(7, 7, 7) == 7


# ------------------------------------------------------------------ trig
def test_sin_cos_known_values():
    assert mathx.sin(0) == pytest.approx(0.0, abs=1e-12)
    assert mathx.cos(0) == pytest.approx(1.0, abs=1e-12)
    assert mathx.sin(math.pi / 2) == pytest.approx(1.0, abs=1e-12)
    assert mathx.cos(math.pi) == pytest.approx(-1.0, abs=1e-12)


def test_sin_cos_ranges():
    for i in range(-50, 51):
        v = i / 7.0
        assert -1.0 <= mathx.sin(v) <= 1.0
        assert -1.0 <= mathx.cos(v) <= 1.0


def test_atan2():
    assert mathx.atan2(1, 0) == pytest.approx(math.pi / 2)
    assert mathx.atan2(0, 1) == pytest.approx(0.0)
    assert mathx.atan2(-1, 0) == pytest.approx(-math.pi / 2)


def test_sqrt():
    assert mathx.sqrt(9) == pytest.approx(3.0)
    assert mathx.sqrt(2) == pytest.approx(math.sqrt(2))
    with pytest.raises(ValueError):
        mathx.sqrt(-1)


# ------------------------------------------------------------------- rnd
def test_rnd_range():
    for _ in range(200):
        v = mathx.rnd(10)
        assert 0.0 <= v <= 10.0
        v = mathx.rnd()
        assert 0.0 <= v <= 1.0


def test_rnd_can_reach_both_ends():
    vals = {round(mathx.rnd(1), 6) for _ in range(500)}
    assert min(vals) < 0.1
    assert max(vals) > 0.9


# --------------------------------------------------------------------- t
def test_t_is_frame_count():
    old = state.frame_count
    try:
        state.frame_count = 42
        assert mathx.t() == 42
        state.frame_count = 0
        assert mathx.t() == 0
    finally:
        state.frame_count = old
