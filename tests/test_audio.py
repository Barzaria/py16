"""Unit tests for py16.audio - waveform generation and buffer lengths.
Kept light: no playback assertions (dummy audio driver)."""
import pytest

from py16 import state
from py16.audio import (
    _build_sound, _generate_waveform, _render_pcm, tone,
    WAVE_SQUARE, WAVE_TRIANGLE, WAVE_SAW, WAVE_NOISE,
)

ALL_WAVES = (WAVE_SQUARE, WAVE_TRIANGLE, WAVE_SAW, WAVE_NOISE)


@pytest.fixture()
def mixer_ok(engine):
    import pygame
    if pygame.mixer.get_init() is None:
        pytest.skip("pygame mixer unavailable")
    state.sound_enabled = True


# ------------------------------------------------------- waveform buffers
@pytest.mark.parametrize("wave", ALL_WAVES)
def test_generate_waveform_length(wave):
    out = _generate_waveform(wave, 1000, 100, 440, 100, 0.5)
    assert len(out) == 1000


@pytest.mark.parametrize("wave", ALL_WAVES)
def test_generate_waveform_range(wave):
    out = _generate_waveform(wave, 1000, 100, 440, 100, 0.5)
    assert all(-1.0 <= v <= 1.0 for v in out)


def test_square_is_plusminus_one():
    out = _generate_waveform(WAVE_SQUARE, 400, 100, 440, 100, 0.5)
    assert set(out) == {-1.0, 1.0}
    # pulse width 0.5 over period 100: 50 high then 50 low
    assert out[:50] == [1.0] * 50
    assert out[50:100] == [-1.0] * 50


def test_noise_is_deterministic():
    a = _generate_waveform(WAVE_NOISE, 500, 100, 440, 100, 0.5)
    b = _generate_waveform(WAVE_NOISE, 500, 100, 440, 100, 0.5)
    assert a == b


# -------------------------------------------------------- sound buffers
def test_build_sound_buffer_length(mixer_ok):
    snd = _build_sound(440, 100, WAVE_SQUARE)
    # 100 ms at 44100 Hz mono 16-bit = 4410 samples = 8820 bytes
    n = int(44100 * 100 / 1000.0)
    assert len(snd.get_raw()) == n * 2
    assert snd.get_length() == pytest.approx(0.1, abs=0.01)


def test_build_sound_various_durations(mixer_ok):
    for ms in (10, 50, 250):
        snd = _build_sound(220, ms, WAVE_TRIANGLE)
        assert snd.get_length() == pytest.approx(ms / 1000.0, abs=0.01)


def test_render_pcm_matches_build_sound(mixer_ok):
    # The mixer-free synthesis core must stay bit-identical to the
    # Sound buffer _build_sound produces.
    for wave_id in ALL_WAVES:
        buf = _render_pcm(440, 100, wave_id)
        assert buf == _build_sound(440, 100, wave_id).get_raw()


def test_render_pcm_is_mixer_free_and_exact():
    # No mixer needed: pure bytes, same length formula as _build_sound.
    n = int(44100 * 50 / 1000.0)
    buf = _render_pcm(220, 50, WAVE_SAW, attack_ms=5, release_ms=10)
    assert len(buf) == n * 2


# ------------------------------------------------------------------ tone
def test_tone_caches_sound(mixer_ok):
    tone(440, 50, WAVE_SQUARE)
    key = (440, 50, WAVE_SQUARE, 0.5, 0, 0, 1.0, 0)
    assert key in state.sfx_cache
    assert state.sfx_cache[key].get_length() == pytest.approx(0.05, abs=0.01)


def test_tone_cache_key_variants(mixer_ok):
    tone(220, 100, WAVE_SAW, attack_ms=10, release_ms=20, sustain=0.5)
    key = (220, 100, WAVE_SAW, 0.5, 10, 0, 0.5, 20)
    assert key in state.sfx_cache


def test_tone_ignores_nonpositive_pitch(mixer_ok):
    tone(0, 100)
    tone(-5, 100)
    assert state.sfx_cache == {}


def test_tone_noop_when_sound_disabled(mixer_ok):
    state.sound_enabled = False
    try:
        tone(440, 50)
        assert state.sfx_cache == {}
    finally:
        state.sound_enabled = True
