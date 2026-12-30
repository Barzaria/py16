"""Unit tests for py16.samples - .wav loading into sample slots."""
import base64
import struct
import wave

import pytest

from py16 import state
from py16 import samples


def _make_wav(path, n_samples=1000, rate=44100):
    """Tiny mono 16-bit WAV via the stdlib wave module."""
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(struct.pack(f"<{n_samples}h", *([0] * n_samples)))
    return path


def test_load_sample_slot_state(engine, tmp_path):
    path = _make_wav(tmp_path / "blip.wav")
    raw = path.read_bytes()
    slot = samples.load_sample(0, str(path))
    assert slot["data"] == base64.b64encode(raw).decode("ascii")
    assert slot["format"] == "wav"
    assert slot["base_note"] == samples.DEFAULT_BASE_NOTE
    assert slot["name"] == "BLIP"
    assert state.samples[0]["data"] == slot["data"]


def test_load_sample_base_note_and_name(engine, tmp_path):
    path = _make_wav(tmp_path / "x.wav")
    slot = samples.load_sample(1, str(path), base_note=30, name="MYSAMPLE")
    assert slot["base_note"] == 30
    assert slot["name"] == "MYSAMPLE"
    # setter helpers work too
    samples.set_sample_base_note(1, 40)
    assert state.samples[1]["base_note"] == 40
    samples.set_sample_name(1, "RENAMED")
    assert state.samples[1]["name"] == "RENAMED"


def test_invalid_extension_raises(engine, tmp_path):
    bad = tmp_path / "tone.mp3"
    bad.write_bytes(b"\x00" * 16)
    with pytest.raises(ValueError):
        samples.load_sample(0, str(bad))
    bad2 = tmp_path / "tone.txt"
    bad2.write_bytes(b"\x00" * 16)
    with pytest.raises(ValueError):
        samples.load_sample(0, str(bad2))


def test_missing_file_raises(engine, tmp_path):
    with pytest.raises(FileNotFoundError):
        samples.load_sample(0, str(tmp_path / "nope.wav"))


def test_invalid_slot_raises(engine, tmp_path):
    path = _make_wav(tmp_path / "blip.wav")
    with pytest.raises(ValueError):
        samples.load_sample(-1, str(path))
    with pytest.raises(ValueError):
        samples.load_sample(samples.NUM_SAMPLES, str(path))


def test_clear_sample_resets_slot(engine, tmp_path):
    path = _make_wav(tmp_path / "blip.wav")
    samples.load_sample(2, str(path))
    samples.clear_sample(2)
    slot = state.samples[2]
    assert slot["data"] is None
    assert slot["format"] is None
    assert slot["base_note"] == samples.DEFAULT_BASE_NOTE
    assert slot["name"] == ""


def test_num_samples_is_16():
    assert samples.NUM_SAMPLES == 16
