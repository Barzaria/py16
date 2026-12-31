"""Unit tests for py16 audio authoring: note-string parsing, patch
building, mixer-free PCM rendering, WAV export, sample_set() and the
music() fade-out. All headless (dummy SDL drivers set in conftest.py)."""
import hashlib
import struct
import wave

import pytest

from py16 import state
from py16 import audio, samples, sfx_data, tracker
from py16.sfx_data import (
    notes, sfx_from_notes,
    NOTES_PER_SFX, NOTE_EMPTY, FX_NONE,
    is_sample_instrument, instrument_to_sample_slot, note_freq,
)


@pytest.fixture()
def mixer_ok(engine):
    import pygame
    if pygame.mixer.get_init() is None:
        pytest.skip("pygame mixer unavailable")
    state.sound_enabled = True
    return engine


# ======================================================================
# GOLDEN HASHES - regression guard for the synthesis refactor
# ======================================================================
# Method: BEFORE the synthesis code was refactored, a capture script
# rendered the representative patches below through the code path that
# existed at that moment and hashed the composed raw PCM bytes (mono
# s16le @ 44100 Hz) with sha256:
#   - synth instrument cells: audio._build_sound(...).get_raw() per
#     cell (verified byte-identical to the internal buffer under the
#     mono 44100/-16/1 mixer), with the un-rounded note_freq() and
#     cell-duration values (the 2 Hz / 5 ms rounding is a playback-cache
#     concern only);
#   - sample instrument cells: samples._build_shifted_sound(...).get_raw()
#     per cell, windowed to the cell length (truncate / zero-pad);
#   - empty and vol=0 cells: zeros for one cell length.
# Every patch covers all 32 cells. The sample patch needs slot 0 loaded
# with _write_golden_wav()'s deterministic wav (bit-exact decode is
# asserted in test_golden_sample_decode_is_exact). Cell duration =
# int(speed * 1000/60) ms, n = int(44100 * dur_ms / 1000) samples.
# The constants MUST NOT change: they pin the exact PCM output of the
# synthesis core (amplitude 8000, int truncation, seeded noise RNG).
GOLDEN_SHA256 = [
    "861860c826e92101649c3d8e5976c520188fea43d0ce4ec190cf29720537a384",  # 0 INST_SQUARE flat, pw 0.5
    "e525275c1a7b095587c986b42fe1069bb87eb23783933016408b855dc42e2135",  # 1 INST_TRIANGLE full ADSR
    "6ba5025c813ec7a969824dcc1412dce5f201dc756f862b39d8d77ca007024b3d",  # 2 INST_SAW sustain+release
    "10376517089aa1fd4e93d8911b59abd28eaa2d69326b4cbe3d5e46e17656400a",  # 3 INST_NOISE flat (seeded RNG)
    "230eabedebf53efa06853162c4295a8fb14ed4cb790c827f594285e135cb6a17",  # 4 INST_TILTED pw 0.25
    "8a5045d71ef2e607babacef1d518613c5ca0c995819b61b4ae2823ac6f9c33d6",  # 5 INST_ORGAN full ADSR
    "129c9319d40f64b47550f7b104a0ac928bf481e0c5e59de221798c6bc8b1c41f",  # 6 INST_PHASER flat
    "defeb4c60a4755de2f655f3940ef11e2b57fd9bf0327a5f40fd70c986c8d56a3",  # 7 INST_BRASS short attack
    "20195af6448a7a7c0f7898b405dda0274fbca9d1692f990f7542138509c3741c",  # 8 sample instrument (slot 0)
]

SAMPLE_LEN = 4000   # samples in the golden wav


def _write_golden_wav(path):
    """Deterministic mono s16le 44100 Hz wav: SAMPLE_LEN samples of
    ((i * 251) % 6000) - 3000 (same as the pre-refactor capture)."""
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(44100)
        frames = bytearray()
        for i in range(SAMPLE_LEN):
            frames += struct.pack("<h", ((i * 251) % 6000) - 3000)
        w.writeframes(bytes(frames))


def _golden_patches():
    """Representative patches - same definitions the pre-refactor
    capture script hashed (one per synth instrument + one sample)."""
    return [
        # 1) INST_SQUARE, flat envelope, default pulse width
        sfx_from_notes("c2 e2 g2 c3", inst=0, speed=3),
        # 2) INST_TRIANGLE, full ADSR (non-flat envelope path)
        sfx_from_notes("a1 c2 e2 rest a2", inst=1, speed=4,
                       attack_ms=15, decay_ms=30, sustain=0.6, release_ms=40),
        # 3) INST_SAW, sustain + release
        sfx_from_notes("f1 f2 f3", inst=2, speed=3,
                       sustain=0.5, release_ms=25),
        # 4) INST_NOISE, flat (seeded RNG path)
        sfx_from_notes("c4 c4 c4", inst=3, speed=2),
        # 5) INST_TILTED, narrow pulse width
        sfx_from_notes("g2 b2 d3", inst=4, speed=3, pulse_width=0.25),
        # 6) INST_ORGAN, full ADSR
        sfx_from_notes("e2 g2 b2 e3", inst=5, speed=5,
                       attack_ms=5, decay_ms=10, sustain=0.7, release_ms=15),
        # 7) INST_PHASER, flat
        sfx_from_notes("d3 d3 d3 d3", inst=6, speed=3),
        # 8) INST_BRASS, short attack
        sfx_from_notes("c3 e3 g3 c4 e4 g4", inst=7, speed=3, attack_ms=2),
        # 9) sample instrument (slot 0), exercises resample up/down
        sfx_from_notes("c3 c4 rest c3", inst=8, speed=3),
    ]


def _cell_frame_count(speed):
    """Samples per note cell - same tracker timing truncation."""
    dur_ms = int(speed * (1000 / 60))
    return max(1, int(44100 * (dur_ms / 1000.0)))


def _render_cell_current_path(patch, cell):
    """One cell's PCM composed through the ORIGINAL synthesis path
    (audio._build_sound / samples._build_shifted_sound)."""
    note, inst, vol, fx = cell
    n_bytes = _cell_frame_count(patch["speed"]) * 2
    if note == NOTE_EMPTY or vol <= 0:
        return b"\x00" * n_bytes
    if is_sample_instrument(inst):
        sd = state.samples[instrument_to_sample_slot(inst)]
        if not sd["_pcm"]:
            return b"\x00" * n_bytes
        ratio = 2.0 ** ((note - sd["base_note"]) / 12.0)
        raw = bytes(samples._build_shifted_sound(sd, ratio).get_raw())
        take = min(n_bytes, len(raw))
        return raw[:take] + b"\x00" * (n_bytes - take)
    snd = audio._build_sound(
        note_freq(note), int(patch["speed"] * (1000 / 60)),
        tracker._instrument_to_wave(inst),
        pulse_width=patch.get("pulse_width", 0.5),
        attack_ms=patch.get("attack_ms", 0),
        decay_ms=patch.get("decay_ms", 0),
        sustain=patch.get("sustain", 1.0),
        release_ms=patch.get("release_ms", 0))
    raw = bytes(snd.get_raw())
    assert len(raw) == n_bytes
    return raw


def _render_patch_current_path(patch):
    return b"".join(_render_cell_current_path(patch, c)
                    for c in patch["notes"])


def test_golden_sample_decode_is_exact(mixer_ok, tmp_path):
    """The golden sample patch assumes wav decode is bit-exact."""
    _write_golden_wav(tmp_path / "golden.wav")
    slot = samples.load_sample(0, str(tmp_path / "golden.wav"))
    assert slot["_sr"] == 44100
    assert slot["_pcm"] == [((i * 251) % 6000) - 3000
                            for i in range(SAMPLE_LEN)]


def test_golden_hashes_pre_refactor_path(mixer_ok, tmp_path):
    """The composed buffers rendered through the original synthesis path
    must hash to the captured golden constants."""
    _write_golden_wav(tmp_path / "golden.wav")
    samples.load_sample(0, str(tmp_path / "golden.wav"))
    patches = _golden_patches()
    assert len(patches) == len(GOLDEN_SHA256)
    for patch, want in zip(patches, GOLDEN_SHA256):
        got = hashlib.sha256(_render_patch_current_path(patch)).hexdigest()
        assert got == want


def test_golden_hashes_render_sfx_pcm(mixer_ok, tmp_path):
    """render_sfx_pcm must be bit-identical to the original path."""
    _write_golden_wav(tmp_path / "golden.wav")
    samples.load_sample(0, str(tmp_path / "golden.wav"))
    for patch, want in zip(_golden_patches(), GOLDEN_SHA256):
        got = hashlib.sha256(tracker.render_sfx_pcm(patch)).hexdigest()
        assert got == want


# ======================================================================
# notes() parsing
# ======================================================================

def test_notes_basic_letters():
    assert notes("c4 e4 g4")[:3] == [48, 52, 55]


def test_notes_length_and_padding():
    out = notes("c4")
    assert len(out) == NOTES_PER_SFX
    assert out[0] == 48
    assert out[1:] == [NOTE_EMPTY] * (NOTES_PER_SFX - 1)


def test_notes_sharps_flats():
    # c#4 = 49, db4 = 49 (enharmonic), bb3 = 46, b3 = 47
    assert notes("c#4 db4 bb3 b3")[:4] == [49, 49, 46, 47]


def test_notes_octaves():
    assert notes("c0 c1 c4 c5")[:4] == [0, 12, 48, 60]
    assert notes("a1")[:1] == [21]      # A1 = 9 + 12


def test_notes_rests():
    assert notes("- . rest c4")[:4] == [NOTE_EMPTY, NOTE_EMPTY,
                                        NOTE_EMPTY, 48]


def test_notes_empty_string():
    assert notes("") == [NOTE_EMPTY] * NOTES_PER_SFX


def test_notes_uppercase_accepted():
    assert notes("C4 Rest Bb3")[:3] == [48, NOTE_EMPTY, 46]


def test_notes_too_many_raises():
    with pytest.raises(ValueError):
        notes("c4 " * (NOTES_PER_SFX + 1))


def test_notes_bad_token_names_token():
    for bad in ("x4", "c", "c9", "h2", "c##4", "c44", "c-4", "rest4"):
        with pytest.raises(ValueError) as e:
            notes(f"c4 {bad}")
        assert bad in str(e.value)


def test_notes_range_edges():
    # 0 = C0 .. 63 = D#5 are valid; beyond raises, naming the token
    assert notes("c0 d#5")[:2] == [0, 63]
    for bad in ("e5", "b7", "c7"):
        with pytest.raises(ValueError) as e:
            notes(bad)
        assert bad in str(e.value)


# ======================================================================
# sfx_from_notes()
# ======================================================================

def test_sfx_from_notes_shape():
    p = sfx_from_notes("c4 e4 - g4", inst=2, vol=5, speed=3)
    assert p["speed"] == 3
    assert len(p["notes"]) == NOTES_PER_SFX
    assert p["notes"][0] == (48, 2, 5, FX_NONE)
    assert p["notes"][1] == (52, 2, 5, FX_NONE)
    assert p["notes"][2] == (NOTE_EMPTY, 0, 0, FX_NONE)
    assert p["notes"][3] == (55, 2, 5, FX_NONE)
    assert all(c == (NOTE_EMPTY, 0, 0, FX_NONE) for c in p["notes"][4:])
    # header defaults from make_empty_sfx()
    assert p["loop_start"] == 0 and p["loop_end"] == 0
    assert p["attack_ms"] == 0 and p["decay_ms"] == 0
    assert p["sustain"] == 1.0 and p["release_ms"] == 0
    assert p["pulse_width"] == 0.5


def test_sfx_from_notes_defaults():
    p = sfx_from_notes("c4")
    assert p["speed"] == 3
    assert p["notes"][0] == (48, 0, 7, FX_NONE)


def test_sfx_from_notes_env_keys():
    p = sfx_from_notes("c4", attack_ms=10, decay_ms=20, sustain=0.5,
                       release_ms=30, pulse_width=0.25,
                       loop_start=1, loop_end=9)
    assert p["attack_ms"] == 10
    assert p["decay_ms"] == 20
    assert p["sustain"] == 0.5
    assert p["release_ms"] == 30
    assert p["pulse_width"] == 0.25
    assert p["loop_start"] == 1
    assert p["loop_end"] == 9


def test_sfx_from_notes_sample_instrument():
    p = sfx_from_notes("c3", inst=8, vol=7)
    assert p["notes"][0] == (36, 8, 7, FX_NONE)


def test_sfx_from_notes_validation():
    with pytest.raises(ValueError):
        sfx_from_notes("c4", inst=24)
    with pytest.raises(ValueError):
        sfx_from_notes("c4", inst=-1)
    with pytest.raises(ValueError):
        sfx_from_notes("c4", vol=8)
    with pytest.raises(ValueError):
        sfx_from_notes("c4", vol=-1)
    with pytest.raises(ValueError):
        sfx_from_notes("c4", speed=0)
    with pytest.raises(ValueError) as e:
        sfx_from_notes("c4", bogus=1)
    assert "bogus" in str(e.value)


# ======================================================================
# render_sfx_pcm() / sfx_write_wav()
# ======================================================================

def test_render_sfx_pcm_full_length(engine):
    patch = sfx_from_notes("c3 e3 g3", inst=0, speed=3)
    n_cell = int(44100 * (int(3 * 1000 / 60)) / 1000.0)   # 2205
    data = tracker.render_sfx_pcm(patch)
    assert len(data) == NOTES_PER_SFX * n_cell * 2


def test_render_sfx_pcm_frames_truncate_and_pad(engine):
    patch = sfx_from_notes("c3", inst=0, speed=3)
    n_cell = int(44100 * (int(3 * 1000 / 60)) / 1000.0)
    full = NOTES_PER_SFX * n_cell
    assert len(tracker.render_sfx_pcm(patch, frames=100)) == 200
    big = tracker.render_sfx_pcm(patch, frames=full + 5)
    assert len(big) == (full + 5) * 2
    assert big[full * 2:] == b"\x00" * 10


def test_render_sfx_pcm_silence_cells(engine):
    patch = sfx_from_notes("c3", inst=0, speed=3)   # 1 note + 31 empty
    n_cell = int(44100 * (int(3 * 1000 / 60)) / 1000.0)
    data = tracker.render_sfx_pcm(patch)
    assert data[:n_cell * 2] != b"\x00" * (n_cell * 2)      # note sounds
    assert data[n_cell * 2:] == b"\x00" * ((NOTES_PER_SFX - 1) * n_cell * 2)


def test_sfx_write_wav_roundtrip(engine, tmp_path):
    patch = sfx_from_notes("c3 e3 g3", inst=0, speed=3)
    path = tmp_path / "out.wav"
    data = tracker.render_sfx_pcm(patch, frames=1000)
    tracker.sfx_write_wav(patch, path, frames=1000)
    with wave.open(str(path)) as w:
        assert w.getnchannels() == 1
        assert w.getsampwidth() == 2
        assert w.getframerate() == 44100
        assert w.getnframes() == 1000
        assert w.readframes(1000) == data


def test_sfx_write_wav_full_length(engine, tmp_path):
    patch = sfx_from_notes("c3", inst=0, speed=3)
    path = tmp_path / "full.wav"
    tracker.sfx_write_wav(patch, path)
    n_cell = int(44100 * (int(3 * 1000 / 60)) / 1000.0)
    with wave.open(str(path)) as w:
        assert w.getnframes() == NOTES_PER_SFX * n_cell
        assert w.getframerate() == 44100


# ======================================================================
# sample_set()
# ======================================================================

def test_sample_set_validates_slot(engine, tmp_path):
    _write_golden_wav(tmp_path / "x.wav")
    for bad in (-1, 16):
        with pytest.raises(ValueError) as e:
            samples.sample_set(bad, str(tmp_path / "x.wav"))
        assert "slot" in str(e.value)


def test_sample_set_missing_file_raises(engine, tmp_path):
    with pytest.raises(FileNotFoundError):
        samples.sample_set(0, str(tmp_path / "nope.wav"))


def test_sample_set_loads(engine, tmp_path):
    _write_golden_wav(tmp_path / "boom.wav")
    slot = samples.sample_set(0, str(tmp_path / "boom.wav"))
    assert slot["data"] is not None
    assert slot["format"] == "wav"
    assert state.samples[0]["data"] == slot["data"]


# ======================================================================
# music() fade-out
# ======================================================================

def _setup_music():
    """One pattern/track with a synth SFX cycling on music channel 0."""
    state.sfx_patches[0] = sfx_from_notes(
        "c3 e3 g3 c3 e3 g3 c3 e3", inst=0, vol=7, speed=3)
    state.music_patterns[0]["channels"] = [
        0, sfx_data.SFX_EMPTY, sfx_data.SFX_EMPTY, sfx_data.SFX_EMPTY]
    state.music_tracks[0] = [0]


def test_music_fade_ramps_channel_volume(mixer_ok):
    import pygame
    _setup_music()
    tracker.music(0, fade_ms=100)
    ch = pygame.mixer.Channel(0)
    assert ch.get_volume() == 1.0
    vols = []
    for _ in range(3):
        tracker.tick()
        vols.append(ch.get_volume())
    # 3 frames = 50 ms of 100 ms -> about half the volume left
    assert vols[-1] == pytest.approx(0.5, abs=1e-6)
    assert vols[0] > vols[1] > vols[2]
    # all 4 music channels fade, not just channel 0
    assert pygame.mixer.Channel(3).get_volume() == pytest.approx(
        vols[-1], abs=1e-6)
    # after 100 ms (6 frames) the fade is done: playback stopped,
    # channel volumes restored
    for _ in range(3):
        tracker.tick()
    assert state.music_playing is None
    assert state.audio_channels[0] is None
    assert ch.get_volume() == 1.0


def test_music_fade_stop_with_fade(mixer_ok):
    import pygame
    _setup_music()
    tracker.music(0)
    tracker.tick()
    tracker.music(-1, fade_ms=50)     # fade out instead of stopping now
    assert state.music_playing is not None
    for _ in range(4):                # 4 frames = 66 ms > 50 ms
        tracker.tick()
    assert state.music_playing is None
    assert pygame.mixer.Channel(0).get_volume() == 1.0


def test_music_fade_zero_keeps_behavior(mixer_ok):
    import pygame
    _setup_music()
    tracker.music(0)                  # fade_ms=0 -> no fading at all
    for _ in range(12):
        tracker.tick()
    assert state.music_playing is not None
    assert pygame.mixer.Channel(0).get_volume() == 1.0


def test_music_fade_argument_accepted(mixer_ok):
    _setup_music()
    tracker.music(0, fade_ms=250)     # must be accepted without error
    tracker.music(-1)
    assert state.music_playing is None


# ---------------------------------------------------------------- set_* mutators (B3)

def test_set_sfx_patch_installs_and_plays():
    patch = sfx_from_notes("c4 e4 g4", inst=1, vol=6, speed=2)
    tracker.set_sfx_patch(3, patch)
    assert state.sfx_patches[3]["notes"] == patch["notes"]
    assert state.sfx_patches[3]["speed"] == 2
    tracker.set_sfx_patch(3, sfx_data.make_empty_sfx())   # idempotent replace


def test_set_sfx_patch_validates():
    patch = sfx_from_notes("c4", inst=0)
    with pytest.raises(ValueError, match="patch_id"):
        tracker.set_sfx_patch(64, patch)
    with pytest.raises(ValueError, match="notes"):
        tracker.set_sfx_patch(0, {"speed": 3})
    short = dict(patch, notes=patch["notes"][:4])
    with pytest.raises(ValueError, match="32"):
        tracker.set_sfx_patch(0, short)
    badcell = dict(patch, notes=[(1, 2, 3)] + patch["notes"][1:])
    with pytest.raises(ValueError, match="cell"):
        tracker.set_sfx_patch(0, badcell)


def test_set_music_pattern_and_track():
    tracker.set_sfx_patch(2, sfx_from_notes("c3", inst=0))
    tracker.set_music_pattern(1, {"channels": [2, 255, 255, 255],
                                  "loop": True, "stop": False})
    assert state.music_patterns[1]["channels"][0] == 2
    tracker.set_music_track(4, [1, 1])
    assert state.music_tracks[4] == [1, 1]
    with pytest.raises(ValueError, match="pattern_id"):
        tracker.set_music_pattern(64, {"channels": [0, 255, 255, 255]})
    with pytest.raises(ValueError, match="channels"):
        tracker.set_music_pattern(0, {"channels": [0]})
    with pytest.raises(ValueError, match="channel must be"):
        tracker.set_music_pattern(0, {"channels": [99, 255, 255, 255]})
    with pytest.raises(ValueError, match="track_id"):
        tracker.set_music_track(8, [])
    with pytest.raises(ValueError, match="pattern ids"):
        tracker.set_music_track(0, [99])


# ------------------------------------------------- review fixes (D2 hardening)

def test_set_sfx_patch_defaults_missing_header_fields(mixer_ok):
    """Partial patch dicts install with make_empty_sfx() defaults and
    never crash tick() (review finding 1: KeyError 'speed')."""
    cells = [(12, 0, 7, 0)] + [(sfx_data.NOTE_EMPTY, 0, 0, 0)] * 31
    tracker.set_sfx_patch(0, {"notes": cells})          # no speed etc.
    p = state.sfx_patches[0]
    base = sfx_data.make_empty_sfx()
    assert p["speed"] == base["speed"]
    assert p["loop_end"] == base["loop_end"]
    assert p["attack_ms"] == base["attack_ms"]
    tracker.sfx(0)
    for _ in range(5):
        tracker.tick()                                   # must not raise


def test_set_sfx_patch_type_checks_header_fields():
    cells = [(12, 0, 7, 0)] * 32
    with pytest.raises(ValueError, match="speed"):
        tracker.set_sfx_patch(0, {"notes": cells, "speed": "fast"})
    with pytest.raises(ValueError, match="speed"):
        tracker.set_sfx_patch(0, {"notes": cells, "speed": 99})
    with pytest.raises(ValueError, match="sustain"):
        tracker.set_sfx_patch(0, {"notes": cells, "sustain": 2.0})
    with pytest.raises(ValueError, match="unknown patch field"):
        tracker.set_sfx_patch(0, {"notes": cells, "bogus": 1})


def test_set_sfx_patch_cell_ranges():
    """Cell values are range-checked (review finding 8)."""
    def patch(cell):
        return {"notes": [cell] + [(sfx_data.NOTE_EMPTY, 0, 0, 0)] * 31}
    with pytest.raises(ValueError, match="note"):
        tracker.set_sfx_patch(0, patch((200, 0, 0, 0)))
    with pytest.raises(ValueError, match="inst"):
        tracker.set_sfx_patch(0, patch((12, 99, 0, 0)))
    with pytest.raises(ValueError, match="vol"):
        tracker.set_sfx_patch(0, patch((12, 0, 99, 0)))
    with pytest.raises(ValueError, match="fx"):
        tracker.set_sfx_patch(0, patch((12, 0, 0, 99)))
    tracker.set_sfx_patch(0, patch((sfx_data.NOTE_EMPTY, 255 - 232, 0, 0)))
    tracker.set_sfx_patch(0, patch((63, 23, 7, 7)))       # maxima fine


def test_set_music_pattern_defaults_loop_stop(mixer_ok):
    """Pattern without loop/stop installs with False defaults and
    never crashes tick() (review finding 2: KeyError 'stop')."""
    tracker.set_sfx_patch(0, sfx_data.make_empty_sfx())
    tracker.set_music_pattern(0, {"channels": [0, 255, 255, 255]})
    pat = state.music_patterns[0]
    assert pat["loop"] is False and pat["stop"] is False
    tracker.set_music_track(0, [0])
    tracker.music(0)
    for _ in range(5):
        tracker.tick()                                   # must not raise
    tracker.music(-1)
    with pytest.raises(ValueError, match="unknown pattern field"):
        tracker.set_music_pattern(0, {"channels": [0, 255, 255, 255], "x": 1})
    with pytest.raises(ValueError, match="must be a bool"):
        tracker.set_music_pattern(0, {"channels": [0, 255, 255, 255],
                                      "loop": 1})


def test_music_fade_ms_validated(mixer_ok):
    """Negative/non-numeric fade_ms raises instead of ramping volume up
    forever (review finding 3)."""
    _setup_music()
    with pytest.raises(ValueError, match="fade_ms"):
        tracker.music(0, fade_ms=-5)
    with pytest.raises(ValueError, match="fade_ms"):
        tracker.music(0, fade_ms="250")
    assert getattr(state, "music_fade", None) is None


def test_music_fade_done_stops_channels(mixer_ok):
    """At fade completion the pygame music channels are stopped, not
    just volume-restored (review finding 4: tail note pops back up)."""
    import pygame
    _setup_music()
    tracker.music(0, fade_ms=100)                       # ~6 frames
    for _ in range(20):
        tracker.tick()
    assert state.music_fade is None
    assert state.music_playing is None
    for i in range(sfx_data.CHANNELS_PER_PAT):
        assert not pygame.mixer.Channel(i).get_busy(), \
            f"music channel {i} still playing after fade-out"


def test_restore_clears_stale_music_fade(mixer_ok):
    """restore() drops a live fade ramp (review finding 9: transient
    state must not leak across restores)."""
    from py16 import snapstate
    _setup_music()
    tracker.music(0, fade_ms=500)
    tracker.tick()
    assert state.music_fade is not None
    snap = snapstate.capture()
    snapstate.apply(snap)
    assert state.music_fade is None
