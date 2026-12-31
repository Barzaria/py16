"""
py16.tracker
============
background sequencer for SFX and music. Called once per frame
ueber `tick()` called and entscheidet, welche Note auf welchem
Audio-channel gerade active sein must.

Effekte werden tickweise processes (frame-genau bei 60 FPS):
  SLIDE   : Pitch interpoliert linear von Vorgaengernote zu currentr Note
  VIBRATO : Pitch sinusfoermig moduliert um Zielnote
  DROP    : Pitch faellt linear during der Notendauer
  FIN/FOT : volume steigt/faellt linear
  ARF/ARS : Akkord-Arpeggio (Note + Quart + Quint im Switch)
"""

import math
import wave
import pygame

from . import state, sfx_data
from .audio import (_build_sound, _render_pcm, WAVE_SQUARE, WAVE_TRIANGLE,
                    WAVE_SAW, WAVE_NOISE)

# ----------------------------------------------------------------------
# TRACKER-STATE (im state-Modul, damit alle Module dieselbe Instanz sehen)
# ----------------------------------------------------------------------

def init_tracker_state():
    """Sets initial data in state. Called from core._init_engine()."""
    if not hasattr(state, "sfx_patches"):
        state.sfx_patches = [sfx_data.make_empty_sfx() for _ in range(sfx_data.NUM_SFX)]
        state.music_patterns = [sfx_data.make_empty_pattern() for _ in range(sfx_data.NUM_PATTERNS)]
        state.music_tracks = [sfx_data.make_empty_track() for _ in range(sfx_data.NUM_TRACKS)]

        # Aktuell laufende Tracks pro Audio-channel
        # channels 0..3 = Music, 4..7 = SFX and Editor-preview
        # Jeder Eintrag: dict with sfx_id, note_pos, frame_in_note, etc.
        state.audio_channels = [None] * 8

        # Current Music-Wiedergabe
        state.music_playing = None      # dict: track, pattern_idx, ...
        # Optional music fade-out (dict or None, see music())
        state.music_fade = None
        # Cache for kurze Note-Sounds
        state.note_sound_cache = {}

# ----------------------------------------------------------------------
# WELLENFORM-AUSWAHL PRO INSTRUMENT
# ----------------------------------------------------------------------

def _instrument_to_wave(inst):
    """Maps Instrument auf waveform for den Sound-Builder."""
    return {
        sfx_data.INST_SQUARE:   WAVE_SQUARE,
        sfx_data.INST_TRIANGLE: WAVE_TRIANGLE,
        sfx_data.INST_SAW:      WAVE_SAW,
        sfx_data.INST_NOISE:    WAVE_NOISE,
        sfx_data.INST_TILTED:   WAVE_SQUARE,    # Variation: different volume envelope
        sfx_data.INST_ORGAN:    WAVE_TRIANGLE,
        sfx_data.INST_PHASER:   WAVE_SAW,
        sfx_data.INST_BRASS:    WAVE_SAW,
    }.get(inst, WAVE_SQUARE)

# ----------------------------------------------------------------------
# NOTE ABSPIELEN (low level)
# ----------------------------------------------------------------------

def _play_note_on_channel(channel_idx, freq, instrument, volume_8, duration_ms,
                          patch=None, note_num=None):
    """Plays a note on a specific mixer channel.

    patch (optional): SFX patch dict with ADSR and pulse-width settings.
                      None = old flat-sound logic.
    note_num (optional): py-16 note number, needed for sample pitch shift.
                         Synth notes don't need this (they use freq)."""
    if not state.sound_enabled or freq <= 0 or volume_8 <= 0:
        return

    # Sample instrument? Dispatch to sample player instead of synth.
    if sfx_data.is_sample_instrument(instrument):
        slot = sfx_data.instrument_to_sample_slot(instrument)
        from . import samples
        samples.play_sample(slot, note=note_num,
                            channel=channel_idx,
                            volume=volume_8 / 7.0)
        return

    wave = _instrument_to_wave(instrument)

    # Extract patch settings (or defaults if none given)
    pw     = (patch or {}).get("pulse_width", 0.5)
    att_ms = (patch or {}).get("attack_ms",   0)
    dec_ms = (patch or {}).get("decay_ms",    0)
    sus    = (patch or {}).get("sustain",     1.0)
    rel_ms = (patch or {}).get("release_ms",  0)

    # Cache key incl. sound params (rounded, else cache explodes)
    key = (int(freq // 2) * 2,
           int(duration_ms // 5) * 5,
           wave,
           round(pw, 2),
           int(att_ms),
           int(dec_ms),
           round(sus, 2),
           int(rel_ms))
    if key not in state.note_sound_cache:
        sound = _build_sound(
            key[0] if key[0] > 0 else 1,
            key[1] if key[1] > 0 else 5,
            wave,
            pulse_width=pw,
            attack_ms=att_ms, decay_ms=dec_ms,
            sustain=sus, release_ms=rel_ms,
        )
        state.note_sound_cache[key] = sound
    sound = state.note_sound_cache[key]
    sound.set_volume(0.2 * (volume_8 / 7.0))
    ch = pygame.mixer.Channel(channel_idx % 8)
    ch.play(sound)

# ----------------------------------------------------------------------
# CHANNEL-RUNNER (plays einen SFX-Patch ab)
# ----------------------------------------------------------------------

def _start_sfx_on_channel(channel_idx, sfx_id, is_music=False):
    """Belegt einen Audio-channel with einem SFX-Patch."""
    if sfx_id == sfx_data.SFX_EMPTY:
        state.audio_channels[channel_idx] = None
        return
    state.audio_channels[channel_idx] = {
        "sfx_id":         sfx_id,
        "note_pos":       0,        # current Notencell 0..31
        "frame_in_note":  0,        # Frame inside der current Note
        "is_music":       is_music, # ob aus Music-Loop kommend
        "current_note":   None,     # gerade gehaltene Note
        "prev_note_value": sfx_data.NOTE_EMPTY,  # for SLIDE effect
    }

def _advance_channel(channel_idx):
    """Processes einen Frame for einen Audio-channel. Return True if fertig."""
    ch = state.audio_channels[channel_idx]
    if ch is None:
        return False

    sfx = state.sfx_patches[ch["sfx_id"]]
    speed = max(1, sfx["speed"])

    # If am Anfang einer Notencell: gamee Note an
    if ch["frame_in_note"] == 0:
        cell = sfx["notes"][ch["note_pos"]]
        note, inst, vol, fx = cell
        ch["current_note"] = cell
        if note != sfx_data.NOTE_EMPTY and vol > 0:
            # Notendauer in ms berechnen (speed * frames * (1000/60))
            dur_ms = int(speed * (1000 / 60))
            base_freq = sfx_data.note_freq(note)
            # Effekte can frequency/volume later modifizieren,
            # darum gameen wir bei FX einen kuerzeren "Tick" and retriggern
            if fx in (sfx_data.FX_VIBRATO, sfx_data.FX_DROP,
                      sfx_data.FX_SLIDE, sfx_data.FX_ARP_FAST,
                      sfx_data.FX_ARP_SLOW):
                # Fuer modulated effects: short ticks per frame
                pass  # output below in _apply_effect
            else:
                # Einfache Note: einmal angameen
                fade_vol = vol
                if fx == sfx_data.FX_FADE_IN:
                    fade_vol = max(1, vol // 2)
                _play_note_on_channel(channel_idx, base_freq, inst, fade_vol, dur_ms, patch=sfx, note_num=note)

    # Effekte tickweise apply (bei modulierten FX)
    _apply_effect(channel_idx)

    # advance frame
    ch["frame_in_note"] += 1
    if ch["frame_in_note"] >= speed:
        # Next Notencell
        ch["prev_note_value"] = ch["current_note"][0] if ch["current_note"] else sfx_data.NOTE_EMPTY
        ch["frame_in_note"] = 0
        ch["note_pos"] += 1

        # Loop-Behandlung
        loop_end = sfx["loop_end"]
        loop_start = sfx["loop_start"]
        if loop_end > loop_start and ch["note_pos"] >= loop_end:
            # Im Music-Modus loopen wir das SFX, else beenden
            if ch["is_music"]:
                ch["note_pos"] = loop_start
            else:
                state.audio_channels[channel_idx] = None
                return True

        if ch["note_pos"] >= sfx_data.NOTES_PER_SFX:
            state.audio_channels[channel_idx] = None
            return True

    return False

def _apply_effect(channel_idx):
    """Wendet Effekte tickweise an, indem kurze Note-Ticks abgefeuert werden."""
    ch = state.audio_channels[channel_idx]
    if ch is None or ch["current_note"] is None:
        return
    note, inst, vol, fx = ch["current_note"]
    if fx == sfx_data.FX_NONE or note == sfx_data.NOTE_EMPTY or vol == 0:
        return

    sfx = state.sfx_patches[ch["sfx_id"]]
    speed = sfx["speed"]
    progress = ch["frame_in_note"] / max(1, speed)   # 0..1 in der Note
    base_freq = sfx_data.note_freq(note)

    # Wir gameen pro Frame einen kurzen Tick (~16ms) with modulierter frequency/Vol.
    # Das ist not perfekt smooth, aber reicht for 16-Bit-Effekte.
    tick_ms = 30
    cur_freq = base_freq
    cur_vol = vol

    if fx == sfx_data.FX_SLIDE and ch["prev_note_value"] != sfx_data.NOTE_EMPTY:
        prev_freq = sfx_data.note_freq(ch["prev_note_value"])
        cur_freq = prev_freq + (base_freq - prev_freq) * progress
    elif fx == sfx_data.FX_VIBRATO:
        cur_freq = base_freq * (1 + 0.04 * math.sin(progress * 8 * math.pi))
    elif fx == sfx_data.FX_DROP:
        cur_freq = base_freq * (1 - 0.5 * progress)
    elif fx == sfx_data.FX_FADE_IN:
        cur_vol = max(1, int(vol * progress))
    elif fx == sfx_data.FX_FADE_OUT:
        cur_vol = max(0, int(vol * (1 - progress)))
    elif fx == sfx_data.FX_ARP_FAST:
        # Akkord: Grundton, Quart, Quint im 3-Frame-Switch
        offset = [0, 5, 7][ch["frame_in_note"] % 3]
        cur_freq = sfx_data.note_freq(note + offset)
    elif fx == sfx_data.FX_ARP_SLOW:
        offset = [0, 5, 7][(ch["frame_in_note"] // 4) % 3]
        cur_freq = sfx_data.note_freq(note + offset)

    # Bei modulierten Effekten triggern wir nur alle 2 Frames neu (else stottert es)
    if fx in (sfx_data.FX_SLIDE, sfx_data.FX_VIBRATO, sfx_data.FX_DROP,
              sfx_data.FX_ARP_FAST, sfx_data.FX_ARP_SLOW):
        if ch["frame_in_note"] % 2 == 0:
            _play_note_on_channel(channel_idx, cur_freq, inst, cur_vol, tick_ms, patch=sfx, note_num=note)
    elif fx in (sfx_data.FX_FADE_IN, sfx_data.FX_FADE_OUT):
        if ch["frame_in_note"] % 4 == 0:
            _play_note_on_channel(channel_idx, cur_freq, inst, cur_vol, tick_ms * 2, patch=sfx, note_num=note)

# ----------------------------------------------------------------------
# PCM-RENDERING / WAV-EXPORT (mixer-free)
# ----------------------------------------------------------------------

def _cell_frame_count(speed):
    """PCM samples per note cell at 44100 Hz (tracker timing: `speed`
    60-FPS frames -> duration_ms, same truncation as note playback)."""
    dur_ms = int(speed * (1000 / 60))
    return max(1, int(44100 * (dur_ms / 1000.0)))

def _render_sample_cell(note, inst, n_bytes):
    """Renders one sample-instrument cell: the slot PCM resampled to the
    cell's note, windowed to the cell length (truncate / zero-pad)."""
    from . import samples
    samples.init_state()
    sd = state.samples[sfx_data.instrument_to_sample_slot(inst)]
    if not sd["_pcm"]:
        return b"\x00" * n_bytes
    semitones = note - sd["base_note"]
    ratio = 2.0 ** (semitones / 12.0)
    raw = samples._resample_to_bytes(sd["_pcm"], ratio)
    take = min(n_bytes, len(raw))
    return raw[:take] + b"\x00" * (n_bytes - take)

def render_sfx_pcm(patch, frames=None):
    """Renders an SFX patch to raw mono s16le PCM (44100 Hz) and returns
    it as bytes - no mixer involvement anywhere.

    Each note cell lasts `speed` 60-FPS frames and is rendered with the
    same synthesis (amplitude 8000, rounding) as audio._build_sound:
    synth cells through the shared render core, sample-instrument cells
    by resampling the loaded slot PCM. Empty cells and vol=0 cells render
    as silence. Effects (FX_*) are not rendered - they are live retrigger
    artifacts of the sequencer - and loop_start/loop_end are ignored
    (the 32 cells always render linearly). Cell volume is not baked in
    (like Sound.set_volume, it is a playback-time concern).

    frames: number of PCM sample frames to return (1 frame = 1 mono s16
    sample = 2 bytes). None = the full 32-cell patch; anything else is
    truncated or zero-padded to exactly `frames` frames.
    """
    speed = patch.get("speed", 8)
    if speed < 1:
        speed = 1
    n_bytes = _cell_frame_count(speed) * 2
    out = bytearray()
    for cell in patch.get("notes", []):
        note, inst, vol, _fx = cell
        if note == sfx_data.NOTE_EMPTY or vol <= 0:
            out += b"\x00" * n_bytes
        elif sfx_data.is_sample_instrument(inst):
            out += _render_sample_cell(note, inst, n_bytes)
        else:
            out += _render_pcm(
                sfx_data.note_freq(note), int(speed * (1000 / 60)),
                _instrument_to_wave(inst),
                pulse_width=patch.get("pulse_width", 0.5),
                attack_ms=patch.get("attack_ms", 0),
                decay_ms=patch.get("decay_ms", 0),
                sustain=patch.get("sustain", 1.0),
                release_ms=patch.get("release_ms", 0))
    if frames is not None:
        want = max(0, int(frames)) * 2
        if len(out) < want:
            out += b"\x00" * (want - len(out))
        else:
            del out[want:]
    return bytes(out)

def sfx_write_wav(patch, path, frames=None):
    """Writes an SFX patch to a WAV file (44100 Hz, mono, 16-bit) on top
    of render_sfx_pcm() and the stdlib wave module. No mixer involvement.
    `frames` behaves exactly as in render_sfx_pcm()."""
    data = render_sfx_pcm(patch, frames=frames)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(44100)
        w.writeframes(data)

# ----------------------------------------------------------------------
# OEFFENTLICHE API
# ----------------------------------------------------------------------

def sfx(sfx_id, channel=-1):
    """Plays einen SFX-Patch ab. channel -1 = default (channel 4)."""
    if not state.sound_enabled:
        return
    if not (0 <= sfx_id < sfx_data.NUM_SFX):
        return
    # Standard: channel 4 for SFX, damit Music auf 0..3 ungestoert weiterlaeuft
    ch = channel if channel >= 0 else 4
    if not (0 <= ch < 8):
        return
    _start_sfx_on_channel(ch, sfx_id, is_music=False)


_SFX_HEADER_RANGES = {           # field -> (min, max); ints
    "speed":       (1, 32),
    "loop_start":  (0, 31),
    "loop_end":    (0, 32),
    "attack_ms":   (0, 200),
    "decay_ms":    (0, 500),
    "release_ms":  (0, 500),
}
_SFX_HEADER_FLOATS = {           # field -> (min, max); numbers
    "sustain":     (0.0, 1.0),
    "pulse_width": (0.0, 1.0),
}


def set_sfx_patch(patch_id, patch):
    """Replaces SFX patch `patch_id` (0..63) with `patch` (B3 authoring API).

    `patch` is a dict in make_empty_sfx() shape: required 'notes' = 32
    cells of (note, inst, vol, fx); the speed/ADSR/pulse_width/loop
    fields are optional and default to make_empty_sfx() values. All
    values are type- and range-checked (same schema mcp.sfx_set
    enforces) and the stored patch is fully normalized, so
    tracker.tick() can never KeyError on an installed patch.
    Raises ValueError on bad id or shape. Sandboxed-cart safe.
    """
    if not (0 <= patch_id < sfx_data.NUM_SFX):
        raise ValueError(f"patch_id must be 0..{sfx_data.NUM_SFX - 1}")
    if not isinstance(patch, dict):
        raise ValueError("patch must be a dict with a 'notes' list")
    if not isinstance(patch.get("notes"), (list, tuple)):
        raise ValueError("patch must be a dict with a 'notes' list")
    out = sfx_data.make_empty_sfx()
    for key in patch:
        if key not in out:
            raise ValueError(f"unknown patch field {key!r}")
    for key, (lo, hi) in _SFX_HEADER_RANGES.items():
        if key in patch:
            v = patch[key]
            if isinstance(v, bool) or not isinstance(v, int):
                raise ValueError(f"{key} must be an int {lo}..{hi}, got {v!r}")
            if not lo <= v <= hi:
                raise ValueError(f"{key} must be {lo}..{hi}, got {v}")
            out[key] = v
    for key, (lo, hi) in _SFX_HEADER_FLOATS.items():
        if key in patch:
            v = patch[key]
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                raise ValueError(f"{key} must be a number {lo}..{hi}, got {v!r}")
            if not lo <= v <= hi:
                raise ValueError(f"{key} must be {lo}..{hi}, got {v}")
            out[key] = float(v)
    notes = list(patch["notes"])
    if len(notes) != sfx_data.NOTES_PER_SFX:
        raise ValueError(f"patch needs {sfx_data.NOTES_PER_SFX} note cells")
    for cell in notes:
        if not isinstance(cell, (list, tuple)) or len(cell) != 4:
            raise ValueError("each note cell must be (note, inst, vol, fx)")
        note, inst, vol, fx = cell
        if any(isinstance(v, bool) or not isinstance(v, int) for v in cell):
            raise ValueError("note cell values must be ints")
        if not (0 <= note <= 63 or note == sfx_data.NOTE_EMPTY):
            raise ValueError(f"note must be 0..63 or NOTE_EMPTY, got {note}")
        if not (0 <= inst <= sfx_data.INST_SAMPLE_LAST):
            raise ValueError(
                f"inst must be 0..{sfx_data.INST_SAMPLE_LAST}, got {inst}")
        if not (0 <= vol <= 7):
            raise ValueError(f"vol must be 0..7, got {vol}")
        if not (0 <= fx <= 7):
            raise ValueError(f"fx must be 0..7, got {fx}")
    out["notes"] = [tuple(cell) for cell in notes]
    state.sfx_patches[patch_id] = out


def set_music_pattern(pattern_id, pattern):
    """Replaces music pattern `pattern_id` (0..63): a dict with
    'channels' = 4 SFX patch ids (0..63 or sfx_data.SFX_EMPTY) and
    optional 'loop'/'stop' bools (default False; B3 authoring API).
    The stored pattern is fully normalized, so tracker.tick() can
    never KeyError on an installed pattern. Raises ValueError on
    bad shape."""
    if not (0 <= pattern_id < sfx_data.NUM_PATTERNS):
        raise ValueError(f"pattern_id must be 0..{sfx_data.NUM_PATTERNS - 1}")
    if not isinstance(pattern, dict) or not isinstance(pattern.get("channels"), (list, tuple)):
        raise ValueError("pattern must be a dict with a 'channels' list")
    for key in pattern:
        if key not in ("channels", "loop", "stop"):
            raise ValueError(f"unknown pattern field {key!r}")
    channels = list(pattern["channels"])
    if len(channels) != sfx_data.CHANNELS_PER_PAT:
        raise ValueError(f"pattern needs {sfx_data.CHANNELS_PER_PAT} channels")
    for cid in channels:
        if isinstance(cid, bool) or not isinstance(cid, int) or not (0 <= cid < sfx_data.NUM_SFX or cid == sfx_data.SFX_EMPTY):
            raise ValueError(f"channel must be an SFX patch id 0..{sfx_data.NUM_SFX - 1} or SFX_EMPTY")
    out = sfx_data.make_empty_pattern()
    out["channels"] = channels
    for flag in ("loop", "stop"):
        if flag in pattern:
            if not isinstance(pattern[flag], bool):
                raise ValueError(f"{flag} must be a bool, got {pattern[flag]!r}")
            out[flag] = pattern[flag]
    state.music_patterns[pattern_id] = out


def set_music_track(track_id, track):
    """Replaces music track `track_id` (0..7): a list of pattern ids
    (B3 authoring API). Raises ValueError on bad shape."""
    if not (0 <= track_id < sfx_data.NUM_TRACKS):
        raise ValueError(f"track_id must be 0..{sfx_data.NUM_TRACKS - 1}")
    if not isinstance(track, (list, tuple)):
        raise ValueError("track must be a list of pattern ids")
    pids = list(track)
    for pid in pids:
        if not isinstance(pid, int) or not (0 <= pid < sfx_data.NUM_PATTERNS):
            raise ValueError(f"pattern ids must be 0..{sfx_data.NUM_PATTERNS - 1}")
    state.music_tracks[track_id] = pids

def _set_music_channel_volume(vol):
    """Sets the mixer volume on the 4 music channels (0..3)."""
    for i in range(sfx_data.CHANNELS_PER_PAT):
        pygame.mixer.Channel(i).set_volume(vol)

def _start_music_fade(fade_ms):
    """Ramps the music channels' mixer volume linearly down to 0 over
    fade_ms milliseconds, driven from tick(); playback stops at 0."""
    state.music_fade = {"elapsed": 0, "fade_ms": float(fade_ms)}
    _set_music_channel_volume(1.0)

def _cancel_music_fade():
    """Cancels a running fade-out and restores channel volumes."""
    if getattr(state, "music_fade", None):
        state.music_fade = None
        _set_music_channel_volume(1.0)

def music(track_id, fade_ms=0):
    """Starts a music track in the background. -1 stops music.

    fade_ms : optional fade-out length in milliseconds. 0 or None =
              immediate start/stop (unchanged behavior). When set, the
              music channels' mixer volume ramps linearly down to 0 over
              that many milliseconds (driven from tick()) and playback
              stops at the end of the fade. music(-1, fade_ms=...) fades
              the running music out instead of stopping at once.
              Negative or non-numeric values raise ValueError.
    """
    if fade_ms is not None and fade_ms != 0:
        if isinstance(fade_ms, bool) or not isinstance(fade_ms, (int, float)) \
                or fade_ms <= 0:
            raise ValueError(
                f"fade_ms must be a number of milliseconds > 0 "
                f"(or 0/None), got {fade_ms!r}")
    if not state.sound_enabled:
        return
    if fade_ms:
        if track_id < 0:
            # Fade the running music out instead of stopping at once.
            if state.music_playing is not None \
                    and getattr(state, "music_fade", None) is None:
                _start_music_fade(fade_ms)
            return
        if not (0 <= track_id < sfx_data.NUM_TRACKS):
            return
        track = state.music_tracks[track_id]
        if not track:
            return
        _cancel_music_fade()
        state.music_playing = {
            "track_id":      track_id,
            "pattern_seq":   0,
        }
        _start_pattern(track[0])
        _start_music_fade(fade_ms)
        return
    _cancel_music_fade()
    if track_id < 0:
        state.music_playing = None
        for i in range(4):     # nur Music-channels emptyn
            state.audio_channels[i] = None
        return
    if not (0 <= track_id < sfx_data.NUM_TRACKS):
        return
    track = state.music_tracks[track_id]
    if not track:
        return
    state.music_playing = {
        "track_id":      track_id,
        "pattern_seq":   0,         # Position in der Pattern-Liste des Tracks
    }
    _start_pattern(track[0])

def _start_pattern(pattern_id):
    """Belegt die 4 Music-channels with dem gegebenen Pattern."""
    if not (0 <= pattern_id < sfx_data.NUM_PATTERNS):
        return
    pat = state.music_patterns[pattern_id]
    for ch_idx in range(sfx_data.CHANNELS_PER_PAT):
        sfx_id = pat["channels"][ch_idx]
        if sfx_id != sfx_data.SFX_EMPTY:
            _start_sfx_on_channel(ch_idx, sfx_id, is_music=True)
        else:
            state.audio_channels[ch_idx] = None

def tick():
    """Called once per frame in the main loop."""
    if not state.sound_enabled:
        return

    # Alle 8 channels voranbringen (0..3 Music, 4..7 SFX/Editor)
    for i in range(8):
        _advance_channel(i)

    # Music fade-out: linear ramp on the music channels, one step per frame
    fade = getattr(state, "music_fade", None)
    if fade:
        fade["elapsed"] += 1
        vol = 1.0 - (fade["elapsed"] * (1000.0 / 60.0)) / fade["fade_ms"]
        if vol <= 0.0:
            # Fade done: stop playback and restore channel volumes.
            state.music_fade = None
            state.music_playing = None
            for i in range(sfx_data.CHANNELS_PER_PAT):
                pygame.mixer.Channel(i).stop()
                state.audio_channels[i] = None
            _set_music_channel_volume(1.0)
        else:
            _set_music_channel_volume(vol)

    # Music-Pattern-Switch: nur die ersten 4 channels zaehlen for Music
    if state.music_playing:
        all_done = all(state.audio_channels[i] is None for i in range(4))
        if all_done:
            mp = state.music_playing
            track = state.music_tracks[mp["track_id"]]
            cur_pat_idx = mp["pattern_seq"]
            cur_pat = state.music_patterns[track[cur_pat_idx]] if cur_pat_idx < len(track) else None

            if cur_pat and cur_pat["stop"]:
                state.music_playing = None
                return
            if cur_pat and cur_pat["loop"]:
                _start_pattern(track[cur_pat_idx])
                return

            # Nexts Pattern in der Sequenz
            mp["pattern_seq"] += 1
            if mp["pattern_seq"] >= len(track):
                mp["pattern_seq"] = 0   # Track loopt
            _start_pattern(track[mp["pattern_seq"]])
