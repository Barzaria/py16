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
import json
import os
import random
import subprocess
import sys
import wave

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
# M1 - headless CLI (landed; formerly xfail[M1-headless-cli])
# ----------------------------------------------------------------------
def test_m1_headless_cli(tmp_path):
    """`py16 run <cart> --headless --frames N --screenshot out.png` exits 0
    and writes a PNG, no window."""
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
# M2 - determinism (landed: was xfail[M2-determinism])
# ----------------------------------------------------------------------
def test_m2_determinism(tmp_path, engine):
    """xfail[M2-determinism]: same cart + same py16.seed() -> identical
    per-frame hash sequences across two runs."""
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
# M3 - sandbox (landed: was xfail[M3-sandbox])
# ----------------------------------------------------------------------
def test_m3_sandbox(tmp_path, engine):
    """xfail[M3-sandbox]: carts with `import os`/os.system/open(...)
    are rejected at load/exec time."""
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
# M4 - snapshots (landed: was xfail[M4-snapshot])
# ----------------------------------------------------------------------
def test_m4_snapshot(tmp_path, engine):
    """xfail[M4-snapshot]: py16.snapshot()/restore() exist; a snapshot
    at frame N restored into a fresh boot reproduces the
    continuous-run hash sequence."""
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
# M5 - MCP server surface (landed: was xfail[M5-mcp])
# ----------------------------------------------------------------------
MCP_METHODS = ("boot", "step", "screenshot", "state_get", "state_set",
               "input_inject", "reset", "snapshot", "restore")


def test_m5_mcp(tmp_path):
    """xfail[M5-mcp]: `py16 mcp` / py16.mcp exposes boot, step,
    screenshot, state_get, state_set, input_inject, snapshot, restore
    over JSON-RPC. (Landed in M5: the module-level Luna surface also
    carries `reset()`, and the `py16 mcp` CLI dispatch exists.)"""
    mod = importlib.import_module("py16.mcp")
    missing = [n for n in MCP_METHODS
               if not callable(getattr(mod, n, None))]
    assert not missing, f"py16.mcp is missing methods: {missing}"
    # the CLI dispatch exists too: `py16 mcp --help` exits 0
    env = dict(os.environ, SDL_VIDEODRIVER="dummy", SDL_AUDIODRIVER="dummy",
               HOME=str(tmp_path), USERPROFILE=str(tmp_path),
               PYGAME_HIDE_SUPPORT_PROMPT="1")
    proc = subprocess.run(
        [sys.executable, "-m", "py16", "mcp", "--help"],
        capture_output=True, text=True, timeout=60,
        cwd=str(tmp_path), env=env)
    assert proc.returncode == 0, (
        "`py16 mcp --help` did not exit 0: "
        + (proc.stdout + proc.stderr)[-500:])


# ----------------------------------------------------------------------
# M6 - sprite priority (landed: was xfail[M6-priority])
# ----------------------------------------------------------------------
def test_m6_priority(engine):
    """xfail[M6-priority]: fset(sprite, 7, True) draws that sprite
    UNDER layer 2 but OVER layer 0 regardless of call order."""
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
# M6 - custom RGB palette entry (landed: was xfail[M6-pal-rgb])
# ----------------------------------------------------------------------
def test_m6_pal_rgb(engine):
    """xfail[M6-pal-rgb]: pal_rgb(i, r, g, b) makes palette entry i
    render as exactly (r, g, b)."""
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
# M6 - diffable sprite sheet (landed: was xfail[M6-diffable-sheet])
# ----------------------------------------------------------------------
def test_m6_diffable_sheet(tmp_path, engine):
    """xfail[M6-diffable-sheet]: save_cart emits a diffable sheet.png
    (or RLE file) next to the .p16 base64 blob."""
    from py16 import cart as cart_mod

    engine.reset()
    out = tmp_path / "cart.p16"
    cart_mod.save_cart(str(out))
    artifacts = [p for p in tmp_path.iterdir()
                 if p.suffix.lower() in (".png", ".rle")]
    assert artifacts, (
        "save_cart emitted no diffable sheet artifact next to the cart")


# ----------------------------------------------------------------------
# M5+ agent tool surface (cart_save / sfx_set / music_set /
# sfx_render_preview / sample_set) against a live `py16 mcp` subprocess.
# Each tool: happy path + at least one validation-error path (errors come
# back as JSON-RPC errors, never a crash).
# ----------------------------------------------------------------------
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class McpSession:
    """Live `python -m py16 mcp` subprocess: newline-delimited JSON-RPC
    2.0 over stdio (same transport as tests/agent_contract.py)."""

    def __init__(self, tmp_path):
        env = dict(os.environ,
                   SDL_VIDEODRIVER="dummy", SDL_AUDIODRIVER="dummy",
                   PYGAME_HIDE_SUPPORT_PROMPT="1",
                   HOME=str(tmp_path), USERPROFILE=str(tmp_path))
        self._errlog = open(tmp_path / "mcp_stderr.log", "w")
        self.proc = subprocess.Popen(
            [sys.executable, "-m", "py16", "mcp"],
            cwd=REPO_ROOT, env=env,
            stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=self._errlog, text=True, bufsize=1)
        self._next_id = 0

    def request(self, method, params=None):
        self._next_id += 1
        rid = self._next_id
        msg = {"jsonrpc": "2.0", "id": rid, "method": method}
        if params is not None:
            msg["params"] = params
        self.proc.stdin.write(json.dumps(msg) + "\n")
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        assert line, "mcp server closed stdout (crashed?)"
        resp = json.loads(line)
        assert resp.get("id") == rid, f"id mismatch: {rid} vs {resp.get('id')}"
        return resp

    def result(self, method, params=None):
        resp = self.request(method, params)
        assert "error" not in resp, f"{method} failed: {resp.get('error')}"
        return resp["result"]

    def error(self, method, params=None):
        resp = self.request(method, params)
        assert "error" in resp, f"{method} unexpectedly succeeded: {resp}"
        return resp["error"]

    def close(self):
        try:
            self.proc.stdin.close()
        except OSError:
            pass
        try:
            self.proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait(timeout=10)
        self._errlog.close()


@pytest.fixture()
def mcp_session(tmp_path):
    s = McpSession(tmp_path)
    yield s
    s.close()


def _write_tiny_wav(path):
    """A valid 44100 Hz mono 16-bit WAV (1000 silent frames)."""
    import struct
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(44100)
        w.writeframes(struct.pack("<1000h", *([0] * 1000)))
    return path


def test_agent_tool_cart_save(tmp_path, mcp_session, engine):
    """cart_save: refuses with no cart loaded, writes the .p16 +
    sheet.png sidecar, defaults to the engine's F5 destination beside
    the cart source, and the .p16 loads back via cart.load_cart()."""
    err = mcp_session.error("cart_save", {"path": str(tmp_path / "x.p16")})
    assert err["code"] == -32000 and "no cart loaded" in err["message"]

    cart = _write_cart(tmp_path, "mini_cart.py", RND_CART)
    assert mcp_session.result("boot", {"cart_path": str(cart)}).get("ok")

    out = tmp_path / "saved.p16"
    res = mcp_session.result("cart_save", {"path": str(out)})
    assert res["ok"] is True
    assert os.path.samefile(res["path"], out)
    assert out.exists() and (tmp_path / "saved.sheet.png").exists()

    # default destination: beside the cart source (F5 logic)
    res = mcp_session.result("cart_save", {})
    assert res["ok"] is True
    assert os.path.samefile(res["path"], tmp_path / "mini_cart.p16")
    assert (tmp_path / "mini_cart.p16").exists()
    assert (tmp_path / "mini_cart.sheet.png").exists()

    # validation error: non-string path
    err = mcp_session.error("cart_save", {"path": 42})
    assert err["code"] == -32602
    # app error: unwritable destination
    err = mcp_session.error("cart_save",
                            {"path": str(tmp_path / "no_dir" / "x.p16")})
    assert err["code"] == -32000 and "cannot write" in err["message"]

    # the saved cart round-trips through the engine's own loader
    from py16 import cart as cart_mod
    engine.reset()
    assert cart_mod.load_cart(str(out)) is True


def test_agent_tool_sfx_set(tmp_path, mcp_session):
    """sfx_set: a full patch dict stores verbatim; a notes_text spec
    expands to exactly 32 note cells; bad input is a JSON-RPC error."""
    from py16 import sfx_data

    # happy path: full patch dict (built with the engine's own helper)
    patch = sfx_data.sfx_from_notes("c3 e3 g3 c4", inst=1, vol=6, speed=4,
                                    attack_ms=5)
    res = mcp_session.result("sfx_set", {"patch_id": 2, "patch": patch})
    assert res == {"ok": True}
    head = mcp_session.result("state_get", {"path": "sfx_patches.2"})["value"]
    assert head["speed"] == 4 and head["attack_ms"] == 5
    assert head["notes"][0] == [36, 1, 6, 0]
    assert head["notes"][3] == [48, 1, 6, 0]
    assert head["notes"][4] == [255, 0, 0, 0]

    # happy path: notes_text expands to 32 cells (padded with empty)
    res = mcp_session.result("sfx_set", {"patch_id": 3, "patch": {
        "notes_text": "c3 e3 g3 - c4", "inst": 2, "vol": 5, "speed": 3}})
    assert res == {"ok": True}
    cells = mcp_session.result("state_get",
                               {"path": "sfx_patches.3.notes"})["value"]
    assert len(cells) == 32
    assert cells[0] == [36, 2, 5, 0]
    assert cells[1] == [40, 2, 5, 0]
    assert cells[2] == [43, 2, 5, 0]
    assert cells[3] == [255, 0, 0, 0]
    assert cells[4] == [48, 2, 5, 0]
    assert all(c == [255, 0, 0, 0] for c in cells[5:])

    # validation errors (server keeps serving afterwards)
    err = mcp_session.error("sfx_set", {"patch_id": 64, "patch": patch})
    assert err["code"] == -32602
    err = mcp_session.error("sfx_set", {"patch_id": 0, "patch": {
        "notes_text": "c3", "inst": 99}})
    assert err["code"] == -32602
    err = mcp_session.error("sfx_set", {"patch_id": 0, "patch": {}})
    assert err["code"] == -32602 and "notes_text" in err["message"]
    assert mcp_session.result("ping", {}) == {}


def test_agent_tool_music_set(tmp_path, mcp_session):
    """music_set: patterns (0..63) and tracks (0..7) store exactly;
    wrong kind/shape is a JSON-RPC error."""
    res = mcp_session.result("music_set", {"kind": "pattern", "id": 5,
                                           "data": {"channels": [1, 255, 3, 255],
                                                    "loop": True,
                                                    "stop": False}})
    assert res == {"ok": True}
    pat = mcp_session.result("state_get", {"path": "music_patterns.5"})["value"]
    assert pat == {"channels": [1, 255, 3, 255], "loop": True, "stop": False}

    res = mcp_session.result("music_set", {"kind": "track", "id": 2,
                                           "data": [0, 1, 5]})
    assert res == {"ok": True}
    track = mcp_session.result("state_get", {"path": "music_tracks.2"})["value"]
    assert track == [0, 1, 5]

    err = mcp_session.error("music_set", {"kind": "song", "id": 0, "data": []})
    assert err["code"] == -32602 and "kind" in err["message"]
    err = mcp_session.error("music_set", {"kind": "pattern", "id": 64,
                                          "data": {"channels": [0, 0, 0, 0]}})
    assert err["code"] == -32602
    err = mcp_session.error("music_set", {"kind": "track", "id": 8, "data": []})
    assert err["code"] == -32602
    err = mcp_session.error("music_set", {"kind": "track", "id": 0,
                                          "data": [99]})
    assert err["code"] == -32602
    err = mcp_session.error("music_set", {
        "kind": "pattern", "id": 0,
        "data": {"channels": [0, 0, 0, 300]}})
    assert err["code"] == -32602
    assert mcp_session.result("ping", {}) == {}


def test_agent_tool_sfx_render_preview(tmp_path, mcp_session):
    """sfx_render_preview writes a real WAV (re-read with the stdlib
    wave module: 44100 Hz, mono, 16-bit, nonzero frames); invalid
    patch_id / unwritable path are JSON-RPC errors."""
    mcp_session.result("sfx_set", {"patch_id": 1, "patch": {
        "notes_text": "c3 e3 g3", "speed": 3}})
    out = tmp_path / "preview.wav"
    res = mcp_session.result("sfx_render_preview",
                             {"patch_id": 1, "path": str(out)})
    assert res["ok"] is True and os.path.samefile(res["path"], out)
    with wave.open(str(out), "rb") as w:
        assert w.getnchannels() == 1
        assert w.getsampwidth() == 2
        assert w.getframerate() == 44100
        assert w.getnframes() > 0

    err = mcp_session.error("sfx_render_preview",
                            {"patch_id": -1, "path": str(tmp_path / "x.wav")})
    assert err["code"] == -32602
    err = mcp_session.error("sfx_render_preview", {
        "patch_id": 0, "path": str(tmp_path / "no_dir" / "x.wav")})
    assert err["code"] == -32000 and "cannot write" in err["message"]
    assert mcp_session.result("ping", {}) == {}


def test_agent_tool_sample_set(tmp_path, mcp_session):
    """sample_set loads a .wav into a slot and returns a small
    confirmation object; bad slot / missing file are JSON-RPC errors."""
    wav = _write_tiny_wav(tmp_path / "boom.wav")
    res = mcp_session.result("sample_set", {"slot": 0, "path": str(wav)})
    assert res["ok"] is True and res["slot"] == 0
    assert res["format"] == "wav" and res["name"] == "BOOM"
    assert isinstance(res["base_note"], int)

    err = mcp_session.error("sample_set", {"slot": 16, "path": str(wav)})
    assert err["code"] == -32602
    err = mcp_session.error("sample_set",
                            {"slot": 1, "path": str(tmp_path / "nope.wav")})
    assert err["code"] == -32000 and "not found" in err["message"]
    assert mcp_session.result("ping", {}) == {}
