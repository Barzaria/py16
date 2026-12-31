#!/usr/bin/env python3
"""M5 acceptance client: scripted agent session against `py16 mcp`.

Spawns `python -m py16 mcp` as a subprocess and drives a FULL agent
session over newline-delimited JSON-RPC 2.0 on stdio - exactly what an
LLM agent would do (this doubles as the docs/agent_api.md transcript
generator):

  1.  MCP handshake: initialize + notifications/initialized + tools/list
      (20 tools), one tools/call round-trip
  2.  protocol hardening: malformed line -> -32700, unknown method ->
      -32601, server stays alive
  3.  boot pong (examples/wiki/pong.py)
  4.  input_inject() a paddle for 40 frames, step to 600 frames total
      with screenshots every 100 frames (base64 -> PNG magic)
  5.  state_get() proving the game state CHANGED: pong keeps its state
      in the cart's live Python namespace (module globals of the runpy
      cart), so the readable fields are `cart.bx`, `cart.right`,
      `cart.score`, ... via the `cart.*` state path (plus the engine's
      own `frame_count`). `cart.right` moves only because input_inject
      drove it.
  6.  snapshot() at frame 300; step 300 more; restore(snap) -> the
      screen is byte-identical to the frame-300 capture (hash check)
  7.  exact continuity sub-session (the M4 acceptance choreography over
      RPC, two boots): play 300 frames with CLOSED-LOOP defense (steer
      the paddle from state_get reads), snapshot, run 100 more frames
      (continuous) -> fresh boot #2 with the same deterministic control
      loop -> snapshot/restore at 300 IMMEDIATELY -> 100 frames: the
      replayed frame 350/400 are byte-identical to the continuous run
      (LIVE gameplay frames). Why "immediately": cart-local Python
      globals are outside the snapshot contract (py16.snapstate
      "EXCLUDED STATE"); the live namespace is kept alive, so a restore
      continues the machine exactly only while the namespace still
      holds the snapshotted point in the program (proof-script
      scenario 2).
  8.  authoring tools chained: sfx_set (from a notes_text string) ->
      sfx_render_preview (real WAV, re-read with stdlib wave) ->
      cart_save (.p16 + sheet.png sidecar)
  9.  art pipeline chain: sprite_set + sprite_fill + anim_set ->
      sheet_export_png (re-read: PNG magic + 256x256 IHDR dims)
  10. art_generate chain (fake backend, 2 sprite frames) -> frame +
      sheet PNGs re-read from disk (PNG magic + IHDR dims)
  11. state_set() poke, reset() -> frame_count 0

Prints one PASS/FAIL line per check and a summary. Exit code 0 = all
checks passed. Runs headless anywhere; the python executable is
sys.executable by default, overridable with $PY16_PYTHON or argv[1].

    .venv/bin/python py16/tests/agent_contract.py

This file is a runnable script (main-guarded) and deliberately NOT
pytest-collectable (name it as you see: agent_contract.py).
"""
import base64
import json
import os
import struct
import subprocess
import sys
import tempfile

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
CLONE_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PONG = os.path.join(CLONE_ROOT, "examples", "wiki", "pong.py")
EXPECTED_TOOLS = ("boot", "step", "screenshot", "state_get", "state_set",
                  "input_inject", "reset", "snapshot", "restore",
                  "cart_save", "sfx_set", "music_set", "sfx_render_preview",
                  "sample_set", "art_generate", "sprite_set", "sprite_fill",
                  "sheet_import_png", "sheet_export_png", "anim_set")


class RpcClient:
    """Minimal JSON-RPC 2.0 stdio client: one request per line."""

    def __init__(self, proc):
        self.proc = proc
        self._next_id = 0

    def send_raw(self, line):
        self.proc.stdin.write(line + "\n")
        self.proc.stdin.flush()

    def read_message(self):
        line = self.proc.stdout.readline()
        if line == "":
            raise RuntimeError("server closed stdout (crashed?)")
        return json.loads(line)            # protocol purity: must be JSON

    def request(self, method, params=None):
        self._next_id += 1
        rid = self._next_id
        msg = {"jsonrpc": "2.0", "id": rid, "method": method}
        if params is not None:
            msg["params"] = params
        self.send_raw(json.dumps(msg))
        resp = self.read_message()
        if resp.get("id") != rid:
            raise RuntimeError(f"id mismatch: sent {rid}, got {resp.get('id')}")
        return resp

    def notify(self, method, params=None):
        msg = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            msg["params"] = params
        self.send_raw(json.dumps(msg))


class CheckRunner:
    def __init__(self):
        self.results = []

    def check(self, name, ok, detail=""):
        self.results.append((name, bool(ok), detail))
        print(f"[{'PASS' if ok else 'FAIL'}] {name}"
              + (f": {detail}" if detail else ""), flush=True)
        return ok

    def summary(self):
        n_ok = sum(1 for _, ok, _ in self.results if ok)
        n_bad = len(self.results) - n_ok
        print(f"--- SUMMARY: {n_ok} passed, {n_bad} failed "
              f"({len(self.results)} checks) ---", flush=True)
        if n_bad:
            for name, ok, detail in self.results:
                if not ok:
                    print(f"    FAILED: {name}: {detail}", flush=True)
            print("RESULT: FAIL", flush=True)
            return 1
        print("RESULT: ALL CHECKS PASSED", flush=True)
        return 0


def _result(resp):
    """Return the result object of a response, or raise with the error."""
    if "error" in resp:
        raise RuntimeError(f"jsonrpc error {resp['error'].get('code')}: "
                           f"{resp['error'].get('message')}")
    return resp.get("result")


def _png_magic(b64):
    try:
        return base64.b64decode(b64)[:8] == PNG_MAGIC
    except Exception:
        return False


def run_session(c, r, snapdir):
    """The full agent session. c = RpcClient, r = CheckRunner."""
    # ---------------- MCP handshake ----------------
    resp = c.request("initialize", {"protocolVersion": "2025-03-26",
                                    "capabilities": {},
                                    "clientInfo": {"name": "agent-contract",
                                                   "version": "1"}})
    init = _result(resp)
    r.check("initialize",
            init.get("protocolVersion", "").startswith("2024-")
            and init.get("serverInfo", {}).get("name") == "py16",
            f"protocol {init.get('protocolVersion')}, server "
            f"{init.get('serverInfo')}")

    c.notify("notifications/initialized")   # no response expected

    tools = _result(c.request("tools/list", {})).get("tools", [])
    names = tuple(t.get("name") for t in tools)
    schemas_ok = all(isinstance(t.get("inputSchema"), dict) for t in tools)
    r.check("tools/list", names == EXPECTED_TOOLS and schemas_ok,
            f"{len(tools)} tools: {' '.join(names)}"
            + ("" if schemas_ok else " (inputSchema missing!)"))

    # ---------------- protocol hardening ----------------
    c.send_raw("{this is not json")
    resp = c.read_message()
    r.check("malformed input -> parse error",
            resp.get("error", {}).get("code") == -32700,
            f"error = {resp.get('error')}")
    resp = c.request("definitely/not/a/method", {})
    r.check("unknown method -> -32601",
            resp.get("error", {}).get("code") == -32601,
            f"error = {resp.get('error')}")
    _result(c.request("ping"))
    r.check("server alive after bad input", True)

    # ---------------- boot pong ----------------
    boot = _result(c.request("boot", {"cart_path": PONG}))
    r.check("boot pong", boot.get("ok") and boot.get("cart_type") == "py"
            and boot.get("frame_count") == 0,
            f"cart_type={boot.get('cart_type')} frame_count="
            f"{boot.get('frame_count')}")

    val = _result(c.request("state_get", {"path": "frame_count"}))["value"]
    r.check("state_get frame_count at boot", val == 0, f"value={val}")
    score0 = _result(c.request("state_get", {"path": "cart.score"}))["value"]
    right0 = _result(c.request("state_get", {"path": "cart.right"}))["value"]
    bx0 = _result(c.request("state_get", {"path": "cart.bx"}))["value"]
    r.check("state_get pong fields (cart.*)",
            score0 == [0, 0] and isinstance(right0, int)
            and isinstance(bx0, int),
            f"cart.score={score0} cart.right={right0} cart.bx={bx0}")

    # one tool call through the MCP layer (not the direct method surface)
    resp = c.request("tools/call", {"name": "state_get",
                                    "arguments": {"path": "frame_count"}})
    tc = _result(resp)
    tc_val = json.loads(tc["content"][0]["text"])["value"]
    r.check("tools/call dispatch", tc.get("isError") is False
            and tc_val == 0, f"state_get via tools/call -> frame_count={tc_val}")

    # ---------------- gameplay: inject + step to 600 ----------------
    inj = _result(c.request("input_inject",
                            {"buttons": ["down"], "frames": 40}))
    r.check("input_inject accepted", inj.get("ok") is True,
            f"buttons={inj.get('buttons')} frames={inj.get('frames')}")

    shot_hashes = {}          # frame -> sha256 of the PNG bytes

    def shot(frame):
        s = _result(c.request("screenshot", {}))
        ok = (_png_magic(s.get("png_base64", ""))
              and s.get("width") == 256 and s.get("height") == 224)
        import hashlib
        raw = base64.b64decode(s["png_base64"])
        shot_hashes[frame] = hashlib.sha256(raw).hexdigest()
        return r.check(f"screenshot @{frame}: PNG 256x224", ok,
                       f"sha256 {shot_hashes[frame][:16]}...")

    st = _result(c.request("step", {"n": 100}))
    r.check("step to 100", st.get("frame_count") == 100
            and st.get("running") is True,
            f"frames={st.get('frames')} frame_count={st.get('frame_count')}")
    shot(100)

    # save one screenshot through the optional `path` param too
    out_png = os.path.join(snapdir, "frame100.png")
    s = _result(c.request("screenshot", {"path": out_png}))
    r.check("screenshot path param saves PNG",
            os.path.exists(out_png)
            and open(out_png, "rb").read(8) == PNG_MAGIC
            and _png_magic(s["png_base64"]),
            out_png)

    st = _result(c.request("step", {"n": 100}))
    r.check("step to 200", st.get("frame_count") == 200,
            f"frame_count={st.get('frame_count')}")
    shot(200)

    # game state CHANGED because input_inject drove the right paddle:
    # pong reads py16.btn('down')/'up' for it and clamps at H-32 = 192.
    right1 = _result(c.request("state_get", {"path": "cart.right"}))["value"]
    bx1 = _result(c.request("state_get", {"path": "cart.bx"}))["value"]
    r.check("state_get game state CHANGED (input_inject drove cart.right)",
            right1 == 192 and right1 != right0,
            f"cart.right {right0} -> {right1} (held 'down' 40 frames)")
    r.check("state_get game state CHANGED (ball moved: cart.bx)",
            bx1 != bx0, f"cart.bx {bx0} -> {bx1}")

    st = _result(c.request("step", {"n": 100}))
    r.check("step to 300", st.get("frame_count") == 300,
            f"frame_count={st.get('frame_count')}")
    shot(300)

    snapwrap = _result(c.request("snapshot", {}))
    snap = snapwrap.get("snapshot", {})
    r.check("snapshot at 300", snap.get("frame_count") == 300
            and snap.get("snapshot_version") == 1,
            f"snapshot frame_count={snap.get('frame_count')} "
            f"version={snap.get('snapshot_version')}")
    r.check("snapshot JSON round-trips",
            json.loads(json.dumps(snap)) == snap)

    # step 300 more (frames 301..400 have NO injections: that window is
    # the continuity window compared below); inject after frame 400.
    st = _result(c.request("step", {"n": 100}))
    r.check("step to 400", st.get("frame_count") == 400,
            f"frame_count={st.get('frame_count')}")
    shot(400)                                   # continuity target
    _result(c.request("input_inject", {"buttons": ["w"], "frames": 40}))
    st = _result(c.request("step", {"n": 100}))
    r.check("step to 500", st.get("frame_count") == 500,
            f"frame_count={st.get('frame_count')}")
    shot(500)
    st = _result(c.request("step", {"n": 100}))
    r.check("step to 600", st.get("frame_count") == 600
            and st.get("running") is True,
            f"frame_count={st.get('frame_count')}")
    shot(600)

    score600 = _result(c.request("state_get", {"path": "cart.score"}))["value"]
    bx600 = _result(c.request("state_get", {"path": "cart.bx"}))["value"]
    r.check("state_get game state CHANGED (600 frames of pong)",
            score600 != score0 or bx600 != bx0,
            f"cart.score {score0} -> {score600}, cart.bx {bx0} -> {bx600}")

    # ---------------- restore: machine state exactly ----------------
    rr = _result(c.request("restore", {"snap": snap}))
    r.check("restore(snap@300): frame_count back to 300",
            rr.get("frame_count") == 300, f"frame_count={rr.get('frame_count')}")
    s = _result(c.request("screenshot", {}))
    import hashlib
    restore_hash = hashlib.sha256(
        base64.b64decode(s["png_base64"])).hexdigest()
    r.check("restore continuity: screen == frame-300 capture (hash)",
            restore_hash == shot_hashes.get(300),
            f"sha256 {restore_hash[:16]}... vs @{300} "
            f"{str(shot_hashes.get(300))[:16]}...")

    st = _result(c.request("step", {"n": 100}))
    r.check("step 100 after restore", st.get("frame_count") == 400
            and st.get("running") is True,
            f"frame_count={st.get('frame_count')} (t() continues from 300; "
            f"pong's ball/score are cart-local globals kept alive - the "
            f"documented M4 pass-through)")

    # ---------------- exact continuity sub-session ----------------
    # The M4 acceptance choreography over RPC: a continuous 300+100 run
    # vs snapshot@300 -> restore into a fresh boot -> 100 frames. The
    # sub-session plays CLOSED-LOOP defense (track cart.by with the
    # right paddle) so the 300..400 window is LIVE gameplay, not a
    # game-over freeze. Both boots run the same deterministic control
    # loop and the replay window has zero injections on both sides, so
    # the replayed frames must be byte-identical to the continuous run.
    import hashlib

    def continuity_boot(c, r, label):
        _result(c.request("reset", {}))
        _result(c.request("boot", {"cart_path": PONG}))
        # 300 frames of closed-loop defense: every 25 frames steer the
        # right paddle toward the ball (reads drive the injections, and
        # both boots read identical state -> identical schedules).
        for _ in range(12):
            by = _result(c.request("state_get",
                                   {"path": "cart.by"}))["value"]
            right = _result(c.request("state_get",
                                      {"path": "cart.right"}))["value"]
            if right < by - 14:
                _result(c.request("input_inject",
                                  {"buttons": ["down"], "frames": 20}))
            elif right > by - 10:
                _result(c.request("input_inject",
                                  {"buttons": ["up"], "frames": 20}))
            _result(c.request("step", {"n": 25}))
        snap = _result(c.request("snapshot", {}))["snapshot"]
        r.check(f"{label}: snapshot at 300",
                snap.get("frame_count") == 300,
                f"frame_count={snap.get('frame_count')}")
        return snap

    snap_b = continuity_boot(c, r, "continuity boot #1")
    _result(c.request("step", {"n": 50}))               # continuous 301..350
    s350c = _result(c.request("screenshot", {}))
    _result(c.request("step", {"n": 50}))               # continuous 351..400
    s_cont = _result(c.request("screenshot", {}))
    h350c = hashlib.sha256(
        base64.b64decode(s350c["png_base64"])).hexdigest()
    cont400 = hashlib.sha256(
        base64.b64decode(s_cont["png_base64"])).hexdigest()

    snap_c = continuity_boot(c, r, "continuity boot #2")
    rr = _result(c.request("restore", {"snap": snap_b}))  # IMMEDIATELY
    r.check("continuity boot #2: restore puts machine at frame 300",
            rr.get("frame_count") == 300,
            f"frame_count={rr.get('frame_count')}")
    _result(c.request("step", {"n": 50}))               # replay 301..350
    s350r = _result(c.request("screenshot", {}))
    st = _result(c.request("step", {"n": 50}))          # replay 351..400
    s_rep = _result(c.request("screenshot", {}))
    h350r = hashlib.sha256(
        base64.b64decode(s350r["png_base64"])).hexdigest()
    replay400 = hashlib.sha256(
        base64.b64decode(s_rep["png_base64"])).hexdigest()
    live = "live-frame window" if h350c != cont400 \
        else "static-frame window (game over)"
    r.check("exact continuity: restored replay @350 == continuous @350",
            h350r == h350c,
            f"sha256 {h350r[:16]}... vs continuous {h350c[:16]}...")
    r.check("exact continuity: restored replay @400 == continuous @400",
            st.get("frame_count") == 400 and replay400 == cont400,
            f"frame_count={st.get('frame_count')} "
            f"sha256 {replay400[:16]}... vs continuous {cont400[:16]}... "
            f"({live})")

    # ---------------- authoring chain: sfx_set -> preview -> save -----
    # The new authoring tools chained like an agent session: write an
    # SFX patch from a note string, render it to a WAV (verified with
    # the stdlib wave module) and save the booted cart (.p16 +
    # sheet.png sidecar).
    if CLONE_ROOT not in sys.path:
        sys.path.insert(0, CLONE_ROOT)
    from py16 import sfx_data

    text = "c3 e3 g3 - c4 e4 - -"
    sv = _result(c.request("sfx_set", {"patch_id": 0, "patch": {
        "notes_text": text, "inst": 0, "vol": 7, "speed": 3}}))
    r.check("sfx_set (notes_text)", sv == {"ok": True}, f"result={sv}")
    cells = _result(c.request("state_get",
                              {"path": "sfx_patches.0.notes"}))["value"]
    want = sfx_data.notes(text)
    r.check("sfx_set notes_text expands to 32 cells",
            len(cells) == 32 and [c[0] for c in cells] == want,
            f"{len(cells)} cells, notes {want[:8]}...")

    wav = os.path.join(snapdir, "sfx_preview.wav")
    pv = _result(c.request("sfx_render_preview",
                           {"patch_id": 0, "path": wav}))
    import wave as wavemod
    with wavemod.open(wav, "rb") as w:
        wav_ok = (w.getnchannels() == 1 and w.getsampwidth() == 2
                  and w.getframerate() == 44100 and w.getnframes() > 0)
    r.check("sfx_render_preview writes 44100/mono/16 WAV",
            pv.get("ok") is True and os.path.exists(wav) and wav_ok,
            f"path={pv.get('path')}")

    saved = os.path.join(snapdir, "agent_cart.p16")
    cs = _result(c.request("cart_save", {"path": saved}))
    r.check("cart_save writes .p16 + sheet.png sidecar",
            cs.get("ok") is True and os.path.exists(saved)
            and os.path.exists(os.path.join(snapdir,
                                            "agent_cart.sheet.png")),
            f"path={cs.get('path')}")

    # ---------------- art pipeline chain: sprite_set -> sprite_fill ->
    # anim_set -> sheet_export_png -------------------------------------
    # Purpose-built sheet/anim verbs chained like an agent art session:
    # paint a sprite literal, clobber a neighbour cel, install an
    # animation and export the sheet. The exported PNG is re-read from
    # disk (PNG magic + IHDR dims are header fields, stdlib-only).
    grid = ["88888888", "8......8", "8......8", "8......8",
            "8......8", "8......8", "8......8", "88888888"]
    ss = _result(c.request("sprite_set", {"sprite_id": 20, "grid": grid}))
    r.check("sprite_set paints a sprite literal",
            ss == {"ok": True, "sprite_id": 20}, f"result={ss}")
    sf = _result(c.request("sprite_fill", {"sprite_id": 21,
                                           "color_index": 9}))
    r.check("sprite_fill fills a cel solid",
            sf == {"ok": True, "sprite_id": 21}, f"result={sf}")
    an = _result(c.request("anim_set", {"name": "chain", "frames": [20, 21],
                                        "fps": 12, "loop": "pingpong"}))
    r.check("anim_set defines a named animation",
            an == {"ok": True, "name": "chain"}, f"result={an}")
    anims = _result(c.request("state_get", {"path": "anims"}))["value"]
    r.check("anim_set read back via state_get(anims)",
            anims.get("chain") == {"frames": [20, 21], "frame_ms": 83,
                                   "loop": "pingpong"},
            f"anims.chain={anims.get('chain')}")
    art_png = os.path.join(snapdir, "art_sheet.png")
    ep = _result(c.request("sheet_export_png", {"path": art_png}))
    sheet_ok, dims = False, "no file"
    if ep.get("ok") is True and os.path.exists(art_png):
        with open(art_png, "rb") as f:
            head = f.read(24)
        w, h = struct.unpack(">II", head[16:24])
        dims = f"{w}x{h} PNG at {ep.get('path')}"
        sheet_ok = head[:8] == PNG_MAGIC and (w, h) == (256, 256)
    r.check("sheet_export_png writes a 256x256 PNG", sheet_ok, dims)

    # ---------------- art_generate chain (fake backend) ---------------
    # The SD-art verb through its deterministic CI backend: 2 sprite
    # frames into a deterministic artifact dir; the written PNGs are
    # re-read from disk (PNG magic + IHDR dims are header fields,
    # stdlib-only).
    ag = _result(c.request("art_generate", {
        "prompt": "tiny crystal sword", "style": "sprite", "frames": 2,
        "seed": 7, "out_dir": os.path.join(snapdir, "art_out"),
        "backend": "fake"}))
    r.check("art_generate result keys (fake backend)",
            ag.get("ok") is True and ag.get("model") == "psd16"
            and ag.get("size") == 16 and len(ag.get("frames") or []) == 2
            and isinstance(ag.get("sheet"), str)
            and ag.get("p16img") is None,
            f"model={ag.get('model')} size={ag.get('size')} "
            f"frames={len(ag.get('frames') or [])} "
            f"sheet={os.path.basename(ag.get('sheet') or '')}")

    def _png_dims(path):
        if not path or not os.path.exists(path):
            return None
        with open(path, "rb") as f:
            head = f.read(24)
        if head[:8] != PNG_MAGIC:
            return None
        return struct.unpack(">II", head[16:24])

    art_dims = [(_png_dims(p), os.path.basename(p or "")) for p
                in list(ag.get("frames") or []) + [ag.get("sheet")]]
    r.check("art_generate frame + sheet PNGs re-read (magic + IHDR)",
            [d for d, _ in art_dims] == [(16, 16), (16, 16), (256, 256)],
            ", ".join(f"{n}={d}" for d, n in art_dims))

    # ---------------- state_set poke + reset ----------------
    sv = _result(c.request("state_set", {"path": "camera.x", "value": 7}))
    gv = _result(c.request("state_get", {"path": "camera.x"}))["value"]
    r.check("state_set/get round-trip (camera.x)", sv.get("value") == 7
            and gv == 7, f"state_set -> {sv.get('value')}, state_get -> {gv}")
    resp = c.request("state_set", {"path": "screen", "value": 1})
    r.check("state_set refuses engine internals (screen)",
            "error" in resp, f"error = {resp.get('error', {}).get('message')}")
    resp = c.request("input_inject", {"buttons": ["nope"], "frames": 1})
    r.check("input_inject rejects unknown button",
            resp.get("error", {}).get("code") == -32602,
            f"error = {resp.get('error')}")

    rr = _result(c.request("reset", {}))
    val = _result(c.request("state_get", {"path": "frame_count"}))["value"]
    r.check("reset: fresh engine, frame_count 0",
            rr.get("frame_count") == 0 and val == 0, f"value={val}")


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    python_exe = (os.environ.get("PY16_PYTHON")
                  or (argv[0] if argv else None)
                  or sys.executable)

    print("=== py16 M5 agent-contract client (Luna surface over "
          "JSON-RPC 2.0 stdio) ===", flush=True)
    print(f"python: {python_exe}", flush=True)
    print(f"server: {python_exe} -m py16 mcp  (cwd {CLONE_ROOT})",
          flush=True)

    with tempfile.TemporaryDirectory() as tmp:
        env = dict(os.environ,
                   SDL_VIDEODRIVER="dummy", SDL_AUDIODRIVER="dummy",
                   PYGAME_HIDE_SUPPORT_PROMPT="1",
                   HOME=tmp, USERPROFILE=tmp)
        errlog = os.path.join(tmp, "server_stderr.log")
        with open(errlog, "w") as errf:
            proc = subprocess.Popen(
                [python_exe, "-m", "py16", "mcp"],
                cwd=CLONE_ROOT, env=env,
                stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                stderr=errf, text=True, bufsize=1)
            r = CheckRunner()
            try:
                c = RpcClient(proc)
                run_session(c, r, tmp)
            except Exception as e:
                r.check("session completed without protocol error", False,
                        f"{type(e).__name__}: {e}")
            finally:
                try:
                    proc.stdin.close()
                except Exception:
                    pass
                try:
                    proc.wait(timeout=30)
                except Exception:
                    proc.kill()
                rc = proc.poll()
                r.check("server exited cleanly", rc == 0,
                        f"exit code {rc}")

        if rc not in (0, None):
            try:
                with open(errlog) as f:
                    tail = f.read()[-800:]
                print(f"--- server stderr tail ---\n{tail}\n---",
                      flush=True)
            except OSError:
                pass
        return r.summary()


if __name__ == "__main__":
    sys.exit(main())
