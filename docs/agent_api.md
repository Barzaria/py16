# py16 Agent API — the Luna contract, over stdio

**Audience: LLM agents and the humans who wire them up.** This is the
contract for driving the py-16 fantasy console programmatically: boot a
cart, step frames, read/write live state, inject input, screenshot,
snapshot, restore — headless, deterministic, no GUI. It is the project's
differentiator (M5): a Luna-style agent surface with an MCP protocol
layer so real MCP clients connect over stdio out of the box.

- Server: `python -m py16 mcp` (JSON-RPC 2.0 over stdio)
- Scripted acceptance client: `py16/tests/agent_contract.py` (a complete
  worked session; run `.venv/bin/python py16/tests/agent_contract.py`)
- Related contracts: `docs/cart_api.md` (what cart code may call),
  `py16.snapstate` (the snapshot data contract)

---

## 1. Transport

Newline-delimited **JSON-RPC 2.0** over stdio: **one request object per
line in, one response object per line out.**

- `stdout` is the protocol channel and carries **only** response JSON
  objects (one per line). While the server runs, engine/cart prints are
  diverted to `stderr` — never parse anything but JSON from stdout.
- `stderr` carries server logs (`py16 mcp server ready ...`).
- Notifications (no `"id"` member) are dispatched but **never answered**
  (JSON-RPC 2.0). Send `"notifications/initialized"` after
  `initialize` like any MCP client.
- Malformed input **never crashes the server**: bad JSON -> `-32700`,
  non-object/missing method -> `-32600`, unknown method -> `-32601`,
  bad params -> `-32602`, unexpected failure -> `-32603`. Application
  errors (cart not found, no cart loaded, ...) use `-32000`. The loop
  keeps serving after every error.
- Batches are not supported (send one object per line).
- No auth: this is a local tool. The server forces SDL dummy drivers —
  it never opens a window and never polls real gamepads
  (`state.controller_poll_enabled = False`), so runs are reproducible.

Request/response shape:

```json
--> {"jsonrpc": "2.0", "id": 1, "method": "step", "params": {"n": 60}}
<-- {"jsonrpc": "2.0", "id": 1, "result": {"ok": true, "frames": 60,
     "frame_count": 60, "running": true}}
```

`params` may be an object (named, as everywhere in this doc) or an array
(positional). Every method also exists as an **MCP tool** (below), so
clients that only speak MCP `tools/call` get the same surface.

---

## 2. Method table (the Luna surface)

All results are JSON objects with `"ok": true` on success. Errors are
JSON-RPC `error` objects `{code, message}`.

| method | params | returns | errors |
|---|---|---|---|
| `boot` | `cart_path`: str (`.py` / `.p16` / `.pdf`) | `{ok, cart, cart_type: "py"\|"engine", frame_count}` | `-32000` cart not found / load failed / never called `py16.run()` / `init()` raised; `-32602` bad path |
| `step` | `n`: int = 1 (0..100000) | `{ok, frames, frame_count, running}` | `-32000` no cart loaded; `-32602` bad `n` |
| `screenshot` | `path`: str? (also save PNG there) | `{ok, width: 256, height: 224, frame_count, png_base64}` | `-32000` no screen; `-32000` path not writable |
| `state_get` | `path`: str (dotted, see §4) | `{ok, path, value}` (JSON-safe) | `-32602` unknown path / non-JSON value (surface, callable, module) |
| `state_set` | `path`: str, `value`: any JSON | `{ok, path, value}` (normalized) | `-32602` unknown/denied path, protected target, bad type |
| `input_inject` | `buttons`: str \| [str], `frames`: int = 1 (1..100000) | `{ok, buttons, frames}` | `-32000` no cart loaded; `-32602` unknown button / bad frames |
| `reset` | — | `{ok, frame_count: 0}` | — |
| `snapshot` | — | `{ok, snapshot}` (M4 data contract, JSON-safe) | — |
| `restore` | `snap`: object (from `snapshot()`) | `{ok, frame_count}` | `-32602` snap not an object / no `snapshot_version`; `-32000` version too new / code rebind rejected |
| `cart_save` | `path`: str? (default = F5 logic: beside cart source, else `~/.py16/carts/untitled.p16`) | `{ok, path}` (`.p16` + `.sheet.png` sidecar) | `-32000` no cart loaded / not writable; `-32602` bad path |
| `sprite_set` | `sprite_id`: int (0..1023), `grid`: [str] \| str, `colors`: {str: int}? | `{ok, sprite_id}` | `-32602` bad id / ragged grid / unknown char / out of sheet |
| `sprite_fill` | `sprite_id`: int (0..1023), `color_index`: int (0..255) = 0 | `{ok, sprite_id}` | `-32602` bad id / color |
| `sheet_import_png` | `path`: str, `quantize`: bool = true | `{ok, width, height}` | `-32000` file missing; `-32602` bad path / non-bool `quantize` / `quantize=false` refused (verbatim = sidecar domain) |
| `sheet_export_png` | `path`: str | `{ok, path}` (256x256 RGB PNG, sidecar-identical) | `-32000` not writable; `-32602` bad path |
| `anim_set` | `name`: str, `frames`: [int], `fps`: number = 8, `loop`: `"loop"`\|`"once"`\|`"pingpong"` = `"loop"` | `{ok, name}` | `-32602` bad name / frames / loop / fps |
| `sfx_set` | `patch_id`: int (0..63), `patch`: object (full dict or `{notes_text, ...}`) | `{ok}` | `-32602` bad id / schema / ambiguous `notes`+`notes_text` |
| `music_set` | `kind`: `"pattern"`\|`"track"`, `id`: int, `data`: object \| [int] | `{ok}` | `-32602` bad kind / id / shape |
| `sfx_render_preview` | `patch_id`: int (0..63), `path`: str | `{ok, path}` (WAV, 44100/mono/16) | `-32000` not writable; `-32602` bad id / path |
| `sample_set` | `slot`: int (0..15), `path`: str | `{ok, slot, path, name, format, base_note}` | `-32000` file missing; `-32602` bad slot / too large / unsupported format |
| `art_generate` | `prompt`: str, `style`: `"sprite"`\|`"hero"`\|`"icon"` = `"sprite"`, `frames`: int = 1 (1..32), `seed`: int = 0 (≥ 0), `out_dir`: str?, `backend`: `"auto"`\|`"fake"`\|`"subprocess"` = `"auto"` | `{ok, model, size, frames: [path], sheet: path, p16img: path\|null}` | `-32602` bad prompt/style/frames/seed/out_dir/backend; `-32000` SD backend unavailable (names `PY16_SD_VENV`/`PY16_SD_DRIVER`) / generation failed / not writable |

MCP protocol methods: `initialize`, `tools/list`, `tools/call`
(dispatches to the twenty tools above), `notifications/*` (accepted,
never answered), `ping`.

### Method semantics

**`boot(cart_path)`** — resets the engine (see `reset`), loads and
starts a cart, calls its `init()`. Fresh session each call.
- **`.py` carts** run via `runpy` with `py16.run()` intercepted to
  capture `init/update/draw` (the same mechanics as
  `scripts/snapshot_determinism_proof.py`) instead of entering the GUI
  loop. The cart's live Python namespace is what `cart.*` reads.
- **`.p16` / `.pdf` engine carts** load through `cart_runtime` (the
  cartridge path, sandboxed by the M3 strict machine); `init()` runs
  during load. `cart.*` reads the sandbox namespace.
- Returns the initial `frame_count` (0 for a fresh boot).

**`step(n=1)`** — advances up to `n` frames through the real engine
loop (`py16.step()`: input sampling, `update()`+`draw()`, tracker tick,
frame counter). `frame_count` is the engine's cumulative counter and is
preserved exactly (it never resets except via `reset`/`boot`).
`frames` is how many frames actually advanced. `running: false` means a
frame signalled quit (QuitRequested / window close) and stepping stopped
early. `n` is capped at 100000 per call.

**`screenshot(path?)`** — encodes `state.screen` (256x224, the logic
screen) as PNG and returns it base64 (`png_base64` decodes to
`\x89PNG\r\n\x1a\n...`). With `path`, the PNG is also written to disk.

**`state_get(path)` / `state_set(path, value)`** — dotted-path access to
live state; see §4 for the path language and the write policy.

**`input_inject(buttons, frames=1)`** — holds the named buttons for the
next `frames` `step()` calls, then releases them. Names: `up down left
right z x a s w d q e space enter shift` (aliases `start` = `enter`,
`select` = `space`). Overlapping injections stack (union while
active). Edge detection works naturally: `btnp()` sees the press on the
first held frame and the release after expiry.

**`reset()`** — fresh minimal engine state (`frame_count` 0, empty
screen, empty maps/sprites, fresh tracker), cart unloaded, pending
injections and pins cleared.

**`snapshot()` / `restore(snap)`** — exact wrappers over the M4 machine
state (`py16.snapshot()` / `py16.restore()`): palette, sprites, maps,
camera, input, tracker, samples, particles, RNG stream, `frame_count`,
screen pixels — all JSON-safe, `json.loads(json.dumps(snap)) == snap`.
`restore` does **not** call `init()` (the snapshot is authoritative).
Caveats that matter to agents:
- **Cart-local Python globals are outside the snapshot** (documented
  `py16.snapstate` exclusion). A host-driven `.py` cart keeps its live
  namespace and functions across `restore` (the engine re-binds them for
  you) — so a restore continues the machine *exactly* only while the
  namespace still holds the snapshotted point in the program. Snapshot
  and restore close together (save-state semantics), or use engine
  carts whose code re-executes from the snapshot. The exact-continuity
  proof in `tests/agent_contract.py` shows the working choreography.
- `restore` clears pending `input_inject()` calls and `keys.*` pins
  (input state itself comes back from the snapshot).

### Asset tools (art-pipeline)

Purpose-built verbs for asset creation — the sanctioned alternative to
unblocking `state_set` denied roots (`sprite_sheet`, `screen`,
`cart_code` stay denied). All work headless.

**`cart_save(path?)`** — persists the booted cart exactly like the F5
key: the `.p16` JSON **and** its diffable `<name>.sheet.png` sidecar.
Default destination mirrors the engine (`_derive_cart_save_path`):
beside the cart's source file, else `~/.py16/carts/`.

**`sprite_set(sprite_id, grid, colors=None)`** — paints one cel from a
character-grid literal (the engine's `py16.sprite()`): `grid` is an
array of equal-length strings (or one whitespace/newline-split string),
one char per pixel. Default color map: hex digits `0-9a-f` → palette
0-15, `.` keeps the existing pixel; `colors` overrides the map
entirely. Grids larger than 8x8 spill across adjacent sheet slots (up
to 64x64). Validates before writing — a rejected literal leaves the
sheet untouched.

**`sprite_fill(sprite_id, color_index=0)`** — fills sprite_id's 8x8
cel with one palette color (clear/clobber helper).

**`sheet_import_png(path, quantize=True)`** — quantizes a PNG onto the
effective palette (factory 256 colors + `pal_rgb` deltas) into the
sprite sheet — the same code path as `py16.load_spritesheet()`.
`quantize=False` is refused: verbatim (unquantized) import is the
domain of the `sheet.png` sidecar, which `cart_save`/`sheet_export_png`
round-trip exactly.

**`sheet_export_png(path)`** — writes the current 256x256 sprite sheet
as RGB PNG. Byte-identical to the `save_cart` sidecar — re-importable
via `sheet_import_png` and editable in any pixel editor.

**`anim_set(name, frames, fps=8, loop="loop")`** — installs a named
animation (`frames` = sprite ids 0-1023; `loop` ∈ `loop/once/pingpong`).
Read back via `state_get("anims")`; drawn by cart code via `py16.anim()`.

**`sfx_set(patch_id, patch)`** — installs an SFX patch. Either a full
dict in `make_empty_sfx()` shape (32 note cells of `[note 0..63|255,
inst 0..23, vol 0..7, fx 0..7]`, `speed` 1-32, ADSR/pulse/loop fields,
missing fields defaulted) or a compact form with `notes_text` (e.g.
`"c3 e3 g3 - c4"`, expanded via `py16.sfx_from_notes()`) plus optional
`inst`/`vol`/`speed`/envelope keys. Ambiguous input (both `notes` and
`notes_text`) is rejected. Mirrors the F3 editor's cache behavior
(cache keys are synthesis parameters; replaced patches rebuild on
demand).

**`music_set(kind, id, data)`** — `kind: "pattern"` installs a music
pattern (`id` 0-63, `data` = `{channels: [4× (0..63|255)], loop: bool,
stop: bool}`); `kind: "track"` installs a track (`id` 0-7, `data` =
list of pattern ids). The F4 editor's data, no editor needed.

**`sfx_render_preview(patch_id, path)`** — renders a patch to a
standard WAV file (44100 Hz, mono, 16-bit) without touching the mixer.
Agents stay "deaf" in-session by contract; the WAV artifact on disk is
the verification surface (re-read it, hash it, diff renders).

**`sample_set(slot, path)`** — loads an `.ogg`/`.wav` file (≤256 KB)
into sample slot 0-15 (instruments 8-23 in patches). Returns slot
metadata only — never the embedded audio payload.

**`art_generate(prompt, style="sprite", frames=1, seed=0, out_dir=None,
backend="auto")`** — local stable-diffusion art at the sheet seam. Runs
the art pipeline (`py16.artgen`): raw generation via the diffusion
subprocess (`scripts/art_sd_driver.py` inside the `PY16_SD_VENV` venv),
then the deterministic post-process in fixed order — background removal
→ grid snap → palette quantization — so output lands palette-exact on
the py16 table (background removal floods border-connected pixels
within RGB distance 32 of the corner color — sprite pixels matching
the background can be eaten at the seam; the CLI's `--keep-bg` skips
the stage). Styles: `sprite` (16×16 props, `pixel-sprite-diffusion`,
MIT), `hero` (64×64 characters, SDXL + pixel-art-xl LoRA), `icon`
(32×32 `.p16img` icons). `frames` > 1 generates a reproducible batch
(frame *i* uses `seed+i`); the returned `frames` paths are the
post-processed candidates (bg-removed, grid-snapped, quantized — not
raw backend output) and `sheet` is the 256×256 sheet PNG ready for
`sheet_import_png` (cels laid row-major from slot 0). `backend: "fake"`
returns deterministic placeholder art (CI/smoke; no GPU). `backend:
"subprocess"` forces the real diffusion backend. `backend: "auto"`
(prefers a configured SD server — `PY16_SD_SERVER` — then the
subprocess driver) fails loudly with the missing-venv message when no
diffusion backend is present — never a silent fallback: agents must
know when they got no real art. Artifacts land in `~/.py16/art/` (or `out_dir`)
in a deterministic per-request subdirectory (`art_<16-hex>`; re-runs
overwrite): `frame_%02d.png` candidates, `sheet.png` (cels row-major
from slot 0 — feed to `sheet_import_png`), and `icon.p16img` for
style `icon`. Models/licenses: `docs/art_sd_models.md`.

---

## 3. MCP layer (real clients)

`initialize` -> the server answers with **its** supported protocol
version (currently `2024-11-05` — spec-conformant negotiation), `capabilities:
{"tools": {}}` and `serverInfo: {"name": "py16", "version": ...}`.

`tools/list` -> the twenty methods as tools, each with an `inputSchema`
(names and shapes identical to §2 — `boot` takes `cart_path`, `step`
takes `n`, `restore` takes `snap`, ...).

`tools/call` with `{"name": "...", "arguments": {...}}` -> dispatches to
the same functions. Result content is the JSON result object as text;
application failures come back as `{"content": [{"type": "text",
"text": <message>}], "isError": true}` (unknown tool names are a
`-32602` protocol error).

Both surfaces are live simultaneously: an agent may mix direct method
calls and MCP tool calls freely.

---

## 4. State paths (`state_get` / `state_set`)

The path language is dotted (`a.b.c`), segments resolve as dict keys,
list indices or attributes. No segment may start with `_`.

### Common reads

| path | meaning |
|---|---|
| `frame_count` | cumulative frames since boot (the `t()` clock) |
| `camera.x`, `camera.y`, `camera.clip` | camera position / clip rect |
| `cam_x`, `cam_y`, `clip_rect` | the raw engine attributes (same things) |
| `keys` | friendly held-buttons view `{up: false, ..., key_<code>: true}` |
| `keys.up`, `keys.z`, ... | one button, true/false |
| `mouse.x`, `mouse.y`, `mouse.btn` | mouse in logic coordinates |
| `blend_mode`, `blend_alpha` | blend state (`"normal"|"add"|"sub"|"alpha"`) |
| `map_data`, `map_data.<y>.<x>` | tile map layer 0 (128x128) |
| `map_layers.<l>.<y>.<x>` | tile map layers 1..3 |
| `sprite_flags.<id>` | sprite flag byte |
| `pal_remap`, `transparent` | palette remap / transparency set |
| `screen.width`, `screen.height` | 256, 224 (the pixels: `screenshot()`) |
| `cart.<name>` | **the loaded cart's live Python globals** — e.g. pong exposes `cart.score`, `cart.bx`, `cart.by`, `cart.left`, `cart.right`, `cart.vx`, `cart.vy` |
| `cart` | lists the cart's JSON-safe globals (introspection) |
| `snapshot_version`, `rng`, ... | any `py16.state` attribute that exists |

`value` is always JSON-safe: lists/tuples become arrays, dicts get
string keys, sets become sorted string lists, non-finite floats
normalize to `0.0`. Live surfaces, callables and modules are **not**
readable (`-32602` naming the type) — pixels come from `screenshot()`.

### Write policy (`state_set`): documented open surface with rails

`state_set` is an **open surface**, not a whitelist — justified: the
client is the machine's operator (a local tool, no auth by design; the
M3 sandbox is a trust boundary against *cart code*, not against the
operator), and a whitelist would silently block legitimate knobs
(`blend_alpha`, `pal_remap`, `transparent`, `cam_x`, `cart.*` gameplay
variables, ...) while needing to track engine growth. The rails below
keep honest clients from corrupting the session or the protocol:

1. JSON-safe values only (enforced; the transport guarantees it for
   RPC clients).
2. No private/dunder segments (`_*`).
3. Callables, modules and pygame surfaces are never overwritten —
   cart functions and engine API cannot be clobbered with data.
4. Engine-internal roots are refused: `screen`, `sprite_sheet`,
   `clock`, font/sfx caches, `frame_hook`, `max_frames`,
   `controller_poll_enabled`, the `cart_*` identity fields,
   `cart_update_fn`/`cart_draw_fn`/`cart_init_fn`, `cart_stack`,
   `next_cart_action`, controller bindings, per-frame-regenerated
   gamepad sets, editor/BIOS/recording plumbing.
5. Root-level `py16.state` attributes must already exist (no inventing
   engine internals); dict keys and `cart.*` globals may be created
   freely (`state_set("cart.score", [5, 0])` works). Lists never grow
   (in-range indices only).
6. `keys.<button>` takes `true`/`false` as a **pin** that survives
   `step()` and overrides `input_inject` for that button; `null`
   unpins. Whole-value writes to `keys`/`keys_prev` are refused — use
   pins or `input_inject`.

Types beyond JSON-safety are the operator's responsibility (the engine
will happily render a `pal_remap` of the wrong shape as garbage).

---

## 5. Example session (transcript)

Real exchange against `examples/wiki/pong.py` (base64 elided). Lines
`-->` are written to the server's stdin, `<--` lines are stdout.

```json
--> {"jsonrpc": "2.0", "id": 1, "method": "initialize",
     "params": {"protocolVersion": "2025-03-26", "capabilities": {}}}
<-- {"jsonrpc": "2.0", "id": 1, "result": {"protocolVersion": "2024-11-05",
     "capabilities": {"tools": {}}, "serverInfo": {"name": "py16", "version": "1.2.1"}}}

--> {"jsonrpc": "2.0", "method": "notifications/initialized"}
<-- (nothing - notifications are never answered)

--> {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}}
<-- {"jsonrpc": "2.0", "id": 2, "result": {"tools": [
     {"name": "boot", "inputSchema": {"type": "object",
      "properties": {"cart_path": {"type": "string"}}, "required": ["cart_path"]}},
     ... 8 more: step, screenshot, state_get, state_set, input_inject,
     reset, snapshot, restore ...]}}

--> {"jsonrpc": "2.0", "id": 3, "method": "boot",
     "params": {"cart_path": "examples/wiki/pong.py"}}
<-- {"jsonrpc": "2.0", "id": 3, "result": {"ok": true,
     "cart": ".../examples/wiki/pong.py", "cart_type": "py", "frame_count": 0}}

--> {"jsonrpc": "2.0", "id": 4, "method": "input_inject",
     "params": {"buttons": ["down"], "frames": 40}}
<-- {"jsonrpc": "2.0", "id": 4, "result": {"ok": true, "buttons": ["down"], "frames": 40}}

--> {"jsonrpc": "2.0", "id": 5, "method": "step", "params": {"n": 100}}
<-- {"jsonrpc": "2.0", "id": 5, "result": {"ok": true, "frames": 100,
     "frame_count": 100, "running": true}}

--> {"jsonrpc": "2.0", "id": 6, "method": "state_get", "params": {"path": "cart.right"}}
<-- {"jsonrpc": "2.0", "id": 6, "result": {"ok": true, "path": "cart.right", "value": 192}}

--> {"jsonrpc": "2.0", "id": 7, "method": "state_get", "params": {"path": "cart.score"}}
<-- {"jsonrpc": "2.0", "id": 7, "result": {"ok": true, "path": "cart.score", "value": [0, 0]}}

--> {"jsonrpc": "2.0", "id": 8, "method": "screenshot", "params": {}}
<-- {"jsonrpc": "2.0", "id": 8, "result": {"ok": true, "width": 256, "height": 224,
     "frame_count": 100, "png_base64": "iVBORw0KGgoAAAANSUhE..."}}

--> {"jsonrpc": "2.0", "id": 9, "method": "snapshot", "params": {}}
<-- {"jsonrpc": "2.0", "id": 9, "result": {"ok": true, "snapshot": {
     "snapshot_version": 1, "frame_count": 100, "rng": {...},
     "palette": {...}, "sprites": {...}, "map": {...}, "camera": {...},
     "input": {...}, "tracker": {...}, "samples": [...], "particles": {...},
     "cart": {...}, "screen_b64": "..."}}}

--> {"jsonrpc": "2.0", "id": 10, "method": "restore", "params": {"snap": { ...snapshot... }}}
<-- {"jsonrpc": "2.0", "id": 10, "result": {"ok": true, "frame_count": 100}}

--> {"jsonrpc": "2.0", "id": 11, "method": "nope"}
<-- {"jsonrpc": "2.0", "id": 11, "error": {"code": -32601, "message": "unknown method 'nope'"}}

--> {"jsonrpc": "2.0", "id": 12, "method": "reset", "params": {}}
<-- {"jsonrpc": "2.0", "id": 12, "result": {"ok": true, "frame_count": 0}}
```

The scripted version of exactly this session (plus the continuity
proofs and the error-handling probes) is
`py16/tests/agent_contract.py`; its PASS/FAIL transcript is the
executable acceptance record.

---

## 6. Mapping to Luna's API

Luna (`k0b3n4irb/luna`, MPL-2.0) is the reference point: a cycle-accurate
SNES emulator that is agent-native — headless CLI, serializable machine
state, MCP server. py16 brings the same contract to a GPL-3.0 fantasy
console:

| Luna | py16 | where |
|---|---|---|
| `luna run <rom> -n N --until-frame F --screenshot out.png` (headless, frame-bounded) | `py16 run <cart> --headless --frames N --screenshot out.png` (+ `--seed`, `--hash`/`--hashes`) | M1/M2 CLI |
| frame-exact stepping for automation | `py16.step()` / MCP `step(n)` — one frame per call, no window, no pacing | M2 + this API |
| deterministic replay | `py16.seed(n)`, controller polling off, snapshot-carried RNG | M2/M4 |
| `luna state --screenshot` — structured, serializable machine snapshots | `snapshot()`/`restore()` (JSON round-trip safe) + `screenshot()` (base64 PNG) + `state_get()` (structured state introspection) | M4 + this API |
| `luna mcp` — the agent drives the machine over JSON-RPC | `python -m py16 mcp` — this document | M5 |
| — (emulator boots ROMs) | `boot(cart_path)` runs real carts (`.py` scripts or sandboxed `.p16`/`.pdf` engine carts) | this API |
| — | `input_inject()` friendly buttons; `state_set()` live state writes; `cart.*` game-state introspection | this API |

What py16 adds over the emulator shape: the machine is a *fantasy
console whose carts are programs* — `state_get("cart.score")` reads the
game's own variables because the cart namespace is live and addressable,
and `state_set("cart.score", [5, 0])` pokes them (open-surface policy,
§4). An agent can play, debug, test and balance a game without any
harness code beyond this protocol.

---

## 7. Operational notes

- **Launch**: `python -m py16 mcp` from the py16 clone root (or any cwd
  with the package installed). Runs headless everywhere (SDL dummy).
- **Ordering**: `step`/`input_inject` need a booted cart; everything
  else works from a cold start (`snapshot`/`reset` auto-initialize a
  blank machine). `state_get`'s `cart.*` paths need a loaded cart.
- **Cart runtime errors** render an on-screen error panel (engine
  behavior) and keep the loop alive — `screenshot()` shows it; fix via
  `state_set`/re-`boot`.
- **Python executable** for the acceptance client: `sys.executable` by
  default, `$PY16_PYTHON` or `argv[1]` to override.
- The contract tests (`tests/test_contract_agent_api.py`) pin this
  surface; `test_m5_mcp` is the module-level regression.
