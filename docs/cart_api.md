# py16 Cart API — the legal surface of sandboxed cart code

This document is the authoritative reference for what cart code may do
inside the py16 strict machine (M3). It feeds the LLM cheat sheets: a
tool writing carts must stay inside this surface or the cart is rejected
at load time.

## Trust boundary

Two execution zones, deliberately different:

| Zone | What | How it runs | Sandbox |
|---|---|---|---|
| **Sandboxed** | Code **strings** from cartridges: `.p16`/`.pdf` cart code, code typed or pasted into the F6 code editor and run with F9 (including external files pulled into the editor buffer) | `cart_runtime._load_cart_file()` → `code_editor.execute_code()` | **yes** — strict machine |
| **Not sandboxed** | Standalone `.py` cart files | `py16 run cart.py`, `python cart.py`, `runpy` | no — a user-chosen program, like any script |

Rule of thumb: a cartridge is **untrusted content** (it may come from a
downloaded cart, a PDF, or an agent), so its code string gets the strict
machine. A `.py` file the user explicitly launches is a program the user
chose to run, exactly like any other Python script.

Known asymmetry on purpose: the same source text is sandboxed when it
lives in a cart code string or the editor buffer, and unrestricted when
run as a standalone `.py` program.

## How rejection works

Fail-closed and loud. Every code string is checked **statically** (AST
whitelist + name/attribute policy) *before any of its code runs*; the
exec namespace is restricted again at runtime. A rejected cart raises
`py16.sandbox.CartSecurityError` naming the offending construct and its
line, e.g.:

    <cart>:1: import statements are not allowed in cart code (found: 'import os')
    <cart>:1: name 'open' is not part of the cart API (no imports, file IO or OS access inside carts)
    <cart>:1: dunder attribute '__class__' is not allowed in cart code

The engine keeps its previous state; the F6/F9 editor shows
`CART SECURITY ERROR: ...` in the status bar and `cart_runtime` cart
switches abort with the error recorded for display. Nothing of the
rejected cart executes — not even `init()`.

This is a **first barrier** against accidental or malicious carts, **NOT
a hardened security boundary**. See "Residual risks" below.

## The cart language (AST whitelist)

Allowed: ordinary Python — module-level code, `def`/`class`, `lambda`,
assignments (incl. `:=` and annotations), `for`/`while`/`if`, `with`,
`try`/`except`/`finally`/`raise`, `match`, comprehensions and generator
expressions, `yield`, f-strings, slicing, starred expressions, all usual
operators (arithmetic, bitwise, comparison, boolean), `global`/
`nonlocal`, `pass`/`break`/`continue`, `assert`.

Forbidden constructs (each raises `CartSecurityError`):

| Construct | Reason |
|---|---|
| `import ...` / `from ... import ...` | the py16 API is pre-injected (see below); nothing else may be imported |
| `async def` / `async for` / `async with` / `await` | no async machinery in the cart machine |
| `except*` (`TryStar`) | not part of the cart language |
| `type X = Y` (`TypeAlias`) | not part of the cart language |
| any syntax node outside the whitelist | fail-closed against unknown/new syntax |

A cart defines `init()`, `update()` and `draw()`; the engine drives them
each frame. Do **not** call `py16.run()` from cart code (it is
engine-internal, see below).

## Name and attribute policy

* Legal names: names bound inside the cart itself (variables, functions,
  classes, parameters, loop/comprehension/`match` targets), the safe
  builtins below, and the injected py16 API names. Every other name is
  rejected **at load time** — including `open`, `eval`, `exec`,
  `compile`, `input`, `__import__`, `getattr`, `setattr`, `delattr`,
  `globals`, `locals`, `vars`, `dir`, `breakpoint`.
* Dunder policy: identifiers and attribute names starting with `__` are
  rejected. Sole exceptions: `__name__` and `__file__`, which the engine
  injects as cart metadata (`__name__` is `"__cart__"` inside a cart).
  This blocks `__class__`, `__bases__`, `__mro__`, `__subclasses__`,
  `__globals__`, `__builtins__`, `__import__`, `__init_subclass__`, …
  Dunder string **dict keys** are rejected too (they would smuggle
  dunder methods into `type(name, bases, dict)`).
* Interpreter-internal attributes are rejected even without dunder
  prefix: `gi_frame`, `gi_code`, `cr_frame`, `ag_frame`, `tb_frame`,
  `f_back`, `f_globals`, `f_builtins`, `f_locals`, `f_code`, …
  (a generator's `.gi_frame.f_globals['open']` would otherwise leak the
  real builtins).

## Safe builtins

`abs, all, any, bool, callable, chr, dict, divmod, enumerate, filter,
float, frozenset, hash, int, isinstance, iter, len, list, map, max, min,
next, ord, pow, print, range, reversed, round, set, sorted,
str, sum, tuple, type, zip`

Exception classes that may be raised/caught:

`Exception, ArithmeticError, AssertionError, AttributeError, IndexError,
KeyError, NameError, NotImplementedError, OSError, OverflowError,
RecursionError, RuntimeError, StopIteration, TimeoutError, TypeError,
ValueError, ZeroDivisionError`

(`True`/`False`/`None` are literals, not builtins.) Deliberately
absent: `open`, `eval`, `exec`, `compile`, `input`, `__import__`,
`getattr`/`setattr`/`delattr`, `globals`/`locals`, `vars`, `dir`,
`breakpoint`, `help`, `exit`, `quit`, `super`, `object`, `memoryview`.

## Injected namespace

Inside cart code, **no import is needed** — the engine pre-injects:

* `py16` — the API facade (all names below, via `py16.<name>`);
* every API name **bare** — `cls(0)` works as well as `py16.cls(0)`;
* `__name__` (`"__cart__"`) and `__file__` (the cart path).

## py16 API reference

All names below are available both bare and as `py16.<name>`, in every
execution zone. Full `py16.__all__` minus the engine-internal `run`/
`step` (see "Engine-internal").

### core — constants

| Name | Purpose |
|---|---|
| `WIDTH`, `HEIGHT` | logic screen size, 256×224 |
| `SCALE`, `FPS` | display scale, 60 FPS target |
| `SHEET_SIZE`, `SPRITES_PER_ROW`, `SPRITE_PIX` | sprite sheet geometry (256×256, 32×32 cels of 8×8) |
| `MAP_W`, `MAP_H` | map size, 128×128 tiles |
| `PALETTE` | the fixed 256-color table (index → (r, g, b)) |
| `NUM_LAYERS`, `MAX_PARTICLES`, `NUM_SAMPLES`, `MAX_PLAYERS` | capacity constants |
| `WAVE_SQUARE`, `WAVE_TRIANGLE`, `WAVE_SAW`, `WAVE_NOISE` | waveform selectors for `tone` |
| `QuitRequested` | exception: raise it in cart code to quit cleanly |

### graphics (`py16.graphics`)

| Function | Purpose |
|---|---|
| `cls(color_index=0)` | clear the screen |
| `pset(x, y, color_index)` / `pget(x, y)` | pixel write / read (palette index) |
| `rect(x, y, w, h, c)` / `rectfill(...)` | outline / filled rectangle |
| `line(x0, y0, x1, y1, c)` | line |
| `circ(x, y, r, c)` / `circfill(...)` | outline / filled circle |
| `text(string, x, y, c=7, upper=True)` | 5px bitmap font |
| `camera(x=0, y=0)` | scroll offset for all drawing |
| `clip(x=None, y=None, w=None, h=None)` | clip rectangle (None = full screen) |
| `pal(c0=None, c1=None)` | palette entry remap (`pal()` resets; `pal(c0)` resets one entry to identity) |
| `palt(color_index=None, transparent=True)` | per-color transparency for sprites |
| `pal_rgb(index, r, g, b)` | **A3+ (M6):** set palette entry `index` to render as exactly `(r, g, b)` (clamped 0..255) |
| `blend_mode(mode="normal", alpha=128)` | `"normal"` / additive-style blend control |

**`pal_rgb` semantics.** The 256-color palette is the engine's color
model: every draw call resolves its color index through it. `pal_rgb`
changes one entry of that table additively — `pal()`/`palt()` keep their
exact meaning (remap / transparency). The new color applies to every
subsequent draw that uses the index (primitives, `sset` writes, sheet
quantization on load/save); pixels already painted into the sprite
sheet keep their stored RGB (the sheet stores colors, not indices — set
your palette before painting sprites). `pal_rgb` entries survive
`snapshot()`/`restore()` (captured as `palette.base`) and are persisted
in saved carts (see "Cart save / load" below). Duplicates are legal:
if two entries share one RGB, `sget`/`pget` resolve to the **lowest
index** (ties), so `sget` of a duplicated color returns the earlier
entry.

### sprites (`py16.sprites`)

| Function | Purpose |
|---|---|
| `sset(x, y, color_index)` / `sget(x, y)` | sprite-sheet pixel write / read |
| `spr(sprite_id, x, y, w=1, h=1, flip_x=False, flip_y=False)` | draw sprite cel(s) |
| `sprite(sid, grid, colors=None)` | **A1:** paint sprite `sid`'s cel from a character-grid literal |
| `load_spritesheet(filename)` | **A3:** import a PNG: quantize its pixels onto the effective palette into the sheet |

`sget` resolves a sheet pixel's color against the **live palette**
(fixed table + `pal_rgb` entries) by nearest RGB; exact matches always
win and **duplicate RGBs resolve to the lowest index**. `sset` stores
the palette RGB at write time.

**Sprite literal (`sprite`, A1).** `sprite(sid, grid)` paints a cel
from characters, one char = one sheet pixel at the slot origin
(`(sid % 32) * 8, (sid // 32) * 8`); grids up to 64×64 spill
right/down across adjacent slots. `grid` is equal-length row strings
(list/tuple), or one string split on whitespace/newlines. `colors`
maps char → palette index and **replaces** the default map (hex digits
`0-9`/`a-f`, case-insensitive → 0..15); `.` always keeps the sheet's
existing pixel. Returns `sid`, so `spr(py16.sprite(12, (...)))` works
inline. Errors raise `ValueError` (ragged rows, chars not in the map,
grid extending beyond the 256×256 sheet).

**PNG import (`load_spritesheet`, A3).** Quantizes any image onto the
**effective palette** (factory table + live `pal_rgb` deltas — set your
palette first) and writes it into the sheet at the origin: sub-256
images land at `(0, 0)`, larger ones are clipped to 256×256. A missing
file warns and leaves the sheet untouched. Runs headless (no display
needed). Nearest-color matching is the same rule as `save_cart`'s
index quantization.

### Sprite priority (M6 A2) — flag bit 7

`fset(sprite_id, 7, True)` puts a sprite into the **priority band**:
it draws **OVER map layers 0–1** and **UNDER map layers 2–3**,
regardless of the order of the draw calls. The frame composites in
three bands:

| Band | Contents |
|---|---|
| back | map layers 0 and 1 (`draw_map(..., layer=0/1)`) |
| middle | priority sprites (flag bit 7) |
| front | map layers 2 and 3 (`draw_map(..., layer=2/3)`) |

Precise rules:

- **Call order independence:** a priority sprite drawn *after*
  `draw_map(layer=2/3)` still lands under it (pixels covered by the
  foreground are excluded from the sprite's blit), and one drawn
  *before* `draw_map(layer=0/1)` still lands over it (background tiles
  skip pixels the priority sprite painted). Same final pixels in every
  call order.
- **Layers 1 and 3:** layer 1 behaves exactly like layer 0 (priority
  sprites over it); layer 3 behaves exactly like layer 2 (priority
  sprites under it).
- **Multiple priority sprites:** they share the middle band; among
  themselves, later `spr()` calls paint over earlier ones (call order
  is the z-order inside the band). They never erase each other's
  pixels.
- **Map tiles ignore the priority bit:** tiles drawn by `draw_map`
  always render at their layer's band, even if the tile's sprite has
  bit 7 set. The bit only affects direct `spr()` calls.
- **Immediate-mode draws stay immediate:** `spr()` *without* bit 7 and
  all primitives (`pset`, `rectfill`, `text`, ...) paint over whatever
  is on screen at call time — unchanged from pre-M6 behavior. They do
  not participate in the bands.
- **Frame scope:** the band claims are per-frame render state. They
  reset on `cls()`, at the start of every engine frame (`py16.step()`/
  `run()`), and on engine reset/`restore()`. A background tile never
  overpaints a pixel a priority sprite painted *this frame*, even if a
  later immediate-mode draw overpainted it (the claim persists for the
  frame).
- Sprites without bit 7 are completely unaffected — old carts render
  byte-identically.
- Blend modes apply to priority sprites per pixel with the same
  formulas (`add`/`sub`/`alpha`).

### anims (`py16.anims`)

| Function | Purpose |
|---|---|
| `anim_set(name, frames, fps=8, loop="loop", frame_ms=None)` | define/replace an animation |
| `anim_frame(name, tick)` | resolve one frame → sprite id |
| `anim(name, tick, x, y)` | draw the resolved frame at `(x, y)` (a `spr` wrapper) |
| `anim_get(name)` / `anim_del(name)` | inspect (a copy) / remove (missing names are ignored) |

An animation entry is `{"frames": [sprite id, ...], "frame_ms": int,
"loop": "loop"|"once"|"pingpong"}`. `frames` is a non-empty list of
sprite ids 0..1023; `fps>0` gives `frame_ms = round(1000/fps)`, and a
direct `frame_ms=` wins when both are passed. `anim_frame` resolves
the caller's frame counter `tick`: `"loop"` → `frames[tick % n]`,
`"once"` → `frames[min(max(tick, 0), n-1)]`, `"pingpong"` → triangle
wave `0,1,...,n-1,n-2,...,1` repeating. Unknown names raise
`KeyError`; validation errors raise `ValueError`. Entries are plain
data: carts persist them under the additive `"anims"` JSON key and
snapshots capture them (see `py16.snapstate`); a missing key means no
animations.

### maps and flags (`py16.maps`)

| Function | Purpose |
|---|---|
| `mset(cel_x, cel_y, sprite_id, layer=0)` / `mget(cel_x, cel_y, layer=0)` | map tile write / read (3 layers) |
| `mclear(layer=0)` | clear one map layer |
| `draw_map(cel_x, cel_y, sx, sy, cel_w, cel_h, layer_flag=-1, layer=0)` | blit a map region to the screen |
| `fset(sprite_id, flag_index, value=True)` / `fget(sprite_id, flag_index=None)` | per-sprite flags (bit 0..7) |

### mode7 / scanlines / splitscreen

| Function | Purpose |
|---|---|
| `mode7(...)` | pseudo-3D floor transform |
| `mode7_wave`, `mode7_earthquake`, `mode7_tunnel`, `mode7_curve` | mode7 effects |
| `scanline_apply` | CRT-style scanlines |
| `scanline_wave`, `scanline_jitter`, `scanline_lens`, `scanline_interlace`, `scanline_pinch` | scanline effects |
| `split_layout`, `viewport`, `for_each_player`, `viewport_rect`, `num_viewports`, `viewport_local` | multiplayer split-screen |

### input (`py16.input`, `py16.controller`)

| Function | Purpose |
|---|---|
| `btn(key_name, player=0)` / `btnp(key_name, player=0)` | button held / pressed-this-frame. Keys: `'left' 'right' 'up' 'down' 'z' 'x' 'a' 's' 'w' 'd' 'q' 'e'` etc. |
| `mouse_x()`, `mouse_y()` | mouse position (logic coords) |
| `mouse_btn(idx=0)` / `mouse_btnp(idx=0)` | mouse button held / pressed |
| `player_connected(p)`, `player_count()`, `player_name(p)`, `num_controllers()` | gamepad presence |

### audio (`py16.audio`, `py16.tracker`, `py16.sfx_data`)

| Function | Purpose |
|---|---|
| `tone(pitch, duration_ms=100, wave=WAVE_SQUARE, channel=-1, ...)` | play one tone |
| `sfx(sfx_id, channel=-1)` | play a tracker SFX patch |
| `music(track_id, fade_ms=0)` | start/stop a music track; `fade_ms > 0` fades the music channels linearly to silence over that many ms (also `music(-1, fade_ms=…)` to fade out) |
| `notes(text)` | **B3:** parse a note string (e.g. `"c3 e3 g3 - c4"`) into 32 note cells — letters `a-g`, optional `#`/`b`, octave `0-7`; `-`/`.`/`rest` = empty |
| `sfx_from_notes(text, inst=0, vol=7, speed=3, **env)` | **B3:** build a full SFX patch dict from a note string (env: attack_ms/decay_ms/sustain/release_ms/pulse_width/loop_start/loop_end) |
| `render_sfx_pcm(patch, frames=None)` | **B3:** render a patch to mono s16 @ 44100 Hz PCM bytes, no mixer (headless-safe) |
| `sfx_write_wav(patch, path, frames=None)` | **B3:** render a patch to a standard WAV file |
| `set_sfx_patch(patch_id, patch)` | **B3:** install a patch dict into slot 0-63 (validated) |
| `set_music_pattern(pattern_id, pattern)` | **B3:** install a pattern dict (4 channel SFX ids + loop/stop) |
| `set_music_track(track_id, track)` | **B3:** install a track (list of pattern ids) |

**Programmatic SFX authoring (B3).** A patch is a plain dict
(`sfx_data.make_empty_sfx()`): `speed`, `loop_start`/`loop_end`, ADSR
(`attack_ms`/`decay_ms`/`sustain`/`release_ms`), `pulse_width`, and `notes` —
32 cells of `(note, inst, vol, fx)`. `notes("c4 e4")` +
`sfx_from_notes(...)` build one from a text melody; install it with
`set_sfx_patch(id, patch)` (or embed it in the cart's `sfx` list) and play
with `sfx(id)`. `set_music_pattern`/`set_music_track` cover the F4
pattern/track data the same way. `sfx_write_wav` produces an audition
artifact without any audio device.

### samples (`py16.samples`)

| Function | Purpose |
|---|---|
| `load_sample(slot, path, base_note=None, name=None)` | load a WAV into a sample slot (needs real files) |
| `sample_set(slot, path)` | **B3:** validated `load_sample` wrapper (slot 0-15) |
| `play_sample(slot, note=None, channel=-1, volume=1.0)` | play a sample |
| `clear_sample(slot)`, `set_sample_name(slot, name)`, `set_sample_base_note(slot, note)` | sample slot maintenance |

### particles (`py16.particles`)

| Function | Purpose |
|---|---|
| `particle(x, y, vx=0, vy=0, life=60, color=7, ...)` | spawn one particle |
| `burst(x, y, count=20, color=8, life=30, speed=2.0, size=1, ...)` | spawn a burst |
| `particles_update()`, `particles_draw()`, `particles_clear()`, `particles_count()` | particle system control |
| `Emitter` | reusable emitter class |
| `burst_explosion(x, y, color=8)`, `burst_sparks(...)`, `burst_smoke(...)`, `burst_confetti(...)` | canned effects |

### mathx (`py16.mathx`)

| Function | Purpose |
|---|---|
| `rnd(max_val=1.0)` | deterministic-seeded uniform random |
| `seed(n=None)` | reseed the engine RNG (harmless; allowed in carts) |
| `get_rng_state()` / `set_rng_state(rng_state)` | snapshot/restore the RNG stream |
| `flr(v)`, `ceil(v)`, `abs_(v)`, `mid(a, b, c)` | floor / ceil / abs / median |
| `sin(v)`, `cos(v)`, `atan2(y, x)`, `sqrt(v)` | trig (radians) |
| `t()` | frames since start (cumulative frame counter) |
| `fps()` | measured FPS |

### cart and runtime (`py16.cart`, `py16.cart_runtime`, `py16`)

| Function | Purpose |
|---|---|
| `run_cart(path)` | discard the current cart, boot `path` (deferred to between frames) |
| `push_cart(path)` / `pop_cart()` | cart stack: run another cart, return later |
| `cart_stack_depth()` / `current_cart_file()` | cart stack info |
| `save_cart(filename="cart.p16")` / `load_cart(filename="cart.p16")` | cart save / load (writes/reads a file — by design) |
| `snapshot()` / `restore(snap)` | machine-state save/restore as a JSON-safe dict (M4 save states; see below) |

**Cart save / load (M6 D1).** `save_cart("game.p16")` writes the JSON
cart **and** a diffable sprite-sheet artifact next to it:
`game.sheet.png` — the 256×256 sheet as plain RGB PNG (humans and
git-diffs can read it; edit it and it takes effect on load).

- **Loader precedence:** if `game.sheet.png` exists next to the
  `.p16`, the loader takes the sheet from the **PNG (preferred)** —
  loaded verbatim as RGB — and ignores the embedded base64 sheet. If
  the sidecar is missing (or fails to load), the base64 blob is used,
  exactly as before M6. Carts without a sidecar (old carts, `.pdf`
  embeds) load unchanged.
- The JSON blob keeps its embedded base64 `sheet` field either way
  (self-contained carts; `.pdf` export).
- `pal_rgb` deltas are persisted in the JSON (`"pal_rgb": [[i, r, g, b],
  ...]`, entries differing from the factory table) and applied on load
  before the sheet is decoded.
| `set_code_file(path)` | point the F6 editor at an external `.py` (often `__file__`) |
| `set_cart_code(code_text)` | set the cart code/editor buffer programmatically |
| `go_to_bios()` | return to the BIOS screen |
| `export_pdf(filename, title=None, author=None)` | write a PDF cart (needs reportlab+pypdf) |
| `get_cart_cover(pdf_path, cell_w=64, cell_h=48)` | read a PDF cover (needs pymupdf) |
| `toggle_fullscreen()` | display mode toggle |

## Save states: `snapshot()` / `restore()` (M4)

**Cart-visible decision (M4):** `snapshot()` and `restore()` are pure
state operations and are part of the sandboxed cart API — a cart may
implement its own save states, exactly like `save_cart`/`load_cart`
(both already exposed) are. They never re-enter the frame loop and have
no file side effects.

| Call | What it does |
|---|---|
| `snapshot()` | full cross-run-observable machine state as a JSON-safe dict: `frame_count`, the RNG stream, palette incl. `pal()`/`palt()` remap, sprite-sheet pixels + flags, all 4 map layers, camera + clip, blend mode, input state, tracker/sequencer + audio-channel state, sample slots, named animations (`anims`), the particle system, cart identity (code string, code file, meta), screen pixels, and the cart stack. Versioned (`"snapshot_version": 1`, append-only). No live objects: `json.loads(json.dumps(snap)) == snap` holds. |
| `restore(snap)` | reconstructs everything (sprite-sheet and screen surfaces are rebuilt from the captured pixels). Sandbox-zone cart code strings are **re-executed through the M3 strict machine** (same AST whitelist + restricted namespace as F9, fail-closed) to re-bind `update`/`draw`/`init` — a restored cart obeys the same trust boundary. `init()` is deliberately **not** called: the snapshot's state is authoritative. |

Notes:

* **Cart-local Python variables** (values a cart defines at top level)
  are not machine state and cannot be serialized in general: restoring
  re-executes the code string, which restarts them at their top-level
  values. Keep durable gameplay state in what the machine observes, or
  re-establish it after a restore (the host may call `init()` before
  `restore()`).
* Code loaded from **external `.py` files** (`set_code_file`) is host
  program code, not a cartridge code string: `restore()` then restores
  machine state only and leaves the driving `update`/`draw` to the
  host-supplied functions.
* Host instrumentation (e.g. the frame-hash hook) survives a restore;
  derived caches (note sounds, glyphs) are cleared and rebuilt
  identically on demand.
* The complete field inventory and the documented exclusions live in
  `py16/snapstate.py` (module docstring) — it is the data contract.

## Engine-internal (NOT available inside carts)

| Name | Why |
|---|---|
| `py16.run(...)` | starts the host frame loop — the engine already drives `init`/`update`/`draw`; a nested `run()` would re-enter the loop |
| `py16.step()` | the per-frame host primitive for scripted/agent runs (`py16 run`, tests, MCP); a cart calling it would recurse into the frame |

Referencing them raises `CartSecurityError` (bare `run`/`step` at load
time; `py16.run`/`py16.step` at call time through the API facade).
Host-side drivers (`py16 run` CLI, tests, the future MCP server) use
them freely — they are outside cart code.

## Residual risks (why this is a first barrier, not a sandbox OS)

* `while True:` is not limited — a cart can hang the frame loop.
* Memory growth is not limited.
* `save_cart`/`load_cart`/`export_pdf`/`load_spritesheet`/`load_sample`
  keep their real file semantics (they are documented API) — a
  malicious cart can write a `.p16`/`.pdf` to any path it can name.
* String-key escapes through `type(name, bases, dict)` built indirectly
  (`dict([('__x__', f)])`) are not all pattern-matched — but any dunder
  reachable afterwards is still blocked by the name/attribute policy.

True isolation (one subprocess per cart, resource limits) is future
work; this document will be updated when it lands.
