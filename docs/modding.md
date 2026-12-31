# py16 Modding Guide — change a cart without touching its code

**Audience: humans and LLM agents** (same contract style as
`docs/cart_api.md`). A py16 cart is data + code. This document is the
authoritative reference for the **data** half: what you may edit, how, and
what edits actually take effect. The worked example is
`examples/modding/` (TOXIC CAVERNS, a data-only total conversion of
`examples/wiki/layered_rpg.py`) — every claim below is demonstrated there.

- Code surface (what cart code may call): `docs/cart_api.md`
- Agent surface (driving a cart programmatically): `docs/agent_api.md`
- Snapshot data contract: `py16.snapstate` module docstring

---

## 1. Trust boundary: data vs code

| | Where it lives | Who may edit it | Execution |
|---|---|---|---|
| **Data** | cart JSON fields + the `sheet.png` sidecar | anyone (mods, tools, PIL, diff/merge) | never executed |
| **Code** | the `code` string in the cart JSON | the cart's author | sandboxed by the M3 strict machine |

Code strings are **untrusted content**: `import`, `open`, `os`/`sys`,
`eval`/`exec`, dunders — all rejected at load (`py16.sandbox`). A mod that
edits data can never change what the machine executes. Conversely, a mod
cannot "fix" behavior by editing code strings — that is a different cart.

## 2. Cart anatomy — schema v3 (verified against `py16/cart.py`)

A `.p16` cart is one JSON object. Fields (`save_cart` output):

| field | type | meaning |
|---|---|---|
| `version` | `3` | schema version (loader accepts 1..3, fills defaults) |
| `engine` | `"py-16"` | engine id |
| `width`, `height` | `256` | sprite-sheet size in pixels |
| `sheet` | base64 str | 65536 bytes = 256×256 **palette indices**, row-major (`index = y*256 + x`). Self-contained fallback |
| `sheet.png` | sidecar file | **the editable sheet** — see §3. Not inside the JSON; written next to it |
| `map` | 128×128 ints | layer 0: tile ids (0..1023; `0` = empty, never drawn) |
| `map_layers` | list ≤ 3 | layers 1..3, each a 128×128 grid or `null` (= blank layer) |
| `flags` | 1024 ints 0..255 | one flag byte per sprite id (bits 0..7) |
| `sfx` | list | SFX patches (notes, ADSR, PWM) |
| `patterns`, `tracks` | lists | music patterns / tracks |
| `samples` | list | 16 sample slots: name/format/base_note **plus the raw OGG/WAV bytes base64-embedded** in the cart JSON (self-contained) |
| `anims` | object | **A2** named frame animations: `name -> {"frames": [sprite ids], "frame_ms", "loop"}` (additive key; absent in old carts = none defined) |
| `code` | str | the cart's code string (sandboxed at load) |
| `code_file` | str \| null | editor pointer to an external `.py` (metadata) |
| `meta` | object | free-form (title, author, ...) |
| `pal_rgb` | `[[i, r, g, b], ...]` | palette deltas vs the factory 256-color table; applied **before** the sheet is decoded |

Tiles reference **sprite ids** (`spr` geometry: id `n` lives at sheet pixels
`((n%32)*8, (n//32)*8)`, 8×8 per cel). `draw_map` skips tile id 0. Validate a
cart without running its code: `python examples/wiki/inspect_cart.py game.p16`.

## 3. The sheet.png sidecar (D1 diffable sheet)

`save_cart("game.p16")` also writes **`game.sheet.png`** — the 256×256 sheet
as a plain RGB PNG. Rules (loader, `py16/cart.py`):

1. If `game.sheet.png` exists next to `game.p16`, it is loaded **verbatim
   as RGB** and the base64 `sheet` blob is ignored. The PNG is the
   human-editable source of truth for pixels.
2. If it is missing or fails to load, the base64 blob is used (old carts,
   `.pdf` embeds). Carts without a sidecar are unaffected.
3. Keep the pair together: `mv game.p16 other.p16` without `game.sheet.png`
   silently falls back to the blob. Name pattern: `<cart>.p16` →
   `<cart>.sheet.png` (same basename).

Editing tools: **any pixel editor** (GIMP, Aseprite, mspaint — save as PNG,
256×256, no transparency needed) or **PIL one-liners**:

```python
from PIL import Image
img = Image.open("game.sheet.png").convert("RGB")   # 256x256, loaded verbatim
px = img.load()
px[12, 4] = (255, 0, 128)              # one pixel (cel 1 spans x 8..15, y 0..7)

# repalette: swap every exact RGB (a flat tile recolor)
w, h = img.size
data = [(255, 0, 128) if p == (0, 135, 81) else p for p in img.getdata()]
img.putdata(data)
img.save("game.sheet.png")
```

The base64 `sheet` field stores quantized **indices**; the sidecar stores
free **RGB**. Colors outside the 256-color table survive only via the
sidecar (or `pal_rgb`, below). On the next `save_cart` the engine rewrites
both (sidecar = live sheet verbatim; blob = nearest-index quantization).

### PNG import (`load_spritesheet`)

External art comes in through `load_spritesheet("art.png")` (any cart
or tool code): the image's pixels are **quantized onto the effective
palette** — the factory 256 colors *plus* the live `pal_rgb` deltas —
and written into the sheet at the origin. Set your `pal_rgb` entries
*first* and custom-palette art imports exactly; sub-256 images land at
`(0, 0)`, larger ones are clipped to 256×256; a missing file warns and
changes nothing. The nearest-color rule matches save-time
quantization, so an import → `save_cart` → reload round-trip is
stable (demonstrated by `examples/modding/make_png_import_demo.py`,
including numpy/python quantization parity). The `sheet.png` sidecar
remains the human-editable source of truth — import is how generated
or external art gets *into* that pipeline.

Reading pixels back: `sget()` resolves a sheet pixel's color against the
live palette (factory + `pal_rgb`) by nearest RGB; **duplicate RGBs resolve
to the lowest index** — design mod palettes with unique colors where
round-tripping matters.

## 4. Palette edits — `pal_rgb` (A3+)

The 256-color palette is the color model every draw call resolves through.
Two data levers:

* **`"pal_rgb": [[i, r, g, b], ...]` in the cart JSON** — persistent deltas
  vs the factory table, applied at load before the sheet decodes. This is
  the modding lever: entries are plain data, diffable and mergeable.
* `pal_rgb(i, r, g, b)` at runtime (cart code) — same table, same effect.

Semantics that matter to mods (full detail in `docs/cart_api.md`):

* The new RGB applies to every subsequent draw using the index —
  primitives, `sset` writes (**`sset` stores the palette RGB at write
  time**, so code that repaints sprites picks up your mod), and sheet
  quantization on save.
* Pixels already in the sheet keep their stored RGB (the sheet stores
  colors, not indices). **Repaint the sidecar and set `pal_rgb` together**
  for a consistent look.
* `pal()`/`palt()` (draw-time remap / transparency) are separate and
  unchanged; `pal_rgb` entries survive `snapshot()`/`restore()`.

## 5. Map, flags, and what they can do

* **Map** (`map` + `map_layers`): plain 128×128 integer grids. Tile id →
  sprite id; `0` draws nothing. Levels are data: reposition walls, extend
  bridges, draw new rooms by setting ids. Watch the layer: the game decides
  what each layer means (collision, decoration, foreground).
* **Flags** (`flags`, 8 bits × 1024 sprites): per-sprite bit data. By
  convention bit 0 = solid, bit 1 = enemy, bit 2 = item (a game's
  `fget` calls define the real meaning). **Bit 7 is the M6 sprite-priority
  flag**: `fset(id, 7, True)` puts a direct `spr()` draw in the priority
  band (over map layers 0–1, under layers 2–3); map tiles drawn by
  `draw_map` ignore the bit. `draw_map(..., layer_flag=k)` can filter tiles
  by flag bit k — handy for secret/one-way tile classes in data-first mods.
* **Anims** (`anims`, A2): named frame animations (`frames`, `frame_ms`,
  `loop`) are plain data too — retime, re-sequence or delete them
  (deleting a missing name is a no-op) without touching code.
* Audio fields (`sfx`, `patterns`, `tracks`, `samples`) are data too —
  sound mods need no code.

## 6. What is NOT data — the `init()` rebuild caveat

The deepest modding trap, demonstrated by the worked example:

**A cart boot runs its code string and calls `init()` after your data has
loaded** (`cart_runtime` → sandboxed `exec` → `init()`). Code-first games
(like the wiki examples) *build* their sheet/map/flags in `init()` — every
boot overwrites data edits to whatever `init()` rewrites. Data-first carts
(`init()` empty or absent; assets built in the editor or by tools) take
sheet/map/flags edits live.

Before modding, check what the cart's `init()` touches:

* `pal_rgb` — survives everything (code repaints *through* your palette).
* `flags` bits the code never `fset`s — survive; they change behavior where
  the code `fget`s them (collision etc.).
* `sheet.png` pixels / `map*` cells in regions `init()` rewrites — replaced
  at every boot (the edit lives in the file and in the diff, but the run
  shows `init()`'s output).

In the worked example (`examples/modding/README.md` per-edit table):
palette and the `flags[0]` collision bit change the running game; the
sheet grain and the map cells are shipped pixel/cell data that this
particular game re-sprays at boot — they are the live levers for
data-first carts.

## 7. The worked example (D2 proof)

`examples/modding/` — `vanilla.p16` (a wiki game as a cartridge) →
`toxic_caverns.p16` by **data edits alone**: 9 `pal_rgb` entries (full
visual conversion), sheet.png tile retexture/repalette (PIL), 10 map cell
edits, 1 flag byte (collision rule). Same code string byte-for-byte.
Rebuild with `python examples/modding/make_toxic_caverns.py`; before/after
screenshots and the exact before→after table live in
`examples/modding/README.md`. The PNG import path has its own worked
example: `python examples/modding/make_png_import_demo.py` builds
`png_import_demo.p16` from `png_import_source.png` (data-first cart,
custom-palette quantization, sheet sidecar round-trip checks).

## 8. Mod workflow + verification

1. `cp game.p16 mymod.p16 && cp game.sheet.png mymod.sheet.png` (keep the pair).
2. Edit `mymod.sheet.png` (pixels) and/or the JSON fields. Never touch
   `"code"`.
3. Verify headless: `py16 run mymod.p16 --headless --frames 60 --screenshot out.png`
   (exit 0 = boots green). Diff screenshots against the unmodded cart.
4. Verify determinism: `py16 run mymod.p16 --frames 60 --hash` twice —
   identical for data-only carts (use `--seed N` if the code uses `rnd()`).
5. Optional, agent-grade checks: `python -m py16 mcp` + `boot`/`step`/
   `state_get`/`screenshot` (`docs/agent_api.md`) — read live game state,
   inject input, compare behavior before/after.
6. Ship the pair (`mymod.p16` + `mymod.sheet.png`); the code string inside
   stays exactly the original author's.
