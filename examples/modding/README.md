# examples/modding — TOXIC CAVERNS, a data-only total conversion (D2 proof)

**What this is:** the worked data-only mod for `docs/modding.md`. Two carts,
one code string. `vanilla.p16` is `examples/wiki/layered_rpg.py` saved as a
cartridge; `toxic_caverns.p16` is the same cartridge with **data edits only** —
zero bytes of logic changed. The variant is visibly different and runs green:

```console
$ py16 run examples/modding/vanilla.p16       --headless --frames 60 --screenshot preview_vanilla.png
py16 run: 60 frames                          # exit 0
$ py16 run examples/modding/toxic_caverns.p16 --headless --frames 60 --screenshot preview_toxic.png
py16 run: 60 frames                          # exit 0
```

| | |
|---|---|
| before | `preview_vanilla.png` — dk-green floor, grey walls, green decor, brown bridge, blue player |
| after  | `preview_toxic.png` — dark-teal floor, **toxic-green walls**, magenta decor, sickly-yellow bridge, **hot-pink player**, deep-purple void, acid HUD |

Rebuild both carts from scratch (reproducible; prints every edit):

```console
$ python examples/modding/make_toxic_caverns.py     # from the py16 clone root
```

Determinism (data-only carts are deterministic — no RNG in this cart):

```console
$ py16 run examples/modding/toxic_caverns.p16 --frames 60 --hash
final-hash da24c51fe6e0c64d87b2f0495c4f68f800f4b19edfc1e3fce66e39a05f20c616
$ py16 run examples/modding/toxic_caverns.p16 --frames 60 --hash
final-hash da24c51fe6e0c64d87b2f0495c4f68f800f4b19edfc1e3fce66e39a05f20c616
```

---

## The code string (unchanged — the point of D2)

Both carts embed the **identical** code string: the text of
`examples/wiki/layered_rpg.py` minus its `import py16` line. That line is
dropped because the cart machine has no imports at all (M3 sandbox, M0
translation): the `py16` API is injected into cart code, and any `import`
is rejected at load. `init()` / `update()` / `draw()` are byte-identical to
the wiki source. (That is also why `space_shooter.py` cannot become a cart:
it needs `random`, which is not part of the cart API.)

## The exact data edits (vanilla → toxic_caverns)

### 1. `pal_rgb` entries in `toxic_caverns.p16` (cart JSON) — **visible at runtime**

`"pal_rgb": [[index, r, g, b], ...]` redefines palette entries. Every draw
resolves its color index through the palette, so the whole game reskins:

| index | used by | before (factory) | after (toxic) |
|------:|---------|------------------|---------------|
| 0  | screen clear, HUD strip      | (0, 0, 0) black      | (16, 8, 32) deep void purple |
| 3  | floor tile                   | (0, 135, 81) dk-green | (8, 56, 52) dark toxic teal |
| 4  | bridge tile                  | (171, 82, 54) brown  | (160, 170, 30) sickly yellow |
| 5  | wall tile                    | (95, 87, 79) dk-grey | (40, 230, 90) **toxic green** |
| 7  | HUD text                     | (255, 241, 232) white | (190, 255, 170) pale acid |
| 8  | exit (while coins remain)    | (255, 0, 77) red     | (130, 25, 60) dark crimson |
| 10 | coins                        | (255, 236, 39) yellow | (235, 255, 60) acid yellow |
| 11 | decor tile + ready exit      | (0, 228, 54) green   | (225, 50, 170) toxic magenta |
| 12 | player                       | (41, 173, 255) blue  | (255, 70, 150) hot pink |

Verified pixel-exact in the screenshots (sampled floor/wall/coin/bridge/
exit/player pixels: every one is the "after" RGB).

### 2. `sheet.png` sidecar pixels (PIL) — artifact-level in *this* game

`vanilla.sheet.png` → `toxic_caverns.sheet.png`, the game's four tile cels
repainted (retexture/repalette with PIL — see the `cel()` loop in
`make_toxic_caverns.py`):

| cel (sheet pixels) | tile | before | after |
|--------------------|------|--------|-------|
| 1 — x 8–15, y 0–7   | floor  | flat (0, 135, 81) | teal (8, 56, 52) + crackle (16, 78, 70) at `(3x+5y)%7==0` |
| 2 — x 16–23, y 0–7  | wall   | flat (95, 87, 79) | toxic green (40, 230, 90) + brick mortar (22, 140, 55) |
| 3 — x 24–31, y 0–7  | decor  | flat (0, 228, 54) | magenta (225, 50, 170) + sparkles (255, 160, 235) at 5 px |
| 4 — x 32–39, y 0–7  | bridge | flat (171, 82, 54) | yellow (160, 170, 30) + hazard stripes (70, 74, 12) |

**Visibility truth:** the loader takes the sidecar verbatim as RGB — but
this game's `init()` re-sprays cels 1–4 from the palette on **every boot**
(`sset` stores the palette RGB at write time), so at runtime you see the
flat toxic base colors (which are exactly the `pal_rgb` entries for 3/5/11/4)
and the grain is flattened. The grain is real, shipped pixel data (the PNG
diff shows it) and is the live lever for **data-first carts** whose `init()`
does not rebuild the sheet — see `docs/modding.md` § "code-first carts".

### 3. `map_layers` cells in `toxic_caverns.p16` (cart JSON) — artifact-level in *this* game

| field | cell (tile x,y) | before | after |
|-------|-----------------|--------|-------|
| `map_layers[1]` (layer 2, decor id 3) | (26,17) (27,17) (28,17) (26,18) (27,18) | 0 | 3 — "toxic spore cluster" |
| `map_layers[2]` (layer 3, bridge id 4) | (20,15) (21,15) (27,15) (28,15) (29,15) | 0 | 4 — bridge widened 22–26 → 20–29 |

**Visibility truth:** `layered_rpg`'s `init()` rebuilds all map layers
(`mclear` + `mset`) every boot, so these cells are overwritten at load; they
are real data in the file (the level is plain JSON) and the live lever for
carts that don't rebuild their maps in `init()`.

### 4. `flags` byte in `toxic_caverns.p16` (cart JSON) — **visible at runtime (behavior)**

| field | before | after | effect |
|-------|--------|-------|--------|
| `flags[0]` (sprite 0, bit 0) | 0 | 1 | the void becomes solid |

The game's `blocked()` resolves empty wall-layer cells through
`fget(mget(..., layer=1), 0)` — empty cells are tile id 0, so `flags[0]`
bit 0 is the collision bit for "no tile". Set: every empty cell reads solid
and **the player is pinned at spawn** (the SOLID-VOID conversion — the maze
rules are data). Screenshots/hashes are unaffected (no input is injected).
Verify with the agent API:

```console
$ python -m py16 mcp
--> {"jsonrpc":"2.0","id":1,"method":"boot","params":{"cart_path":"examples/modding/toxic_caverns.p16"}}
--> {"jsonrpc":"2.0","id":2,"method":"input_inject","params":{"buttons":["right"],"frames":30}}
--> {"jsonrpc":"2.0","id":3,"method":"step","params":{"n":30}}
--> {"jsonrpc":"2.0","id":4,"method":"state_get","params":{"path":"cart.x"}}
<-- value 16          # vanilla moves to 46; here the void is solid
```

Free roaming: set `flags[0]` back to `0` in `toxic_caverns.p16` (one byte).

---

## What is NOT data

The game logic lives in the code string (`init`/`update`/`draw`) and runs in
the M3 sandbox — modding never touches it (and cannot: `import`, `open`,
`os`/`sys` are rejected at load). Everything above is data: palette deltas,
sheet pixels, map cells, flag bytes, plus the `sfx`/`patterns`/`tracks`/
`samples` audio fields (not edited here). Full field reference:
`docs/modding.md`; cart code surface: `docs/cart_api.md`; agent surface:
`docs/agent_api.md`.
