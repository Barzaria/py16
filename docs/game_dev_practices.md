# Game-dev practices — sprites, tiles, animation, verification

Field-tested rules for building games on py16.  Everything here was
learned the hard way while building the **Kitty Escape** demo
(`games/kitty_escape.py` + `games/gen_kitty_art.py` in the
`py16-game-dev` project) and is written as first-shot checklists:
walk cycles, tiles, and sprites are basic functionality and there is
no reason to get them wrong twice.

Provenance per section: each rule names the failure it prevents.

---

## 1. How sprites work

### 1.1 One master sheet, packed ahead of time

`load_spritesheet(png)` **ignores PNG alpha and overwrites the sheet
rect at the origin** (clamped to 256×256).  Consequences:

- A game loads **one** pre-packed `256×256` master sheet at startup.
  Loading a second image clobbers the first one's top-left region.
- The sheet's **background color is the transparency sentinel**:
  palette index 0 `(0,0,0)`, the engine's default `palt` colorkey.
  Pack transparent regions as index 0.
- Opaque art must **never** quantize to index 0 — a dark outline that
  lands on the sentinel becomes a hole.  Remap opaque near-black
  pixels to the nearest non-zero palette entry at pack time (the same
  problem `artgen.write_p16img` solves with `opaque_skip`; sheets
  have no such switch, so the packer must do it).  Critical for dark
  props like asphalt.
- Record every frame's slot id + size in a sidecar manifest
  (`kitty_slots.json` pattern) so game code never hardcodes pixel
  math.  Animation lists go there too.

### 1.2 Multi-slot cels

`spr(sid, x, y, w, h, flip_x, flip_y)` draws a `w×h` block of 8×8
slots starting at the slot origin of `sid`.  A 32×32 character frame
is `spr(sid, x, y, 4, 4)`.  Keep frame edges slot-aligned (multiples
of 8) when packing.

**Gotcha:** `py16.anims` entries are bare sprite-id lists — they do
**not** know frame sizes, and `anim()` draws 1×1 slots only.  For
multi-slot frames resolve the id with `anim_frame(name, tick)` and
call `spr(id, x, y, w, h)` yourself.

### 1.3 Facing convention

Generate all character art **facing right**; the game flips
(`flip_x=True`) only when moving left.  Two reasons to enforce this in
the packer rather than trusting prompts:

- SDXL ignores "facing right" in prompts roughly half the time.
- If one animation comes out mirrored, the character moon-walks.

Normalize at **pack time**: a per-frame `flip` list in the manifest,
applied to the cached frames when the sheet is packed (a re-pack is
free; regeneration is not).  Then check the game's flip logic matches
— draw calls flip on `moving left`, not `moving right`.

---

## 2. Animation pipeline — same character, same markings, different poses

The requirement in one line: **the same character, with the same
markings, in different animation poses**.  Three independent axes,
every one of them load-bearing:

1. **Character identity** — species, shape, proportions.
2. **Marking identity** — spots, stripes, collar, palette placement.
   Fine-grained texture: the axis people forget.
3. **Pose freedom** — the frames must actually differ (a walk cycle,
   not a shimmer).

The failure modes arrive in stages, and each fix can regress the last:

| Stage | What you see | Cause |
|---|---|---|
| 1 | **Different cats in the same pose** | independent per-frame generation |
| 2 | **Same cat, different spots, same pose** | anchored chains, but one knob (img2img denoise) is doing double duty |
| 3 | **Same cat, same spots, different poses** — the goal | identity and pose driven by separate controls |

Stage 2 is the subtle one and was hit building Kitty Escape: anchor
chains fix the *character*, but img2img denoise is simultaneously the
pose-change strength and the "how much of the anchor texture
survives" strength.  Low denoise (0.45): markings hold, pose barely
moves — the strip **shimmers**.  High denoise (0.62): pose moves, but
spots/patterns get re-rolled — **same cat with different spots in the
same pose** is exactly what a mis-tuned chain looks like when the
pose language is also vague.  No denoise value satisfies both axes
alone.

### 2.1 Identity: anchored chains, never independent frames

- **Independent per-frame generation cannot animate a character.**
  A 4-frame "run cycle" comes back as four different animals; a walk
  as several different people.  (Pixel-sprite-diffusion/psd16 frames
  are independent generations: perfect for a heart icon, wrong for a
  walk cycle.)
- Use **sdxl img2img anchor chains**: ONE base prompt + ONE seed per
  character.  Frame 0 of every request is then byte-identical (the
  seed contract), and each pose is `frames=2, anchor="img2img"`
  keeping frame 1 — every frame poses the same character.
- Candidate selection shifts the request seed (`seed+10000*c`), so it
  must run **once per identity** and every later request pins the
  CHOSEN seed.  Run candidates per asset and identity breaks.
- Shape and posture live in the base prompt: "cute chibi ... round
  simple mascot shape, big head, short stubby legs" plus drift
  negatives ("curvy, humanoid body, realistic anatomy" for animals;
  "hunched, slouched, leaning forward" for people).  SDXL defaults to
  curvy/hunched figures unless told otherwise.

### 2.2 The designed answer: drive pose and identity separately

The engine already contains the architecture that resolves the
stage-2 trade-off — `anchor: "pose"`:

- **ControlNet OpenPose + DWPose drives the POSE** from driving
  images (one per frame: "frame i is posed by driving[min(i, len-1)]").
  The pose comes from the driving image, not from denoise strength.
- **IP-Adapter anchors IDENTITY** to the reference — markings,
  palette, texture — while the pose moves freely underneath.
- **Batch-shared palette** across the frame set keeps colors from
  drifting frame to frame.

This is the frame-by-frame recipe the art-pipeline research settled
on (char reference + pose driver + shared palette; **not** AnimateDiff).

**Quadruped limit (verified 2026-12-31):** DWPose detects *human*
bodies — `anchor: "pose"` with a cat driving image fails with "no pose
detected".  For quadrupeds: bring-your-own-skeleton (the server path
renders your pre-drawn skeleton through its ControlNet), or generate
the base character with img2img chains and treat pose range as the
compromise.  Record which path you took in the generator docstring.

### 2.3 If stuck with img2img chains (the common case)

When only `anchor: "img2img"` is available (quadrupeds, no skeleton):

- **Denoise is a compromise knob, not a pose knob.**  Stay in the
  middle band (~0.55–0.62); verify BOTH axes after every bake.
- Put the pose in the language, not the noise: explicit gait phases —
  contact / pass / contact-opposite / pass: "left legs forward and
  right legs back, stride fully extended" → "all legs passing close
  together under the body, stride collected" → mirrored → collected.
  Vague suffixes ("running pose, legs stretched") leave the model
  sitting in the anchor pose regardless of denoise.
- Order matters: alternating extended/collected at the target fps
  reads as a stride; four extended frames read as shaking.
- 4 frames @ ~8fps reads as a run; 2 frames @ ~6fps as a walk.
- Accept that marking stability degrades as pose range grows; prefer
  the *readable stride* over perfect spots at 32px, and note the
  trade-off in the generator docstring.

### 2.4 Verification: check markings, not just species

"Same character" QA must compare the frames on all three axes:

- [ ] Species/shape identical (stage 1 check).
- [ ] **Markings identical**: spot/stripe pattern, collar, color
      placement match frame to frame (stage 2 check — the one QA
      usually skips and the one that silently regresses).
- [ ] Poses visibly distinct — extended vs collected, not shimmer
      (stage 3 check).
- [ ] All frames face the same direction.

A contact sheet at 4× zoom shows all four at once.  If markings drift,
do not tune denoise blindly — switch to the §2.2 architecture or
accept and document the compromise.

---

## 3. How tiles work

### 3.1 Tiles are full-bleed textures

- Prompt for **seamless edge-to-edge texture** ("flat vibrant colors,
  simple clean shapes, seamless edge to edge game texture"), never
  "sprite/character/tile with border" language.
- **No outlines on tiles.**  An outlined tile reads as a grid of gaps
  between tiles in-game.  Keep outline language for characters only.
- Generator models (psd16 especially) render art **centered on a
  backdrop**.  That margin becomes the "small space between all the
  tiles" bug.  Post-process: detect the border-ring backdrop color,
  crop to the content bbox, nearest-resize back to the tile size
  (the `fill` step in `gen_kitty_art.py`).
- Subject tiles (window, ladder, crate) legitimately keep margins —
  they are objects sitting on a surface, not textures.  Texture tiles
  (brick, asphalt, sidewalk, shingles) get the `fill` treatment.

### 3.2 Tiles that characters pass through

Ladder/platform tiles need explicit collision semantics.  The safe
recipe (and the bug it prevents):

- A ladder tile never blocks sideways; it is **one-way from above**
  (standable) and climbable; pressing Down drops through.
- **The one-way catch must only fire when the feet enter the tile
  from above** (`prev_feet <= tile_top + ε` before the move).
  Unconditional catching is the "cat shoots up the ladder" bug: any
  movement while overlapping a ladder column — just walking past it —
  snaps the character up one rung per frame, because every rung tile
  acts as a floor.  Write the regression test first
  (`spikes/ladder_exit_smoke.py` pattern: walk through the column,
  cross the landing hole, tap sideways mid-run, fall past the pole;
  assert no upward translation beyond a tolerance).
- Ladder runs that pass through platform/roof rows are also **holes
  in those platforms** — cover the "walk across the hole" case in the
  same test.

---

## 4. How to verify (first-shot verification)

Verification is part of the art/asset pipeline, not an afterthought.

### 4.1 Contact-sheet QA after every bake

Compose all frames of one character into a labeled grid at 4× zoom
and read it before packing.  Checklist:

- [ ] Same identity across all frames of an animation (markings,
      proportions, palette).
- [ ] Gait phases visibly distinct (no shimmer set).
- [ ] All frames face the same direction.
- [ ] No stray artifacts (scribbles, second figures, red shapes).
- [ ] Tiles are edge-to-edge; no backdrop margins on textures.

Automatable parts (fill ratio, facing asymmetry) can be scored, but
the eye is the final judge — see §4.2.

### 4.2 Scoring is a hint, not a verdict

`artgen.score_frame` rewards a single dominant centered subject.  It
misfires at small sizes and on thin standing figures (a perfectly good
walking human scores ~0.2) and cannot see gait or identity.  Use it to
rank candidates; treat warnings as "look at this frame", never as
automatic rejection.

### 4.3 Drive the real game loop with a scripted bot

Headless smoke runs (`--frames`) prove the game boots; they do not
prove it **plays**.  A waypoint-driven input-injection bot — monkey-
patch `py16.btn`/`btnp`, walk the real `update()`/`draw()` through the
full route, screenshot checkpoints, assert the end state — catches
physics bugs that unit tests miss (the ladder ratchet above, jump-cut
eating taps, grounded flicker eating jumps).  Keep it in `spikes/`,
exit nonzero on failure.

### 4.4 Determinism

`--hashes` must match across two runs for the same seed.  Any
divergence is a bug in the game (unseeded randomness) or the engine.
The art side is covered by pinned seeds: re-running the generator
reproduces the sheet byte-for-byte on a fixed GPU/software stack.

---

## 5. Graphics system-level requirements (engine gaps to watch)

Practices above work with today's engine; these are the sharp edges to
remember or fix upstream:

| Seam | Today | Requirement it suggests |
|---|---|---|
| `load_spritesheet` | ignores alpha, overwrites rect at origin | alpha-aware loading or merge mode would kill the sentinel convention |
| Transparency | single colorkey (`palt`), sentinel = index 0 | opaque-pixel remap belongs in the packer; a `sheet_import` with `opaque_skip` would make it standard |
| `anims` | no frame size; `anim()` draws 1×1 slots | size metadata in anim entries |
| Full-screen art | no blit API; load the sheet + one giant cel (`spr(0,0,0,32,28)`) | a `.p16canvas` loader in the cart API |
| One-way tiles | game-side collision code | an engine one-way platform primitive with the prev-feet guard |
| `anchor: "pose"` | DWPose detects human bodies only (quadrupeds: "no pose detected") | quadruped-friendly pose driving; bring-your-own-skeleton on the local driver (today it exists on the server path) |
| Animation identity | img2img denoise is both the pose-change and the texture-survival strength | a pose/identity split (ControlNet + IP-Adapter) on every backend, not just `anchor: "pose"` |
| Note DSL | `sfx_from_notes` range stops at MIDI-ish 63 (no e5+) | document the range in the API |

---

## 6. Generating through the SD server

`artserver.ServerBackend` is the primary generation path
(`PY16_SD_SERVER` / `--server`; ComfyUI or AUTOMATIC1111-family).
Server start-up, the request contract, ControlNet `anchor="pose"`
pose-anchoring and the preinstalled model inventory live in
`docs/art_sd_server.md`.
Four facts learned the hard way while switching the Kitty Escape
bake from the deprecated local driver (2026-12-31) — each one
produced garbage output silently:

1. **The server samples AT the request size.**  A `width/height` of
   16 or 64 is a 16×16 / 64×64 latent — noise for SDXL-class
   checkpoints.  (The old local driver hid this: it always rendered
   1024² internally and downscaled.)  **Render every request at
   ≥512 and shrink afterwards** — the "generate LARGE, make it
   smaller" rule is mandatory on the server path, not a preference.
2. **Pin the checkpoint.**  The server picks from its own list
   (`artserver` auto-pick: `xl` names for `model='sdxl'`, **else the
   first entry** for `model='psd16'`).  On a box whose first entry is
   a photo-realistic checkpoint, every prop comes back as photo mush.
   Pass `checkpoint=` explicitly (and record it in the generator).
3. **One sampling profile.**  The old psd16 profile (steps 32 /
   cfg 1.5) is LCM tuning for the deprecated local ONNX runtime;
   on a Pony-class checkpoint cfg 1.5 renders washed-out mush.
   steps 40 / cfg 6.5 for everything unless the checkpoint says
   otherwise.
4. **Watch the prompt's noun.**  "game character sprite" / "game item
   sprite" makes Pony draw literal **sprite sheets** — a 2×2 grid of
   the subject in one frame (and the subject counts as one connected
   blob to `score_frame`, so QA misses it).  Ask for a "single
   character cartoon illustration"; keep "sprite sheet" in the
   negatives.

And the reducer rule, A/B verified: **nearest-neighbour AFTER
quantize** (chained power-of-two halvings).  BOX/area averaging
before quantize turns small props into mush.

**New asset bake (SD server) checklist**
1. Server up (`py16 art sd --check --server URL` shows `available`);
   checkpoint PINNED in the generator.
2. All requests render at ≥512; `size_out` reached only by the
   reduce step.
3. steps 40 / cfg 6.5 (or the checkpoint's own profile).
4. No "sprite" nouns in prompts; "sprite sheet" in negatives.
5. QA the contact sheet (§4.1) on the three animation axes (§2.4)
   AND for sheet-grids / photo-realism telltales.

---

## Quick checklists

**New character animation**
1. One base prompt + one seed; anchor candidates once; pin chosen seed.
2. Pose and identity on separate controls (`anchor: "pose"` where the
   body type allows; else img2img chains with explicit gait phases at
   middle-band denoise and an accepted markings trade-off).
3. Explicit gait phases; 4 frames run / 2 frames walk.
4. Shape + posture language and drift negatives in the base prompt.
5. Contact-sheet QA on ALL THREE axes: same character, **same
   markings**, visibly different poses, consistent facing.  Flip list
   if needed.
6. Repack; scripted bot playtest.

**New tile set**
1. Seamless-edge-to-edge prompts; no outline language.
2. `fill` crop for textures; margins OK for object tiles only.
3. Ladder/platform tiles: one-way from above only (prev-feet guard),
   sideways-transparent; regression-test the contact cases.
4. Contact-sheet QA at 4×: no gaps, no margins on textures.

**Before calling it done**
1. Contact sheet reviewed by eye.
2. Scripted bot completes the route (final state asserted).
3. `--hashes` deterministic across two runs.
4. Both endings/screens reachable and rendering.
