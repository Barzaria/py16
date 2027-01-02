# Changelog

All notable changes to py-16 are documented in this file.

Format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project follows [Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added

- **`docs/art_pipeline_architecture.md`** — the model-driven art
  pipeline: keyframe + LoRA + Wan image-to-video + QA-driven
  auto-iteration.  Governing principle: the tooling works unattended
  (never hand-tweak art); the demo is only its test suite.
- **Request key `lora`** — style is LOADED through the API, never
  prompted: `{'name', 'strength_model'?, 'strength_clip'?}` or a name
  string.  ComfyUI splices `LoraLoader` after the checkpoint; the
  a1111 family gets native `<lora:name:model:clip>` prompt syntax.
  Unknown names fail loudly listing the server's real list.
- **`ServerBackend.render_video(request)`** — Wan 2.1 image-to-video:
  one keyframe (`start_image`) + a motion prompt -> a clip as
  `[PIL frames]`.  The video model generates the motion; pipelines
  sample frames from the clip.  Models auto-picked (unet prefers
  `i2v`, clip = umt5/wan, vae = wan) with explicit overrides;
  `/history` poll budget raised to 1h for clip runs; a1111 family
  raises a clear error (no I2V API).

### Deprecated

- **Bundled local SD runtime** (`py16.artgen.SubprocessBackend` +
  `scripts/art_sd_driver.py` + the downloaded models in
  `docs/art_sd_models.md`): it duplicates the work of a Stable
  Diffusion server on the same machine.  Generate through a running
  SD server instead — `PY16_SD_SERVER=http://host:8188` or
  `--server URL` (`py16.artserver.ServerBackend`; ComfyUI or an
  AUTOMATIC1111-family server), now the primary generation path.
  The local path keeps working for existing workflows and emits a
  `DeprecationWarning` when constructed (including `pick_backend`
  auto-fallback); `py16 art sd --check` and `--backend` help label
  it deprecated.  Removal in a future release.

### Added

- **`docs/game_dev_practices.md`**: first-shot checklists for game
  graphics, distilled from building the Kitty Escape demo.  Covers how
  sprites work (one master sheet, transparency sentinel, multi-slot
  cels, facing convention), walk/run animation (sdxl img2img anchor
  chains for character identity, explicit gait phases + denoise for
  real strides — never independent per-frame generation), tiles
  (seamless full-bleed prompts, no outlines, crop the generator's
  backdrop margin; one-way ladder/platform tiles need the prev-feet
  guard or characters ratchet up the column), and verification
  (contact-sheet QA, score_frame as hint-only, scripted input-injection
  bots playing the real loop, `--hashes` determinism).  Plus a table of
  engine seams each rule works around.
- **SD-server interoperability**: `py16 art sd --server http://host:8188`
  (or `PY16_SD_SERVER`) generates through the user's own Stable Diffusion
  server — ComfyUI or AUTOMATIC1111-family (A1111, SD.Next, Forge) —
  auto-detected, auto-checkpoint, no models or venv downloaded for py16.
  Full feature parity at the same seams: txt2img, img2img identity
  anchoring, and `anchor: "pose"` via the server's ControlNet+openpose
  (server-side preprocessing when its nodes exist, bring-your-own-skeleton
  fallback otherwise). The bundled local driver and fake backend remain
  first-class equals; `py16 art sd --check` reports all three paths and
  how to enable each. API failures name the server URL and endpoint.
- **Pose anchor (`anchor: "pose"`)**: the documented ControlNet+IP-Adapter
  upgrade seam is real. Frame 0 = txt2img; frame *i*>0 = ControlNet
  OpenPose conditioned on a DWPose skeleton extracted from
  `driving[min(i, len-1)]`, with IP-Adapter identity anchoring to
  frame 0. `py16 art sd --anchor pose --driving IMG [IMG...]`;
  reproducible (frame *i* = seed+*i*, run-twice byte-identical).
  Models (all Apache-2.0, provenance in `docs/art_sd_models.md`):
  xinsir/controlnet-openpose-sdxl-1.0, h94/IP-Adapter, DWPose weights.
- **Boundary flattening for generated art**: the sdxl downscale is now
  median-smoothed, majority-vote block-merged, and color-clustered
  (≤8 tones) instead of nearest-neighbor — dither stipple and
  glyph-like decoration no longer survive into the palette quantizer,
  so sprites come out as flat pixel-art regions.

- **Art-pipeline Phase 3: the SD bridge.** `py16 art sd` CLI generates
  real art locally: `pixel-sprite-diffusion` (MIT, native 16x16 props)
  or SDXL + `pixel-art-xl` LoRA (64x64 characters) through a diffusion
  subprocess (`scripts/art_sd_driver.py`, env `PY16_SD_VENV`), then a
  deterministic post-process in fixed order — background removal →
  grid snap → palette quantize — landing palette-exact at the existing
  seams: `sheet.png`, `.p16img`, `.p16canvas`, or a data-first `.p16`
  cart with an `anims` walk-cycle entry. Frame batches are reproducible
  (frame *i* = seed+*i*; SDXL identity anchoring via img2img). Pipeline
  lives in `py16.artgen` (`FakeBackend` for CI); models + licenses in
  `docs/art_sd_models.md`.
- **Art-pipeline: agent-integrated asset authoring** (branch `art-pipeline`).
  Cart API: `sprite()` string-literal sprite painting; named animations
  (`anim_set`/`anim_frame`/`anim`/`anim_get`/`anim_del`, stored in the
  additive `anims` cart/snapshot key); note-string SFX authoring
  (`notes`, `sfx_from_notes`), patch/pattern/track installers
  (`set_sfx_patch`, `set_music_pattern`, `set_music_track`), mixer-free
  PCM render + WAV export (`render_sfx_pcm`, `sfx_write_wav`), and
  `sample_set`. `music()` gained a real `fade_ms` fade-out (was dead).
  `load_spritesheet` now quantizes against the effective palette
  (incl. `pal_rgb` deltas) and works headless.
- **MCP agent surface 9 → 19 tools**: `cart_save`, `sprite_set`,
  `sprite_fill`, `sheet_import_png`, `sheet_export_png`, `anim_set`,
  `sfx_set` (dict or `notes_text`), `music_set`, `sfx_render_preview`
  (WAV artifact), `sample_set`. `state_set` denied roots unchanged.

### Fixed

- `docs/modding.md` claimed sample PCM "stays beside the cart"; samples
  have always been base64-embedded in the `.p16` JSON.

### Known differences

- `sfx_write_wav`/`render_sfx_pcm` previews use unrounded pitch and cell
  durations, while live playback rounds through its sound cache (2 Hz /
  5 ms). A preview WAV can differ from what is audibly played by that
  much — pre-existing cache behavior, unchanged.

## [1.2.1] - 2026-12-27

Includes everything from 1.2, which was only available on GitHub.

**Installation:** `pypdf` is now a required dependency, so a plain
`pip install py-16` can play PDF carts.

### Added

- PDF manual spans as many pages as it needs: long lines are word-wrapped,
  a full page continues on the next one, pages are numbered
  ("MANUAL (2/3)", "MANUAL PAGE 2 OF 3")
- `# @page` inside the `@manual` block forces a page break
- Manual images: new **MANUAL** tab in the PDF editor (F7) for up to 16
  images per cart, embedded in the cart (`meta.manual_images`)
  - add via path + Enter, drag & drop onto the window, or **Ctrl+G** to
    add the current game frame as a screenshot
  - per-image caption (printed below the image), reorder with left/right,
    remove with Del, live preview
  - large images are downscaled / stored as JPEG automatically
    (max ~300 KB each), transparent areas become white
- `# @image 2`, `# @image name.png` and `# @image 2 50%` place a manual
  image inside the `@manual` block; images that are not placed are
  appended at the end of the manual under "IMAGES"
- Pixel-art images and screenshots are upscaled with nearest neighbour
  in the PDF, so they stay crisp
- PDF editor shows the manual's page and image count and warns about
  `@image` references that point to no image
- Drag & drop of image files in the PDF editor: on the IMAGE tab the
  file becomes the cover image, on all other tabs a manual image
- PDF editor text fields: **Ctrl+V** pastes, **Ctrl+Backspace** clears
  the field, **Enter** in an image path field loads the image

### Changed

- PDF editor text input follows the keyboard layout (pygame TEXTINPUT),
  so `/`, `:`, `\`, `~` and umlauts can be typed on non-US keyboards
  such as German QWERTZ
- PDF editor tabs: **Tab / Shift+Tab** switch tabs everywhere; **Q/W**
  only switch tabs outside text fields (they can now be typed in title,
  author, paths and captions)
- The PDF editor grabs a fresh game frame every time it is opened
  (before: only the first time per cart)

### Fixed

- `py16 cart.pdf` and `py16 cart.p16` start again from the command line. The cart
  was loaded before the engine was initialized, which crashed for every cart.
- A cart started with `run_cart()` before the code editor was ever opened no longer
  fails with "CART NEEDS update() AND draw() FUNCTIONS".
- README pictures and project links work on PyPI
- Cover style "screenshot" showed the PDF editor itself instead of the
  game when saving with Ctrl+S inside the PDF editor
- Manual text that did not fit on one page was cut off silently
- AltGr (reported as Ctrl+Alt on Windows) no longer triggers PDF editor
  shortcuts

## [1.1.0] - 2026

second public release.

### Added

- 256x224 engine running at 60 FPS
- 256-color freely-assignable palette
- 256x256 sprite sheet (1024 sprites of 8x8) with multi-cel sprites and flipping
- 128x128 tile map with multi-layer rendering via sprite flags
- 8-channel audio system with 4 waveforms (Square, Triangle, Saw, Noise)
- Per-SFX-patch ADSR envelope (attack, decay, sustain, release)
- Pulse-width modulation for square waves (12.5%, 25%, 50%, 75%)
- SFX patches with tracker effects: slide, vibrato, drop, fade in/out,
  arpeggio fast/slow
- Music tracks built from pattern sequences, plays in background
- Built-in sprite editor (F1) with mouse pixel painter
- Map editor (F2) with scrollable map view and tile picker
- SFX editor (F3) with tracker grid, piano keyboard, and ADSR/PW panel
- Music editor (F4) for pattern and track composition
- Code editor (F6) with cursor, selection, clipboard, undo/redo, search,
  auto-indent
- Live reload (F9) for cart code without program restart
- `.p16` cart format (JSON with base64 sheet)
- `.pdf` cart format with cover, manual, asset overview and code listing -
  game cart and manual in one file
- Manual sections extracted from `# @manual ... # @end` comments
- BIOS screen with cart list, power menu, config management
- Auto-boot cart with countdown
- Cart stack (`run_cart`, `push_cart`, `pop_cart`) for runtime cart switching
- PDF cover previews in the boot-cart browser (with cache)
- Fullscreen mode (F11) with automatic scaling and letterboxing
- Linux power commands (poweroff/reboot) configurable
- Example boot cart with cover browser in 2x3 grid
- PDF metadata editor (F7) with live cover preview, color/font/image
  customization
- Demo cart with platformer, parallax, multi-layer map, sound demos

### Known limitations

- Cart code runs without sandbox - only load trusted carts
- Audio effects are simulated tick-by-tick, not streaming-smooth
  (16-bit character)
- Code editor displays lowercase letters as uppercase glyphs (original
  case is preserved in storage)

### Added (2027-01-02)

- **`py16.artpipe`** - the generic game-art pipeline, extracted
  from the Kitty Escape generator.  A game supplies a MANIFEST
  (`ASSETS`/`ENDINGS`/`NAME`/optional `ASSETS_DIR`) and gets:
  layered generation (keyframe + Wan I2V + post-chain) with every
  layer persisted for audit (`--audit N --depth N`, `--replay
  --from/--layer`), the CLIP semantic judge (`--describe`,
  `--negate` -> persisted negatives), auto-iteration, QA report +
  GIF gallery.  `games/kitty_art.py` is the manifest pattern.
  Probe scripts ship in `py16/scripts/` (CLIP + pose gait).
