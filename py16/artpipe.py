#!/usr/bin/env python3
"""Kitty Escape - art generator (pre-bake all game art from local SD).

=====================================================================
THE PROCESS (documented here, in code, by request)
=====================================================================
The technique is the one that produced the engine's own hero demo,
``py16/docs/skull_candle.gif``: **start with a LARGE image and make it
smaller**.  Concretely, for every sprite in this game:

  1. RIGHT MODEL FOR THE JOB.  Three content classes:
       * ANIMATED CHARACTERS (cat, human) -> ``model="sdxl"``
         (Pony V6 XL base + nerijs/pixel-art-xl LoRA) with img2img
         ANCHORING, because animation frames must be the SAME
         character in different poses.  psd16 frames are independent
         generations (probed: a 4-frame 'run cycle' came back as four
         different cats sitting still; a 2-frame walk as two different
         people) - fine for a heart icon, useless for a walk cycle.
       * STATIC PROPS + TILES (items, traps, gate, tiles, decor) ->
         ``model="psd16"``.  On the SERVER this means: the pinned
         Pony checkpoint + the ", pixel art" style suffix
         (artserver._MODEL_SUFFIX).  Server facts learned 2026-12-31:
         (a) the server samples AT the request latent size - small
         requests are noise, so everything renders at >=512 and
         reduce_frame (step 5) shrinks it (the old local driver hid
         this: it always rendered 1024^2 internally); (b) checkpoint
         auto-pick for psd16 is 'else the first entry' - on this box
         that was a PHOTO-REALISTIC checkpoint (props came back as
         photo mush), so always PIN the checkpoint (ponyDiffusionV6XL
         here); (c) the old psd16 sampling profile (steps 32 / cfg
         1.5) is LCM tuning for the deprecated local ONNX runtime and
         renders washed-out mush on Pony - one profile everywhere:
         steps 40 / cfg 6.5; (d) 'game character sprite' wording
         makes Pony draw literal SPRITE SHEETS (a 2x2 grid of cats) -
         say 'single character cartoon illustration', and keep
         'sprite sheet' in the global negatives.  Pony also drifts
         object prompts into anime figures at small sizes (probed:
         'heart icon' -> anime girl, 'building window' -> girl's face).
       * ENDING SCENES -> ``model="sdxl"`` at 512 (the skull-candle
         hero's own size), reduced x2 - the skull-candle recipe:
         **start with a LARGE image and make it smaller**.  At scene
         scale SDXL's painterliness is a feature.

  2. KEYFRAME + MOTION (characters) - the MODEL makes the motion.
     The three axes (same character, same markings, different pose)
     are satisfied STRUCTURALLY, not by tuning:
       (a) ONE quality keyframe per character: txt2img with the
           pixel-art LoRA LOADED (the 'lora' request key - style is
           loaded, never prompted), gated candidate selection
           (step 3), one seed per character.  Identity + markings
           live here and are byte-stable across all animations.
       (b) MOTION comes from the video model: Wan 2.1 image-to-video
           (ServerBackend.render_video) takes the keyframe + a
           motion prompt ('a cat running to the right') and
           GENERATES a clip - the model animates the character.
           Animation frames are SAMPLED from the clip at even
           intervals.  No hand-drawn skeletons, no per-frame pose
           authoring, no denoise sweeps: those were artisanal local
           optima (user directive 2027-01-01 - the tooling must
           work unattended).
       (c) The sampled frames ride the same fixed post-chain and QA
           gate as everything else (steps 4-8).  Garbage keyframes
           yield garbage clips - the keyframe gate is what keeps
           the clip honest.
     Historical note: the ControlNet-skeleton + denoise path (anchor
     'pose' with hand-authored POSE_SKELETONS) reached only
     denoise-swept local optima (frozen at 0.6, Picasso at 0.9) and
     is DELETED.  The gait probe that measured it survives as QA.
     FACING: all prompts say 'facing right' and the game flips when
     moving left; frames that SD renders the wrong way round are
     mirrored at pack time (step 6, `flip` in the manifest) after
     visual QA.

  3. CANDIDATES + SCORING + AUTO-ITERATION.  Keyframe selection is
     GATED, not raw-scored (learned 2026-12-31): first DISQUALIFY
     candidates whose border is dirty (border_clearance below
     BORDER_GATE) - flood removal in the fixed post-chain only works
     on plain light backgrounds, and a streak/gradient that reaches
     the border survives removal and quantizes into garish palette
     blocks (the magenta-cat failure; score_frame ranked the
     streakiest render first because it measures the SUBJECT, never
     the ring).  Then DISQUALIFY multi-subject frames
     (subject_count != 1 - flood-fill blob count on alpha;
     score_frame can't see figure COUNT: a close-up figure plus a
     background one scores like one dominant subject, the 'two
     humans' failure).  Among survivors, ``score_frame`` picks the
     most subject-like frame.
     AUTO-ITERATION: when QA (step 8) rejects a frame set, the
     pipeline ITSELF regenerates with varied seed and prompt-variants
     until pass or a fixed budget is spent - zero manual calls.  The
     agent directs the API and reads the report; it never hand-tweaks
     frames (user directive 2027-01-01).  ONE judge (run_qa) serves
     both the retry loop and the final report - two judges disagreed
     once (cat_climb passed the loop, died in the report) and two is
     one too many.  Clip frames are chosen by MOTION-AWARE SAMPLING
     (motion_sample: the window maximizing frame-to-frame change,
     wrap pair included): the video model makes the motion, the
     sampler harvests the most of it.

  4. FIXED POST-PROCESS (engine order, never reversed):
     remove_background (flood from corners, binary alpha)
     -> grid_snap (recover block grid, majority vote)
     -> quantize (nearest-RGB snap to the 256-color py16 palette).
     A second, more tolerant border flood runs afterwards (4b) because
     SDXL sometimes paints a dotted frame that blocks the first
     flood's corner connectivity and leaves a visible box.

  5. MAKE IT SMALLER (everything).  Reduce from the >=512 render to
     final size with NEAREST NEIGHBOUR applied AFTER quantize -
     chained power-of-two halvings.  NN-after-quantize is the
     verified reducer (A/B 2026-12-31: BOX-average before quantize
     turns to mush).  NN steps on quantized art pick whole palette
     pixels; interpolating would smear the palette colors the
     previous stage just snapped.

  6. SHEET PACKING + TRANSPARENCY SEAM.  ``load_spritesheet`` ignores
     PNG alpha and overwrites its rect, so the game loads ONE
     pre-packed 256x256 sheet (written here) whose background IS the
     transparency sentinel: palette index 0, (0,0,0), the engine's
     default ``palt`` colorkey.  Art must not contain opaque black -
     after quantize we remap any opaque pixel that landed on index 0
     to the nearest NON-zero palette entry (the same sentinel problem
     ``artgen.write_p16img`` solves with ``opaque_skip``; critical for
     dark tiles like asphalt that quantize near black).  Frame slots
     land in ``kitty_slots.json`` so the game never hardcodes pixel
     math.  FACING normalization also happens here: frames the
     manifest lists under `flip` are mirrored before packing.

  7. ENDING SCREENS are full 256x224 scenes: generated at 512,
     reduced x2, cropped, written as standalone RGB PNGs.  The game
     swaps one in at ending time via ``load_spritesheet`` (which
     replaces the sheet rect at the origin) and blits it as one
     32x28-slot cel - documented seam from engine recon: there is no
     full-screen image API.  Scenes keep their true blacks: the game
     calls ``palt(0, False)`` while drawing an ending (making the
     sentinel opaque) so shadow black is not punched out.

  8. QA GATE - the bake EXITS NONZERO unless the frames pass
     machine checks (run_qa).  Eyeballing contact sheets shipped
     'shimmer without movement' three times; the checks measure what
     the eye kept missing:
       * MOTION: articulation = 1 - IoU of the two frames' subject
         silhouettes after centroid alignment, on JUNK-CLEANED masks
         (anisotropic opening).  Pixels changing is not motion -
         junk and sprite drift fake it (a static human pair once
         scored 0.69 'shape change' on stripe debris alone).
         Locomotion (fps>=5) needs artic >= 0.25; the measured
         split between a real stride and a frozen pose is huge
         (human stride ~0.7 vs static ~0.05-0.15).
       * STATIC/JITTER/SHIMMER verdicts name the exact failure;
         MOTION UNRELIABLE when junk is fused to the subject.
       * IDENTITY: palette-histogram L1 across a cycle catches
         'different creatures in one animation'.
       * ART: palette conformance (the 16-color GAME_PALETTE),
         coverage bounds, stripe-junk detection (long-and-thin
         fused debris that ships into the game), junk islands.
     When a metric and an image disagree, READ THE IMAGE and fix
     the metric - the masks are dumped to PNG precisely so they can
     be looked at.

  9. REPORT (the repeatable process).  One command runs the whole
     pipeline: prompt the SD server via API (steps 1-7), score the
     output's quality (step 8), score its GAIT with the pose model,
     and have a VLM LOOK at every asset and describe it - then write
     assets/QA_REPORT.md.  The report is the single artifact to
     read: one text file instead of 33 screenshots (token saving),
     and the VLM verdicts automate quality beyond one number
     ('two identical characters', 'purple dragon', 'woman in a
     yellow dress' all surface in its descriptions).

     Gait is SEMANTIC: DWPose (human) / RTMPose ap10k (animal)
     estimate joints per frame; gait = joint travel in body-
     diagonals.  Pixel deltas measure difference, not motion - junk
     and sprite drift fake them.  Measured floor: 0.02 on a frozen
     pair; stride gate 0.15 (calibrate on the first real cycle).
     Sprites defeat every DETECTOR (yolox wants photo subjects) so
     the probe (spikes/pose_gait_probe.py, ComfyUI venv) feeds the
     alpha-mask bbox straight to the pose estimator.  If the pose
     model cannot read the art (kps < 3), that is itself a QA signal
     - reported, with silhouette articulation as the fallback.
     Probe models are preinstalled (pixel-art-models/dwpose,
     pixel-art-models/animalpose); the VLM is local (ollama
     moondream).  Never blocks on downloads.

Determinism: every seed is pinned in MANIFEST.ASSETS/MANIFEST.ENDINGS below; re-running
regenerates identical art on this GPU/software stack (seed contract in
docs/art_sd_models.md sec. 3: frame i = seed+i).

Models/licenses recorded in py16/docs/art_sd_models.md (SDXL lineage:
CreativeML Open RAIL++-M - outputs commercially usable; do NOT swap
in Civitai #277680 "Sprite Shaper" without written permission).

=====================================================================
USAGE
=====================================================================
    python3 games/gen_kitty_art.py            # generate everything
    python3 games/gen_kitty_art.py --only cat # one asset group
    python3 games/gen_kitty_art.py --list     # print the manifest

Output (project-root/assets/):
    kitty_sheet.png    256x256 master sprite sheet
    kitty_slots.json   sid/size/anim map consumed by kitty_escape.py
    ending_home.png    256x224 "caught: loving home" scene
    ending_kingdom.png 256x224 "escaped: cat kingdom" scene

Needs the py16 clone (../py16 relative to this file) and a running
Stable Diffusion server (ComfyUI or AUTOMATIC1111-family).  The
ServerBackend is the generation path - set PY16_SD_SERVER=http://host:8188
(default here: http://127.0.0.1:8188).  The bundled local driver
(SubprocessBackend) is DEPRECATED upstream: it duplicates the SD
server's work - never use it for this generator.
"""

import argparse
import json
import random
import os
import sys
import time

# ---- import path fix (same quirk as games/pacman.py): the py16 clone
# ---- dir shadows the real package as a namespace stub; pin the clone
# ---- root and purge the stub.
_HERE = os.path.dirname(os.path.abspath(__file__))
for _cand in (os.path.join(_HERE, "py16"), os.path.join(_HERE, "..", "py16")):
    if os.path.isfile(os.path.join(_cand, "py16", "__init__.py")):
        sys.path.insert(0, os.path.abspath(_cand))
        break
_stale = sys.modules.get("py16")
if _stale is not None and getattr(_stale, "__file__", None) is None:
    del sys.modules["py16"]

from PIL import Image  # noqa: E402

from py16 import artgen  # noqa: E402

try:
    _NEAREST = Image.Resampling.NEAREST
except AttributeError:  # Pillow < 9.1
    _NEAREST = Image.NEAREST

ASSETS_DIR = os.path.abspath(os.path.join(_HERE, "..", "assets"))


def _set_paths(assets_dir):
    """Outputs live with the GAME (the manifest), never inside the
    tool.  The manifest may declare ASSETS_DIR; default = assets/
    next to the manifest."""
    global ASSETS_DIR, FRAMES_DIR, NEG_DIR
    ASSETS_DIR = os.path.abspath(assets_dir)
    FRAMES_DIR = os.path.join(ASSETS_DIR, "_frames")
    NEG_DIR = os.path.join(os.path.dirname(ASSETS_DIR), "_negs")

SCORE_WARN = 0.35  # score_frame floor; below this we log a warning

# ======================================================================
# MANIFEST - the art direction lives here as data.
# ======================================================================
#
# ======================================================================
# ART DIRECTION: "PICO-8 CITY" - one look, enforced structurally.
# ======================================================================
# The screenshots of bake5 looked like assets from five different
# games: rainbow noise tiles, a gray-blob cat, faces baked into
# bricks.  Root cause: artgen quantizes to the FULL py16 palette -
# 16 designed game colors (indices 0-15) FOLLOWED BY 240 raw
# RGB-cube colors.  Noisy SD renders snap to the loudest cube
# entries and no two assets share a language.
#
# The fix is structural, not prompt-level: quantize EVERY frame to
# the 16 designed entries only.  At 16-64px that is the classic
# pixel-game budget (PICO-8 ships exactly this palette).  Coherence
# is then guaranteed: the cat can only be orange-on-cream, bricks
# can only be the warm grays, the sky only the one blue.
GAME_PALETTE = artgen._live_palette()[:16]

# Shared style spine - ONE sentence, every prompt.  Keep it SHORT:
# crowded style wording drowns the subject (learned 2026-12-31).
# NOTE: NO 'cute'/'cartoon' here - on Pony V6 (booru-trained, draws
# characters by default) those words summon anime girls into heart
# icons and tiles (seen: blue-haired girl as the heart pickup,
# 2027-01-02).  Item/texture language stays neutral; character sets
# carry their own 'cute kawaii style' in their base prompts.
STYLE = ("flat color pixel art, bold simple shapes, game asset, "
         "simple background")
NEG = ("two subjects, duplicate, person, text, watermark, "
       "photorealistic, photo, 3d, blurry, noise, grid, "
       "checkerboard, dark background, frame, border")


# ---- generation constants (verified from ComfyUI /history) ----
LORA = {"name": "pixel-art-xl.safetensors",
        "strength_model": 1.0, "strength_clip": 1.0}
VIDEO_PX = 256       # clip resolution; everything is downscaled later
# video sampler steps: 20 produced camera-drift wrecks (the cat
# half-off-frame over a dark void) - under-stepped I2V guesses.
# 50 for coherent motion (user: 60 MINIMUM applies to images; the
# video model needs its own honest budget).
VIDEO_STEPS = 50
VIDEO_NEG = ("static, frozen, no movement, still frame, stop motion, "
             "duplicate, two subjects, extra limbs")
ATTEMPTS = 3         # auto-iteration budget per asset
# sampling steps: 40 left faces undercooked ("scary,
# impressionistic" = not enough passes).  60 MINIMUM (user
# directive 2027-01-02); sweep with PY16_STEPS.
IMG_STEPS = int(os.environ.get("PY16_STEPS", "60"))

# Every motion prompt gets this: a clip asked to move 'slightly'
# then measured for motion is a contradiction (cat_idle asked to sit
# STILL and failed the idle-motion gate).  Pipeline constant, not
# per-asset tuning.
MOTION_STYLE = (", walking in place like a game sprite animation, "
                "camera completely static, subject fully in frame "
                "at all times, rhythmic leg movement, side view")

VARIANTS = (         # motion-prompt variants, indexed by attempt
    "",
    ", clean bold shapes",
    ", simple flat colors, strong silhouette",
)

# ======================================================================
# PIPELINE
# ======================================================================

def reduce_frame(img, size_out, mode="nn"):
    """Process step 5: reshape to final size, power-of-two steps only,
    either direction.

    mode="nn" (default, SUBJECTS): NEAREST NEIGHBOUR after quantize -
    integer NN steps on block-quantized pixel art pick whole art
    pixels; interpolating would blend the palette colors quantize
    just snapped.  64->32, 128->64...

    mode="box" (FULL-BLEED TEXTURES): area-average BEFORE quantize.
    A 512px texture reduced 32:1 by NN samples 1 pixel per 32x32
    block = confetti (bake9 tiles); the tile wants the DOMINANT color
    of each block, which is exactly what area-averaging computes.
    Tiles are texture, not subject: the smoothness is the point.

    Up (psd16 art): 16->32/64 - lossless block doubling, the
    .p16img 2x2-block convention."""
    w = img.size[0]
    if img.size[0] != img.size[1]:
        raise ValueError(f"reduce_frame: non-square {img.size}")
    if w == size_out:
        return img
    lo, hi = min(w, size_out), max(w, size_out)
    if hi % lo or (hi // lo) & (hi // lo - 1):
        raise ValueError(
            f"reduce_frame: {img.size} -> {size_out} is not a "
            f"power-of-2 reshape; fix the manifest's sizes instead")
    step = 2 if size_out > w else 0  # 0 marks halving
    while w != size_out:
        w = w * 2 if step else w // 2
        img = img.resize((w, w),
                         _NEAREST if mode == "nn" else Image.BOX)
    return img


def strip_bg_again(img, tolerance=45):
    """Process step 4b: belt-and-braces border flood.  SDXL sometimes
    paints a dotted frame around the subject; the engine's first flood
    (corner-color connectivity, tolerance 32) can be blocked by it and
    leave a box.  This re-floods opaque pixels near the border ring's
    modal color with a wider tolerance.  Only ever removes -> alpha 0;
    never paints."""
    rgba = img.convert("RGBA")
    w, h = rgba.size
    if w < 3 or h < 3:
        return rgba        # too small for a ring - nothing to flood
    px = rgba.load()
    counts = {}
    ring = []
    for x in range(w):
        ring += [(x, 0), (x, 1), (x, h - 1), (x, h - 2)]
    for y in range(h):
        ring += [(0, y), (1, y), (w - 1, y), (w - 2, y)]
    for x, y in ring:
        r, g, b, a = px[x, y]
        if a:
            counts[(r, g, b)] = counts.get((r, g, b), 0) + 1
    if not counts:
        return rgba
    cr, cg, cb = max(counts, key=counts.get)
    tol2 = tolerance * tolerance

    def near(x, y):
        r, g, b, a = px[x, y]
        return a and ((r - cr) ** 2 + (g - cg) ** 2 + (b - cb) ** 2) <= tol2

    seen = bytearray(w * h)
    stack = [(x, y) for x in range(w) for y in (0, h - 1)]
    stack += [(x, y) for y in range(h) for x in (0, w - 1)]
    while stack:
        x, y = stack.pop()
        i = y * w + x
        if seen[i]:
            continue
        seen[i] = 1
        if not near(x, y):
            continue
        px[x, y] = (0, 0, 0, 0)
        if x > 0:
            stack.append((x - 1, y))
        if x < w - 1:
            stack.append((x + 1, y))
        if y > 0:
            stack.append((x, y - 1))
        if y < h - 1:
            stack.append((x, y + 1))
    return rgba


def remap_opaque_off_index0(img, palette):
    """Process step 6: opaque pixels must not land on palette index 0
    (0,0,0) - it is the sheet's transparency sentinel (engine default
    palt colorkey).  artgen.write_p16img solves the same problem with
    opaque_skip; sheets have no such switch, so we do it here: every
    opaque near-black pixel is remapped to its nearest NON-zero palette
    entry (dark tiles like asphalt depend on this)."""
    rgba = img.convert("RGBA")
    p0 = tuple(palette[0][:3])
    out = []
    cache = {}
    for r, g, b, a in rgba.getdata():
        if a and (r, g, b) == p0:
            alt = cache.get(p0)
            if alt is None:
                best, bd = p0, 1 << 30
                for idx, (pr, pg, pb) in enumerate(palette):
                    if idx == 0:
                        continue
                    d = (r - pr) ** 2 + (g - pg) ** 2 + (b - pb) ** 2
                    if d < bd:
                        bd, best = d, (pr, pg, pb)
                alt = best
                cache[p0] = alt
            out.append((alt[0], alt[1], alt[2], a))
        else:
            out.append((r, g, b, a))
    rgba.putdata(out)
    return rgba


NEG_DIR = os.path.join(os.path.dirname(ASSETS_DIR), "_negs")


def load_negs(name):
    """CLIP-driven accumulated negatives (see --negate): misreadings
    ('this heart looks like a potion') become negative tags so the
    next render loses the wrong reading.  Persisted per asset -
    the loop must survive across runs."""
    try:
        with open(os.path.join(NEG_DIR, name + ".json")) as f:
            return [str(x) for x in json.load(f)]
    except (OSError, ValueError):
        return []


# Words that make a booru-trained model draw a picture OF the
# concept instead of the thing: 'run cycle' -> a sprite-sheet
# illustration of a run cycle (two identical cats, 2027-01-02;
# 'sprite' did the same earlier).  The image prompt must describe
# THE THING, never the artifact around it.
PROMPT_BANNED = ("cycle", "sprite", "sheet", "sequence",
                 "storyboard", "frames")


def guard_prompt(text):
    hits = [w for w in PROMPT_BANNED if w in str(text).lower()]
    if hits:
        raise ValueError(
            f"prompt contains sprite-sheet trigger word(s) {hits}: "
            f"{text!r} - a booru model will draw the CONCEPT (an "
            f"illustration of a run cycle = two cats), not the "
            f"thing.  Describe the subject's pose instead.")
    return text


def _request(spec, frames, suffix=None, seed=None, denoise=None,
             prompt=None):
    model = spec.get("model", "sdxl")
    guard_prompt(prompt if prompt is not None else spec["prompt"])
    neg = NEG + ((", " + spec["neg"]) if spec.get("neg") else "")
    extra_negs = load_negs(spec["name"])
    if extra_negs:
        neg += ", " + ", ".join(extra_negs)
    # RENDER LARGE, then make it smaller (step 5) - on the SD server
    # this is MANDATORY, not a preference: the server samples at the
    # request latent size, and SDXL below ~512 is noise.  (The old
    # local driver hid this: it always rendered 1024^2 internally and
    # downscaled.)  size_out is reached by reduce_frame afterwards.
    gen = max(int(spec["size_gen"]), 512)
    # One sampling profile for the server: every checkpoint on it is
    # a Pony-class SDXL model.  The old psd16 split (steps 32 / cfg
    # 1.5) was LCM tuning for the deprecated local ONNX runtime; at
    # cfg 1.5 Pony renders washed-out mush.
    _seed = seed if seed is not None else spec.get("seed")
    # -1 = 'random' is the A1111 convention; ComfyUI takes seeds
    # literally, so translate here (None or -1 -> a fresh roll)
    if _seed is None or int(_seed) == -1:
        _seed = random.randrange(2 ** 31)   # fresh roll every run
    req = dict(
        model=model,
        prompt=prompt if prompt is not None else spec["prompt"],
        negative=neg,
        width=gen, height=gen,
        frames=frames, seed=_seed,
        steps=IMG_STEPS, cfg=6.5,
        lora=LORA,               # style is LOADED, never prompted
        anchor="img2img" if frames > 1 else "none")
    if suffix is not None:
        req["frame_suffix"] = suffix
    if denoise is not None:
        req["denoise"] = float(denoise)
    return req


def fill_frame(fr):
    """Crop the uniform backdrop margin off a full-bleed tile and
    re-fill the frame with its texture (process step 6b).  psd16
    renders art centered on a backdrop; that margin is exactly the
    'small space between tiles' seen in-game.  Finds the bbox of
    pixels that differ from the border-ring color, crops to it, and
    nearest-resizes back to full size."""
    rgba = fr.convert("RGBA")
    w, h = rgba.size
    px = rgba.load()
    # modal border-ring color = the backdrop to crop away
    counts = {}
    ring = [(x, 0) for x in range(w)] + [(x, h - 1) for x in range(w)]
    ring += [(0, y) for y in range(h)] + [(w - 1, y) for y in range(h)]
    for x, y in ring:
        p = px[x, y][:3]
        counts[p] = counts.get(p, 0) + 1
    if not counts:
        return fr
    bg = max(counts, key=counts.get)
    tol2 = 24 * 24
    x0, y0, x1, y1 = w, h, -1, -1
    for y in range(h):
        for x in range(w):
            r, g, b = px[x, y][:3]
            if ((r - bg[0]) ** 2 + (g - bg[1]) ** 2
                    + (b - bg[2]) ** 2) > tol2:
                x0, y0 = min(x0, x), min(y0, y)
                x1, y1 = max(x1, x), max(y1, y)
    if x1 < x0 or (x0, y0, x1, y1) == (0, 0, w - 1, h - 1):
        return fr
    return rgba.crop((x0, y0, x1 + 1, y1 + 1)).resize((w, h), _NEAREST)


BORDER_GATE = 0.98   # border must be essentially clean: flood-based
                     # bg removal only works on an isolated subject


def border_clearance(img):
    """Distance from the subject's bbox to the nearest image edge,
    in units of 5% of min(w, h), clipped to 1.0 (clean candidates
    read 1.00 in the gated-pick rows).  A subject touching or
    bleeding along the border breaks the flood removal in the fixed
    post-chain - candidates below BORDER_GATE are disqualified
    (process step 3).  Subject = any pixel that is not near-white
    and not near-gray (SDXL 'white' is noisy off-white ~240)."""
    rgb = img.convert("RGB")
    w, h = rgb.size
    px = rgb.load()
    xs, ys = [], []
    for y in range(h):
        for x in range(w):
            r, g, b = px[x, y]
            if min(r, g, b) < 200 or max(r, g, b) - min(r, g, b) > 40:
                xs.append(x)
                ys.append(y)
    if not xs:
        return 0.0
    m = min(min(xs), min(ys), w - 1 - max(xs), h - 1 - max(ys))
    return min(1.0, m / max(1.0, 0.05 * min(w, h)))


def subject_count(fr):
    """Flood-fill blob count on alpha, min 1% area each (process
    step 3): a frame with 0 or 2+ subjects is disqualified."""
    comps = _alpha_components(fr)
    total = fr.size[0] * fr.size[1]
    return sum(1 for c in comps if len(c) >= 0.01 * total)


def render_candidates(req, backend, cand, frame_i=0):
    """cand raw renders at req['seed']+10000*c -> [(seed, raw)].
    The FIRST images SD makes - layer 1 of the pipeline."""
    base = int(req["seed"])
    out = []
    for c in range(cand):
        r = dict(req, seed=base + 10000 * c)
        raws = backend.render(r)
        out.append((base + 10000 * c,
                    raws[min(frame_i, len(raws) - 1)]))
    return out


def pick_candidate(cands, keep_bg, spec=None):
    """GATED rank (process step 3) over [(seed, raw)] -> the winner.
    Dirty-border and multi-subject candidates are disqualified
    first, then - when a spec is given - the CLIP family score
    decides (the image must READ AS the intended thing), with
    score_frame as tie-break.  Returns (frame, seed, rows)."""

    def finish(raw):
        # the engine's fixed chain on one raw render (artgen.generate
        # would re-render; the chain is public: bg -> snap -> quantize)
        img = artgen.remove_background(raw, keep_bg=keep_bg)
        img = artgen.grid_snap(img)
        return artgen.quantize(img, palette=GAME_PALETTE)

    best = None          # (rank, chosen_seed, frame)
    rows, finished, metas = [], [], []
    for seed, raw in cands:
        clear = border_clearance(raw)
        fr = finish(raw)
        score = artgen.score_frame(fr)
        nsubj = subject_count(fr) if not keep_bg else 1
        dq = clear < BORDER_GATE or nsubj != 1
        finished.append(fr)
        metas.append((seed, dq, score))
    fams = ([(0.0, 0.0, 0.0, False)] * len(finished) if spec is None
            else clip_family_scores(finished, spec))
    for i, ((seed, dq, score),
            (rank_s, fam, pose_m, artifact)) in enumerate(
                zip(metas, fams)):
        dq = dq or artifact
        rows.append(f"#{i} fam={fam:.2f} pose={pose_m:+.2f} "
                    f"score={score:.2f}"
                    + (" ARTIFACT" if artifact else "")
                    + (" DQ" if dq and not artifact else ""))
        rank = (-2 if artifact else (-1 if dq else 0), rank_s, score)
        if best is None or rank > best[0]:
            best = (rank, seed, finished[i])
    return best[2], best[1], ", ".join(rows)


def gated_pick(req, backend, keep_bg, cand, frame_i=0):
    """render_candidates + pick_candidate (compat wrapper)."""
    return pick_candidate(
        render_candidates(req, backend, cand, frame_i), keep_bg)


# =====================================================================
# LAYERED OUTPUT PIPELINE (auditable, replayable)
# =====================================================================
# Every asset's generation is an ordered list of named LAYERS, each a
# fn(ctx, frames) -> frames.  PRODUCTION (generate_asset) and
# DIAGNOSIS (--audit / --replay) walk the SAME list - the audit IS
# the pipeline, so it cannot lie about it.  --audit persists every
# layer to assets/_audit/<name>/<NN>_<layer>/ and lets CLIP describe
# the image at that depth; --replay re-runs any pure layer on saved
# inputs WITHOUT re-paying the layers before it: isolate what is
# broken instead of running the complete pipeline over and over.
#
#   video assets:  keyframe_cands -> keyframe -> clip_raw -> sampled
#                  -> [stripped] -> quantized -> remapped -> final
#   static assets: sd_cands -> sd_pick -> (same post chain;
#                  fill sets: filled -> [stripped] -> reduced ->
#                  quantized -> final)
#
#   python3 gen_kitty_art.py --audit cat_run              # all layers
#   python3 gen_kitty_art.py --audit cat_run --depth 2    # first 2
#   python3 gen_kitty_art.py --replay cat_run --from quantized
#   python3 gen_kitty_art.py --replay cat_run --layer stripped

import glob as _glob


def _stg_kf_cands(ctx, frames):
    """txt2img candidates - the FIRST images SD makes (4 raw)."""
    spec = ctx["spec"]
    req = _request(spec, frames=1, seed=spec["seed"],
                   prompt=spec["prompt"])
    ctx["kf_req"] = req
    cands = render_candidates(
        req, ctx["backend"], spec.get("anchor_candidates", 4))
    ctx["kf_cands"] = cands
    return [raw for _seed, raw in cands]


def _stg_kf_pick(ctx, frames):
    """Gated rank -> THE keyframe (identity anchor)."""
    fr, chosen_seed, rows = pick_candidate(ctx["kf_cands"],
                                           keep_bg=False,
                                           spec=ctx["spec"])
    print(f"    keyframe [{rows}] -> seed {chosen_seed}", flush=True)
    return [fr]


def _stg_clip(ctx, frames):
    """Wan image-to-video: the keyframe + motion prompt -> clip.
    The MODEL animates (step 2)."""
    spec = ctx["spec"]
    n = int(spec.get("frames", 2))
    # clip length: 4k+1 frames; idle-tier sets (fps<5) get a longer
    # clip so motion_sample has more range to harvest from
    length = (9 if spec.get("fps", 1) < 5 else 5) if n <= 2 else 25
    return list(ctx["backend"].render_video({
        "prompt": (str(spec["motion"]) + MOTION_STYLE
                   + VARIANTS[ctx["variant"] % 3]),
        # VIDEO negatives: Wan ignores image-junk words; what makes
        # it freeze a pose is missing motion words.  'static' et al
        # + the clip-vision conditioning = the legs finally cycle.
        "negative": VIDEO_NEG + ((", " + spec["neg"])
                                 if spec.get("neg") else ""),
        "width": VIDEO_PX, "height": VIDEO_PX,
        "length": length,
        "seed": int(spec["seed"]) + 1000 * ctx["variant"],
        "steps": VIDEO_STEPS, "cfg": 6.0,
        "start_image": frames[0],
    }))


def center_subject(fr):
    """Translate so the alpha-bbox center sits at the canvas center.
    Wan walks the subject ACROSS the frame; a sprite cycle must be
    the subject walking IN PLACE.  Both axes: for game sprites the
    motion lives in the pose, the game moves the position."""
    from PIL import ImageChops
    bbox = fr.split()[-1].getbbox()
    if not bbox:
        return fr
    cx = (bbox[0] + bbox[2]) / 2
    cy = (bbox[1] + bbox[3]) / 2
    dx = int(round(fr.size[0] / 2 - cx))
    dy = int(round(fr.size[1] / 2 - cy))
    return fr.transform(fr.size, Image.AFFINE,
                        (1, 0, -dx, 0, 1, -dy),
                        resample=Image.NEAREST)


def _stg_sample(ctx, frames):
    """Sanity filter + motion-aware pick over RAW clip frames.  The
    metrics mirror the downstream chain exactly (same transforms), so
    the sampler judges what the judge will see."""
    spec = ctx["spec"]
    n = int(spec.get("frames", 2))

    def mirror(fr):
        # must match the downstream chain ORDER exactly
        fr = center_subject(strip_bg_again(fr))
        fr = reduce_frame(fr, spec["size_out"], mode="box")
        fr = artgen.quantize(fr, palette=GAME_PALETTE)
        return remap_opaque_off_index0(fr, GAME_PALETTE)

    mets = [mirror(f) for f in frames]
    valid = [i for i, f in enumerate(mets) if _frame_ok(f)]
    if len(valid) < n:
        print(f"    {spec['name']}: only {len(valid)}/{len(mets)} "
              f"clip frames are sane - sampling all", flush=True)
        valid = list(range(len(mets)))
    # IDENTITY-GATED motion sampling (lesson 2027-01-02: the
    # motion-maximizer picked the fast-moving DEGRADED frames of a
    # long clip - motion-rich != identity-good).  Keep the frames
    # that still READ AS the subject, then maximize motion among
    # those.
    if spec.get("motion") and len(valid) > n:
        scores = clip_family_scores([mets[i] for i in valid], spec)
        keep = [i for i, s in zip(valid, scores)
                if not s[3] and s[1] >= 0.15]
        if len(keep) >= n:
            print(f"    {spec['name']}: identity filter kept "
                  f"{len(keep)}/{len(valid)} clip frames", flush=True)
            valid = keep
    pick = motion_sample([mets[i] for i in valid], n)
    idx = [valid[i] for i in pick]
    print(f"    {spec['name']}: sampled {idx} of {len(frames)} clip "
          f"frames (variant {ctx['variant']})", flush=True)
    return [frames[i] for i in idx]


def _stg_sd_cands(ctx, frames):
    """psd16 props/tiles: raw candidates for each output frame -
    the FIRST images SD makes for this asset."""
    spec = ctx["spec"]
    entries = list(spec.get("frames", [])) or ["cartoon illustration"]
    base = spec["seed"] + 1000 * ctx["variant"]
    # SAME seed for every entry of a static set: different seeds
    # gave tuna two different cans (identity L1 1.37).  Identity
    # by construction, same rule as the character keyframe.
    seeds = spec.get("seeds") or [base] * len(entries)
    groups, out = [], []
    for i, frag in enumerate(entries):
        prompt = (frag if "pixel art" in frag
                  else frag + ", " + STYLE) + VARIANTS[ctx["variant"] % 3]
        req = _request(spec, frames=1, seed=seeds[i], prompt=prompt)
        cands = render_candidates(
            req, ctx["backend"], spec.get("anchor_candidates", 1))
        groups.append(len(cands))
        out += [raw for _seed, raw in cands]
    ctx["sd_groups"] = groups
    return out


def _stg_sd_pick(ctx, frames):
    """Gated rank per output frame -> the picked renders."""
    spec = ctx["spec"]
    groups = ctx.get("sd_groups") or [len(frames)]
    out, i = [], 0
    for g in groups:
        fr, _seed, rows = pick_candidate(
            [(0, f) for f in frames[i:i + g]],
            keep_bg=spec.get("keep_bg", False), spec=spec)
        if g > 1:
            print(f"    {spec['name']}[{len(out)}] [{rows}]",
                  flush=True)
        out.append(fr)
        i += g
    return out


def _stg_filled(ctx, frames):
    return [fill_frame(f) for f in frames]


def _stg_stripped(ctx, frames):
    spec = ctx["spec"]
    if spec.get("keep_bg", False):
        return list(frames)
    out = [center_subject(strip_bg_again(f)) for f in frames]
    # score BEFORE reducing: score_frame needs a subject-sized image
    # (it misfires on final-size frames)
    if spec.get("model", "sdxl") == "sdxl":
        for fr in out:
            score = artgen.score_frame(fr)
            if score < SCORE_WARN:
                print(f"    WARN score_frame={score:.2f} on a frame "
                      f"of {spec['name']} (threshold {SCORE_WARN}) - "
                      f"consider regenerating with --only "
                      f"{spec['group']}", flush=True)
    return out


def _stg_reduced_box(ctx, frames):
    return [reduce_frame(f, ctx["spec"]["size_out"], mode="box")
            for f in frames]


def _stg_quantized(ctx, frames):
    return [artgen.quantize(f, palette=GAME_PALETTE) for f in frames]


def _stg_remapped(ctx, frames):
    return [remap_opaque_off_index0(f, GAME_PALETTE) for f in frames]


def _stg_remap_final(ctx, frames):
    """fill-set last layer: palette index remap at final size."""
    return _stg_remapped(ctx, frames)


def _stg_reduce_final(ctx, frames):
    """subject-set last layer: score warn + reduce to size_out."""
    spec = ctx["spec"]
    for fr in frames:
        if (spec.get("model", "sdxl") == "sdxl"
                and not spec.get("keep_bg", False)):
            score = artgen.score_frame(fr)
            if score < SCORE_WARN:
                print(f"    WARN score_frame={score:.2f} on a frame "
                      f"of {spec['name']} (threshold {SCORE_WARN}) - "
                      f"consider regenerating with --only "
                      f"{spec['group']}", flush=True)
    return [reduce_frame(f, spec["size_out"]) for f in frames]


def pipeline_for(spec):
    """The ordered (layer_name, fn) layers for one asset.  BOTH the
    generator and the audit walk this list - one pipeline."""
    if spec.get("model", "sdxl") != "sdxl":
        head = [("sd_cands", _stg_sd_cands),
                ("sd_pick", _stg_sd_pick)]
    else:
        head = [("keyframe_cands", _stg_kf_cands),
                ("keyframe", _stg_kf_pick),
                ("clip_raw", _stg_clip),
                ("sampled", _stg_sample)]
    tail = []
    if spec.get("fill"):
        tail.append(("filled", _stg_filled))
        if not spec.get("keep_bg", False):
            tail.append(("stripped", _stg_stripped))
        tail += [("reduced", _stg_reduced_box),
                 ("quantized", _stg_quantized),
                 ("final", _stg_remap_final)]
    else:
        # SUBJECT chain order matters (layered audit 2027-01-02):
        # quantize at 256 then 8:1 nn-subsample turned a cat into a
        # fox then a dog.  Reduce with AREA-AVERAGING first (each
        # output pixel = its block's dominant color), THEN snap to
        # the palette - the fill path proved this order.
        if not spec.get("keep_bg", False):
            tail.append(("stripped", _stg_stripped))
        tail += [("reduced", _stg_reduced_box),
                 ("quantized", _stg_quantized),
                 ("final", _stg_remap_final)]
    return head + tail


def _layer_dir(outdir, idx, name):
    d = os.path.join(outdir, f"{idx:02d}_{name}")
    os.makedirs(d, exist_ok=True)
    return d


def _load_layer(outdir, name):
    hits = sorted(_glob.glob(os.path.join(outdir, f"*_{name}",
                                          "frame_*.png")))
    if not hits:
        raise FileNotFoundError(
            f"no saved layer {name!r} under {outdir} - run --audit "
            f"first (layers are persisted there)")
    return [Image.open(h).convert("RGBA") for h in hits]


def negate_misreads(name, frames, spec):
    """The second half of the loop: CLIP's top labels that are NOT
    the intended reading get appended to the asset's persisted
    negatives.  Next render gets them as negative tags - if we ask
    for a dog and get a robot dog, we say 'robot' and re-render
    BEFORE wasting a video run on it."""
    (top, _res) = describe_text(frames)
    verb = name.rsplit("_", 1)[-1]
    fam, pos, opp = _clip_texts(spec.get("group", "cat")
                                if spec.get("group") != "prop"
                                else "item",
                                POSE_FAMILY.get(verb))
    # intended = ONLY what this asset should read as (family +
    # pose).  A shared allow-list would make some misreads
    # unnegatable ('potion' is intended for a potion, a MISREAD for
    # the heart) - the spec decides, not a global list.
    intended = set(fam) | set(pos) | set(opp)
    misreads = [t for t, s in top
                if t not in intended and s >= 0.03]
    if not misreads:
        print(f"[negate] {name}: no misreads in top labels - "
              f"nothing to add")
        return []
    os.makedirs(NEG_DIR, exist_ok=True)
    path = os.path.join(NEG_DIR, name + ".json")
    have = load_negs(name)
    add = [t.replace("a ", "").replace("an ", "")
           for t in misreads if t not in have]
    with open(path, "w") as f:
        json.dump(have + add, f, indent=1)
    print(f"[negate] {name}: added {add} -> {os.path.relpath(path)}")
    return add


def run_pipeline(spec, backend, variant=0, audit=False, depth=None,
                 from_stage=None, only_stage=None):
    """Walk the layer list.  Production: audit=False -> just the
    final frames.  Audit modes persist every layer + CLIP-describe
    it; --from re-runs layers from a saved point; --only re-runs one
    layer from its saved inputs."""
    spec = dict(spec)
    if spec.get("seed") is None or int(spec.get("seed", 0)) == -1:
        spec["seed"] = random.randrange(2 ** 31)  # one fresh roll
    stages = pipeline_for(spec)
    names = [n for n, _ in stages]
    outdir = os.path.join(ASSETS_DIR, "_audit", spec["name"])
    ctx = {"spec": spec, "backend": backend, "variant": variant}
    frames = None
    report = []
    for i, (name, fn) in enumerate(stages):
        is_input = ((from_stage and i < names.index(from_stage))
                    or (only_stage and name != only_stage
                        and i < names.index(only_stage)))
        if is_input:
            frames = _load_layer(outdir, name)
            if audit or from_stage or only_stage:
                _f, _w, desc = clip_describe(spec["name"], frames,
                                             spec)
                report.append(f"  {name:14} [load] reads as: {desc}")
            continue
        frames = fn(ctx, frames)
        if audit or from_stage or only_stage:
            d = _layer_dir(outdir, i, name)
            for j, fr in enumerate(frames):
                fr.save(os.path.join(d, f"frame_{j}.png"))
            _f, _w, desc = clip_describe(spec["name"], frames, spec)
            verdict = "FAIL" if _f else "ok"
            report.append(f"  {name:14} [{verdict:4}] reads as: "
                          f"{desc}")
        if only_stage and name == only_stage:
            break
        if depth is not None and i + 1 >= depth:
            break
    if report:
        print(f"[audit] {spec['name']}: CLIP readability at every "
              f"layer", flush=True)
        for line in report:
            print(line, flush=True)
        with open(os.path.join(outdir, "report.txt"), "w") as f:
            f.write("\n".join(report))
        print(f"[audit] layers: {outdir}/", flush=True)
    return frames


def generate_asset(spec, backend, variant=0):
    """One manifest entry -> list of final RGBA frames at size_out.
    PRODUCTION walks the SAME layered pipeline the audit walks.

    variant > 0 is an auto-iteration retry (step 3): the KEYFRAME
    stays identical (identity), only the video seed and motion-prompt
    variant change.  psd16 entries retry with a shifted seed + prompt
    variant."""
    return run_pipeline(spec, backend, variant=variant)


def audit_asset(spec, backend, depth=None, from_stage=None,
                only_stage=None):
    """--audit / --replay: describe every layer with CLIP and persist
    each layer's images so any layer can be re-run in isolation."""
    os.makedirs(os.path.join(ASSETS_DIR, "_audit"), exist_ok=True)
    return run_pipeline(spec, backend, variant=0, audit=True,
                        depth=depth, from_stage=from_stage,
                        only_stage=only_stage)


def _frame_ok(fr):
    """A clip frame is sane if the judge's own basic checks pass:
    exactly one subject and cover in bounds.  Sampling garbage is
    how 'keeping best attempt' shipped junk-fused frames."""
    try:
        comps = _alpha_components(fr)
    except Exception:
        return False
    if not comps:
        return False
    comps.sort(key=len, reverse=True)
    total = fr.size[0] * fr.size[1]
    cover = len(comps[0]) / total
    # exactly ONE dominant subject: a doubled subject (max-motion
    # frames are double-exposures) or detached blobs = not a sprite
    subjects = sum(1 for c in comps if len(c) >= 0.01 * total)
    dominant = (len(comps) == 1
                or len(comps[1]) < 0.2 * len(comps[0]))
    return (QA_COVER[0] <= cover <= QA_COVER[1]
            and subjects == 1 and dominant)


# ======================================================================
# FRAME CACHE - intermediates land on disk so --only <group> can
# regenerate one group and still repack the FULL sheet from every
# group's cached frames (incremental, never partial).
# ======================================================================

FRAMES_DIR = os.path.join(ASSETS_DIR, "_frames")


def save_frame(fr, name):
    os.makedirs(FRAMES_DIR, exist_ok=True)
    fr.save(os.path.join(FRAMES_DIR, name + ".png"))


def load_all_frames():
    if not os.path.isdir(FRAMES_DIR):
        return []
    # SUBJECT sprites only: full-bleed textures (fill) and kept
    # backgrounds are content, not junk.
    subjects = {s["name"] for s in MANIFEST.ASSETS
                if not s.get("fill") and not s.get("keep_bg")}
    out = []
    for fn in sorted(os.listdir(FRAMES_DIR)):
        if fn.endswith(".png"):
            name = fn[:-4]
            fr = Image.open(
                os.path.join(FRAMES_DIR, fn)).convert("RGBA")
            root = name.rsplit("_", 1)[0]
            if root in subjects:
                fr = keep_main_subject(fr)
            out.append((name, fr))
    return out


def keep_main_subject(fr, floor=0.20):
    """Zero every alpha component except the largest (and any that
    are >= floor of its area - a detached tail/limb survives).
    Kills the small disconnected junk flood-removal missed:
    squiggle marks, red bars at frame edges, streak remnants.
    Runs at load time so the frame cache needs no re-bake."""
    im = fr.convert("RGBA")
    w, h = im.size
    px = im.load()
    seen = bytearray(w * h)
    comps = []
    for y0 in range(h):
        for x0 in range(w):
            if px[x0, y0][3] == 0 or seen[y0 * w + x0]:
                continue
            stack = [(x0, y0)]
            seen[y0 * w + x0] = 1
            cells = []
            while stack:
                x, y = stack.pop()
                cells.append((x, y))
                for nx, ny in ((x-1, y), (x+1, y), (x, y-1), (x, y+1)):
                    if 0 <= nx < w and 0 <= ny < h \
                            and px[nx, ny][3] and not seen[ny * w + nx]:
                        seen[ny * w + nx] = 1
                        stack.append((nx, ny))
            comps.append(cells)
    if len(comps) <= 1:
        return im
    comps.sort(key=len, reverse=True)
    keep_from = len(comps)
    for i, cells in enumerate(comps[1:], 1):
        if len(cells) >= floor * len(comps[0]):
            keep_from = i      # keep everything down to here
        else:
            break
    for cells in comps[keep_from:]:
        for x, y in cells:
            px[x, y] = (0, 0, 0, 0)
    return im


# ======================================================================
# QA GATE (process step 8) - a bake is not DONE until this passes.
# ======================================================================
# Learned 2026-12-31: eyeballing contact sheets and calling the
# animation 'done' shipped shimmer THREE times.  The complaint has an
# exact signature: 'a shimmer effect without the person moving' =
# pixels CHANGE but the silhouette does NOT MOVE.  So measure both:
#
#   delta = fraction of pixels that change between consecutive
#           frames (RGBA compare, wrap-around so cycles check every
#           boundary)
#   shape = 1 - IoU of the two frames' alpha silhouettes - the
#           MOTION metric.  Texture flicker on a static body keeps
#           the silhouette identical (shape ~ 0); a swinging leg
#           changes it.
#
# Verdict per animated frame set:
#   STATIC  delta < QA_DELTA_MIN  -> frames are duplicates
#   JITTER  shift >= 0.02 but artic < need -> sprite nudged around,
#           pose frozen (the human_walk pair: two identical standing
#           figures; the 'motion' was junk debris + position drift)
#   SHIMMER artic < need with no shift -> flicker on a frozen pose
#   MOVED   artic >= need -> the character actually changes pose
# plus IDENTITY: palette-histogram L1 across frames must stay low -
# different creatures in one cycle is the third failure axis.
#
# Art checks (every frame): palette conformance (16-color game
# palette - the coherence guarantee), junk islands (small debris the
# flood-removal missed), subject coverage (unreadable speck / full-
# frame blob).  Full-bleed textures skip subject checks.
#
# main() runs this on the frame cache after every bake/pack and
# EXITS NONZERO on any FAIL.  Thresholds are fractions, resolution
# independent.

QA_DELTA_MIN = 0.02   # below this, nothing is happening
QA_ARTIC_MIN_STRIDE = 0.25  # locomotion: pose must visibly change
QA_ARTIC_MIN_IDLE = 0.04    # idle/two-frame accents: not pure shimmer
QA_COVER = (0.05, 0.95)   # main-silhouette area fraction bounds
QA_HIST_MAX_IDLE = 0.45   # palette-histogram L1 across frames
QA_HIST_MAX_STRIDE = 0.60  # stride cycles shift color distribution


def _main_mask(fr, erode=1):
    """Cleaned binary silhouette of the SUBJECT: anisotropic
    morphological opening (erode -> largest component -> dilate,
    clipped to the original).  Erosion is VERTICAL-heavy
    (rx=erode, ry=erode+1): horizontal stripe debris dies (it is
    thin in y), vertical sprite limbs survive (they are thin in x).
    Isotropic radius 2 severed limbs; radius 1 left stripes fused
    to the figure (the metric then compared a blob to a person).
    Connected junk fooled score_frame, my eyes, AND this metric
    until the masks were dumped to PNG and read."""
    im = fr.convert("RGBA")
    w, h = im.size
    px = im.load()
    opaque = {(x, y) for y in range(h) for x in range(w)
              if px[x, y][3]}

    def shrink(mask, rx, ry):
        out = set()
        for x, y in mask:
            if all((x + dx, y + dy) in mask
                   for dx in range(-rx, rx + 1)
                   for dy in range(-ry, ry + 1)):
                out.add((x, y))
        return out

    core = shrink(opaque, erode, erode + 1)
    if not core:
        return opaque        # tiny sprite: no erosion possible
    # largest component of the core
    seen, comps = set(), []
    for p in core:
        if p in seen:
            continue
        stack = [p]
        seen.add(p)
        cells = []
        while stack:
            x, y = stack.pop()
            cells.append((x, y))
            for nx, ny in ((x-1, y), (x+1, y), (x, y-1), (x, y+1)):
                if (nx, ny) in core and (nx, ny) not in seen:
                    seen.add((nx, ny))
                    stack.append((nx, ny))
        comps.append(cells)
    comps.sort(key=len, reverse=True)
    big = set(comps[0])
    # grow back within the original mask
    grown = set(big)
    for _ in range(erode + 1):
        grown |= {(x + dx, y + dy) for x, y in grown
                  for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1))}
    return grown & opaque


def _stripe_junk(fr, frac=0.5, max_thick=4):
    """True if any alpha row contains a horizontal run >= frac of the
    frame width inside a structure only <= max_thick px TALL.
    Fused stripe debris is long-and-thin; a legitimate horizontal
    subject (curled cat body) is long-and-thick.  This is the junk
    shape that ships INTO the game (keep_main_subject can't cut it
    away: it is one component) and that fooled score_frame, my eyes,
    and the motion metric until the masks were dumped and read."""
    im = fr.convert("RGBA")
    w, h = im.size
    px = im.load()

    def vext(x, y):
        """vertical extent of the alpha run containing (x, y)."""
        y0 = y
        while y0 > 0 and px[x, y0 - 1][3]:
            y0 -= 1
        y1 = y
        while y1 < h - 1 and px[x, y1 + 1][3]:
            y1 += 1
        return y1 - y0 + 1

    for y in range(h):
        run = 0
        for x in range(w):
            run = run + 1 if px[x, y][3] else 0
            if run >= frac * w:
                # thickness sampled at the run's middle
                if vext(x - run // 2, y) <= max_thick:
                    return True
                run = 0   # this run is a thick body, keep scanning
    return False


def _centroid(mask):
    if not mask:
        return 0.0, 0.0
    sx = sum(p[0] for p in mask) / len(mask)
    sy = sum(p[1] for p in mask) / len(mask)
    return sx, sy


def motion_metrics(frames):
    """Per consecutive pair (wrap-around):
    (delta_frac, articulation, shift_frac).

    articulation = 1 - IoU of the CLEANED silhouettes after centroid
    alignment - the real motion metric.  Measuring raw IoU instead
    let junk debris and sprite drift fake a walk cycle (human_walk
    scored 0.686 'shape change' on two identical standing poses).
    shift_frac = how far the centroid moved / width - pure
    displacement reported separately: jitter is shift WITHOUT
    articulation."""
    out = []
    n = len(frames)
    for i in range(n):
        a, b = frames[i], frames[(i + 1) % n]
        pa, pb = a.load(), b.load()
        w, h = a.size
        changed = 0
        for y in range(h):
            for x in range(w):
                if pa[x, y] != pb[x, y]:
                    changed += 1
        ma, mb = _main_mask(a), _main_mask(b)
        ca, cb = _centroid(ma), _centroid(mb)
        dx, dy = round(ca[0] - cb[0]), round(ca[1] - cb[1])
        aligned = {(x + dx, y + dy) for x, y in mb}
        inter = len(ma & aligned)
        union = len(ma | aligned) or 1
        artic = 1.0 - inter / union
        shift = ((ca[0] - cb[0]) ** 2 + (ca[1] - cb[1]) ** 2) ** 0.5 / w
        out.append((changed / (w * h), artic, shift))
    return out


def _hist_l1(frames):
    """Max pairwise L1 distance of normalized palette histograms.
    Same character in different poses keeps its color distribution;
    different creatures don't (the identity axis, measured)."""
    pal = {tuple(c[:3]): i for i, c in enumerate(GAME_PALETTE)}
    hists = []
    for fr in frames:
        h = [0] * len(GAME_PALETTE)
        px = fr.load()
        w, hgt = fr.size
        for y in range(hgt):
            for x in range(w):
                r, g, b, a = px[x, y]
                if a:
                    idx = pal.get((r, g, b))
                    if idx is not None:
                        h[idx] += 1
        s = sum(h) or 1
        hists.append([c / s for c in h])
    worst = 0.0
    for i in range(len(hists)):
        for j in range(i + 1, len(hists)):
            l1 = sum(abs(hists[i][k] - hists[j][k])
                     for k in range(len(hists[0])))
            worst = max(worst, l1)
    return worst


def qa_frame_set(name, frames, subject=True, animated=True, spec=None):
    """One manifest entry's final frames -> (fails, warns, report).
    Fails block the bake; warns are art imperfections (auto-repaired
    junk etc)."""
    fails, warns = [], []
    pal = {tuple(c[:3]) for c in GAME_PALETTE}
    stripe_hit = False
    for i, fr in enumerate(frames):
        px = fr.load()
        w, h = fr.size
        # palette conformance: opaque pixels must be game-palette
        off = 0
        for y in range(h):
            for x in range(w):
                r, g, b, a = px[x, y]
                if a and (r, g, b) not in pal:
                    off += 1
        if off:
            fails.append(f"{name}[{i}] PALETTE: {off} px outside "
                         f"the 16-color game palette")
        if subject:
            # coverage + junk islands on the raw frame
            comps = _alpha_components(fr)
            if not comps:
                fails.append(f"{name}[{i}] EMPTY frame")
                continue
            if _stripe_junk(fr):
                stripe_hit = True
                fails.append(f"{name}[{i}] STRIPE JUNK: horizontal "
                             f"runs span the frame (fused debris - "
                             f"ships into the game, poisons metrics)")
            comps.sort(key=len, reverse=True)
            total = w * h
            cover = len(comps[0]) / total
            if not QA_COVER[0] <= cover <= QA_COVER[1]:
                fails.append(f"{name}[{i}] COVER: subject is "
                             f"{cover:.0%} of the frame "
                             f"(want {QA_COVER[0]:.0%}-{QA_COVER[1]:.0%})")
            junk = [len(c) for c in comps[1:]
                    if 0.005 * total <= len(c) < 0.20 * len(comps[0])]
            if junk:
                warns.append(f"{name}[{i}] junk: {len(junk)} debris "
                             f"islands (auto-repaired at pack)")
    # Pose motion vs texture flicker (learned from tuna 2027-01-01):
    # a glint pair (can -> can+sparkle) changes TEXTURE, never the
    # silhouette - articulation can only fail it.  Character sets
    # carry 'motion' (the Wan path) and are judged on articulation;
    # static sets are judged on delta + identity only.
    pose_motion = bool(spec.get("motion")) if spec else True
    if animated and len(frames) >= 2 and not pose_motion:
        mets = motion_metrics(frames)
        dmin = min(m[0] for m in mets)
        hl1 = _hist_l1(frames)
        rep = (f"{name} texture-flicker: delta min={dmin:.3f} "
               f"identity L1={hl1:.3f}")
        if dmin < QA_DELTA_MIN:
            fails.append(f"{name} STATIC (texture set does not "
                         f"change): " + rep)
        else:
            warns.append("OK " + rep)
        hmax = QA_HIST_MAX_IDLE
        if hl1 > hmax:
            fails.append(f"{name} IDENTITY: palette histogram L1 "
                         f"{hl1:.2f} > {hmax} - frames look like "
                         f"different creatures")
    elif animated and len(frames) >= 2:
        mets = motion_metrics(frames)
        deltas = [m[0] for m in mets]
        artics = [m[1] for m in mets]
        shifts = [m[2] for m in mets]
        dmin = min(deltas)
        amean = sum(artics) / len(artics)
        smax = max(shifts)
        # locomotion cycles (run/walk - fps>=5) must REALLY move.
        # Verdicts are deliberately harsh: the human_walk pair is two
        # IDENTICAL standing poses (read the image!) that earlier
        # scored '0.686 shape change' on junk + drift alone.
        stride = (spec.get("fps", 1) >= 5)
        need = QA_ARTIC_MIN_STRIDE if stride else QA_ARTIC_MIN_IDLE
        tier = "stride" if stride else "idle"
        amin, amax = min(artics), max(artics)
        rhythm = (amin / amax) if amax > 1e-6 else 1.0
        rep = (f"{name} motion[{tier}]: delta min={dmin:.3f} "
               f"artic mean={amean:.3f} shift max={smax:.3f} "
               f"rhythm={rhythm:.2f} "
               f"(need artic >= {need}, rhythm >= 0.15)")
        if stripe_hit:
            # junk fused to the subject poisons every mask-based
            # metric (the blob-vs-person comparison that scored
            # 0.69 'articulation' on a STATIC pair).  Unmeasurable
            # motion on unshippable frames is a FAIL, not an OK.
            fails.append(f"{name} MOTION UNRELIABLE (junk-fused "
                         f"frames): " + rep)
        elif dmin < QA_DELTA_MIN:
            fails.append(f"{name} STATIC: " + rep)
        elif amean < need:
            why = ("JITTER (sprite shifts "
                   f"{smax:.2f}px/px but holds pose)" if smax >= 0.02
                   else "SHIMMER (flicker, pose frozen)")
            fails.append(f"{name} {why}: " + rep)
        elif rhythm < 0.15:
            # one giant change + frozen pairs = a wiggle, not a
            # motion cycle (cat_run scored 0.41 artic on chaos -
            # 4 random poses of a cat, NOT a run)
            fails.append(f"{name} CHAOS (not a motion cycle): " + rep)
        else:
            warns.append("OK " + rep)
        # identity axis: same character across the cycle
        hl1 = _hist_l1(frames)
        hmax = QA_HIST_MAX_STRIDE if stride else QA_HIST_MAX_IDLE
        if hl1 > hmax:
            fails.append(f"{name} IDENTITY: palette histogram L1 "
                         f"{hl1:.2f} > {hmax} - frames look "
                         f"like different creatures")
    return fails, warns


def _alpha_components(fr):
    """Connected components of the opaque mask -> list of cell lists."""
    im = fr.convert("RGBA")
    w, h = im.size
    px = im.load()
    seen = bytearray(w * h)
    comps = []
    for y0 in range(h):
        for x0 in range(w):
            if px[x0, y0][3] == 0 or seen[y0 * w + x0]:
                continue
            stack = [(x0, y0)]
            seen[y0 * w + x0] = 1
            cells = []
            while stack:
                x, y = stack.pop()
                cells.append((x, y))
                for nx, ny in ((x-1, y), (x+1, y), (x, y-1), (x, y+1)):
                    if 0 <= nx < w and 0 <= ny < h \
                            and px[nx, ny][3] and not seen[ny * w + nx]:
                        seen[ny * w + nx] = 1
                        stack.append((nx, ny))
            comps.append(cells)
    return comps




# ======================================================================
# STAGE 9: GAIT (pose model) + VLM DESCRIBE -> QA_REPORT.md
# ======================================================================
# The repeatable process (user directive 2027-01-01): prompt via API,
# score quality, score GAIT with the pose model, and have a VLM LOOK
# at every asset and describe it.  One command, one report, no manual
# per-asset inspection.  The report is text: the reviewing agent reads
# ONE file instead of 33 screenshots (token saving) and the VLM
# verdicts automate quality beyond a single number.
#
# Gait is SEMANTIC: the pose model (DWPose for humans / RTMPose ap10k
# for quadrupeds, both preinstalled) estimates joints per frame and
# we measure JOINT TRAVEL in body-diagonals.  Pixel deltas measure
# difference, not motion - junk and sprite drift fake them (a static
# pair once scored 0.69 'shape change'); the pose model reads the ART.
# Measured floor: 0.02 on a frozen pair; a real stride swings ankles
# 0.3+ (thresholds below get one calibration pass on the first real
# cycle).  Sprites defeat every DETECTOR (yolox wants photo subjects;
# verified 0 detections on kawaii art) so the probe feeds the alpha-
# mask bbox straight to the pose estimator.

def _probe_py():
    """Interpreter that has open_clip/torch (the ComfyUI venv
    on this machine).  Generic default = this interpreter;
    override with PY16_PROBE_PY."""
    return os.environ.get("PY16_PROBE_PY", sys.executable)


POSE_PY = _probe_py()  # legacy alias
POSE_PROBE = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                          "..", "spikes", "pose_gait_probe.py")
VLM_URL = "http://127.0.0.1:11434/api/generate"
VLM_MODEL = "moondream"
GAIT_STRIDE_MIN = 0.15   # joint travel / body diagonal (stride cycles)
GAIT_IDLE_MIN = 0.05     # idle/two-frame accents


def run_gait_probe(specs):
    """One subprocess call to the pose probe for all animated sets.
    specs: {root: (kind, [frame paths], stride_bool)} with kind in
    ('human', 'animal').  Returns {root: metric dict} ({} on any
    probe failure - callers fall back to silhouette articulation)."""
    import subprocess
    send = {"human": {}, "animal": {}}
    meta = {}
    for root, (kind, paths, stride) in specs.items():
        send[kind][root] = paths
        meta[root] = stride
    try:
        p = subprocess.run(
            [POSE_PY, POSE_PROBE], input=json.dumps(send),
            capture_output=True, text=True, timeout=600)
        out = json.loads(p.stdout)
    except Exception as e:
        print(f"[qa] gait probe unavailable: {e}", flush=True)
        return {}
    flat = {}
    for kind in ("human", "animal"):
        for root, m in (out.get(kind) or {}).items():
            m["stride"] = meta.get(root, False)
            flat[root] = m
    return flat


CLIP_PY = _probe_py()
CLIP_PROBE = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                          "scripts", "clip_describe_probe.py")

# Semantic vocabularies (CLIP zero-shot).  The judge must DESCRIBE
# what the image reads as (user directive 2027-01-01: the cat gif
# did not read visually as a cat and every mechanical gate passed
# it).  Calibration on real frames 2027-01-01: good cat frames score
# 0.45-0.75 on the cat family; a wrong-species frame read 0.41
# 'rabbit' vs 0.27 cat; all four fake 'run' frames read 0.42-0.62
# still vs 0.01-0.03 stride.
CLIP_FAMILY = {
    "cat": ["a cat", "a cute cartoon cat"],
    "human": ["a person", "a man", "a cartoon man"],
    "item": ["an object in a game", "a can of food", "a heart",
             "a small game item"],
    "tile": ["a tile texture", "a patterned surface", "a brick pattern"],
}
# entity distractors ONLY - texture words like 'garbled pixels'
# describe pixel art itself and poison the family vote (calibrated
# 2027-01-01: 'garbled pixels' swept 0.65 on every valid sprite).
CLIP_NEG = ["a dog", "a rabbit", "a fox", "a colorful blob",
            "an anime character", "a pattern of random colors"]
# artifact readings = the image is ABOUT the subject (sprite
# sheets, duplicates) instead of BEING the subject.  If one of
# these beats the family, the frame is rejected.
CLIP_ARTIFACT = ["a sprite sheet of animation poses",
                 "two cats", "two people", "multiple figures",
                 "a collage of pictures", "an artist illustration "
                 "of a game character"]
CLIP_FAM_FLOOR = 0.35        # family must own >= 35% of the vote
CLIP_POSE_FLOOR = 0.12       # intended pose must beat this AND
                             # its opposite
POSE_FAMILY = {              # name-suffix -> intended pose
    "run": "stride", "walk": "stride", "climb": "stride",
    "idle": "still", "grab": "still",
    "jump": "air", "fall": "air", "hurt": "still",
}


def _clip_texts(family, pose):
    """Identity texts + pose texts for one family."""
    noun = {"cat": "cat", "human": "man", "item": "game item",
            "tile": "texture"}.get(family, "object")
    fam = CLIP_FAMILY[family]
    if pose == "stride":
        pos = [f"a {noun} in running pose, legs in stride",
               f"a {noun} moving mid-stride"]
        opp = [f"a {noun} sitting", f"a {noun} standing still"]
    elif pose == "air":
        pos = [f"a {noun} in mid-air jumping"]
        opp = [f"a {noun} sitting", f"a {noun} standing still"]
    else:
        pos = [f"a {noun} sitting", f"a {noun} standing still"]
        opp = [f"a {noun} in running pose, legs in stride"]
    return fam, pos, opp


# Broad artifact/creature vocabulary for --describe: the words that
# catch misreads (a "heart" that reads as "potion", a "cat" that
# reads as "dog").  CLIP outputs TEXT by ranking these labels.
DESCRIBE_VOCAB = [
    "a cat", "a dog", "a fox", "a rabbit", "a person", "a girl",
    "a boy", "an anime character", "a mascot", "a robot", "a statue",
    "a doll", "a monster", "a creature", "an animal",
    "a heart", "a potion", "a bottle", "a jar", "a gem", "a coin",
    "a can of food", "a key", "a weapon", "a shield", "a hat",
    "a bow", "a dress", "a shoe", "a toy", "a trophy", "a bowl",
    "a book", "a box", "a cage", "a gate", "a ladder", "a window",
    "a brick pattern", "a tile texture", "a building", "a cloud",
    "a tree", "food", "candy", "a jewel", "a crown",
    "abstract art", "a pattern of random colors", "a colorful blob",
]
DESCRIBE_TOP = 6
# labels that are always OK to see (the art IS game art)
DESCRIBE_ALLOW = {"a heart", "a can of food", "a key", "a gem",
                  "a coin", "a cage", "a gate", "a ladder",
                  "a window", "a brick pattern", "a tile texture",
                  "a building", "a cloud", "a tree", "a bow",
                  "a crown", "a jewel", "a trophy", "a shield",
                  "a hat", "a shoe", "a toy", "a box", "a bowl",
                  "a book", "a potion", "a bottle", "a jar",
                  "a weapon", "a dress", "candy", "food"}


def describe_text(frames, extra=()):
    """CLIP OUTPUTS TEXT on these images: rank the broad vocabulary
    (+ optional extra hypotheses) and return the top labels with
    scores.  This is the 'what does the image look like' step of
    the describe -> negate -> re-render loop."""
    import subprocess
    texts = list(dict.fromkeys(list(DESCRIBE_VOCAB) + list(extra)))
    import tempfile
    items = []
    with tempfile.TemporaryDirectory() as td:
        for i, fr in enumerate(frames):
            pth = os.path.join(td, f"{i}.png")
            fr.save(pth)
            items.append({"image": pth, "texts": texts})
        out = subprocess.run([CLIP_PY, CLIP_PROBE],
                             input=json.dumps({"items": items}),
                             capture_output=True, text=True,
                             timeout=180)
        res = json.loads(out.stdout)["results"]
    # vote across frames: mean score per label
    mean = {t: sum(r["scores"][t] for r in res) / len(res)
            for t in texts}
    top = sorted(mean, key=mean.get, reverse=True)[:DESCRIBE_TOP]
    return [(t, mean[t]) for t in top], res


def clip_family_scores(frames, spec):
    """Per-frame candidate scores for PICKING: family (is it the
    intended thing?) minus artifact (is it a sprite-sheet/duplicate
    ABOUT the thing?) plus pose margin (is it in the intended pose
    for animated sets?).  The semantic judge must pick the keyframe,
    not just audit it ('verify we are getting what we ask for
    before wasting a video run').  Returns [(rank_score, fam, pose)]
    per frame."""
    import subprocess
    import tempfile
    family = spec.get("group", "cat")
    if family == "prop":
        family = "item"
    family = family if family in CLIP_FAMILY else "item"
    fam = CLIP_FAMILY[family]
    verb = str(spec.get("name", "")).rsplit("_", 1)[-1]
    pose = POSE_FAMILY.get(verb)
    pos, opp = ([], [])
    if pose and spec.get("motion"):
        _fam2, pos, opp = _clip_texts(family, pose)
    texts = fam + CLIP_NEG + CLIP_ARTIFACT + pos + opp
    items = []
    with tempfile.TemporaryDirectory() as td:
        for i, fr in enumerate(frames):
            pth = os.path.join(td, f"{i}.png")
            fr.save(pth)
            items.append({"image": pth, "texts": texts})
        out = subprocess.run([CLIP_PY, CLIP_PROBE],
                             input=json.dumps({"items": items}),
                             capture_output=True, text=True,
                             timeout=120)
        res = json.loads(out.stdout)["results"]
    out = []
    for r in res:
        fam_s = sum(r["scores"][t] for t in fam)
        art_s = max(r["scores"].get(t, 0.0) for t in CLIP_ARTIFACT)
        pose_m = 0.0
        if pos:
            pose_m = (max(r["scores"][t] for t in pos)
                      - max(r["scores"][t] for t in opp))
        # an ARTIFACT frame (sprite sheet / duplicates) is a hard
        # disqualification, NOT a soft penalty: a sheet full of
        # stride poses scores pose-high and steals the pick (seen
        # 2027-01-02).  Identity gate first, pose bonus second.
        fam_max = max(r["scores"][t] for t in fam)
        artifact = art_s >= 0.25 and art_s >= fam_max
        out.append((round(fam_s + pose_m, 4), round(fam_s, 3),
                    round(pose_m, 3), artifact))
    return out


def clip_describe(name, frames, spec):
    """THE semantic judge: CLIP zero-shot description of what each
    frame READS AS.  Returns (fails, warns, desc)."""
    import subprocess
    family = spec.get("group", "cat")
    if family == "prop":
        family = "item"
    family = family if family in CLIP_FAMILY else "item"
    verb = name.rsplit("_", 1)[-1]
    pose = POSE_FAMILY.get(verb)
    fam, pos, opp = _clip_texts(family, pose) if pose else \
        (_clip_texts(family, None)[0],
         _clip_texts(family, None)[1],
         _clip_texts(family, None)[2])
    fails, warns = [], []
    # per-frame identity
    import tempfile
    items = []
    with tempfile.TemporaryDirectory() as td:
        for i, fr in enumerate(frames):
            pth = os.path.join(td, f"{i}.png")
            fr.save(pth)
            items.append({"image": pth,
                          "texts": fam + CLIP_NEG + CLIP_ARTIFACT})
        req = json.dumps({"items": items})
        out = subprocess.run([CLIP_PY, CLIP_PROBE], input=req,
                             capture_output=True, text=True, timeout=120)
        res = json.loads(out.stdout)["results"]
        tops = [r["top"] for r in res]
        fams = [sum(r["scores"][t] for t in fam) for r in res]
        desc = "/".join(t.split(" ", 1)[-1] for t in tops)
        for i, (r, fs) in enumerate(zip(res, fams)):
            art = max(CLIP_ARTIFACT,
                      key=lambda t: r["scores"].get(t, 0.0))
            ascore = r["scores"].get(art, 0.0)
            if (ascore >= 0.25 and ascore >= fs
                    and art.split(" ", 1)[-1] not in r["top"]):
                fails.append(
                    f"{name}[{i}] ARTIFACT: CLIP reads it as "
                    f"{art!r} ({ascore:.2f}) - the image is ABOUT "
                    f"the subject (sprite sheet/duplicates), not "
                    f"one clean subject")
                continue
            if r["top"] not in fam and fs < CLIP_FAM_FLOOR:
                fails.append(
                    f"{name}[{i}] NOT {fam[0]}: CLIP reads it as "
                    f"{r['top']!r} ({r['scores'][r['top']]:.2f}, "
                    f"family {fs:.2f})")
        if pose and not fails:
            items = []
            with tempfile.TemporaryDirectory() as td2:
                for i, fr in enumerate(frames):
                    pth = os.path.join(td2, f"{i}.png")
                    fr.save(pth)
                    items.append({"image": pth,
                                  "texts": pos + opp})
                req = json.dumps({"items": items})
                out = subprocess.run([CLIP_PY, CLIP_PROBE],
                                     input=req,
                                     capture_output=True, text=True,
                                     timeout=120)
                res = json.loads(out.stdout)["results"]
            ps = sum(max(r["scores"][t] for t in pos) for r in res) \
                / len(res)
            os_ = sum(max(r["scores"][t] for t in opp) for r in res) \
                / len(res)
            desc += f" | pose {pose}: {ps:.2f} vs {os_:.2f}"
            if ps < CLIP_POSE_FLOOR or ps <= os_:
                fails.append(
                    f"{name} DOES NOT READ AS {pose}: CLIP pose "
                    f"{ps:.2f} vs opposite {os_:.2f} - the frames "
                    f"are not in the intended pose")
    return fails, warns, desc


def run_qa(spec, name, frames, gait=None):
    """THE judge - ONE code path for the auto-iteration loop AND the
    final report.  They disagreed once (cat_climb passed the loop,
    was rejected by the report: the loop lacked pose-gait) and two
    judges is one too many.  qa_frame_set (art + motion metrics) +
    the pose-gait verdict when the probe could read the art."""
    subject = not (spec.get("fill") or spec.get("keep_bg"))
    animated = len(frames) >= 2 and spec.get("fps", 1) > 1
    fails, warns = qa_frame_set(name, frames, subject=subject,
                                animated=animated, spec=spec)
    # THE semantic judge (primary): what does the art READ AS?
    desc = "-"
    if subject or spec.get("group") == "tile":
        cf, cw, desc = clip_describe(name, frames, spec)
        fails += cf
        warns += cw
    if gait is not None:
        if not gait.get("detected"):
            warns.append(f"{name} gait: pose model cannot read this "
                         f"art (kps={gait.get('kps')}) - articulation "
                         f"fallback stands")
        else:
            need = (GAIT_STRIDE_MIN if gait.get("stride")
                    else GAIT_IDLE_MIN)
            if gait["gait"] < need:
                fails.append(f"{name} GAIT {gait['gait']:.3f} < {need} "
                             f"(joint travel/body-diag; pose model) - "
                             f"the character does not move")
    return fails, warns, desc


def _pair_motion(fa, fb):
    """Mean abs luminance difference - cheap proxy for 'how different
    do these two clip frames look'."""
    from PIL import ImageChops, ImageStat
    d = ImageChops.difference(fa.convert("L"), fb.convert("L"))
    return ImageStat.Stat(d).mean[0]


def motion_sample(clip, n):
    """Pick n frame indices from the clip that MAXIMIZE motion: the
    video model makes the motion, this samples the MOST of it.  The
    window is scored by consecutive-pair difference plus the wrap
    pair (the QA gate measures the cycle the same way).  Tooling-
    level: no per-asset frame indices anywhere."""
    import itertools
    L = len(clip)
    if n >= L:
        return list(range(L))
    if n == 1:
        return [L // 2]
    best, best_score = None, -1.0
    for window in itertools.combinations(range(L), n):
        # MAXIMIN over transitions (wrap included): the window where
        # even the weakest pair moves.  Sum-maximization harvested
        # chaos (one huge change + frozen pairs = 'cat wiggling');
        # a real cycle has a rhythmic floor in every transition.
        pairs = [_pair_motion(clip[window[k]], clip[window[k + 1]])
                 for k in range(n - 1)]
        pairs.append(_pair_motion(clip[window[-1]], clip[window[0]]))
        score = min(pairs)
        if score > best_score:
            best_score, best = score, window
    return list(best)


def vlm_describe(name, frames):
    """Ask the VLM to LOOK at the asset and answer three labeled
    lines.  This is the 'beyond one number' quality automation and
    the token saver: its answers land in the report instead of 33
    screenshots landing in context."""
    import base64
    import urllib.request
    # contact strip: all frames side by side at 256px
    tiles = []
    for fr in frames:
        rgb = Image.new("RGB", fr.size, (255, 255, 255))
        rgb.paste(fr, (0, 0), fr)
        tiles.append(rgb.resize((256, 256), Image.NEAREST))
    strip = Image.new("RGB", (256 * len(tiles), 256), (255, 255, 255))
    for i, t in enumerate(tiles):
        strip.paste(t, (i * 256, 0))
    buf = __import__("io").BytesIO()
    strip.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode()
    if len(tiles) > 1:
        # The strip is ONE character animating - say so or the VLM
        # counts the frames as a crowd ('two cartoon cats' on a
        # 2-frame set was a false duplicate flag; per-frame figure
        # count is the numeric judge's job via subject_count).
        prompt = ("These are " + str(len(tiles)) + " frames of ONE "
                  "video game character animation, left to right, "
                  "the same character in different poses. Describe "
                  "the character, say whether the poses differ or "
                  "look frozen, and note flaws such as junk marks, "
                  "noise, or a broken body shape.")
    else:
        prompt = ("Describe this video game sprite briefly: what "
                  "creature or object, what pose, and any flaws "
                  "such as junk marks or noise.")
    try:
        req = urllib.request.Request(
            VLM_URL,
            data=json.dumps({"model": VLM_MODEL, "prompt": prompt,
                             "images": [b64], "stream": False}).encode(),
            headers={"Content-Type": "application/json"})
        r = json.load(urllib.request.urlopen(req, timeout=120))
        text = " ".join((r.get("response") or "").split())[:300]
        # moondream can't hold a labeled format; flag issues by
        # keywords over its free-form description instead
        words = ["junk", "noise", "artifact", "garbled", "distorted",
                 "fragmented", "frozen", "identical"]
        if len(tiles) == 1:
            words += ["two", "multiple", "duplicate"]
        flags = [w for w in words if w in text.lower()]
        return {"desc": text, "flags": ",".join(flags) or "-"}
    except Exception as e:
        return {"desc": f"VLM unavailable: {e}", "flags": "-"}


def export_qa_gifs(fails):
    """The HUMAN INSPECTION SURFACE (process step 9b): every asset
    whose QA verdict is ok becomes a looping GIF in QA_GIFS/, the
    rejected land in QA_GIFS/rejected/, and index.html opens the
    whole cast in one page.  This is what the pipeline 'has okayed'
    - anything in the top folder is ready for the game.  Runs from
    the same frame cache the gate judges, so GIF verdicts and report
    verdicts can never disagree."""
    out_ok = os.path.join(ASSETS_DIR, "QA_GIFS")
    out_bad = os.path.join(out_ok, "rejected")
    # wipe both folders first - a stale 'rejected' gif would make the
    # gallery disagree with the report (they must never disagree)
    for d in (out_ok, out_bad):
        os.makedirs(d, exist_ok=True)
        for fn in os.listdir(d):
            if fn.endswith((".gif", ".html")):
                os.remove(os.path.join(d, fn))
    specs = {s["name"]: s for s in MANIFEST.ASSETS}
    groups = {}
    if os.path.isdir(FRAMES_DIR):
        for fn in sorted(os.listdir(FRAMES_DIR)):
            if fn.endswith(".png"):
                root = fn[:-4].rsplit("_", 1)[0]
                groups.setdefault(root, []).append(fn[:-4])
    rows = []
    for root, names in sorted(groups.items()):
        spec = specs.get(root)
        if spec is None:
            continue
        names.sort()
        frames = [Image.open(
            os.path.join(FRAMES_DIR, n + ".png")).convert("RGBA")
            for n in names]
        fps = spec.get("fps", 1)
        # dark backdrop so transparency reads as transparency
        tiles = []
        for fr in frames:
            w, h = fr.size
            bg = Image.new("RGBA", (w, h), (40, 40, 48, 255))
            bg.paste(fr, (0, 0), fr)
            tiles.append(bg.convert("P", palette=Image.ADAPTIVE)
                         .resize((w * 6, h * 6), Image.NEAREST))
        ok = not any(f.startswith(root) for f in fails)
        dest = out_ok if ok else out_bad
        path = os.path.join(dest, f"{root}.gif")
        tiles[0].save(path, save_all=True, append_images=tiles[1:],
                      duration=max(40, int(1000 / max(fps, 1))),
                      loop=0, disposal=2)
        rows.append(("ok" if ok else "REJECTED", root,
                     os.path.relpath(path, ASSETS_DIR), len(tiles)))
    # one page to open: approved first, then rejected
    lines = [f"<html><body><h1>{MANIFEST.NAME} QA gifs</h1>"]
    for verdict in ("ok", "REJECTED"):
        sel = [r for r in rows if r[0] == verdict]
        if not sel:
            continue
        title = ("APPROVED - ready for the game" if verdict == "ok"
                 else "REJECTED - not shipped")
        lines.append(f"<h2>{title}</h2>")
        for _, name, rel, n in sel:
            lines.append(
                f'<div><b>{name}</b> ({n} frames)<br>'
                f'<img src="{rel}" alt="{name}"></div><hr>')
    lines.append("</body></html>")
    idx = os.path.join(out_ok, "index.html")
    with open(idx, "w") as f:
        f.write("\n".join(lines))
    print(f"[gifs] {out_ok}/  ({sum(1 for r in rows if r[0] == 'ok')} "
          f"approved, {sum(1 for r in rows if r[0] == 'REJECTED')} "
          f"rejected) - open QA_GIFS/index.html")
    return idx


def build_report(gait, vlm_rows, fails, warns, clip_rows=None):
    """QA_REPORT.md: one row per asset - the single artifact to read.
    The 'reads as' column is the JUDGE's description of the image
    (CLIP zero-shot) - semantic first, mechanical numbers after.
    Failures get detail lines; passes stay one-liners."""
    clip_rows = clip_rows or {}
    lines = [f"# {MANIFEST.NAME} art QA report", "",
             f"gate: {len(fails)} FAIL / {len(warns)} warn  "
             f"-> {'REJECTED' if fails else 'ACCEPTED'}", "",
             "| asset | verdict | reads as (CLIP) | gait | kps | vlm flags | vlm description |",
             "|---|---|---|---|---|---|---|"]
    spec_by_name = {s["name"]: s for s in MANIFEST.ASSETS}
    names = sorted(set(list(gait) + list(vlm_rows)))
    detail = []
    for name in names:
        g = gait.get(name) or {}
        v = vlm_rows.get(name) or {}
        my_fails = [f for f in fails if f.startswith(name)]
        verdict = "FAIL" if my_fails else "ok"
        gt = (f"{g['gait']:.3f}" if g.get("detected") else
              ("unreadable" if g else "-"))
        kps = ("/".join(map(str, g["kps"][:4])) if g else "-")
        lines.append(f"| {name} | {verdict} | "
                     f"{clip_rows.get(name, '-')[:60]} | {gt} | {kps} | "
                     f"{(v.get('flags') or '-')[:30]} | "
                     f"{(v.get('desc') or v.get('ERROR') or '-')[:70]} |")
        if my_fails:
            detail.append(f"\n## {name} FAIL\n")
            detail += [f"- {f}" for f in my_fails]
            if v:
                detail.append(f"- vlm: {v.get('desc', v)}")
    if detail:
        lines.append("\n# Failures\n")
        lines += detail
    warns_interesting = [w for w in warns if not w.startswith("OK ")]
    if warns_interesting:
        lines.append("\n# Warnings\n")
        lines += [f"- {w}" for w in warns_interesting]
    return "\n".join(lines) + "\n"


# ======================================================================
# SHEET PACKING (process step 6)
# ======================================================================

SHEET = 256
SLOT = 8


def pack_sheet(named_frames):
    """Shelf-pack (name, RGBA frame) pairs into one 256x256 RGB sheet.
    Tall frames first so shelves stay tidy; background = palette 0 =
    the transparency sentinel.  Returns (sheet_img, slots) where slots
    maps name -> dict(sid, w, h) with w/h in SLOTS (spr() units)."""
    pal0 = tuple(artgen._live_palette()[0][:3])
    sheet = Image.new("RGB", (SHEET, SHEET), pal0)
    order = sorted(named_frames, key=lambda kv: (-kv[1].size[1], kv[0]))
    x = y = shelf_h = 0
    slots = {}
    for name, fr in order:
        fw, fh = fr.size
        if fw % SLOT or fh % SLOT:
            raise ValueError(f"{name}: frame {fr.size} not slot-aligned")
        if x + fw > SHEET:
            x = 0
            y += shelf_h
            shelf_h = 0
        if y + fh > SHEET:
            raise ValueError(f"sheet overflow at {name} (y={y}, h={fh})")
        sx, sy = x // SLOT, y // SLOT
        slots[name] = dict(sid=sy * (SHEET // SLOT) + sx,
                           w=fw // SLOT, h=fh // SLOT)
        px = fr.load()
        for yy in range(fh):
            for xx in range(fw):
                r, g, b, a = px[xx, yy]
                sheet.putpixel((x + xx, y + yy),
                               pal0 if a == 0 else (r, g, b))
        x += fw
        shelf_h = max(shelf_h, fh)
    return sheet, slots


# ======================================================================
# MAIN
# ======================================================================



# =====================================================================
# MANIFEST: the game supplies pure data (assets, prompts, seeds) -
# see games/kitty_art.py for the pattern.  The tool never hardcodes
# game content.
# =====================================================================
MANIFEST = None
DEFAULT_CHECKPOINT = "ponyDiffusionV6XL_v6StartWithThisOne.safetensors"


class _Manifest:
    NAME = "game"
    ASSETS = []
    ENDINGS = []


def load_manifest(path):
    """Load a manifest module: ASSETS, ENDINGS, optional NAME and
    STYLE/NEG overrides.  Everything else is tool default."""
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "artpipe_manifest", os.path.abspath(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    if not getattr(mod, "ASSETS", None):
        raise ValueError(f"{path}: manifest has no ASSETS")
    return mod

def main(argv=None):
    global MANIFEST, STYLE, NEG
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("manifest",
                    help="manifest .py: ASSETS/ENDINGS data for one "
                         "game (see py16/scripts/../README)")
    ap.add_argument("--only", metavar="GROUP",
                    help="generate only one group (cat/human/item/"
                         "trap/goal/tile/decor/endings)")
    ap.add_argument("--pack", action="store_true",
                    help="skip generation; repack the sheet from the "
                         "frame cache (apply `flip` fixes, etc.)")
    ap.add_argument("--list", action="store_true",
                    help="print the manifest and exit")
    ap.add_argument("--audit", metavar="NAME",
                    help="run ONE asset through the layered output "
                         "pipeline and let CLIP describe the image "
                         "at EVERY layer - shows WHICH layer "
                         "distorts the art")
    ap.add_argument("--depth", type=int, default=None,
                    help="with --audit: stop after N layers "
                         "(audit the first image SD made: --depth 1)")
    ap.add_argument("--from", dest="from_stage", metavar="LAYER",
                    help="replay: load saved layers, re-run from "
                         "LAYER to the end (no cost for earlier "
                         "layers)")
    ap.add_argument("--layer", dest="only_stage", metavar="LAYER",
                    help="replay: re-run just LAYER from its saved "
                         "inputs")
    ap.add_argument("--describe", metavar="NAME",
                    help="CLIP outputs TEXT on a saved layer (or "
                         "--image): what does the image look like?")
    ap.add_argument("--image", metavar="PATH",
                    help="with --describe: describe this image file "
                         "instead of a saved layer")
    ap.add_argument("--ask", metavar="LABELS",
                    help="with --describe: extra comma-separated "
                         "hypotheses to score ('a potion,a bottle')")
    ap.add_argument("--negate", metavar="NAME",
                    help="CLIP misreads of a saved layer become "
                         "persisted negative tags for the next "
                         "render (describe -> negate -> re-render)")
    a = ap.parse_args(argv)
    MANIFEST = load_manifest(a.manifest)
    global LORA, DEFAULT_CHECKPOINT
    if getattr(MANIFEST, "LORA", "unset") != "unset":
        LORA = MANIFEST.LORA     # e.g. None for SD1.5 bases
    if getattr(MANIFEST, "CHECKPOINT", None):
        DEFAULT_CHECKPOINT = MANIFEST.CHECKPOINT
    if os.environ.get("PY16_LORA") == "0":
        LORA = None       # SD1.5 bases can't take the SDXL LoRA
    _mfile = os.path.abspath(a.manifest)
    _set_paths(getattr(MANIFEST, "ASSETS_DIR",
                       os.path.join(os.path.dirname(_mfile),
                                    "assets")))
    if getattr(MANIFEST, "STYLE", None):
        STYLE = MANIFEST.STYLE
    if getattr(MANIFEST, "NEG", None):
        NEG = MANIFEST.NEG

    if a.list:
        for s in MANIFEST.ASSETS:
            fr = s.get("frames", 1)
            n = fr if isinstance(fr, int) else len(fr)
            motion = f"  motion={s['motion'][:30]!r}" if s.get("motion") else ""
            print(f"{s['group']:6} {s['name']:14} {s['size_gen']}->"
                  f"{s['size_out']}  frames={n} seed={s['seed']}{motion}")
        for e in MANIFEST.ENDINGS:
            print(f"ending {e['name']:14} {e['size_gen']}->"
                  f"{e['out_size']}x{e['crop_h']}  seed={e['seed']}")
        return 0

    os.makedirs(ASSETS_DIR, exist_ok=True)
    # Generation goes through the user's Stable Diffusion server
    # (ServerBackend).  The bundled local SD runtime is deprecated -
    # it duplicates the server's work - and must not be used here.
    # The checkpoint is PINNED: server auto-pick for model='psd16' is
    # 'else the first entry', which on this box is a photo-realistic
    # checkpoint (props came back as photo mush).  Pony XL is the
    # pixel-art-capable checkpoint; 'psd16' then only adds the
    # ', pixel art' style suffix (see py16.artserver._MODEL_SUFFIX).
    server_url = os.environ.get("PY16_SD_SERVER", "http://127.0.0.1:8188")
    checkpoint = os.environ.get("PY16_SD_CHECKPOINT",
                                DEFAULT_CHECKPOINT)
    if a.describe or a.negate:
        name = a.describe or a.negate
        spec = next((s for s in MANIFEST.ASSETS if s["name"] == name), None)
        if spec is None:
            print(f"--describe/--negate: no asset {name!r}",
                  file=sys.stderr)
            return 2
        if a.image:
            frames = [Image.open(a.image).convert("RGBA")]
        else:
            layer = a.only_stage or "final"
            frames = _load_layer(os.path.join(ASSETS_DIR, "_audit",
                                              name), layer)
        if a.describe:
            extra = [t.strip() for t in (a.ask or "").split(",")
                     if t.strip()]
            top, _res = describe_text(frames, extra=extra)
            print(f"[describe] {name} ({len(frames)} frame(s)): "
                  f"CLIP reads it as:")
            for t, s in top:
                print(f"    {s:.3f}  {t}")
        if a.negate:
            negate_misreads(name, frames, spec)
        return 0

    if a.audit:
        spec = next((s for s in MANIFEST.ASSETS if s["name"] == a.audit), None)
        if spec is None:
            print(f"--audit: no asset {a.audit!r} in the manifest",
                  file=sys.stderr)
            return 2
        audit_asset(spec, artgen.pick_backend(
            "server", server_url=server_url, checkpoint=checkpoint),
            depth=a.depth, from_stage=a.from_stage,
            only_stage=a.only_stage)
        return 0
    backend = artgen.pick_backend("server", server_url=server_url,
                                  checkpoint=checkpoint)
    print(f"[gen] backend: SD server at {server_url} "
          f"checkpoint={checkpoint}", flush=True)

    for spec in MANIFEST.ASSETS:
        if a.pack or (a.only and spec["group"] != a.only):
            continue
        fr = spec.get("frames", 1)
        n = fr if isinstance(fr, int) else len(fr)
        print(f"[gen] {spec['name']} "
              f"({spec['size_gen']}->{spec['size_out']}, "
              f"{n} frame(s), seed {spec['seed']})", flush=True)
        subject = not (spec.get("fill") or spec.get("keep_bg"))
        animated = n >= 2 and spec.get("fps", 1) > 1
        # AUTO-ITERATION (process step 3): the pipeline judges its own
        # output and regenerates on rejection - varied seed and
        # prompt-variant, fixed budget, zero manual calls.
        frames, v, best = None, 0, None   # best = (n_fails, frames, v)
        for v in range(ATTEMPTS):
            try:
                frames = generate_asset(spec, backend, variant=v)
            except (RuntimeError, OSError) as e:
                # a render failure (server died, OOM, transient) is a
                # FAILED VARIANT, not a dead bake - one server blip
                # must not kill a multi-hour unattended run
                print(f"    {spec['name']}: variant {v} render failed "
                      f"({str(e)[:70]}) - retrying", flush=True)
                time.sleep(5)
                continue
            for i, f in enumerate(frames):
                save_frame(f, f"{spec['name']}_{i}")
            g = None
            if animated and subject and spec.get("motion"):
                kind = ("human" if spec["group"] == "human"
                        else "animal")
                ps = [os.path.join(FRAMES_DIR, f"{spec['name']}_{i}.png")
                      for i in range(len(frames))]
                g = run_gait_probe(
                    {spec["name"]: (kind, ps,
                                    spec.get("fps", 1) >= 5)}
                ).get(spec["name"])
            fails, _warns, _desc = run_qa(spec, spec["name"], frames, g)
            if not fails:
                if v:
                    print(f"    {spec['name']}: passed on variant {v}",
                          flush=True)
                break
            if best is None or len(fails) < best[0]:
                best = (len(fails), frames, v)
            print(f"    {spec['name']}: variant {v} REJECTED "
                  f"({fails[0][:70]}) - retrying", flush=True)
        else:
            # keep the attempt with the FEWEST failures - keeping the
            # LAST was a bug (said 'best attempt', shipped worst)
            if best is not None:
                frames = best[1]
            print(f"    {spec['name']}: budget spent ({ATTEMPTS} "
                  f"variants) - keeping best attempt "
                  f"(variant {best[2] if best else v}); QA gate "
                  f"will judge", flush=True)

    # ENDING SCREENS (process step 7)
    for spec in MANIFEST.ENDINGS:
        if a.pack or (a.only and a.only != "endings"):
            continue
        print(f"[gen] {spec['name']} "
              f"({spec['size_gen']}->{spec['out_size']}, "
              f"seed {spec['seed']})", flush=True)
        req = dict(
            model="sdxl", prompt=spec["prompt"], negative=NEG,
            width=spec["size_gen"], height=spec["size_gen"],
            frames=1, seed=spec["seed"], steps=40, cfg=6.5, anchor="none")
        fr = artgen.generate_candidates(
            req, backend=backend, keep_bg=True, candidates=2)[0][0]
        fr = artgen.quantize(fr, palette=GAME_PALETTE)
        fr = reduce_frame(fr, spec["out_size"])
        fr = fr.convert("RGB").crop((0, 0, spec["out_size"], spec["crop_h"]))
        fr.save(os.path.join(ASSETS_DIR, spec["name"] + ".png"))

    # Repack from ALL cached frames (including groups not regenerated).
    named_frames = load_all_frames()
    if named_frames:
        # Facing normalization (process step 6): mirror the frames the
        # manifest lists - cheap, cache-side, no regeneration needed.
        flips = {}
        for spec in MANIFEST.ASSETS:
            for i in spec.get("flip", ()):
                flips[f"{spec['name']}_{i}"] = True
        named_frames = [
            (name, fr.transpose(Image.FLIP_LEFT_RIGHT) if flips.get(name)
             else fr)
            for name, fr in named_frames]
        have = {name for name, _ in named_frames}
        anims = {}
        for spec in MANIFEST.ASSETS:
            n = len([1 for name in have
                     if name.startswith(spec["name"] + "_")])
            if n:
                anims[spec["name"]] = dict(
                    frames=[f"{spec['name']}_{i}" for i in range(n)],
                    fps=spec.get("fps", 8))
        sheet, slots = pack_sheet(named_frames)
        sheet_path = os.path.join(ASSETS_DIR, "kitty_sheet.png")
        sheet.save(sheet_path)
        meta = dict(sheet="kitty_sheet.png", sheet_size=[SHEET, SHEET],
                    slot_px=SLOT, slots=slots, anims=anims,
                    endings={e["name"]: e["name"] + ".png" for e in MANIFEST.ENDINGS})
        with open(os.path.join(ASSETS_DIR, "kitty_slots.json"), "w") as f:
            json.dump(meta, f, indent=1)
        print(f"[ok] {sheet_path} ({len(slots)} frames)")
        print(f"[ok] {os.path.join(ASSETS_DIR, 'kitty_slots.json')}")

    # ---- QA GATE (process step 8): art + animation checks on the
    # ---- final frames.  FAIL blocks the bake (nonzero exit) - the
    # ---- 'shimmer without movement' bug shipped three times on
    # ---- eyeballed contact sheets; it must not ship again.
    # ---- STAGE 9 (process step 9): the repeatable process.  Gait
    # ---- via the pose model + VLM description of every asset, all
    # ---- rolled into one QA_REPORT.md.  Runs BEFORE the gate exits
    # ---- - the report matters most on failure.  THE judge is
    # ---- run_qa - the same code path the auto-iteration loop uses.
    gait_specs = {}
    vlm_rows = {}
    specs = {s["name"]: s for s in MANIFEST.ASSETS}
    groups = {}
    if os.path.isdir(FRAMES_DIR):
        for fn in sorted(os.listdir(FRAMES_DIR)):
            if fn.endswith(".png"):
                root = fn[:-4].rsplit("_", 1)[0]
                groups.setdefault(root, []).append(fn[:-4])
    for root, names in sorted(groups.items()):
        spec = specs.get(root)
        if spec is None:
            continue
        names.sort()
        paths = [os.path.join(FRAMES_DIR, n + ".png") for n in names]
        subject = not spec.get("fill") and not spec.get("keep_bg")
        animated = len(paths) >= 2 and spec.get("fps", 1) > 1
        if animated and subject and spec.get("motion"):
            # pose-motion sets only - a glint twinkle has no joints
            kind = "human" if spec["group"] == "human" else "animal"
            gait_specs[root] = (kind, paths,
                                spec.get("fps", 1) >= 5)
        if subject or spec["group"] == "tile":
            vlm_rows[root] = vlm_describe(
                root, [Image.open(p).convert("RGBA") for p in paths])
    gait = run_gait_probe(gait_specs)
    fails, warns, clip_rows = [], [], {}
    for root, names in sorted(groups.items()):
        spec = specs.get(root)
        if spec is None:
            continue
        names.sort()
        frames = [Image.open(
            os.path.join(FRAMES_DIR, n + ".png")).convert("RGBA")
            for n in names]
        f, w, d = run_qa(spec, root, frames, gait.get(root))
        fails += f
        warns += w
        clip_rows[root] = d
    report = build_report(gait, vlm_rows, fails, warns, clip_rows)
    report_path = os.path.join(ASSETS_DIR, "QA_REPORT.md")
    with open(report_path, "w") as f:
        f.write(report)
    print(f"[report] {report_path}")
    export_qa_gifs(fails)   # the human inspection surface (step 9b)

    for w in warns:
        print(f"[qa] warn: {w}")
    for f in fails:
        print(f"[qa] FAIL: {f}")
    if fails:
        print(f"[qa] {len(fails)} failure(s) - bake REJECTED")
        return 1
    print("[qa] all checks pass")
    return 0


if __name__ == "__main__":
    sys.exit(main())
