# Model-driven art pipeline — architecture (2027-01-01)

> **Governing principle (user directive): never hand-tweak art.** The
> tooling must work unattended. The agent directs the API and QA's
> the output; it never hand-crafts frames. If a process needs
> babysitting to look right, the tooling is broken. The demo (Kitty
> Escape) is only the test suite — the *pipeline* is the product.

## The architecture

```
manifest (py16.artpipe) = the GAME's pure data (ASSETS/ENDINGS:
name, prompt, motion, frames, seed) - see games/kitty_art.py.
THE TOOL IS GENERIC: py16.artpipe makes art for ANY game; the
manifest says what to draw.
        │
        ▼
1. KEYFRAME      txt2img + pixel-art LoRA LOADED ('lora' request key)
                 gated candidate selection (border / subject-count /
                 score_frame).  ONE keyframe per character, cached:
                 identity + markings are byte-stable across every
                 animation of that character.
        │
        ▼
2. MOTION        Wan 2.1 image-to-video (ServerBackend.render_video)
                 keyframe + motion prompt ("a cat running to the
                 right") -> the MODEL generates the clip.  The model
                 animates; we never pose.
        │
        ▼
3. SAMPLE        N frames from the clip by MOTION-AWARE SAMPLING
                 (the window maximizing frame-to-frame change,
                 wrap pair included — the model makes the motion,
                 the sampler harvests the most of it) ->
                 the fixed post-chain (bg-remove -> snap -> quantize
                 -> reduce) -> game frames.
        │
        ▼
4. QA + ITERATE  ONE judge (gait + articulation + identity +
                 palette/junk/coverage + VLM) runs in the retry loop
                 AND the final report — two judges disagreeing once
                 (a set passing the loop then dying in the report)
                 is how "almost right" ships.  On REJECTION the
                 pipeline regenerates itself with a varied seed and
                 prompt-variant — fixed budget, zero manual calls.
                 One command, one QA_REPORT.md, one QA_GIFS/ gallery
                 (approved vs rejected).
```

## Why not the old approaches

- **Hand-authored skeleton maps + ControlNet pose + denoise sweeps** —
  artisanal. Measured dead ends: denoise ≤0.6 freezes the pose
  (gait 0.02), ≥0.9 destroys the art. Pixel/denoise knobs cannot
  separate pose-change from identity-survival; the video model can.
- **Prompting for a style** ("pixel art" in text) instead of loading
  the LoRA — the weights were sitting on disk the whole time.
- **One shot per asset + hand-fixing debris** — undercooked art
  ("scary, impressionistic" = not enough passes through the model).
  The pipeline gives every asset the same staged treatment.

## API surface (py16.artserver / request contract)

- `lora` request key — style is LOADED: `{"name", "strength_model"?,
  "strength_clip"?}` or plain name string.  ComfyUI: `LoraLoader`
  spliced after the checkpoint.  a1111 family: native
  `<lora:name:model:clip>`.  Unknown names fail loudly listing the
  server's real list.  (The deprecated local driver ignores it.)
- `ServerBackend.render_video(request)` — Wan I2V: `start_image`
  (keyframe, PIL or path) + `prompt` (motion) + `length/width/height/
  seed/steps/cfg` -> `[PIL frames]` of the clip.  Model files are
  auto-picked (unet prefers `i2v`, clip = umt5 type=wan, vae = wan)
  with explicit overrides.  The a1111 family has no I2V: clear error.

## QA instrument (measured facts)

- **Gait** = joint travel in body-diagonals, extremities only
  (wrists/ankles for humans via DWPose, paws via RTMPose ap10k —
  both preinstalled).  Frozen pair measures 0.02; real stride 0.17+;
  gate 0.15.  Pixel deltas measure *difference*, not motion — junk
  fakes them.
- **Identity** = palette-histogram L1 across a frame set (same
  character keeps its color distribution; different creatures don't).
- **VLM describe** (local moondream) — one description per asset in
  the report: "two identical characters", "purple dragon" catch what
  numbers miss.  Ask free-form + keyword flags.
- Masks are dumped to PNG: **when a metric disagrees with an image,
  read the image and fix the metric.**

## Repeatability rules

1. Asset specs are data (prompt/motion/frames/seed). No per-asset
   code, no per-asset knobs. One parameter set for all.
2. Any tuning the pipeline needs lives in pipeline constants — and
   is calibrated by the measurement tools (gait probe, QA gate),
   never by eyeballing frames.
3. The QA report is the acceptance test. A bake that fails the gate
   is not "almost done" — it is rejected, and the auto-iteration
   budget says how hard the pipeline tries on its own before that.
