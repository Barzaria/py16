# py16 art pipeline — diffusion model provenance & release-fitness record

> **DEPRECATED PATH.**  The bundled in-process SD runtime described
> here (the subprocess driver + these downloaded models) duplicates
> the work of a Stable Diffusion server on the same machine.  The
> primary path is now `py16.artserver.ServerBackend`: point py16 at a
> running ComfyUI or AUTOMATIC1111-family server
> (`PY16_SD_SERVER=http://host:8188` or `--server URL`).  This record
> stays as provenance for the models and the verification artifacts;
> the runtime path it describes remains functional for existing
> workflows until removal.

Date: 2026-12-31 · Track F (SD-venv side) · Companion code: `py16/scripts/art_sd_driver.py`

This is the release-fitness provenance record for the pixel-art diffusion stack used by
the py16 art pipeline. Model root: `/mnt/1TBInstalledDrive/pixel-art-models/`
(1 TB drive, never the root disk). The driver runs as a subprocess inside the ComfyUI
venv (`/mnt/1TBInstalledDrive/ComfyUI/.venv`, torch 2.7.1+cu126, diffusers 0.34.0,
Python 3.10) because the engine venv has no torch. The driver imports no py16 code.

Verification artifacts (sprites, requests, logs) are kept under
`/mnt/1TBInstalledDrive/pixel-art-models/_verify/`.

---

## 1. Download manifest

### 1a. `pixel-sprite-diffusion/` — Hypersniper/pixel-sprite-diffusion (model "small")

Source: <https://huggingface.co/Hypersniper/pixel-sprite-diffusion>
(fetched with `huggingface_hub` 0.33.4 `download --local-dir`; SHA-256 of the LFS
files matches the HF API LFS oids, so the download is integrity-verified).

| File | Bytes | SHA-256 |
|---|---:|---|
| `pixelart_onnx.py` (runtime: tokenizer, DDIM sampler, palette snap) | 9,724 | `d354ca578782709394374756deacfde67145b1db7cb502392caca8d7b3f5ec16` |
| `README.md` (model card, kept as provenance) | 8,261 | `030f04e8be853c786981513b417a8104fbf5db72338a94246329738ff92e06fa` |
| `onnx/config.json` (schedule, defaults, palette, file list) | 17,022 | `3d58aeabb62e5e7a05f55cd4c63469ccfa897f6b1b5bcf7823dffd6b43103c7d` |
| `onnx/clip_merges.txt` (tokenizer data) | 524,605 | `d308b7377a8ceaa9707a21614fe8c831b9196e197b7aeb69833359362907af02` |
| `onnx/clip_text.onnx` (CLIP ViT-B/32 text encoder) | 64,349,763 | `99e0e6ea1929a1b4986905a75512a0d26a25eba89818b2af5640adc91e175585` |
| `onnx/unet_small.onnx` (13.4M-param U-Net, held-out loss 0.0709) | 27,104,215 | `684cd4bcf8aeed0bd4ffbe18e5d6afd6936ed9880ba5568802adfb8f65fa8452` |

**Deliberately NOT downloaded** (recorded per release-fitness duty): `onnx/unet_large.onnx`
(181,229,645 B), `onnx/unet_xl.onnx` (403,298,934 B), `pytorch/small.pt` (53,811,707 B),
`pytorch/large.pt` (361,963,299 B), `pytorch/xl.pt` (806,099,429 B), `pixelart.js` (8,349 B).
The driver uses `model="small"` only; the small U-Net suffices for proof and for 16×16
sprites. Add any of the above by extending the download command's file list.

### 1b. `pixel-art-xl/` — nerijs/pixel-art-xl (SDXL LoRA)

Source: <https://huggingface.co/nerijs/pixel-art-xl>

| File | Bytes | SHA-256 |
|---|---:|---|
| `pixel-art-xl.safetensors` (SDXL LoRA, "pixel art" style) | 170,543,052 | `4234637cb80c998f41e348e6a6cb6bc20d8d038b2b0f256b6129b3b5e353eef7` |
| `README.md` (model card, kept as provenance) | 2,030 | `84229c7aa0e313f138a0e24f64f276be5e75cff84bcbc3ee93c8d29800183645` |

Model card notes (tuning knobs, **not** what the driver uses by default): downscale ×8
with nearest-neighbor for pixel-perfect output; LoRA strength 1.2 "works better" (the
driver uses the contracted 1.0); with an LCM LoRA it runs 8 steps / cfg 1.5.

### 1c. Pony V6 XL base checkpoint — user's existing local library (NOT downloaded here)

| Item | Value |
|---|---|
| Path | `/mnt/1TBInstalledDrive/ComfyUI/models/checkpoints/ponyDiffusionV6XL_v6StartWithThisOne.safetensors` |
| Bytes | 6,938,041,050 |
| SHA-256 | `67ab2fd8ec439a89b3fedb15cc65f54336af163c7eb5e4f2acc98f090a29b0b3` |
| Role | SDXL-architecture base for the pixel-art-xl LoRA; loaded via `StableDiffusionXLPipeline.from_single_file` (fp16). |
| Provenance | Pre-existing local library checkpoint, unmodified by this task. Consult its original distribution listing before any redistribution. |

**Documented fallback:** if `from_single_file` ever fights back, download
`stabilityai/stable-diffusion-xl-base-1.0` (CreativeML Open RAIL++-M) into
`/mnt/1TBInstalledDrive/pixel-art-models/stable-diffusion-xl-base-1.0/`; the driver
automatically falls back to that directory. (As of the verification run,
`from_single_file` works — no fallback snapshot is present or needed.)

---

## 2. License table

| Component | License | License URL / declaration | Commercial use |
|---|---|---|---|
| pixel-sprite-diffusion (code + ONNX weights) | **MIT** | <https://huggingface.co/Hypersniper/pixel-sprite-diffusion> (card `license: mit`); text: <https://opensource.org/license/mit> | ✅ Free commercial use, modification, redistribution; keep the MIT copyright + permission notice. |
| pixel-sprite-diffusion training data (Pixel Art Atlas 1.4M, `Angais/pixel-art-atlas-1.4m`) | **CC0 1.0** | <https://huggingface.co/datasets/Angais/pixel-art-atlas-1.4m> (card `license: cc0-1.0`) | ✅ No restrictions. Honest caveat: the dataset is itself synthetic/AI-generated sprites (Krea 2 Turbo + pixel-art LoRA), and image–caption agreement is not systematically reviewed (per its card). |
| pixel-art-xl (SDXL LoRA) | **CreativeML Open RAIL++-M** (inherited from the SDXL base it declares) | <https://huggingface.co/nerijs/pixel-art-xl> (card `license: creativeml-openrail-m`); text: <https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0/blob/main/LICENSE.md> | ✅ Outputs are commercially usable per RAIL++-M; use restrictions (Attachment A: no illegal/harmful uses) bind use of the model itself. |
| Pony V6 XL base checkpoint | User's local library copy (SDXL lineage) | Local file, see 1c | ⚠️ Not redistributed by this pipeline; check the original listing's terms before redistributing the checkpoint or claiming output rights beyond your local use. |
| sdxl fallback snapshot `stabilityai/stable-diffusion-xl-base-1.0` (not downloaded) | CreativeML Open RAIL++-M | <https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0/blob/main/LICENSE.md> | ✅ Same as pixel-art-xl row. |
| ControlNet OpenPose SDXL (`xinsir/controlnet-openpose-sdxl-1.0`) | **Apache-2.0** | <https://huggingface.co/xinsir/controlnet-openpose-sdxl-1.0> (card `license: apache-2.0`, verified from the downloaded README 2026-12-31) | ✅ Permissive; keep the Apache notice. Used only for the `anchor: "pose"` mode. |
| IP-Adapter SDXL (`h94/IP-Adapter`, `ip-adapter-plus_sdxl_vit-h.safetensors` + `ip-adapter-plus-face_sdxl_vit-h.safetensors` + `models/image_encoder`) | **Apache-2.0** | <https://huggingface.co/h94/IP-Adapter> (card `license: apache-2.0`, verified from the downloaded README 2026-12-31) | ✅ Permissive. Note: NOT MIT as commonly assumed — the card declares Apache-2.0. Identity-anchoring reference for `anchor: "pose"`. |
| DWPose preprocessor weights (`yzd-v/DWPose`: `dw-ll_ucoco_384.onnx`, `yolox_l.onnx`) | **Apache-2.0** | <https://huggingface.co/yzd-v/DWPose> (card `license: apache-2.0`, verified from the downloaded README 2026-12-31) | ✅ Permissive. Pose extraction only (no output rights). |

### ⚠️ Swap caution — Civitai #277680 "Pixel Art Diffusion XL – Sprite Shaper"

IF anyone swaps the Civitai checkpoint
[**#277680 "Pixel Art Diffusion XL – Sprite Shaper"**](https://civitai.com/models/277680)
(author "Yamer") into this pipeline in place of the pony base or the pixel-art-xl LoRA,
be aware of the **author-claim conflict**: the listing carries an explicit author claim
forbidding redistribution to platforms outside Civitai **and selling images without the
author's written consent**. That conflicts head-on with the RAIL++-M commercial-output
posture this record relies on. Do not use that checkpoint in a release build until the
claim is resolved (written permission or a different base). Our current stack
(pony base + nerijs pixel-art-xl LoRA) is unaffected.

---

## 3. Seeding scheme (reproducibility contract)

ONE seed base `S` comes from the request JSON; **frame `i` (i = 0..frames-1) is generated
with seed = S + i**:

- `psd16`: per frame, `PixelArt(...).sample(prompt, n=1, steps, cfg, seed=S+i)` — the
  runtime draws noise with `np.random.default_rng(S+i)`. Frame `i` therefore does **not**
  depend on the `frames` count (frame 3 of `frames=4` is byte-identical to the single
  frame of `frames=1` at the same seed).
- `sdxl`: per frame, `torch.Generator("cuda").manual_seed(S+i)`, plus
  `cudnn.benchmark=False` to favor determinism over autotune.

The same request always produces byte-identical PNGs (verified for psd16: two runs of
frames=4 seed=7 matched SHA-256 on all frames; sdxl is deterministic by construction on
this fixed GPU/software stack — GPU kernels are not contractually byte-stable across
driver or CUDA upgrades). The scheme is also documented in `art_sd_driver.py --help`.

## 4. img2img anchor choice

For `sdxl` with `anchor: "img2img"`, frame 0 is the plain txt2img anchor on seed `S`;
frame `i>0` is `StableDiffusionXLImg2ImgPipeline` seeded `S+i` with frame 0 (the 1024×1024
pre-downscale image) as init, **strength 0.45** (denoise), and the deterministic per-frame
prompt suffix `", walking pose, frame {i} of {n}"`. This is identity anchoring without
ControlNet: 0.45 strength keeps frame 0's palette/composition while letting the pose
shift; the suffix gives the sampler a per-frame differentiation signal. `anchor: "none"`
= independent frames on the seed scheme. For `psd16` the anchor is accepted but ignored
(its ONNX runtime has no img2img entry point) — same for `negative` there.

**Upgrade seam (intentionally not implemented):** the full ControlNet + IP-Adapter
pose-conditioned path for tight frame-to-frame identity. The img2img anchor is the cheap
stand-in until that lands.

## 5. Runtime & environment

- Driver CLI: `python art_sd_driver.py --request req.json --outdir DIR` → exactly one JSON
  line on stdout (`{"ok": true, "frames": [...]}` / `{"ok": false, "error": ...}`),
  diagnostics on stderr, exit 0/1. Also `--selftest` (no model load) and `--probe`.
- Runs inside the ComfyUI venv as a subprocess; the engine venv has no torch and the
  driver imports no py16 code (stdlib + PIL + model runtimes only).
- Env overrides: `PY16_SD_MODELS_DIR` (model root, also `--models-dir`), `PY16_SD_BASE_CKPT`
  (sdxl base checkpoint). Incidental HF config fetches are redirected to
  `<models>/_hf_cache` via `HF_HOME` so nothing lands on the root disk.
- GPU memory notes (12 GB RTX 4070): SDXL fp16 weights are normalized on CPU before
  `.to("cuda")`; the img2img pipeline shares weights via `**pipe.components`
  (`from_pipe` in diffusers 0.34 defaults `torch_dtype=float32` and OOMs — documented in
  the driver comments); VAE slicing + tiling enabled; `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.
- **pip installs made:** none required. `onnxruntime 1.22.1` (+ numpy 2.2.6, Pillow 11.3.0)
  was already present in the ComfyUI venv; `pip install onnxruntime` ran and was a no-op
  ("already satisfied"). No other venv was touched.

## 6. Honesty ceiling

Expect **70–80 % automation**. The pipeline reliably gets: native 16×16 sprite sheets,
palette-snapped colors, big-pixel SDXL tiles, and deterministic frame strips. What it
will not do unsupervised: composition-level art direction (the sdxl proof frames scatter
red clusters across a tiled backdrop rather than staging one clean hero prop), perfect
silhouettes, and production palette discipline. **Hero assets want hand cleanup** —
budget an artist pass; the recommended final step is an **Aseprite CLI** pass
(`aseprite --batch`) for palette culling, silhouette cleanup, and export sheets.
Treat generated frames as strong drafts, not shipped pixels.

## 7. Verification record (2026-12-31, RTX 4070 / ComfyUI venv)

### 7.1 `--selftest`
```
$ python art_sd_driver.py --selftest
{"ok": true, "selftest": true}        exit=0
```
Also passes under the torch-less engine python (stdout is one JSON line in both).

### 7.2 `--probe` (end-to-end psd16: 'red potion', seed 1, steps 32, cfg 1.5)
```
{"ok": true, "probe": true, "frames": ["/mnt/1TBInstalledDrive/pixel-art-models/_verify/probe/frame_000.png"]}   exit=0
```
Pixel check: `size (16, 16) mode RGB`, **44 unique colors**, min/max 2/248, top colors
`(128,128,128)`×100 (gray backdrop), `(4,2,14)`×32 (dark outline), `(196,31,37)`×14 /
`(210,41,39)`×8 (reds), `(134,140,183)`×10 (pink-white highlight). Visually (upscaled
×16 in `_verify/probe/frame_000_x16.png`): a scarlet potion-vessel silhouette with dark
navy outline and a specular highlight at upper-left on a mid-gray backdrop — a real,
palette-snapped 16×16 sprite.

### 7.3 Determinism — psd16, frames=4, seed=7, run twice (24×24 upscale path)
```
run 1: c3431632… frame_000.png  77854402… frame_001.png  fa5a5d04… frame_002.png  be666e97… frame_003.png
run 2: c3431632… frame_000.png  77854402… frame_001.png  fa5a5d04… frame_002.png  be666e97… frame_003.png
DETERMINISM OK: all 4 frames byte-identical
```
(full hashes in `_verify/`; diff of both sha256 lists is empty)

### 7.4 sdxl — frames=2, anchor img2img, 64×64 (worked)
```
{"ok": true, "frames": [".../sdxl/frame_000.png", ".../sdxl/frame_001.png"]}   exit=0   ~21 s warm
```
Mechanics all verified: `from_single_file` of the pony checkpoint (no config fight),
pixel-art-xl LoRA loaded at scale 1.0 (diffusers only warns the LoRA has no
text-encoder keys — expected for this file), frame 0 txt2img at 1024×1024 seed 7,
frame 1 img2img strength 0.45 seed 8 with suffix `'walking pose, frame 1 of 2'`,
nearest-neighbor downscale to 64×64. Two OOMs were hit and fixed first (diffusers-0.34
`from_pipe` fp32-dtype bug; then 1024² VAE-decode fragmentation → expandable CUDA
segments + VAE slicing/tiling). Quality honesty: both frames show the pixel-art style
(flat colors, hard pixels, ~2.5 k colors per 64×64 frame) and frame 1 visibly anchors to
frame 0's palette/layout, but composition is scattered red clusters on a gray tiled
backdrop — not a clean hero prop. cfg/steps tuning per the LoRA card is follow-up work.

### 7.5 Full contract smoke — `req.json` exactly per the 10-key contract
```json
{"model": "psd16", "prompt": "green slime", "negative": "blurry", "width": 32, "height": 32, "frames": 2, "seed": 42, "steps": 16, "cfg": 1.5, "anchor": "img2img"}
```
```
STDOUT (exactly one JSON line): {"ok": true, "frames": [".../smoke/frame_000.png", ".../smoke/frame_001.png"]}
exit=0
stderr: psd16: note: 'negative' prompt is ignored (runtime has none)
        psd16: note: anchor='img2img' is ignored (runtime has no img2img)
        psd16: frame 0 seed 42 -> frame_000.png
        psd16: frame 1 seed 43 -> frame_001.png
```
Error path (missing `seed` key): `{"ok": false, "error": "ValueError: request missing key(s): seed"}` exit=1.

### 7.6 anchor "pose" (ControlNet OpenPose + IP-Adapter + DWPose) — verified 2026-12-31

All on RTX 4070 12 GB (fp16; VAE slicing/tiling + `expandable_segments` as in
§7.4 — the pose stack (SDXL + ControlNet + IP-Adapter, image encoder kept on
CPU) fits with the same settings).

- **Determinism** — sdxl `anchor: "pose"`, frames=2, seed=7,
  `driving=[d0, d1]`, run twice: byte-identical both frames
  (`6ab7b331…` frame 0, `f017f261…` frame 1).
- **Real e2e** — driving images = two generated figures with DWPose-detectable
  bodies (`dg12`: 1 pose, `tp33`: 2 poses); output frames differ visibly
  (different pose conditioning), 64x64, distinct pixel content.
- **Error paths** — `anchor:"pose"` without `driving`:
  `{"ok": false, "error": "... requires request key 'driving' ..."}` exit 1;
  driving image with no detectable body (flat-color PNG):
  `{"ok": false, "error": "RuntimeError: no pose detected in /tmp/flat.png"}`
  exit 1 (naming the file). A `frames=1` request never consumes driving
  (frame 0 is txt2img) — no-pose errors only apply to driving images that
  are actually used.
- **One-entry driving list** repeats for every frame (contract rule).
- **Backward compat** — `anchor: "img2img"` unchanged and green.

Detection hit-rate caveat (honesty ceiling §6, pose edition): DWPose on the
LoRA's big-pixel output is flaky at 512² (1-2 bodies detected per 5 candidates
in the probe runs). Driving images should be realistic/clean figure renders —
the pixel look is for the OUTPUT, not the driving input. controlnet_aux
variant in use: `custom_controlnet_aux` (ComfyUI impact-pack ecosystem).
