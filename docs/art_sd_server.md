# Interacting with the SD server (and ControlNet)

The art pipeline generates through a **Stable Diffusion server**
(ComfyUI or an AUTOMATIC1111-family server) — `py16.artserver.ServerBackend`.
This page is the machine-facing how-to: how to start the server, how
py16 talks to it, how ControlNet pose-anchoring works, and where the
models live. **No step here should ever block on a download: all
required models are already on this machine** (see §4).

The bundled local SD runtime (`py16.artgen.SubprocessBackend` +
`scripts/art_sd_driver.py`) is **deprecated** — it duplicates the
server's work. See `docs/game_dev_practices.md` §6 for generation
pitfalls (render size, checkpoint pinning, sampling profile, prompt
nouns) and `docs/art_sd_models.md` for model provenance/licenses.

**Verified end-to-end 2026-12-31** against the ComfyUI install in §1:
`py16 art sd --check` detects it as `comfy`; a 2-frame `anchor="pose"`
request with a hand-drawn skeleton map produced two distinct pose-
controlled frames via the bring-your-own-skeleton fallback.

---

## 1. Start the server

ComfyUI install (this machine): `/mnt/1TBInstalledDrive/ComfyUI`,
venv `.venv` (torch 2.7.1+cu126). Launch from its own directory:

```bash
cd /mnt/1TBInstalledDrive/ComfyUI
.venv/bin/python main.py --listen 127.0.0.1 --port 8188 \
    --mmap-torch-files --cache-none
```

**Memory-safe flags (do not drop them):** this box has 23GB RAM and
the Wan video stack alone is 10.2GB (Q4_0 unet) + ~5GB (fp8 text
encoder).  Without `--mmap-torch-files`, model weights land in
anonymous (unevictable) RAM while being swapped between GPU and CPU
and the kernel OOM-KILLS the server mid-bake (three times on
2027-01-01 — `Killed` in the server log).  mmap makes weights
reclaimable file pages; `--cache-none` cuts the graph-output cache.
Other rules learned the hard way:

- The `artserver` model pickers prefer QUANTIZED weights
  (gguf unet, fp8 text encoder) automatically — a fp16 text encoder
  beside the 14B unet is an instant OOM.
- `pkill -f "python.*main.py"` matches the caller's own shell — use
  the `"main.py"` concatenation trick when killing the server.
- A render failure (dead server, transient blip) must be a FAILED
  VARIANT in the pipeline's retry loop, never a dead bake.

Health check and capability report:

```bash
py16 art sd --check --server http://127.0.0.1:8188
#   server       : available - ... (detected: comfy)
```

Configure the URL for generation via `PY16_SD_SERVER=http://host:8188`
(or pass `--server URL` to the CLI). ComfyUI answers on
`GET /object_info` (node catalog), `POST /prompt` (queue a graph),
`GET /history/<id>` (results) — that is the whole interop surface
`artserver` uses.

## 2. How py16 talks to the server

```python
from py16 import artgen
be = artgen.pick_backend("server",
                         server_url="http://127.0.0.1:8188",
                         checkpoint="ponyDiffusionV6XL_v6StartWithThisOne.safetensors")
frames = be.render(request)   # request dict -> list of PIL frames
```

Request contract (same for every backend):
`model, prompt, negative, width, height, frames, seed, steps, cfg,
anchor` + optional `driving, frame_suffix, denoise`.

Three server facts that silently produce garbage if ignored
(learned 2026-12-31; details + more in `game_dev_practices.md` §6):

1. **The server samples at the request size** — render at ≥512 and
   shrink afterwards ("generate LARGE, make it smaller" is mandatory).
2. **Pin the checkpoint.**  Auto-pick for `model='psd16'` is "else the
   first entry" — with a photo-realistic checkpoint first, props come
   back as photo mush.  Pass `checkpoint=` explicitly.
3. **One sampling profile**: steps 40 / cfg 6.5 on Pony-class
   checkpoints (the old psd16 `cfg 1.5` is LCM tuning for the
   deprecated local runtime).

Available checkpoints on this server (`/object_info/CheckpointLoaderSimple`):
`ponyDiffusionV6XL_v6StartWithThisOne` (pixel-art-capable — the one to
pin), `waiNSFWIllustrious_v120`, `perfectionRealisticILXL_v20`.

## 3. ControlNet pose-anchoring (`anchor="pose"`)

Pose and identity are **separate controls**: the seed keeps the
character, the ControlNet hint keeps the pose.  This is the structural
fix for "animation frames all shimmer in one pose" (see
`game_dev_practices.md` §2 — img2img denoise cannot do both jobs).

```python
req = dict(model="sdxl", prompt=..., negative=...,
           width=512, height=512, frames=5, seed=CAT_SEED,
           steps=40, cfg=6.5,
           anchor="pose",
           driving=["skeleton_run_1.png", ...],   # one pose map per frame
           denoise=0.55)                          # optional; 0.55 default
```

Mechanics (`artserver.ServerBackend.render`): frame 0 is txt2img (the
identity anchor); each frame *i*>0 is img2img from frame 0 with the
driving image *i* wired through ControlNet
(`LoadImage -> [preprocessor] -> ControlNetApplyAdvanced -> KSampler`),
`denoise` default `POSE_DENOISE = 0.55`.

**Driving images = skeleton maps.**  This server has no
openpose/dwpose preprocessor node, so `artserver` takes its documented
"bring your own skeleton map" fallback: the driving image is consumed
**as-is** as an OpenPose-style hint (black background, colored stick
limbs).  Draw them programmatically — and note this is a *feature* for
game art: DWPose is human-body-only and fails on quadrupeds
("no pose detected"); hand-drawn skeleton maps drive cats, crabs,
anything.

### Installing the ControlNet model (already done on this machine)

ComfyUI's `ControlNetLoader` lists `models/controlnet/*.safetensors`.
The openpose SDXL controlnet is downloaded at:

```
/mnt/1TBInstalledDrive/pixel-art-models/controlnet-openpose-sdxl-1.0/diffusion_pytorch_model.safetensors
   (2.5 GB, diffusers-format, provenance in docs/art_sd_models.md)
```

Install = **symlink it in with a name containing `pose`** (the engine
picks the first advertised name containing "pose" —
`artserver._pick_comfy_controlnet`):

```bash
ln -sf /mnt/1TBInstalledDrive/pixel-art-models/controlnet-openpose-sdxl-1.0/diffusion_pytorch_model.safetensors \
       /mnt/1TBInstalledDrive/ComfyUI/models/controlnet/controlnet-openpose-sdxl-1.0.safetensors
```

No server restart needed: ComfyUI re-lists `models/controlnet` on the
next `/object_info/ControlNetLoader` query.  Verify:

```bash
curl -s http://127.0.0.1:8188/object_info/ControlNetLoader
# -> "controlnet-openpose-sdxl-1.0.safetensors"
```

## 4. Model inventory — do not block on downloads

Everything the art pipeline needs is on the 1 TB drive
(`/mnt/1TBInstalledDrive/`, never the root disk):

| Model | Where | Used for |
|---|---|---|
| Pony V6 XL checkpoint | server checkpoint list (`ComfyUI/models/checkpoints/`) | every generation (pin it) |
| controlnet-openpose-sdxl-1.0 | `pixel-art-models/controlnet-openpose-sdxl-1.0/` → symlinked into `ComfyUI/models/controlnet/` | `anchor="pose"` |
| pixel-art-xl LoRA | `pixel-art-models/pixel-art-xl/` | optional style LoRA |
| pixel-sprite-diffusion (ONNX) | `pixel-art-models/pixel-sprite-diffusion/` | legacy local driver only (deprecated) |

If a needed model is missing from the *server's* list, it is almost
always an **install (copy/symlink), not a download** — look in
`pixel-art-models/` first.  Provenance, versions and licenses:
`docs/art_sd_models.md`.
