#!/usr/bin/env python3
"""art_sd_driver.py -- standalone diffusion backend driver for the py16 art pipeline.

.. deprecated::
    The bundled in-process SD runtime (this script + SubprocessBackend +
    the downloaded models in docs/art_sd_models.md) duplicates the work
    of a Stable Diffusion server on the same machine.  Generate through
    a running SD server instead (PY16_SD_SERVER=http://host:8188 or
    --server URL -> py16.artserver.ServerBackend; ComfyUI or an
    AUTOMATIC1111-family server).  This driver remains functional for
    existing workflows until removal.

Runs ONLY inside a diffusion-capable Python (the ComfyUI venv: torch 2.7.1+cu126,
diffusers 0.34.0).  It is a subprocess of the engine and MUST NOT import py16:
stdlib + PIL + model runtimes only.  The engine venv itself has no torch.

CLI
    python art_sd_driver.py --request req.json --outdir DIR
    python art_sd_driver.py --selftest
    python art_sd_driver.py --probe [--outdir DIR]

Protocol: exactly ONE JSON line on stdout --
    {"ok": true,  "frames": ["<abs path of frame_000.png>", "..."]}   exit 0
    {"ok": false, "error": "<message>"}                               exit 1
All diagnostics go to stderr (stray stdout from model libs is rerouted there,
so stdout carries the JSON line and nothing else).

REQUEST CONTRACT (fixed -- artgen.py speaks this, implement exactly):
    {"model": "psd16"|"sdxl", "prompt": str, "negative": str,
     "width": int, "height": int, "frames": int, "seed": int,
     "steps": int, "cfg": float, "anchor": "none"|"img2img"|"pose",
     "driving": [image_path, ...]}    <- "driving" is OPTIONAL; the other
                                         ten keys are always required

    "driving" = list of image file paths (strings), consumed only by anchor
    "pose".  Contract rules:
      * anchor "pose" REQUIRES "driving" with >= 1 entry -- otherwise an
        error JSON naming 'driving' is emitted (also when it is empty or
        not a list of strings).
      * frame i>0 takes its pose skeleton from
        driving[min(i, len(driving)-1)]: a one-entry list therefore repeats
        for every frame, and extra entries beyond the used ones are ignored.
      * anchor "none"/"img2img" with "driving" present -> "driving" is
        IGNORED (not even type-checked; documented, backward compatible).
      * psd16 ignores "pose" like it ignores "img2img" (logged).
      * if DWPose finds no pose in a driving image that is used, the error
        names that file: 'no pose detected in <path>'.

SEEDING SCHEME (reproducibility contract):
    ONE seed base S comes from the request; frame i (i = 0..frames-1) is
    generated with seed = S + i.
      * psd16: per frame, PixelArt(...).sample(prompt, n=1, steps, cfg,
        seed=S+i) -- noise = np.random.default_rng(S+i).standard_normal(...).
        Frame i is therefore identical whether or not the other frames are
        requested (it does not depend on `frames`).
      * sdxl:  per frame, torch.Generator("cuda").manual_seed(S+i).
    anchor="img2img" (sdxl only): frame 0 is the txt2img anchor on seed S;
    frame i>0 is SDXL img2img from frame 0 (strength/denoise 0.45) with the
    deterministic per-frame prompt suffix ", walking pose, frame {i} of {n}"
    on seed S+i -- identity anchoring without ControlNet.
    anchor="pose" (sdxl only; requires "driving"): frame 0 is the txt2img
    anchor on seed S; frame i>0 is StableDiffusionXLControlNetPipeline
    conditioned on a DWPose OpenPose skeleton map extracted from
    driving[min(i, len(driving)-1)], + IP-Adapter identity reference = the
    generated frame 0 (ip_adapter_scale 0.7), with the SAME prompt suffix
    scheme and seed S+i.
    The same request always yields byte-identical PNGs (verified for psd16;
    sdxl is deterministic by construction on a fixed GPU stack).

MODEL NOTES:
    psd16  Hypersniper/pixel-sprite-diffusion shipped runtime
           (pixelart_onnx.py, ONNX, model="small"), native 16x16 sprites,
           palette-snapping DDIM sampler.  `negative` and `anchor` are
           accepted but unused (the runtime has no negative prompt and no
           img2img entry point).  If the request wants another width/height,
           frames are nearest-neighbor resized (upscaled) to the requested
           size -- the engine pipeline's grid_snap recovers the native grid.
    sdxl   StableDiffusionXLPipeline fp16 on GPU.  Base = local Pony V6 XL
           checkpoint via from_single_file (fallback: a local
           "stable-diffusion-xl-base-1.0" snapshot under --models-dir) plus
           the pixel-art-xl LoRA at scale 1.0.  Frames are generated one at a
           time at 1024x1024 ("big-pixel" style) and nearest-neighbor
           downscaled to the requested size (64 typical).

POSE ANCHOR (the former upgrade seam, now implemented):
anchor "pose" = per-frame ControlNet OpenPose conditioning (DWPose skeleton
of the driving frame) + IP-Adapter identity anchoring to frame 0, instead of
the img2img stand-in.  Stack (all weights local under --models-dir, nothing
fetched at run time; provenance + licenses in docs/art_sd_models.md):
  * ControlNetModel  xinsir/controlnet-openpose-sdxl-1.0 (diffusers format)
  * IP-Adapter       h94/IP-Adapter ip-adapter-plus-face_sdxl_vit-h
                     (fallback ip-adapter-plus_sdxl_vit-h) + OpenCLIP
                     ViT-H-14 image encoder, ip_adapter_scale 0.7
  * DWPose           comfyui_controlnet_aux 1.1.6 ONNX weights (yzd-v/DWPose
                     yolox_l.onnx + dw-ll_ucoco_384.onnx) via OpenCV DNN CPU
                     (onnxruntime CPU fallback), explicit local paths.
"""

from __future__ import annotations

import argparse
import contextlib
import importlib.util
import json
import math
import os
import sys
import tempfile
import traceback
from pathlib import Path

DEFAULT_MODELS_DIR = "/mnt/1TBInstalledDrive/pixel-art-models"
PONY_CKPT = (
    "/mnt/1TBInstalledDrive/ComfyUI/models/checkpoints/"
    "ponyDiffusionV6XL_v6StartWithThisOne.safetensors"
)
PROBE_PROMPT = "red potion"
PROBE_SEED = 1
PROBE_STEPS = 32  # pixel-sprite-diffusion config.json default
PROBE_CFG = 1.5   # ditto (its trained guidance scale; NOT SDXL's 7.0)
SDXL_NATIVE = 1024
IMG2IMG_STRENGTH = 0.45

# ---- anchor="pose" stack (provenance: docs/art_sd_models.md) --------------
CONTROLNET_DIR = "controlnet-openpose-sdxl-1.0"   # under models dir
IP_ADAPTER_DIR = "ip-adapter"                     # under models dir
IP_ADAPTER_WEIGHTS = (           # first (subfolder, weight_name) that exists wins
    ("sdxl_models", "ip-adapter-plus-face_sdxl_vit-h.safetensors"),
    ("sdxl_models", "ip-adapter-plus_sdxl_vit-h.safetensors"),
)
IP_ADAPTER_SCALE = 0.7     # identity strength; 0.6-0.8 band, 0.7 settled on
CONTROLNET_SCALE = 1.0     # OpenPose skeleton conditioning scale
DWPOSE_DIR = "dwpose"      # under models dir
DWPOSE_DET = "yolox_l.onnx"
DWPOSE_POSE = "dw-ll_ucoco_384.onnx"
POSE_MAP_SIZE = SDXL_NATIVE  # driving images stretch-resized to this square

REQUEST_KEYS = (
    "model", "prompt", "negative", "width", "height",
    "frames", "seed", "steps", "cfg", "anchor",
)
OPTIONAL_KEYS = ("driving", "frame_suffix", "denoise", "lora")  # optional extras
# "lora" ({'name', 'strength_model', 'strength_clip'} or str) is
# HONORED ONLY by the server backends (ServerBackend splices
# LoraLoader / emits a1111 <lora:>).  The local driver IGNORES it:
# its deprecated runtime loads no per-request LoRA.

SEEDING_HELP = """\
seeding scheme (reproducibility contract):
  ONE seed base S comes from the request; frame i (i = 0..frames-1) is
  generated with seed = S + i.
    psd16: PixelArt(...).sample(prompt, n=1, steps, cfg, seed=S+i) per frame
           (noise drawn by np.random.default_rng(S+i)); frame i does not
           depend on the `frames` count.
    sdxl : torch.Generator("cuda").manual_seed(S+i) per frame.
  anchor="img2img" (sdxl only): frame 0 = txt2img anchor on seed S; frame i>0
  = SDXL img2img from frame 0 (strength 0.45) with prompt suffix
  ", walking pose, frame {i} of {n}" on seed S+i (identity anchoring without
  ControlNet).  anchor="none" = independent frames on the seed scheme.
  anchor="pose" (sdxl only, REQUIRES "driving"): frame 0 = txt2img anchor on
  seed S; frame i>0 = SDXL + ControlNet-OpenPose conditioned on the DWPose
  skeleton of driving[min(i, len(driving)-1)] + IP-Adapter identity reference
  frame 0 (ip_adapter_scale 0.7), same prompt suffix, seed S+i.
  The same request always produces byte-identical PNGs.

request keys:
  the ten keys above are always required.  "driving" (list of image file
  paths) is optional and only used by anchor "pose" (>= 1 entry required
  there; with "none"/"img2img" it is ignored).  psd16 ignores "pose"/
  "img2img"/"driving" like it ignores "negative".

models:
  psd16 = Hypersniper/pixel-sprite-diffusion ONNX runtime (native 16x16;
          `negative` and `anchor` are ignored; other sizes are nearest-
          neighbor resizes of the 16x16 frames).
  sdxl  = SDXL fp16 (Pony V6 XL checkpoint via from_single_file, fallback a
          local stable-diffusion-xl-base-1.0 snapshot) + pixel-art-xl LoRA
          scale 1.0, 1024x1024 frames nearest-neighbor downscaled to the
          requested size.
"""


def frame_prompt(prompt, i, n, suffix=None):
    """Deterministic per-frame prompt suffix (img2img and pose anchors).
    ``suffix`` (request key 'frame_suffix') replaces the legacy default;
    {i}/{n} placeholders are filled per frame."""
    if suffix:
        try:
            s = suffix.format(i=i, n=n)
        except (KeyError, IndexError, ValueError):
            s = suffix
        return f"{prompt}, {s}"
    return f"{prompt}, walking pose, frame {i} of {n}"


def emit(obj, stream):
    """Write exactly one JSON line and flush."""
    stream.write(json.dumps(obj) + "\n")
    stream.flush()


def log(msg):
    sys.stderr.write(f"[art_sd_driver] {msg}\n")
    sys.stderr.flush()


def validate_request(data):
    """Return a normalized request dict, or raise ValueError with a clear message."""
    if not isinstance(data, dict):
        raise ValueError("request must be a JSON object")
    missing = [k for k in REQUEST_KEYS if k not in data]
    if missing:
        raise ValueError("request missing key(s): " + ", ".join(missing))
    extra = [k for k in data if k not in REQUEST_KEYS and k not in OPTIONAL_KEYS]
    if extra:
        log("ignoring unknown request key(s): " + ", ".join(sorted(extra)))

    req = {}
    model = data["model"]
    if model not in ("psd16", "sdxl"):
        raise ValueError("model must be 'psd16' or 'sdxl' (got %r)" % (model,))
    req["model"] = model

    for key in ("prompt", "negative"):
        if not isinstance(data[key], str):
            raise ValueError("request key %r must be a string" % (key,))
        req[key] = data[key]

    def need_int(key, lo):
        v = data[key]
        if isinstance(v, bool) or not isinstance(v, int):
            raise ValueError("request key %r must be an integer" % (key,))
        if v < lo:
            raise ValueError("request key %r must be >= %d (got %d)" % (key, lo, v))
        return v

    req["width"] = need_int("width", 1)
    req["height"] = need_int("height", 1)
    req["frames"] = need_int("frames", 1)
    req["seed"] = need_int("seed", 0)
    req["steps"] = need_int("steps", 1)

    cfg = data["cfg"]
    if isinstance(cfg, bool) or not isinstance(cfg, (int, float)):
        raise ValueError("request key 'cfg' must be a number")
    cfg = float(cfg)
    if not math.isfinite(cfg) or cfg < 0:
        raise ValueError("request key 'cfg' must be finite and >= 0")
    req["cfg"] = cfg

    if "frame_suffix" in data:
        s = data["frame_suffix"]
        if not isinstance(s, str):
            raise ValueError("request key 'frame_suffix' must be a string")
        req["frame_suffix"] = s
    if "denoise" in data:
        d = data["denoise"]
        if isinstance(d, bool) or not isinstance(d, (int, float)):
            raise ValueError("request key 'denoise' must be a number")
        if not 0 < float(d) <= 1:
            raise ValueError("request key 'denoise' must be in (0, 1]")
        req["denoise"] = float(d)

    anchor = data["anchor"]
    if anchor not in ("none", "img2img", "pose"):
        raise ValueError(
            "anchor must be 'none', 'img2img' or 'pose' (got %r)" % (anchor,)
        )
    req["anchor"] = anchor

    driving = data.get("driving")
    if anchor == "pose":
        # Contract: anchor "pose" REQUIRES "driving" with >= 1 entry.
        if not isinstance(driving, list) or not driving \
                or not all(isinstance(p, str) and p for p in driving):
            raise ValueError(
                "anchor 'pose' requires request key 'driving' with a "
                "non-empty list of image file paths (got %r)" % (driving,)
            )
        req["driving"] = list(driving)
    elif driving is not None:
        # Documented, backward compatible: "driving" is IGNORED for anchor
        # "none"/"img2img" (its contents are not even validated).
        log("ignoring request key 'driving' (anchor %r does not use it)" % anchor)
    return req


def clean_old_frames(outdir):
    for p in sorted(outdir.glob("frame_*.png")):
        name = p.name
        if name.startswith("frame_") and name[6:-4].isdigit():
            p.unlink()
            log(f"removed stale {name}")


def majority_downscale(img, w, h, max_colors=8):
    """Block-merge img down to w x h: each source block becomes its
    dominant color, with near-identical colors (the pixel LoRA's dither
    stipple) counted together. This flattens the noise at the boundary
    instead of preserving it the way nearest-neighbor does, so the
    engine's palette quantizer receives flat regions rather than
    texture. A 3px median pre-pass removes spurious micro-detail (the
    LoRA draws glyph-like decoration around subjects) without touching
    real pixel-art blocks. Non-integer scales fall back to
    nearest-neighbor."""
    import numpy as np
    from PIL import Image, ImageFilter

    src_img = img.convert("RGB")
    sh, sw = src_img.size[1], src_img.size[0]
    if sw < w or sh < h:
        return src_img.resize((w, h), Image.NEAREST)   # upscaling: NN is right
    if sw % w or sh % h:
        return src_img.resize((w, h), Image.NEAREST)   # non-integer block grid
    bx, by = sw // w, sh // h
    if bx >= 4 and by >= 4:
        src_img = src_img.filter(ImageFilter.MedianFilter(3))
    src = np.asarray(src_img, dtype=np.int32)
    blocks = src.reshape(h, by, w, bx, 3)
    # (clustering moved below; max_colors=None returns block-merge only)
    out = np.empty((h, w, 3), dtype=np.uint8)
    for j in range(h):
        for i in range(w):
            blk = blocks[j, :, i, :, :].reshape(-1, 3)
            keys = ((blk >> 5) * np.array([64, 8, 1])).sum(axis=1)
            vals, counts = np.unique(keys, return_counts=True)
            win = keys == vals[counts.argmax()]
            out[j, i] = blk[win].mean(axis=0).round().astype(np.uint8)
    merged = Image.fromarray(out, "RGB")
    if max_colors is None:
        return merged
    return _merge_colors(merged, max_colors)


def _cluster_colors(images, max_colors):
    """Deterministic k-means over the pooled pixels of a batch (seeds =
    the most common colors, fixed iterations). One palette for every
    frame - clustered separately, frames flip edge colors against each
    other and the animation 'boils'."""
    import numpy as np
    flat = np.concatenate([np.asarray(im.convert("RGB"), dtype=np.int32)
                           .reshape(-1, 3) for im in images])
    colors, counts = np.unique(flat, axis=0, return_counts=True)
    if len(colors) <= max_colors:
        return colors.astype(np.float64)
    order = np.argsort(-counts, kind="stable")[:max_colors]
    centers = colors[order].astype(np.float64)
    for _ in range(10):
        d = ((flat[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
        assign = d.argmin(axis=1)
        for k in range(max_colors):
            m = assign == k
            if m.any():
                centers[k] = flat[m].mean(axis=0)
    return centers


def _map_colors(img, centers):
    """Snap every pixel of img to its nearest center."""
    import numpy as np
    from PIL import Image
    arr = np.asarray(img.convert("RGB"), dtype=np.int32)
    flat = arr.reshape(-1, 3)
    d = ((flat[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
    out = centers[d.argmin(axis=1)].round().clip(0, 255).astype(np.uint8)
    return Image.fromarray(out.reshape(arr.shape), "RGB")


def _merge_colors(img, max_colors=8):
    """Single-image color snap (palette-clustering step)."""
    return _map_colors(img, _cluster_colors([img], max_colors))


def save_frame(img, outdir, i):
    """Save one RGB PNG as frame_<i:03d>.png; return its absolute path."""
    path = outdir / f"frame_{i:03d}.png"
    img.convert("RGB").save(path, format="PNG")
    return str(path.resolve())


# ---------------------------------------------------------------- psd16 --

def generate_psd16(req, models_dir, outdir):
    import numpy as np
    from PIL import Image

    repo = models_dir / "pixel-sprite-diffusion"
    runtime_py = repo / "pixelart_onnx.py"
    onnx_dir = repo / "onnx"
    if not runtime_py.is_file():
        raise RuntimeError(f"psd16 runtime missing: {runtime_py}")
    if not (onnx_dir / "config.json").is_file():
        raise RuntimeError(f"psd16 onnx assets missing: {onnx_dir}/config.json")

    spec = importlib.util.spec_from_file_location("pixelart_onnx", runtime_py)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    log("psd16: loading PixelArt runtime (model='small')")
    pa = mod.PixelArt(str(onnx_dir), model="small")

    if req["negative"]:
        log("psd16: note: 'negative' prompt is ignored (runtime has none)")
    if req["anchor"] in ("img2img", "pose"):
        log(f"psd16: note: anchor={req['anchor']!r} is ignored "
            "(runtime has no img2img/ControlNet entry point)")
    if req.get("driving"):
        log("psd16: note: 'driving' is ignored")

    paths = []
    for i in range(req["frames"]):
        seed_i = req["seed"] + i  # seeding scheme: frame i uses seed S+i
        arr = pa.sample(
            req["prompt"], n=1, steps=req["steps"], cfg=req["cfg"], seed=seed_i
        )
        arr = np.asarray(arr)
        if arr.ndim != 4 or arr.shape[0] != 1 or arr.shape[1] != 16 \
                or arr.shape[2] != 16 or arr.shape[3] != 3:
            raise RuntimeError(f"unexpected psd16 output shape {arr.shape}")
        img = Image.fromarray(arr[0].astype("uint8"))
        if img.size != (req["width"], req["height"]):
            img = img.resize((req["width"], req["height"]), Image.NEAREST)
        paths.append(save_frame(img, outdir, i))
        log(f"psd16: frame {i} seed {seed_i} -> frame_{i:03d}.png")
    return paths


# ----------------------------------------------------------------- sdxl --

def load_sdxl_base(models_dir):
    """Return (description, StableDiffusionXLPipeline fp16 on CPU).

    Primary: the local Pony V6 XL checkpoint via from_single_file.
    Fallback: a local `stable-diffusion-xl-base-1.0` snapshot under models_dir.
    """
    import torch
    from diffusers import StableDiffusionXLPipeline

    pony = Path(os.environ.get("PY16_SD_BASE_CKPT") or PONY_CKPT)
    fallback = models_dir / "stable-diffusion-xl-base-1.0"
    problems = []
    if pony.is_file():
        try:
            pipe = StableDiffusionXLPipeline.from_single_file(
                str(pony), torch_dtype=torch.float16
            )
            return f"{pony} (from_single_file)", pipe
        except Exception as e:  # noqa: BLE001 - report and try fallback
            problems.append(f"from_single_file({pony}) failed: {e}")
            log(problems[-1])
    else:
        problems.append(f"pony checkpoint not found at {pony}")
    if fallback.is_dir():
        try:
            pipe = StableDiffusionXLPipeline.from_pretrained(
                str(fallback), torch_dtype=torch.float16
            )
            return f"{fallback} (from_pretrained fallback)", pipe
        except Exception as e:  # noqa: BLE001
            problems.append(f"from_pretrained({fallback}) failed: {e}")
            log(problems[-1])
    else:
        problems.append(f"fallback snapshot not found at {fallback}")
    raise RuntimeError("no sdxl base available: " + "; ".join(problems))


def load_dwpose(models_dir):
    """DWPose detector over the local yzd-v/DWPose ONNX weights.

    Uses comfyui_controlnet_aux 1.1.6 (custom_controlnet_aux) DwposeDetector /
    Wholebody with EXPLICIT local paths -- no hub fetch, no root-disk cache.
    (The PyPI `controlnet_aux` 0.0.10 DWPose needs the MMLab stack + .pth
    checkpoints and cannot consume these ONNX weights -- see
    docs/art_sd_models.md.)  Weights run on OpenCV DNN CPU here (onnxruntime
    CPU is the fallback inside Wholebody), so pose extraction is
    deterministic and never touches the generation GPU.
    """
    from custom_controlnet_aux.dwpose import DwposeDetector
    from custom_controlnet_aux.dwpose.wholebody import Wholebody

    dw = models_dir / DWPOSE_DIR
    det, pose = dw / DWPOSE_DET, dw / DWPOSE_POSE
    for p in (det, pose):
        if not p.is_file():
            raise RuntimeError(f"DWPose weight missing: {p}")
    return DwposeDetector(Wholebody(det_model_path=str(det),
                                    pose_model_path=str(pose)))


def pose_map_for(detector, path):
    """PIL OpenPose skeleton map (POSE_MAP_SIZE square) for one driving image.

    Raises RuntimeError naming the file when it is missing/unreadable or when
    DWPose detects no pose in it.  The driving image is stretch-resized to
    POSE_MAP_SIZE square first (documented), so the map always matches the
    1024x1024 generation size.
    """
    import numpy as np
    from PIL import Image

    p = Path(path)
    if not p.is_file():
        raise RuntimeError(f"driving image not found: {path}")
    try:
        img = Image.open(p).convert("RGB")
    except Exception as e:  # noqa: BLE001 - report as a clear contract error
        raise RuntimeError(f"driving image not readable: {path} ({e})") from e
    img = img.resize((POSE_MAP_SIZE, POSE_MAP_SIZE), Image.BICUBIC)
    poses = detector.detect_poses(np.asarray(img))
    if not poses:
        raise RuntimeError(f"no pose detected in {path}")
    return detector(
        img,
        detect_resolution=POSE_MAP_SIZE,
        include_body=True,
        include_hand=True,
        include_face=True,
        output_type="pil",
    )


def cpu_image_encoder(encoder):
    """Wrap a CLIP image encoder so its forward runs on CPU (VRAM saver).

    SDXL + ControlNet + IP-Adapter + a GPU image encoder overshoots the
    12 GB card once the VAE decode transient lands; keeping the image
    encoder on CPU (it runs once per call on a 224x224 crop, ~2-4 s fp32)
    buys the headroom.  The encoder is kept in fp32 (CPU fp16 kernels are
    the shaky part) and the returned embeds are cast to fp16 on the caller's
    device so the fp16 IP-Adapter projections keep their dtype flow.
    Returned object is a torch.nn.Module (torch is imported lazily so
    --selftest still runs on the torch-less engine python).
    """
    import torch

    class _CpuImageEncoder(torch.nn.Module):
        def __init__(self, enc):
            super().__init__()
            self.enc = enc.to("cpu").to(torch.float32)

        def forward(self, *args, **kwargs):
            device = None
            for a in args:
                if isinstance(a, torch.Tensor):
                    device = a.device
                    break
            cpu_args = [a.to("cpu") if isinstance(a, torch.Tensor) else a
                        for a in args]
            cpu_kwargs = {k: (v.to("cpu") if isinstance(v, torch.Tensor) else v)
                          for k, v in kwargs.items()}
            out = self.enc(*cpu_args, **cpu_kwargs)
            if device is not None:
                for k, v in list(out.items()):
                    if isinstance(v, torch.Tensor):
                        out[k] = v.to(device=device, dtype=torch.float16)
                    elif isinstance(v, (tuple, list)) and v and isinstance(v[0], torch.Tensor):
                        out[k] = type(v)(t.to(device=device, dtype=torch.float16) for t in v)
            return out

    return _CpuImageEncoder(encoder)


def build_pose_stack(pipe, models_dir):
    """Build the anchor="pose" GPU stack on top of the loaded txt2img pipe.

    Called lazily at the first conditioned frame so the frame-0 VAE-decode
    transient runs with only the base stack resident.  Everything the
    ControlNet/IP-Adapter path adds is fp16 on the GPU except the CLIP
    image encoder, which is wrapped to run on CPU (see cpu_image_encoder).
    """
    import torch
    from diffusers import ControlNetModel, StableDiffusionXLControlNetPipeline

    cn_dir = models_dir / CONTROLNET_DIR
    if not (cn_dir / "config.json").is_file():
        raise RuntimeError(f"ControlNet OpenPose model missing: {cn_dir}")
    controlnet = ControlNetModel.from_pretrained(
        str(cn_dir), torch_dtype=torch.float16, local_files_only=True
    )
    # Shares weights with txt2img via pipe.components (the from_pipe
    # fp32-dtype pitfall is documented above).
    cnet_pipe = StableDiffusionXLControlNetPipeline(
        **pipe.components, controlnet=controlnet
    )
    ip_dir = models_dir / IP_ADAPTER_DIR
    ip_pick = next(
        ((s, w) for s, w in IP_ADAPTER_WEIGHTS if (ip_dir / s / w).is_file()),
        None,
    )
    if ip_pick is None:
        raise RuntimeError(
            f"IP-Adapter weight missing under {ip_dir} "
            f"(tried: {[w for _, w in IP_ADAPTER_WEIGHTS]})"
        )
    ip_sub, ip_weight = ip_pick
    cnet_pipe.load_ip_adapter(
        str(ip_dir),
        subfolder=ip_sub,
        weight_name=ip_weight,
        image_encoder_folder=(ip_dir / "models" / "image_encoder").as_posix(),
        local_files_only=True,
    )
    cnet_pipe.set_ip_adapter_scale(IP_ADAPTER_SCALE)
    # load_ip_adapter may add fp32 modules (projections, image encoder);
    # normalize to fp16 (no-op for the shared fp16 weights), move the one
    # non-shared GPU module (ControlNet) over, and keep the image encoder
    # on CPU.
    cnet_pipe.to(dtype=torch.float16)
    cnet_pipe.controlnet.to("cuda")
    cnet_pipe.image_encoder = cpu_image_encoder(cnet_pipe.image_encoder)
    # VAE tiling: the SDXL VAE's default tile_latent_min_size (128) equals
    # the 128x128 latent of a 1024^2 decode, so tiling silently never
    # engages and the fp32-upcast decode needs a ~4 GB transient -- OOM
    # with the pose stack resident.  512x512 sample tiles (25%% overlap,
    # feathered blending, deterministic) cut that ~4x.  Only the pose
    # frames decode with these knobs: frame 0 and the none/img2img paths
    # keep the default, byte-stable decode.
    pipe.vae.tile_sample_min_size = 512
    pipe.vae.tile_latent_min_size = 64
    log(f"sdxl: pose stack ready: controlnet={cn_dir.name}, "
        f"ip-adapter={ip_weight} (scale {IP_ADAPTER_SCALE}), "
        f"controlnet scale {CONTROLNET_SCALE}, image encoder on CPU, "
        f"vae tiles 512px")
    return cnet_pipe


def generate_sdxl(req, models_dir, outdir):
    import torch
    from PIL import Image
    from diffusers import StableDiffusionXLImg2ImgPipeline

    if not torch.cuda.is_available():
        raise RuntimeError("sdxl requires a CUDA GPU (none visible)")
    torch.backends.cudnn.benchmark = False  # favor determinism over autotune
    # Multi-GPU safety: SDXL + ControlNet + IP-Adapter needs ~10-11 GB fp16,
    # so run on the largest-VRAM card when several are visible (an 8 GB card
    # OOMs).  After set_device, plain "cuda" allocations land on that card.
    if torch.cuda.device_count() > 1:
        idx = max(range(torch.cuda.device_count()),
                  key=lambda i: torch.cuda.get_device_properties(i).total_memory)
        torch.cuda.set_device(idx)
        props = torch.cuda.get_device_properties(idx)
        log(f"sdxl: {torch.cuda.device_count()} GPUs visible; using cuda:{idx} "
            f"({props.name}, {props.total_memory // (1024 * 1024)} MiB)")

    desc, pipe = load_sdxl_base(models_dir)
    log(f"sdxl: base = {desc}")

    lora = models_dir / "pixel-art-xl" / "pixel-art-xl.safetensors"
    if os.environ.get("PY16_SD_PIXEL_LORA", "1") == "0":
        log("sdxl: pixel-art LoRA disabled (PY16_SD_PIXEL_LORA=0) - "
            "base-model output; the pixel look comes from the scale-down")
    else:
        if not lora.is_file():
            raise RuntimeError(f"pixel-art-xl LoRA missing: {lora}")
        pipe.load_lora_weights(str(lora.parent), weight_name=lora.name,
                               adapter_name="pixel-art-xl")
        pipe.set_adapters(["pixel-art-xl"], adapter_weights=[1.0])  # scale 1.0
    # Uniform fp16 while the weights are still on CPU, then move to GPU:
    # from_single_file can leave a component in fp32, and paying that
    # conversion on the card blows a 12 GB budget.
    pipe.to(dtype=torch.float16)
    pipe.to("cuda")
    # VAE slicing (lossless) + tiling keeps 1024x1024 decodes inside a 12 GB
    # card; both are deterministic.  The VAE module is shared with i2i below.
    pipe.enable_vae_slicing()
    pipe.enable_vae_tiling()

    i2i = None
    if req["anchor"] == "img2img" and req["frames"] > 1:
        # Do NOT use StableDiffusionXLImg2ImgPipeline.from_pipe(): diffusers
        # 0.34 defaults its torch_dtype to float32 and re-converts the shared
        # modules (CUDA OOM here, and it would change the txt2img dtype too).
        # Building from pipe.components shares the same weight tensors at no
        # extra memory (the documented pattern).
        i2i = StableDiffusionXLImg2ImgPipeline(**pipe.components)
        log("sdxl: img2img anchor pipeline ready (shares weights with txt2img)")

    cnet_pipe = None
    pose_maps = None
    if req["anchor"] == "pose" and req["frames"] > 1:
        # DWPose extraction runs on CPU BEFORE any generation: a driving
        # image without a detectable pose fails fast with the file named.
        # The GPU stack (ControlNet + IP-Adapter) is built lazily at frame 1
        # (build_pose_stack) so frame 0's ~4 GB VAE-decode transient is not
        # competing for the 12 GB card.
        detector = load_dwpose(models_dir)
        driving = req["driving"]
        # Only the driving entries a frame actually consults are extracted;
        # extra entries are ignored and the last entry repeats.
        used = sorted({min(i, len(driving) - 1) for i in range(1, req["frames"])})
        pose_maps = {}
        for j in used:
            pose_maps[j] = pose_map_for(detector, driving[j])
            log(f"sdxl: DWPose skeleton extracted for driving[{j}] = {driving[j]}")
    elif req["anchor"] == "pose":
        log("sdxl: anchor='pose' with frames=1 is txt2img only "
            "(no conditioned frames; 'driving' unused)")

    paths = []
    outs = []  # (frame_i, block-merged img) for the shared batch palette
    anchor_img = None  # frame 0 at 1024x1024: img2img init / IP-Adapter ref
    for i in range(req["frames"]):
        seed_i = req["seed"] + i  # seeding scheme: frame i uses seed S+i
        generator = torch.Generator(device="cuda").manual_seed(seed_i)
        if req["anchor"] in ("img2img", "pose") and i > 0:
            prompt_i = frame_prompt(req["prompt"], i, req["frames"],
                                   req.get("frame_suffix"))
            if req["anchor"] == "pose":
                if cnet_pipe is None:  # lazy: stack lands after frame 0
                    cnet_pipe = build_pose_stack(pipe, models_dir)
                j = min(i, len(req["driving"]) - 1)
                out = cnet_pipe(
                    prompt=prompt_i,
                    negative_prompt=req["negative"],
                    image=pose_maps[j],
                    ip_adapter_image=anchor_img,
                    num_inference_steps=req["steps"],
                    guidance_scale=req["cfg"],
                    controlnet_conditioning_scale=CONTROLNET_SCALE,
                    generator=generator,
                ).images[0]
                log(f"sdxl: frame {i} seed {seed_i} pose-anchor "
                    f"(openpose driving[{j}], ip-adapter ref frame 0 "
                    f"scale {IP_ADAPTER_SCALE}) "
                    f"prompt suffix 'walking pose, frame {i} of {req['frames']}'")
            else:
                out = i2i(
                    prompt=prompt_i,
                    negative_prompt=req["negative"],
                    image=anchor_img,
                    strength=float(req.get("denoise", IMG2IMG_STRENGTH)),
                    num_inference_steps=req["steps"],
                    guidance_scale=req["cfg"],
                    generator=generator,
                ).images[0]
                log(f"sdxl: frame {i} seed {seed_i} img2img(str={IMG2IMG_STRENGTH}) "
                    f"prompt suffix 'walking pose, frame {i} of {req['frames']}'")
        else:
            out = pipe(
                prompt=req["prompt"],
                negative_prompt=req["negative"],
                width=SDXL_NATIVE,
                height=SDXL_NATIVE,
                num_inference_steps=req["steps"],
                guidance_scale=req["cfg"],
                generator=generator,
            ).images[0]
            log(f"sdxl: frame {i} seed {seed_i} txt2img {SDXL_NATIVE}x{SDXL_NATIVE}")
            if i == 0:
                anchor_img = out

        if out.size != (req["width"], req["height"]):
            out = majority_downscale(out, req["width"], req["height"],
                                    max_colors=None)
        outs.append((i, out))
    # One palette for the whole batch: clustered independently, frames
    # flip edge colors against each other (animation line-boil).
    centers = _cluster_colors([o for _, o in outs],
                              max(8, req["width"] // 8))
    for i, o in outs:
        paths.append(save_frame(_map_colors(o, centers), outdir, i))
    return paths


# ------------------------------------------------------------------ CLI --

def build_parser():
    ap = argparse.ArgumentParser(
        prog="art_sd_driver.py",
        description="Standalone diffusion backend driver for the py16 art "
                    "pipeline (runs inside the ComfyUI venv; no py16 imports).",
        epilog=SEEDING_HELP,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--request", metavar="REQ.json",
                    help="request JSON file (see module docstring for contract)")
    ap.add_argument("--outdir", metavar="DIR",
                    help="output directory for frame_000.png ... (required with "
                         "--request; optional for --probe)")
    ap.add_argument("--selftest", action="store_true",
                    help="no model load; print {'ok': true, 'selftest': true} "
                         "and exit 0 (verifies the JSON contract without GPU)")
    ap.add_argument("--probe", action="store_true",
                    help="end-to-end proof: load psd16, generate ONE 16x16 "
                         "sprite of 'red potion' at seed 1 (steps 32, cfg 1.5)")
    ap.add_argument("--models-dir", metavar="DIR", default=None,
                    help=f"model root (default: $PY16_SD_MODELS_DIR or "
                         f"{DEFAULT_MODELS_DIR})")
    return ap


def main(argv=None):
    real_out = sys.stdout
    # SDXL at 1024x1024 on a 12 GB card: give the CUDA allocator expandable
    # segments (must be set before torch's first allocation) so VAE decodes
    # are not starved by fragmentation.
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    ap = build_parser()
    try:
        args = ap.parse_args(argv)
    except SystemExit as e:
        if e.code:  # argparse already printed usage/diagnostics to stderr
            emit({"ok": False, "error": "bad arguments (see stderr)"}, real_out)
            return 1
        return 0

    if args.selftest:
        emit({"ok": True, "selftest": True}, real_out)
        return 0

    # From here on stdout is reserved for the single JSON result line.
    with contextlib.redirect_stdout(sys.stderr):
        try:
            if not args.request and not args.probe:
                raise ValueError("one of --request REQ.json or --probe is required")
            if args.request and args.probe:
                raise ValueError("--request and --probe are mutually exclusive")

            models_dir = Path(
                args.models_dir
                or os.environ.get("PY16_SD_MODELS_DIR")
                or DEFAULT_MODELS_DIR
            )
            if not models_dir.is_dir():
                raise RuntimeError(f"models dir not found: {models_dir}")
            log(f"models dir: {models_dir}")

            # Keep incidental hub/config fetches off the root disk.
            os.environ.setdefault("HF_HOME", str(models_dir / "_hf_cache"))

            if args.request:
                req_path = Path(args.request)
                if not req_path.is_file():
                    raise RuntimeError(f"request file not found: {req_path}")
                try:
                    data = json.loads(req_path.read_text(encoding="utf-8"))
                except json.JSONDecodeError as e:
                    raise ValueError(f"request file is not valid JSON: {e}") from e
                req = validate_request(data)
                if not args.outdir:
                    raise ValueError("--outdir is required with --request")
            else:  # --probe: end-to-end psd16 proof on a fixed tiny request
                req = {
                    "model": "psd16", "prompt": PROBE_PROMPT, "negative": "",
                    "width": 16, "height": 16, "frames": 1,
                    "seed": PROBE_SEED, "steps": PROBE_STEPS, "cfg": PROBE_CFG,
                    "anchor": "none",
                }
                log(f"probe request: {req}")

            outdir = Path(args.outdir or tempfile.mkdtemp(prefix="py16_probe_"))
            outdir.mkdir(parents=True, exist_ok=True)
            clean_old_frames(outdir)
            log(f"outdir: {outdir.resolve()}")

            if req["model"] == "psd16":
                frames = generate_psd16(req, models_dir, outdir)
            else:
                frames = generate_sdxl(req, models_dir, outdir)

            result = {"ok": True}
            if args.probe:
                result["probe"] = True
            result["frames"] = frames
        except Exception as e:  # noqa: BLE001 - every failure becomes one JSON line
            traceback.print_exc(file=sys.stderr)
            emit({"ok": False, "error": f"{type(e).__name__}: {e}"}, real_out)
            return 1

    emit(result, real_out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
