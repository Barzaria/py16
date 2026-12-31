#!/usr/bin/env python3
"""art_sd_driver.py -- standalone diffusion backend driver for the py16 art pipeline.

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
     "steps": int, "cfg": float, "anchor": "none"|"img2img"}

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

UPGRADE SEAM (intentionally NOT implemented here): a ControlNet + IP-Adapter
pose-conditioned sdxl path for tight frame-to-frame identity.  The img2img
anchor above is the cheap stand-in until that lands.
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

REQUEST_KEYS = (
    "model", "prompt", "negative", "width", "height",
    "frames", "seed", "steps", "cfg", "anchor",
)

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
  The same request always produces byte-identical PNGs.

models:
  psd16 = Hypersniper/pixel-sprite-diffusion ONNX runtime (native 16x16;
          `negative` and `anchor` are ignored; other sizes are nearest-
          neighbor resizes of the 16x16 frames).
  sdxl  = SDXL fp16 (Pony V6 XL checkpoint via from_single_file, fallback a
          local stable-diffusion-xl-base-1.0 snapshot) + pixel-art-xl LoRA
          scale 1.0, 1024x1024 frames nearest-neighbor downscaled to the
          requested size.
"""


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
    extra = [k for k in data if k not in REQUEST_KEYS]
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

    anchor = data["anchor"]
    if anchor not in ("none", "img2img"):
        raise ValueError("anchor must be 'none' or 'img2img' (got %r)" % (anchor,))
    req["anchor"] = anchor
    return req


def clean_old_frames(outdir):
    for p in sorted(outdir.glob("frame_*.png")):
        name = p.name
        if name.startswith("frame_") and name[6:-4].isdigit():
            p.unlink()
            log(f"removed stale {name}")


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
    if req["anchor"] == "img2img":
        log("psd16: note: anchor='img2img' is ignored (runtime has no img2img)")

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


def generate_sdxl(req, models_dir, outdir):
    import torch
    from PIL import Image
    from diffusers import StableDiffusionXLImg2ImgPipeline

    if not torch.cuda.is_available():
        raise RuntimeError("sdxl requires a CUDA GPU (none visible)")
    torch.backends.cudnn.benchmark = False  # favor determinism over autotune

    desc, pipe = load_sdxl_base(models_dir)
    log(f"sdxl: base = {desc}")

    lora = models_dir / "pixel-art-xl" / "pixel-art-xl.safetensors"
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

    paths = []
    anchor_img = None  # frame 0 at 1024x1024, used as the img2img init
    for i in range(req["frames"]):
        seed_i = req["seed"] + i  # seeding scheme: frame i uses seed S+i
        generator = torch.Generator(device="cuda").manual_seed(seed_i)
        if i2i is not None and i > 0:
            prompt_i = f"{req['prompt']}, walking pose, frame {i} of {req['frames']}"
            out = i2i(
                prompt=prompt_i,
                negative_prompt=req["negative"],
                image=anchor_img,
                strength=IMG2IMG_STRENGTH,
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
            out = out.resize((req["width"], req["height"]), Image.NEAREST)
        paths.append(save_frame(out, outdir, i))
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
