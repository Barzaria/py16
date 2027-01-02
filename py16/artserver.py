"""
py16.artserver
==============
LAN Stable Diffusion server backend for the py16 art suite: point the
software at your own SD server on your home network (ComfyUI or an
AUTOMATIC1111-family server: A1111, SD.Next, Forge) and generate game
art with zero extra setup - no models downloaded for py16, no separate
venv, plain stdlib HTTP (urllib) only.  This is the PRIMARY generation
path.  The bundled local path (py16.artgen.SubprocessBackend +
scripts/art_sd_driver.py + downloaded local models, see
docs/art_sd_models.md) is DEPRECATED - it duplicates the work of a
Stable Diffusion server - and remains only for existing workflows
until removal.  If a server's API changes and things break, that is
accepted - clear errors naming the URL and endpoint are the mitigation.

API::

    detect_server(url) -> 'comfy' | 'a1111' | None
        GET {url}/object_info -> JSON dict of node classes   -> 'comfy'
        else GET {url}/sdapi/v1/sd-models -> JSON list       -> 'a1111'
        anything else (unreachable, changed shape)           -> None
        ~5s timeout, never raises.

    ServerBackend(url, checkpoint=None)
        the py16.artgen backend protocol: render(request) -> [PIL RGB
        frames]. The server family is detected once on init and cached
        (an unreachable / unsupported server raises RuntimeError naming
        the URL and the endpoints that were probed). ``notes`` collects
        human-readable notes about behavioral substitutions made for
        this server (see the pose fallback below).

REQUEST MAPPING (contract = artgen's 10 keys + optional 'driving'):

  * Seeds: frame i uses seed+i (same scheme as the local driver).
    steps/cfg/width/height come from the request. Server generation is
    square 512 or 1024 (whichever is closest to the requested size);
    every frame is nearest-neighbor resized to the request's
    width x height before returning - the downstream grid_snap stage
    recovers the pixel grid, same as the existing psd16 path.
  * model 'psd16' vs 'sdxl' influences ONLY the checkpoint choice and
    a small style suffix (the main pixel-art wording already rides in
    the request prompt - do not overthink it). Checkpoint choice: the
    explicit ``checkpoint`` argument wins; else auto-pick from the
    server's own list (ComfyUI: /object_info/CheckpointLoaderSimple ->
    input.required.ckpt_name[0]; a1111: /sdapi/v1/sd-models titles):
    names containing 'xl' are preferred when model == 'sdxl', else the
    first entry. A server with no checkpoints raises a clear error.
  * anchor 'none': plain txt2img per frame.
  * anchor 'img2img': frame 0 txt2img; frame i>0 img2img from the
    generated frame 0 (denoise 0.45) with the local driver's
    deterministic prompt suffix ", walking pose, frame {i} of {n}".
  * anchor 'pose' (REQUIRES 'driving' - ValueError naming 'driving'
    otherwise): frame 0 txt2img; frame i>0 is pose-conditioned on
    driving[min(i, len(driving)-1)] with identity anchoring to frame 0
    via img2img latent anchoring (init = frame 0, denoise 0.55)
    combined with the ControlNet unit. This (pose + identity)
    deliberately replaces the local driver's IP-Adapter mechanism on
    servers - server stacks have no portable IP-Adapter API, and
    img2img-latent init + ControlNet gives the same behavioral parity.
    ControlNet hint delivery:
      - a1111 family: the raw driving image is passed as the unit's
        input_image with module 'openpose' (the ControlNet extension
        preprocesses server-side) and the unit model is the first
        entry of /sdapi/v1/controlnet/model_list; a clear error is
        raised when the extension/model list is absent.
      - comfy: when the server advertises an openpose/dwpose
        preprocessor node class in /object_info, the graph wires
        image -> preprocessor -> ControlNetApplyAdvanced. When it
        exposes NONE, the driving image is treated as an
        already-rendered pose map and sent as-is - the 'bring your own
        skeleton map' fallback (pre-render the stick figure yourself).
        The run proceeds; the fallback is recorded in
        ``ServerBackend.notes`` and logged.
  * 'driving' with anchor != 'pose' is ignored.

EXECUTION SHAPES::

    comfy:  POST /prompt {"prompt": {"1": {"class_type", "inputs"}, ...},
            "client_id": ...}; poll GET /history/{prompt_id} (~300s,
            0.5s interval); fetch the SaveImage output via
            GET /view?filename=...&subfolder=...&type=output. Init and
            hint images go through POST /upload/image (multipart) and
            are referenced by filename in LoadImage nodes. txt2img
            graph (node ids = '1'.. in wire order)::

              CheckpointLoaderSimple {ckpt_name}
              [LoraLoader {lora_name, strengths} - only when the
               request carries 'lora'; its model/clip outputs replace
               ckpt[0]/ckpt[1] everywhere downstream]
              CLIPTextEncode {text: prompt,        clip: clip_src[1]}
              CLIPTextEncode {text: negative,      clip: clip_src[1]}
              EmptyLatentImage {width: 512, height: 512}   (txt2img)
              LoadImage -> VAEEncode {vae: ckpt[2]}        (img2img)
              KSampler {seed: seed+i, steps, cfg, denoise,
                        model: ckpt[0], positive: pos[0],
                        negative: neg[0], latent_image: lat[0]}
              VAEDecode {samples: smp[0], vae: ckpt[2]}
              SaveImage {images: dec[0]}
            pose adds: LoadImage (hint); [<preprocessor>];
            ControlNetLoader; ControlNetApplyAdvanced whose
            positive/negative outputs feed the KSampler.

    a1111:  POST /sdapi/v1/txt2img and /sdapi/v1/img2img with
            {prompt, negative_prompt, width, height, steps, cfg_scale,
            seed, denoising_strength?, init_images?: [b64],
            override_settings: {sd_model_checkpoint: <picked>},
            alwayson_scripts?: {controlnet: {args: [...]}}}; the
            response JSON 'images' list is base64 -> PIL.

ERRORS: unreachable servers, missing endpoints and changed JSON shapes
raise RuntimeError naming the server URL, the endpoint and the
expected shape. The backend NEVER silently falls back to fake art.
"""

import base64
import io
import json
import logging
import socket
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid

try:
    from PIL import Image
    _HAS_PIL = True
except ImportError:                     # optional dependency (cart_pdf pattern)
    Image = None
    _HAS_PIL = False

log = logging.getLogger("py16.artserver")

# ---------------------------------------------------------------------
# knobs (module-level so tests / slow servers can tune them)
# ---------------------------------------------------------------------
DETECT_TIMEOUT_S = 5        # family detection probes
REQUEST_TIMEOUT_S = 300     # blocking generation POSTs (a1111)
POLL_TIMEOUT_S = 300        # comfy /history polling budget per frame
VIDEO_POLL_TIMEOUT_S = 3600  # Wan clips take minutes, not seconds
POLL_INTERVAL_S = 0.5
IMG2IMG_DENOISE = 0.45      # anchor 'img2img' identity anchoring
POSE_DENOISE = 0.55         # anchor 'pose' img2img-latent identity anchoring
NATIVE_SIZES = (512, 1024)  # server-native square sizes

# the driver's deterministic per-frame prompt suffix (anchor != 'none')
FRAME_SUFFIX = ", walking pose, frame {i} of {n}"

# model -> small style suffix (the pixel-art wording already rides in
# the request prompt; the model choice is mostly the checkpoint pick)
_MODEL_SUFFIX = {"psd16": ", pixel art", "sdxl": ""}


def _require_pil():
    if not _HAS_PIL:
        raise RuntimeError(
            "py16.artserver needs Pillow (PIL) for image generation; "
            "install it with: pip install Pillow")


if _HAS_PIL:
    try:
        _NEAREST = Image.Resampling.NEAREST
    except AttributeError:              # very old Pillow
        _NEAREST = Image.NEAREST
else:
    _NEAREST = None


def _png_bytes(img):
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _load_image(path):
    """driving/init image file -> PIL RGB."""
    _require_pil()
    try:
        return Image.open(path).convert("RGB")
    except (OSError, ValueError) as e:
        raise RuntimeError(
            f"py16.artserver: cannot read image {path!r}: {e}") from e


# ======================================================================
# HTTP layer (stdlib only)
# ======================================================================
def _join(url, path):
    return url.rstrip("/") + path


def _http(method, url, body=None, headers=None, timeout=REQUEST_TIMEOUT_S):
    """One HTTP round trip -> response bytes. RuntimeError naming the
    URL on network failure / non-2xx / unreadable response (the error
    body tail rides along so server-side detail is never lost)."""
    req = urllib.request.Request(url, data=body, method=method,
                                 headers=dict(headers or {}))
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.read()
    except urllib.error.HTTPError as e:
        try:
            detail = e.read().decode("utf-8", "replace")[:500]
        except Exception:
            detail = ""
        raise RuntimeError(
            f"py16.artserver: {method} {url} answered HTTP {e.code}: "
            f"{detail}") from e
    except (urllib.error.URLError, socket.timeout, TimeoutError,
            ConnectionError, OSError) as e:
        raise RuntimeError(
            f"py16.artserver: cannot reach {url} ({method}): {e}") from e


def _http_json(method, url, payload=None, timeout=REQUEST_TIMEOUT_S):
    """_http + JSON parse -> object. RuntimeError naming the URL when
    the response is not JSON."""
    body = headers = None
    if payload is not None:
        body = json.dumps(payload).encode("utf-8")
        headers = {"Content-Type": "application/json"}
    raw = _http(method, url, body=body, headers=headers, timeout=timeout)
    try:
        return json.loads(raw.decode("utf-8"))
    except (ValueError, UnicodeDecodeError) as e:
        raise RuntimeError(
            f"py16.artserver: {method} {url} did not return JSON: "
            f"{e}: {raw[:200]!r}") from e


def _shape_error(url, endpoint, expected):
    return RuntimeError(
        f"py16.artserver: {url}{endpoint} returned an unexpected JSON "
        f"shape - expected {expected}")


def detect_server(url, timeout=DETECT_TIMEOUT_S):
    """Probe which SD server family (if any) answers at ``url``.

    GET {url}/object_info -> JSON dict of node-class names -> 'comfy';
    else GET {url}/sdapi/v1/sd-models -> JSON list -> 'a1111'
    (AUTOMATIC1111 family: A1111, SD.Next, Forge). Returns None on any
    failure (unreachable, timeout, changed JSON shape)."""
    try:
        data = _http_json("GET", _join(url, "/object_info"),
                          timeout=timeout)
        if isinstance(data, dict):
            return "comfy"
    except RuntimeError:
        pass
    try:
        data = _http_json("GET", _join(url, "/sdapi/v1/sd-models"),
                          timeout=timeout)
        if isinstance(data, list):
            return "a1111"
    except RuntimeError:
        pass
    return None


def _multipart(files, fields=None):
    """stdlib multipart/form-data body -> (content_type, body bytes).
    files: [(field, filename, content_type, bytes)]; fields: {k: v}."""
    boundary = "----py16artserver" + uuid.uuid4().hex
    out = bytearray()
    for name, value in (fields or {}).items():
        out += (f"--{boundary}\r\nContent-Disposition: form-data; "
                f'name="{name}"\r\n\r\n{value}\r\n').encode("utf-8")
    for field, fname, ctype, data in files:
        out += (f"--{boundary}\r\nContent-Disposition: form-data; "
                f'name="{field}"; filename="{fname}"\r\n'
                f"Content-Type: {ctype}\r\n\r\n").encode("utf-8")
        out += data + b"\r\n"
    out += f"--{boundary}--\r\n".encode("utf-8")
    return f"multipart/form-data; boundary={boundary}", bytes(out)


# ======================================================================
# backend
# ======================================================================
class ServerBackend:
    """Generate frames through a user-run SD server on the LAN.

    Same protocol as artgen.FakeBackend / SubprocessBackend:
    render(request) -> [PIL RGB frames] at request width x height.
    Family ('comfy' / 'a1111') is detected on init and cached; see the
    module docstring for the request mapping and error contract."""

    def __init__(self, url, checkpoint=None):
        if not url:
            raise RuntimeError(
                "py16.artserver: ServerBackend needs a server URL "
                "(set PY16_SD_SERVER=http://host:8188 or pass --server)")
        self.url = str(url).rstrip("/")
        self.checkpoint = checkpoint
        self.notes = []                 # behavioral substitutions, see docstring
        self._obj_info = None           # comfy full node table cache
        self.family = detect_server(self.url)
        if self.family is None:
            raise RuntimeError(
                f"py16.artserver: no supported SD server at {self.url} - "
                f"GET {self.url}/object_info must return a JSON node "
                f"table (ComfyUI) or GET {self.url}/sdapi/v1/sd-models "
                f"a JSON model list (AUTOMATIC1111 family: A1111, "
                f"SD.Next, Forge); check the URL and that the server "
                f"is running")

    # ------------------------------------------------------------------
    # request -> per-frame generation
    # ------------------------------------------------------------------
    def render(self, request):
        _require_pil()
        anchor = str(request.get("anchor", "none"))
        if anchor not in ("none", "img2img", "pose"):
            raise ValueError(
                f"py16.artserver: unknown anchor {anchor!r} - expected "
                f"'none', 'img2img' or 'pose'")
        driving = [str(p) for p in (request.get("driving") or [])]
        if anchor == "pose" and not driving:
            raise ValueError(
                "py16.artserver: anchor 'pose' requires 'driving' "
                "(one or more pose image paths)")
        n = int(request["frames"])
        w = int(request["width"])
        h = int(request["height"])
        native = _native_size(w, h)
        ckpt = self._pick_checkpoint(str(request.get("model", "")))
        lora = self._parse_lora(request.get("lora"))
        frames_native = []
        for i in range(n):
            spec = {
                "prompt": self._frame_prompt(request, i),
                "negative": str(request.get("negative", "")),
                "seed": int(request.get("seed", 0)) + i,
                "steps": int(request["steps"]),
                "cfg": float(request["cfg"]),
                "ckpt": ckpt,
                "lora": lora,
                "native": native,
            }
            if anchor == "none" or i == 0:
                img = self._txt2img(spec)
            elif anchor == "img2img":
                img = self._img2img(spec, frames_native[0],
                                    hint_path=None,
                                    denoise=float(request.get(
                                        "denoise", IMG2IMG_DENOISE)))
            else:                       # pose
                hint_path = driving[min(i, len(driving) - 1)]
                img = self._img2img(spec, frames_native[0],
                                    hint_path=hint_path,
                                    denoise=float(request.get(
                                        "denoise", POSE_DENOISE)))
            frames_native.append(img)
        return [img.resize((w, h), _NEAREST) for img in frames_native]

    # ------------------------------------------------------------------
    # image-to-video: the MODEL makes the motion (Wan 2.1 I2V)
    # ------------------------------------------------------------------
    def render_video(self, request):
        """Wan image-to-video: ONE keyframe + a motion prompt -> clip.

        This is the animation surface: motion is GENERATED by the
        video model, never hand-authored.  A pipeline asks for 'a cat
        running' and samples frames from the clip - no pose skeletons,
        no per-frame tweaking.

        request keys:
          prompt      motion description (e.g. 'a cat running right')
          negative    str
          width/height  clip resolution (multiples of 8)
          length      clip frames (Wan: 4k+1, e.g. 5, 9, 13...)
          seed/steps/cfg  as usual
          start_image PIL image or file path - THE KEYFRAME
          unet/clip/vae  optional explicit model names (auto-picked:
                         unet prefers 'i2v', clip = umt5, vae = wan)
          lora        same shape as render()'s (optional)
        Returns [PIL RGB frames] of the clip, in order.
        """
        _require_pil()
        if self.family != "comfy":
            raise RuntimeError(
                "py16.artserver: render_video needs a ComfyUI server - "
                "the a1111 family has no image-to-video API")
        start = request.get("start_image")
        if start is None:
            raise ValueError("py16.artserver: render_video requires "
                             "'start_image' (the keyframe)")
        if isinstance(start, str):
            start = _load_image(start)
        start_png = _png_bytes(start.convert("RGB"))
        lora = self._parse_lora(request.get("lora"))
        unet_node, unet_name = self._pick_comfy_unet(
            request.get("unet"))
        clip_name = self._pick_comfy_video_clip(request.get("clip"))
        vae_name = self._pick_comfy_video_vae(request.get("vae"))
        length = int(request["length"])
        if length < 2:
            raise ValueError("py16.artserver: render_video length must "
                             "be >= 2")
        spec = {
            "prompt": str(request["prompt"]),
            "negative": str(request.get("negative", "")),
            "seed": int(request.get("seed", 0)),
            "steps": int(request.get("steps", 30)),
            "cfg": float(request.get("cfg", 6.0)),
            "width": int(request["width"]),
            "height": int(request["height"]),
            "length": length,
            "unet_node": unet_node,
            "unet_name": unet_name,
            "clip_name": clip_name,
            "vae_name": vae_name,
            "lora": lora,
        }
        start_name = self._comfy_upload(start_png, "py16_keyframe.png")
        graph = self._comfy_video_graph(spec, start_name)
        return self._comfy_run_frames(graph, "/prompt")

    def _pick_comfy_unet(self, explicit):
        """UnetLoaderGGUF (.gguf) vs UNETLoader (.safetensors); auto-
        pick prefers names containing 'i2v'.  Clear error listing
        both loaders' files on failure."""
        all_names = []
        for node, key in (("UnetLoaderGGUF", "unet_name"),
                          ("UNETLoader", "unet_name")):
            try:
                data = _http_json(
                    "GET", _join(self.url, f"/object_info/{node}"),
                    timeout=DETECT_TIMEOUT_S)
                names = data[node]["input"]["required"][key][0]
            except (KeyError, IndexError, TypeError, RuntimeError):
                continue
            if isinstance(names, list):
                for n in names:
                    all_names.append((node, str(n)))
        if not all_names:
            raise RuntimeError(
                f"py16.artserver: {self.url}/object_info lists no unet "
                f"loaders - is ComfyUI-GGUF / core ComfyUI installed?")
        if explicit:
            for node, n in all_names:
                if n == str(explicit):
                    return node, n
            raise RuntimeError(
                f"py16.artserver: unet {explicit!r} not on this server - "
                f"available: {[n for _, n in all_names]}")
        for node, n in all_names:
            if "i2v" in n.lower():
                return node, n
        raise RuntimeError(
            f"py16.artserver: no unet with 'i2v' in its name on this "
            f"server - available: {[n for _, n in all_names]}; pass "
            f"'unet' explicitly")

    def _pick_comfy_video_clip(self, explicit):
        """Wan text encoder: umt5 (type='wan' at load time).
        QUANTIZED names win automatically (fp8/q4/gguf): a fp16
        text encoder OOM-killed the box beside the 14B unet
        (2027-01-01).  Memory-safe picks are a tooling default,
        not a per-run choice."""
        return self._pick_comfy_named(
            "CLIPLoader", "clip_name", explicit,
            ("fp8", "q4", "e4m3", "gguf", "umt5"),
            "text encoder")

    def _pick_comfy_video_vae(self, explicit):
        """Wan VAE: names containing 'wan'."""
        return self._pick_comfy_named(
            "VAELoader", "vae_name", explicit, ("wan",), "vae")

    def _pick_comfy_named(self, node, key, explicit, prefer, what):
        endpoint = f"/object_info/{node}"
        data = _http_json("GET", _join(self.url, endpoint),
                          timeout=DETECT_TIMEOUT_S)
        try:
            names = [str(n) for n in
                     data[node]["input"]["required"][key][0]]
        except (KeyError, IndexError, TypeError):
            raise _shape_error(
                self.url, endpoint,
                f"{{{node}: {{'input': {{'required': {{{key}: "
                f"[[<names>...], ...]}}}}}}}}") from None
        if not names:
            raise RuntimeError(
                f"py16.artserver: {self.url}{endpoint} lists no {what} "
                f"models")
        if explicit:
            if str(explicit) in names:
                return str(explicit)
            raise RuntimeError(
                f"py16.artserver: {what} {explicit!r} not on this "
                f"server - available: {names}")
        for token in prefer:
            for n in names:
                if token in n.lower():
                    return n
        raise RuntimeError(
            f"py16.artserver: no {what} matching {prefer} on this "
            f"server - available: {names}; pass it explicitly")

    def _comfy_video_graph(self, spec, start_name):
        """Wan I2V graph (module docstring sketch): unet+clip+vae
        loaders, WanImageToVideo keyed by the uploaded keyframe, one
        KSampler pass (denoise 1.0 - the keyframe is baked inside the
        Wan latent), decode, SaveImage (one image per clip frame)."""
        nodes = {}

        def node(class_type, **inputs):
            nid = str(len(nodes) + 1)
            nodes[nid] = {"class_type": class_type, "inputs": inputs}
            return nid

        if spec["unet_node"] == "UnetLoaderGGUF":
            unet = node("UnetLoaderGGUF",
                        **self._fill_inputs(
                            "UnetLoaderGGUF",
                            {"unet_name": spec["unet_name"]}))
        else:
            unet = node("UNETLoader",
                        **self._fill_inputs(
                            "UNETLoader",
                            {"unet_name": spec["unet_name"]}))
        clip = node("CLIPLoader",
                    **self._fill_inputs(
                        "CLIPLoader",
                        {"clip_name": spec["clip_name"],
                         "type": "wan"}))
        vae = node("VAELoader",
                   **self._fill_inputs(
                       "VAELoader", {"vae_name": spec["vae_name"]}))
        model_src, clip_src = [unet, 0], [clip, 0]
        if spec.get("lora"):
            lora = spec["lora"]
            lora_id = node("LoraLoader",
                           **self._fill_inputs(
                               "LoraLoader",
                               {"model": model_src, "clip": clip_src,
                                "lora_name": self._pick_comfy_lora(
                                    lora["name"]),
                                "strength_model": lora["strength_model"],
                                "strength_clip": lora["strength_clip"]}))
            model_src, clip_src = [lora_id, 0], [lora_id, 1]
        pos = node("CLIPTextEncode", text=spec["prompt"],
                   clip=clip_src)
        neg = node("CLIPTextEncode", text=spec["negative"],
                   clip=clip_src)
        init = node("LoadImage", image=start_name)
        # CLIP-VISION conditioning (the canonical Wan I2V graph):
        # without it the keyframe reaches the model as a bare latent
        # and the clip holds the pose instead of animating (tail
        # moves, legs frozen - 2027-01-02).  Optional on the node;
        # added when the server has a clip-vision model.
        clip_vision = None
        try:
            cv_name = self._pick_comfy_named(
                "CLIPVisionLoader", "clip_name", None,
                ("clip_vision", "vision", "h"), "clip-vision model")
            cv_load = node("CLIPVisionLoader",
                           **self._fill_inputs(
                               "CLIPVisionLoader",
                               {"clip_name": cv_name}))
            cv_enc = node("CLIPVisionEncode", clip_vision=[cv_load, 0],
                          image=[init, 0], crop="center")
            clip_vision = [cv_enc, 0]
        except RuntimeError:
            pass                      # server has no vision model
        wan_inputs = {"positive": [pos, 0], "negative": [neg, 0],
                      "vae": [vae, 0], "width": spec["width"],
                      "height": spec["height"],
                      "length": spec["length"], "batch_size": 1,
                      "start_image": [init, 0]}
        if clip_vision is not None:
            wan_inputs["clip_vision_output"] = clip_vision
        wan = node("WanImageToVideo",
                   **self._fill_inputs("WanImageToVideo", wan_inputs))
        smp = node("KSampler", model=model_src, positive=[wan, 0],
                   negative=[wan, 1], latent_image=[wan, 2],
                   seed=spec["seed"], steps=spec["steps"],
                   cfg=spec["cfg"], sampler_name="euler",
                   scheduler="normal", denoise=1.0)
        dec = node("VAEDecode", samples=[smp, 0], vae=[vae, 0])
        node("SaveImage", images=[dec, 0], filename_prefix="py16vid")
        return nodes

    def _frame_prompt(self, request, i):
        """request prompt + model style suffix; anchored frames i>0 get
        the driver's deterministic per-frame suffix."""
        prompt = (str(request.get("prompt", ""))
                  + _MODEL_SUFFIX.get(str(request.get("model", "")), ""))
        if request.get("anchor", "none") != "none" and i > 0:
            suffix = request.get("frame_suffix") or FRAME_SUFFIX
            try:
                text = suffix.format(i=i, n=int(request["frames"]))
            except (KeyError, IndexError, ValueError):
                text = suffix
            text = text.lstrip(", ")
            prompt += ", " + text
        return prompt

    def _txt2img(self, spec):
        if self.family == "comfy":
            return self._comfy_run(self._comfy_graph(spec), "/prompt")
        payload = self._a1111_base(spec)
        data = _http_json("POST", _join(self.url, "/sdapi/v1/txt2img"),
                          payload=payload, timeout=REQUEST_TIMEOUT_S)
        return self._a1111_decode(data, "/sdapi/v1/txt2img")


    def _img2img(self, spec, init_img, hint_path, denoise):
        """frame i>0: img2img from the server-native frame 0 (identity
        anchoring), optionally ControlNet-pose-conditioned on the
        driving image."""
        init_png = _png_bytes(init_img)
        hint_png = (_png_bytes(_load_image(hint_path))
                    if hint_path is not None else None)
        if self.family == "comfy":
            init_name = self._comfy_upload(init_png, "py16_init.png")
            hint_name = (self._comfy_upload(hint_png, "py16_hint.png")
                         if hint_png is not None else None)
            preproc = self._find_preprocessor() if hint_name else None
            if hint_name and preproc is None:
                self._note("no openpose/dwpose preprocessor node on this "
                           "ComfyUI server - treating the driving image "
                           "as an already-rendered pose map ('bring your "
                           "own skeleton map' fallback)")
            graph = self._comfy_graph(spec, init_name=init_name,
                                      hint_name=hint_name,
                                      preproc=preproc, denoise=denoise)
            return self._comfy_run(graph, "/prompt")
        payload = self._a1111_base(spec)
        payload["denoising_strength"] = denoise
        payload["init_images"] = [base64.b64encode(init_png).decode("ascii")]
        if hint_png is not None:
            unit = {
                "input_image": base64.b64encode(hint_png).decode("ascii"),
                "module": "openpose",   # extension preprocesses server-side
                "model": self._pick_a1111_controlnet(),
                "weight": 1.0, "resize_mode": "Crop and Resize",
                "processor_res": 512, "threshold_a": 64, "threshold_b": 64,
                "guidance_start": 0.0, "guidance_end": 1.0,
                "control_mode": "Balanced", "pixel_perfect": True,
            }
            payload["alwayson_scripts"] = {"controlnet": {"args": [unit]}}
        data = _http_json("POST", _join(self.url, "/sdapi/v1/img2img"),
                          payload=payload, timeout=REQUEST_TIMEOUT_S)
        return self._a1111_decode(data, "/sdapi/v1/img2img")


    def _note(self, text):
        self.notes.append(text)
        log.warning("py16.artserver: %s", text)

    # ------------------------------------------------------------------
    # checkpoint / controlnet auto-pick
    # ------------------------------------------------------------------
    def _pick_checkpoint(self, model):
        if self.checkpoint:
            return self.checkpoint
        names = self._checkpoint_list()
        if not names:
            raise RuntimeError(
                f"py16.artserver: {self.url} has no checkpoints "
                f"installed ({self._ckpt_endpoint()}) - install a model "
                f"on the server (or pass --checkpoint NAME)")
        if model == "sdxl":
            for name in names:
                if "xl" in name.lower():
                    return name
        return names[0]

    def _ckpt_endpoint(self):
        return ("/object_info/CheckpointLoaderSimple" if self.family == "comfy"
                else "/sdapi/v1/sd-models")

    def _checkpoint_list(self):
        if self.family == "comfy":
            endpoint = "/object_info/CheckpointLoaderSimple"
            data = _http_json("GET", _join(self.url, endpoint),
                              timeout=DETECT_TIMEOUT_S)
            try:
                names = data["CheckpointLoaderSimple"]["input"][
                    "required"]["ckpt_name"][0]
            except (KeyError, IndexError, TypeError):
                raise _shape_error(
                    self.url, endpoint,
                    "{'CheckpointLoaderSimple': {'input': {'required': "
                    "{'ckpt_name': [[<names>...], ...]}}}}") from None
            if not isinstance(names, list):
                raise _shape_error(self.url, endpoint,
                                   "ckpt_name[0] to be a list of names")
            return [str(n) for n in names]
        endpoint = "/sdapi/v1/sd-models"
        data = _http_json("GET", _join(self.url, endpoint),
                          timeout=DETECT_TIMEOUT_S)
        if (not isinstance(data, list)
                or any(not isinstance(m, dict)
                       or not isinstance(m.get("title"), str) for m in data)):
            raise _shape_error(self.url, endpoint,
                               "[{'title': <model name>}, ...]")
        return [m["title"] for m in data]

    def _pick_a1111_controlnet(self):
        endpoint = "/sdapi/v1/controlnet/model_list"
        data = _http_json("GET", _join(self.url, endpoint),
                          timeout=DETECT_TIMEOUT_S)
        if (not isinstance(data, list) or not data
                or any(not isinstance(m, str) for m in data)):
            raise RuntimeError(
                f"py16.artserver: {self.url}{endpoint} returned no "
                f"ControlNet models - is the ControlNet extension "
                f"installed and is an openpose model present? "
                f"(expected a JSON list of model names)")
        return data[0]

    def _pick_comfy_controlnet(self):
        endpoint = "/object_info/ControlNetLoader"
        data = _http_json("GET", _join(self.url, endpoint),
                          timeout=DETECT_TIMEOUT_S)
        try:
            names = data["ControlNetLoader"]["input"][
                "required"]["control_net_name"][0]
        except (KeyError, IndexError, TypeError):
            raise _shape_error(
                self.url, endpoint,
                "{'ControlNetLoader': {'input': {'required': "
                "{'control_net_name': [[<names>...], ...]}}}}") from None
        if not isinstance(names, list) or not names:
            raise RuntimeError(
                f"py16.artserver: {self.url}{endpoint} lists no ControlNet "
                f"models - install an openpose ControlNet model on the "
                f"server")
        for name in names:
            if "pose" in str(name).lower():
                return str(name)
        return str(names[0])

    def _pick_comfy_lora(self, name):
        """Resolve a LoRA name against /object_info/LoraLoader; exact
        or case-insensitive substring match.  A wrong name must fail
        loudly with the server's real list, not silently generate
        unstyled art."""
        endpoint = "/object_info/LoraLoader"
        data = _http_json("GET", _join(self.url, endpoint),
                          timeout=DETECT_TIMEOUT_S)
        try:
            names = data["LoraLoader"]["input"]["required"][
                "lora_name"][0]
        except (KeyError, IndexError, TypeError):
            raise _shape_error(
                self.url, endpoint,
                "{'LoraLoader': {'input': {'required': {'lora_name': "
                "[[<names>...], ...]}}}}") from None
        if not isinstance(names, list) or not names:
            raise RuntimeError(
                f"py16.artserver: {self.url}{endpoint} lists no LoRA "
                f"models - install the LoRA on the server "
                f"(ComfyUI/models/loras/) or drop the 'lora' key")
        for cand in names:
            if str(cand) == name:
                return str(cand)
        low = name.lower()
        for cand in names:
            if low in str(cand).lower():
                return str(cand)
        raise RuntimeError(
            f"py16.artserver: LoRA {name!r} not on this server - "
            f"available: {names}")

    # ------------------------------------------------------------------
    # comfyui family
    # ------------------------------------------------------------------
    def _object_info(self):
        """Cached full /object_info node table (pose path only)."""
        if self._obj_info is None:
            endpoint = "/object_info"
            data = _http_json("GET", _join(self.url, endpoint),
                              timeout=REQUEST_TIMEOUT_S)
            if not isinstance(data, dict):
                raise _shape_error(self.url, endpoint,
                                   "a JSON dict of node classes")
            self._obj_info = data
        return self._obj_info

    def _find_preprocessor(self):
        """First advertised openpose/dwpose preprocessor node class in
        /object_info, or None -> 'bring your own skeleton map'.
        Matches comfyui_controlnet_aux names like OpenposePreprocessor /
        DWPreprocessor (which spells no 'pose')."""
        table = self._object_info()
        names = [k for k in table
                 if "preprocess" in k.lower()
                 and ("pose" in k.lower() or "dw" in k.lower())]
        for pref in ("openpose", "dwpreprocessor", "dw"):
            for name in names:
                if pref in name.lower():
                    return name
        return names[0] if names else None

    def _fill_inputs(self, node, inputs):
        """Fill the node's remaining REQUIRED inputs from its
        /object_info spec defaults (keeps preprocessor wiring robust
        across comfyui_controlnet_aux versions)."""
        table = self._object_info()
        if node not in table:
            raise RuntimeError(
                f"py16.artserver: node class {node!r} is not on this "
                f"ComfyUI server ({self.url}/object_info)")
        required = (table[node].get("input") or {}).get("required") or {}
        out = dict(inputs)
        for key, spec in required.items():
            if key not in out:
                out[key] = _spec_default(node, key, spec)
        return out

    def _parse_lora(self, raw):
        """request['lora'] -> {'name', 'strength_model', 'strength_clip'}
        or None.  Accepts a plain string (name, strengths 1.0) or a
        dict.  A style LoRA must be LOADED through the API, not
        prompted for - that is the whole point of the key."""
        if raw is None:
            return None
        if isinstance(raw, str):
            raw = {"name": raw}
        name = str(raw.get("name") or "").strip()
        if not name:
            raise ValueError("py16.artserver: lora.name must be a "
                             "non-empty string")
        return {
            "name": name,
            "strength_model": float(raw.get("strength_model", 1.0)),
            "strength_clip": float(raw.get("strength_clip", 1.0)),
        }

    def _comfy_graph(self, spec, init_name=None, hint_name=None,
                     preproc=None, denoise=1.0):
        """Build the /prompt graph as {'1': {class_type, inputs}, ...}
        (module docstring has the sketch). Node ids are numeric strings
        allocated in wire order."""
        nodes = {}

        def node(class_type, **inputs):
            nid = str(len(nodes) + 1)
            nodes[nid] = {"class_type": class_type, "inputs": inputs}
            return nid

        ckpt = node("CheckpointLoaderSimple", ckpt_name=spec["ckpt"])
        model_src, clip_src = [ckpt, 0], [ckpt, 1]
        if spec.get("lora"):
            lora = spec["lora"]
            lora_id = node("LoraLoader",
                           **self._fill_inputs(
                               "LoraLoader",
                               {"model": [ckpt, 0], "clip": [ckpt, 1],
                                "lora_name": self._pick_comfy_lora(
                                    lora["name"]),
                                "strength_model": lora["strength_model"],
                                "strength_clip": lora["strength_clip"]}))
            model_src, clip_src = [lora_id, 0], [lora_id, 1]
        pos = node("CLIPTextEncode", text=spec["prompt"],
                   clip=clip_src)
        neg = node("CLIPTextEncode", text=spec["negative"],
                   clip=clip_src)
        if init_name is None:
            lat = node("EmptyLatentImage", width=spec["native"],
                       height=spec["native"], batch_size=1)
        else:
            init = node("LoadImage", image=init_name)
            lat = node("VAEEncode", pixels=[init, 0], vae=[ckpt, 2])
        positive, negative = [pos, 0], [neg, 0]
        if hint_name is not None:
            hint = node("LoadImage", image=hint_name)
            hint_out = [hint, 0]
            if preproc is not None:
                pose = node(preproc, **self._fill_inputs(
                    preproc, {"image": [hint, 0]}))
                hint_out = [pose, 0]
            cn = node("ControlNetLoader",
                      control_net_name=self._pick_comfy_controlnet())
            apply_id = node("ControlNetApplyAdvanced", **self._fill_inputs(
                "ControlNetApplyAdvanced",
                {"positive": positive, "negative": negative,
                 "control_net": [cn, 0], "image": hint_out,
                 "strength": 1.0, "start_percent": 0.0,
                 "end_percent": 1.0}))
            positive, negative = [apply_id, 0], [apply_id, 1]
        smp = node("KSampler", model=model_src, positive=positive,
                   negative=negative, latent_image=[lat, 0],
                   seed=spec["seed"], steps=spec["steps"],
                   cfg=spec["cfg"], sampler_name="euler",
                   scheduler="normal", denoise=denoise)
        dec = node("VAEDecode", samples=[smp, 0], vae=[ckpt, 2])
        node("SaveImage", images=[dec, 0], filename_prefix="py16")
        return nodes

    def _comfy_run(self, graph, endpoint):
        data = _http_json("POST", _join(self.url, endpoint),
                          payload={"prompt": graph,
                                   "client_id": "py16-artserver"},
                          timeout=REQUEST_TIMEOUT_S)
        pid = data.get("prompt_id") if isinstance(data, dict) else None
        if not isinstance(pid, str):
            raise _shape_error(self.url, endpoint, "{'prompt_id': <str>}")
        entry = self._comfy_wait(pid)
        out = self._comfy_first_image(entry)
        view = _join(self.url, "/view?" + urllib.parse.urlencode(out))
        raw = _http("GET", view, timeout=REQUEST_TIMEOUT_S)
        return Image.open(io.BytesIO(raw)).convert("RGB")

    def _comfy_run_frames(self, graph, endpoint):
        """Run a graph whose decode emits a CLIP: fetch every frame."""
        data = _http_json("POST", _join(self.url, endpoint),
                          payload={"prompt": graph,
                                   "client_id": "py16-artserver"},
                          timeout=REQUEST_TIMEOUT_S)
        pid = data.get("prompt_id") if isinstance(data, dict) else None
        if not isinstance(pid, str):
            raise _shape_error(self.url, endpoint, "{'prompt_id': <str>}")
        entry = self._comfy_wait(pid, budget=VIDEO_POLL_TIMEOUT_S)
        frames = []
        for out in self._comfy_all_images(entry):
            view = _join(self.url, "/view?" + urllib.parse.urlencode(out))
            raw = _http("GET", view, timeout=REQUEST_TIMEOUT_S)
            frames.append(Image.open(io.BytesIO(raw)).convert("RGB"))
        return frames


    def _comfy_wait(self, pid, budget=None):
        endpoint = f"/history/{pid}"
        budget = POLL_TIMEOUT_S if budget is None else budget
        deadline = time.monotonic() + budget
        while time.monotonic() < deadline:
            # a transient GET blip must NOT kill a multi-minute video
            # run: swallow round-trip errors and keep polling until
            # the budget actually expires
            try:
                data = _http_json("GET", _join(self.url, endpoint),
                                  timeout=DETECT_TIMEOUT_S)
            except RuntimeError:
                time.sleep(0.5)
                continue
            entry = data.get(pid) if isinstance(data, dict) else None
            if isinstance(entry, dict):
                status = entry.get("status")
                if isinstance(status, dict):
                    if status.get("status_str") == "error":
                        raise RuntimeError(
                            f"py16.artserver: {self.url}{endpoint} reports "
                            f"a failed generation: "
                            f"{status.get('messages')!r}")
                    if status.get("completed"):
                        return entry
                elif entry.get("outputs"):
                    return entry       # older servers: no status block
            elif data not in ({}, None):
                raise _shape_error(self.url, endpoint,
                                   "{<prompt_id>: {...}}")
            time.sleep(POLL_INTERVAL_S)
        raise RuntimeError(
            f"py16.artserver: {self.url}{endpoint} did not finish within "
            f"{budget}s")

    def _comfy_first_image(self, entry):
        endpoint = "/history/<prompt_id>"
        outputs = entry.get("outputs")
        if not isinstance(outputs, dict):
            raise _shape_error(self.url, endpoint, "{'outputs': {...}}")
        for node_out in outputs.values():
            images = (node_out or {}).get("images") if isinstance(
                node_out, dict) else None
            if isinstance(images, list) and images:
                img = images[0]
                if isinstance(img, dict) and isinstance(
                        img.get("filename"), str):
                    return {"filename": img["filename"],
                            "subfolder": img.get("subfolder") or "",
                            "type": img.get("type") or "output"}
        raise RuntimeError(
            f"py16.artserver: {self.url}{endpoint} carries no SaveImage "
            f"output images - expected {{'outputs': {{<node>: {{'images': "
            f"[{{'filename': ...}}]}}}}}}")

    def _comfy_all_images(self, entry):
        """Every SaveImage output across nodes - a video decode emits
        one image per clip frame in one batch."""
        endpoint = "/history/<prompt_id>"
        outputs = entry.get("outputs")
        if not isinstance(outputs, dict):
            raise _shape_error(self.url, endpoint, "{'outputs': {...}}")
        found = []
        for node_out in outputs.values():
            images = (node_out or {}).get("images") if isinstance(
                node_out, dict) else None
            if isinstance(images, list):
                for img in images:
                    if isinstance(img, dict) and isinstance(
                            img.get("filename"), str):
                        found.append({"filename": img["filename"],
                                      "subfolder": img.get("subfolder")
                                      or "",
                                      "type": img.get("type") or "output"})
        if not found:
            raise RuntimeError(
                f"py16.artserver: {self.url}{endpoint} carries no "
                f"SaveImage output images - expected {{'outputs': ...}}")
        return found

    def _comfy_upload(self, png_bytes, name):
        """POST /upload/image (multipart) -> LoadImage filename."""
        ctype, body = _multipart([("image", name, "image/png", png_bytes)],
                                 fields={"overwrite": "true"})
        endpoint = "/upload/image"
        raw = _http("POST", _join(self.url, endpoint), body=body,
                    headers={"Content-Type": ctype},
                    timeout=REQUEST_TIMEOUT_S)
        try:
            data = json.loads(raw.decode("utf-8"))
        except (ValueError, UnicodeDecodeError) as e:
            raise RuntimeError(
                f"py16.artserver: POST {self.url}{endpoint} did not "
                f"return JSON: {e}: {raw[:200]!r}") from e
        if not isinstance(data, dict) or not isinstance(data.get("name"),
                                                        str):
            raise _shape_error(self.url, endpoint,
                               "{'name': <uploaded filename>, ...}")
        sub = data.get("subfolder") or ""
        return f"{sub}/{data['name']}" if sub else data["name"]

    # ------------------------------------------------------------------
    # a1111 family
    # ------------------------------------------------------------------
    def _a1111_base(self, spec):
        prompt = spec["prompt"]
        if spec.get("lora"):
            lora = spec["lora"]
            # a1111-native LoRA syntax; the extension injects the
            # weights at parse time
            prompt += (f" <lora:{lora['name']}:"
                       f"{lora['strength_model']}:{lora['strength_clip']}>")
        return {
            "prompt": prompt,
            "negative_prompt": spec["negative"],
            "width": spec["native"], "height": spec["native"],
            "steps": spec["steps"], "cfg_scale": spec["cfg"],
            "seed": spec["seed"], "batch_size": 1,
            "override_settings": {"sd_model_checkpoint": spec["ckpt"]},
        }

    def _a1111_decode(self, data, endpoint):
        images = data.get("images") if isinstance(data, dict) else None
        if not isinstance(images, list) or not images or not isinstance(
                images[0], str):
            raise _shape_error(self.url, endpoint,
                               "{'images': [<base64 png>, ...]}")
        try:
            raw = base64.b64decode(images[0])
        except (ValueError, TypeError) as e:
            raise RuntimeError(
                f"py16.artserver: {self.url}{endpoint} returned a "
                f"non-base64 image entry: {e}") from e
        return Image.open(io.BytesIO(raw)).convert("RGB")


def _native_size(w, h):
    """Server-native square side: the 512/1024 closest to the request."""
    ref = max(int(w), int(h))
    return 1024 if ref > (NATIVE_SIZES[0] + NATIVE_SIZES[1]) // 2 \
        else NATIVE_SIZES[0]


def _spec_default(node, key, spec):
    """Default value for one required node input per ComfyUI's
    /object_info spec (COMBO -> first option, scalars -> spec default)."""
    if isinstance(spec, (list, tuple)) and spec:
        kind = spec[0]
        opts = spec[1] if len(spec) > 1 and isinstance(spec[1], dict) else {}
        if "default" in opts:
            return opts["default"]
        if isinstance(kind, (list, tuple)):
            return kind[0] if kind else None
        if kind == "INT":
            return int(opts.get("min", 0))
        if kind == "FLOAT":
            return float(opts.get("min", 0.0))
        if kind == "STRING":
            return ""
        if kind == "BOOLEAN":
            return False
    raise RuntimeError(
        f"py16.artserver: node {node!r} input {key!r} has no usable "
        f"default in /object_info - cannot build the graph")
