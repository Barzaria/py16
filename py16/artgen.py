"""
py16.artgen
===========
A2 (art pipeline): deterministic art generation for the py-16
fantasy console - engine side. A backend turns a *request* into raw
RGB frames; a fixed post-processing pipeline turns those into
palette-ready RGBA frames; output writers land the frames in the
engine's data formats (sprite sheet PNG, .p16img, .p16canvas, .p16).

REQUEST CONTRACT (fixed, shared with scripts/art_sd_driver.py)::

    {'model': 'psd16'|'sdxl'|'fake', 'prompt': str, 'negative': str,
     'width': int, 'height': int, 'frames': int, 'seed': int,
     'steps': int, 'cfg': float, 'anchor': 'none'|'img2img'|'pose',
     'driving': [str, ...],        # OPTIONAL - see below
     'lora': {...} | str}          # OPTIONAL - see below

``lora`` is OPTIONAL (key absent = no LoRA).  Value is a name string
or {'name': str, 'strength_model': float = 1.0,
'strength_clip': float = 1.0}.  It asks the server to LOAD a style
LoRA rather than prompting for a style - the tooling loads style,
it never hand-tweaks art.  ServerBackend honors it (ComfyUI:
LoraLoader spliced after the checkpoint; a1111 family: native
<lora:name:model:clip> prompt syntax).  A name the server does not
list raises RuntimeError naming the available LoRAs - it never
silently generates unstyled art.  FakeBackend and the DEPRECATED
local driver ignore the key.

``driving`` is OPTIONAL and included in the request JSON ONLY when
non-empty (the default request keeps the exact 10-key shape). It is a
list of pose-image file paths: frame i is posed by
driving[min(i, len - 1)]. Relative paths resolve to absolute strings
against the cwd at call time when the driver request is built
(SubprocessBackend). ``driving`` is IGNORED for anchor != 'pose'
(FakeBackend ignores both 'driving' and 'pose' entirely - its
deterministic output is unchanged). anchor='pose' REQUIRES non-empty
driving: the DRIVER enforces that, and the CLI (`py16 art sd`) does
too.

BACKENDS - a backend's ``render(request) -> [PIL RGB frames]`` returns
RAW frames (before post-processing):

  * ``SubprocessBackend(sd_venv=None, driver=None)`` runs the Stable
    Diffusion driver script in its own venv. venv from env
    PY16_SD_VENV (default /mnt/1TBInstalledDrive/ComfyUI/.venv),
    driver from env PY16_SD_DRIVER (default <repo>/scripts/
    art_sd_driver.py). The driver prints ONE JSON line on stdout:
    {'ok': true, 'frames': ['<abs png paths>']} or
    {'ok': false, 'error': '...'}. Nonzero exit / bad JSON raises
    RuntimeError carrying the driver's stderr tail.
  * ``ServerBackend(url, checkpoint=None)`` (py16.artserver) talks to
    a user-run SD server on the LAN (ComfyUI or an AUTOMATIC1111-family
    server) over plain stdlib HTTP - a first-class EQUAL alternative to
    the local driver (default URL from env PY16_SD_SERVER). See the
    py16.artserver module docstring for the request mapping.
  * ``FakeBackend()`` deterministic procedural sprite-like output for
    tests/CI: identical request -> byte-identical RGB frames (derived
    from sha256 of prompt/seed/frame_index/size). It ignores
    'driving' and anchor 'pose' (deterministic output unchanged).

``pick_backend(kind='auto', server_url=None, ...)`` picks one of the
three equal paths: 'server' when a URL is configured and detect_server
succeeds, else 'subprocess' when the local driver is available, else a
loud RuntimeError naming BOTH setup options (never a silent fallback
to fake art).

POST-PROCESS (fixed order, never reversed - grid recovery on
quantized colors destroys the upscale-detection and reintroduces
block-voted colors):

  1. remove_background(img)  flood border-connected pixels near the
     corner color to alpha 0 (binary alpha), 2. grid_snap(img)
     majority-vote the detected integer upscale factor away,
     3. quantize(img) nearest palette RGB (ties -> lowest index),
     alpha kept as a mask (transparent pixels map to index 0 in the
     writers' index outputs).

``generate(request, backend=None, keep_bg=False) -> [RGBA frames]``
runs exactly 1 -> 2 -> 3 per frame (keep_bg=True skips step 1).

WRITERS:

  * write_sheet_png(frames, out, sprite_start=0, size=None) -> slots
  * write_p16img(frame, out)     32x32 hex icon (ai_cheatsheets spec)
  * write_p16canvas(img, out)    256x224 v2 canvas (cheatsheet spec)
  * write_cart(frames, out_path, ...) -> slots   .p16 + .sheet.png

STYLES maps the CLI style names to request/writer defaults.

PIL is an OPTIONAL dependency: the module imports without it and the
functions raise a clear error when called (same pattern as
py16.cart_pdf). The engine itself never needs artgen at runtime.
"""

import contextlib
import hashlib
import io
import json
import os
import random
import subprocess
import tempfile
import warnings
from pathlib import Path

try:
    from PIL import Image
    _HAS_PIL = True
except ImportError:                     # optional dependency (cart_pdf pattern)
    Image = None
    _HAS_PIL = False

from .artserver import ServerBackend, detect_server   # noqa: F401 (re-export)
from .core import PALETTE, SHEET_SIZE, SPRITES_PER_ROW, SPRITE_PIX

# ----------------------------------------------------------------------
# misc helpers
# ----------------------------------------------------------------------
if _HAS_PIL:
    try:
        _NEAREST = Image.Resampling.NEAREST
    except AttributeError:              # very old Pillow
        _NEAREST = Image.NEAREST
else:
    _NEAREST = None


def _require_pil():
    if not _HAS_PIL:
        raise RuntimeError(
            "py16.artgen needs Pillow (PIL) for image generation; "
            "install it with: pip install Pillow")


def _pixels(img):
    """Row-major pixel tuples. Wraps Pillow's getdata ->
    get_flattened_data rename (deprecation 2027) for both APIs."""
    getter = getattr(img, "get_flattened_data", None)
    return list(getter() if getter is not None else img.getdata())


def _live_palette():
    """The effective py16 palette at call time (factory table plus the
    live pal_rgb() deltas - py16.sprites._effective_palette)."""
    from .sprites import _effective_palette
    return [tuple(c[:3]) for c in _effective_palette()]


def _nearest_index(rgb, pal, skip=None):
    """Nearest palette index for one RGB triple (squared Euclidean
    distance; strict '<' so ties keep the LOWEST index). ``skip`` is
    one palette index never returned (e.g. .p16img's transparent 7)."""
    r, g, b = rgb
    best, bd = 0, None
    for i, (pr, pg, pb) in enumerate(pal):
        if i == skip:
            continue
        d = (r - pr) * (r - pr) + (g - pg) * (g - pg) + (b - pb) * (b - pb)
        if bd is None or d < bd:
            best, bd = i, d
    return best


def _pixel_indices(img_rgba, pal, transparent_index=0, opaque_skip=None):
    """Flat row-major palette indices for a palette-snapped RGBA image;
    alpha 0 -> ``transparent_index`` (0 everywhere except .p16img,
    whose format defines 7 = transparent). ``opaque_skip`` keeps
    opaque pixels off that same sentinel index."""
    cache = {}
    out = []
    for r, g, b, a in _pixels(img_rgba):
        if a == 0:
            out.append(transparent_index)
            continue
        key = (r, g, b)
        idx = cache.get(key)
        if idx is None:
            idx = _nearest_index(key, pal, skip=opaque_skip)
            cache[key] = idx
        out.append(idx)
    return out


# ======================================================================
# BACKENDS
# ======================================================================
class FakeBackend:
    """Deterministic procedural sprite-like generator (tests/CI).

    Same request -> byte-identical RGB pixels: everything derives from
    sha256(prompt|seed|frame_index|widthxheight). Output is a flat
    background plus a few flat-color regions so the post-process chain
    (bg flood, grid detection, quantize) sees realistic input. After
    the regions, one guard pixel is stamped at (1,1) with a color far
    from both its aligned-run neighbours, so no s>=2 grid ever survives
    grid_snap() and fake frames always keep the requested size. Frames
    follow the driver's seed scheme: frame i derives from seed+i.
    """

    COLORS = (
        (230, 60, 60), (60, 120, 230), (240, 200, 60), (60, 200, 120),
        (200, 80, 200), (245, 245, 245), (30, 30, 30), (250, 140, 40),
    )

    def render(self, request):
        _require_pil()
        w = int(request["width"])
        h = int(request["height"])
        n = int(request["frames"])
        prompt = str(request.get("prompt", ""))
        seed = int(request.get("seed", 0))
        frames = []
        for i in range(n):
            digest = hashlib.sha256(
                f"{prompt}|{seed + i}|{w}x{h}".encode("utf-8")).digest()
            rng = random.Random(int.from_bytes(digest[:8], "big"))
            bg = self.COLORS[digest[8] % len(self.COLORS)]
            colors = [c for c in self.COLORS if c != bg]
            img = Image.new("RGB", (w, h), bg)
            px = img.load()
            for r in range(rng.randint(2, 5)):
                col = colors[rng.randrange(len(colors))]
                if r == 0:
                    x, y = 1, 1
                else:
                    x = rng.randrange(0, max(1, w - 1))
                    y = rng.randrange(0, max(1, h - 1))
                rw = rng.randint(1, max(1, w // 2))
                rh = rng.randint(1, max(1, h // 2))
                for yy in range(min(y, h - 1), min(h, y + rh)):
                    for xx in range(min(x, w - 1), min(w, x + rw)):
                        px[xx, yy] = col
            # Guard pixel AFTER all regions (later regions may have
            # overwritten the odd-origin one): stamp (1,1) with whichever
            # of three well-separated colors is > tolerance from both
            # px[0,1] and px[1,0] (max-channel distance, so it breaks the
            # run under either distance reading), killing every s>=2
            # aligned run so grid_snap can never "recover" a grid.
            if w > 1 and h > 1:
                n0, n1 = px[0, 1], px[1, 0]
                for cand in ((30, 30, 30), (245, 245, 245), (230, 60, 60)):
                    d0 = max(abs(cand[j] - n0[j]) for j in range(3))
                    d1 = max(abs(cand[j] - n1[j]) for j in range(3))
                    if d0 > 8 and d1 > 8:
                        px[1, 1] = cand
                        break
            frames.append(img)
        return frames


DEFAULT_SD_VENV = "/mnt/1TBInstalledDrive/ComfyUI/.venv"
DRIVER_TIMEOUT_S = 600     # generous: sdxl runs take minutes


def _default_driver():
    """<repo_root>/scripts/art_sd_driver.py (repo root = parent of the
    py16 package dir)."""
    return str(Path(__file__).resolve().parent.parent
               / "scripts" / "art_sd_driver.py")


def _stderr_tail(text, n=2000):
    text = text or ""
    if len(text) > n:
        return "...(truncated)...\n" + text[-n:]
    return text


def _parse_driver_json(stdout):
    """The driver prints ONE JSON line; accept a bare JSON object as
    the whole stdout first, then fall back to the last parseable
    JSON-object line (tolerates stray log lines)."""
    text = (stdout or "").strip()
    if not text:
        return None
    try:
        data = json.loads(text)
        if isinstance(data, dict):
            return data
    except ValueError:
        pass
    last = None
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except ValueError:
            continue
        if isinstance(obj, dict):
            last = obj
    return last


def _driver_request(request):
    """The exact JSON payload the driver receives: the request verbatim
    plus 'driving' exactly when it is non-empty. Driving paths become
    absolute strings (relative paths resolve against the cwd at call
    time; os.path.abspath is purely lexical - no symlink resolution).
    Absent/empty 'driving' keeps the pinned 10-key shape untouched."""
    payload = dict(request)
    driving = payload.pop("driving", None) or []
    if driving:
        payload["driving"] = [os.path.abspath(str(p)) for p in driving]
    return payload


class SubprocessBackend:
    """Run the Stable Diffusion driver script in its own venv.

    .. deprecated::
        The bundled in-process SD runtime duplicates the work of a
        Stable Diffusion server (ComfyUI / AUTOMATIC1111-family) on
        the same machine.  Point py16 at a running SD server instead
        (``PY16_SD_SERVER=http://host:8188`` or ``--server URL`` ->
        :class:`ServerBackend`); the server path is the primary path
        going forward.  This backend remains functional for existing
        workflows until removal.

    Writes the request JSON to a temp file and runs
    ``<venv>/bin/python <driver> --request req.json --outdir tmpdir``.
    The driver prints ONE JSON line on stdout:
    ``{'ok': true, 'frames': ['<abs png paths>']}`` or
    ``{'ok': false, 'error': '...'}``; frames are PNGs named
    frame_000.png... in outdir. Nonzero exit / bad JSON -> RuntimeError
    carrying the driver's stderr tail. Optional 'driving' passes
    through to the driver verbatim as absolute paths (see
    _driver_request); omitted from the request JSON when empty/absent.
    """

    def __init__(self, sd_venv=None, driver=None):
        warnings.warn(
            "SubprocessBackend (the bundled local SD driver) is "
            "deprecated: it duplicates a Stable Diffusion server's "
            "work.  Use ServerBackend via PY16_SD_SERVER/--server "
            "(ComfyUI or AUTOMATIC1111-family) instead.",
            DeprecationWarning, stacklevel=2)
        self.venv = (sd_venv
                     or os.environ.get("PY16_SD_VENV")
                     or DEFAULT_SD_VENV)
        self.driver = (driver
                       or os.environ.get("PY16_SD_DRIVER")
                       or _default_driver())

    def python_bin(self):
        return str(Path(self.venv) / "bin" / "python")

    def available(self):
        """True when the venv interpreter AND the driver script exist."""
        return (Path(self.python_bin()).is_file()
                and Path(self.driver).is_file())

    def render(self, request):
        _require_pil()
        with tempfile.TemporaryDirectory(prefix="py16-artgen-") as tmp:
            tmp = Path(tmp)
            outdir = tmp / "out"
            outdir.mkdir()
            req_path = tmp / "request.json"
            req_path.write_text(json.dumps(_driver_request(request)))
            cmd = [self.python_bin(), str(self.driver),
                   "--request", str(req_path), "--outdir", str(outdir)]
            try:
                proc = subprocess.run(cmd, capture_output=True, text=True,
                                      timeout=DRIVER_TIMEOUT_S)
            except subprocess.TimeoutExpired:
                raise RuntimeError(
                    f"driver timed out after {DRIVER_TIMEOUT_S}s "
                    f"({self.driver}); raise artgen.DRIVER_TIMEOUT_S "
                    f"if long sdxl runs are expected")
            except OSError as e:
                raise RuntimeError(
                    f"py16.artgen: cannot run driver {self.driver} "
                    f"with {self.python_bin()}: {e}") from e
            tail = _stderr_tail(proc.stderr)
            if proc.returncode != 0:
                raise RuntimeError(
                    f"driver exited {proc.returncode}: {tail}")
            data = _parse_driver_json(proc.stdout)
            if data is None:
                raise RuntimeError(
                    f"driver produced no JSON on stdout: {tail}")
            if not data.get("ok"):
                raise RuntimeError(
                    f"driver error: {data.get('error', '(no error)')}: "
                    f"{tail}")
            frames = []
            for p in data.get("frames", []):
                fp = Path(p)
                if not fp.is_file():
                    raise RuntimeError(
                        f"driver listed missing frame {p}: {tail}")
                frames.append(Image.open(fp).convert("RGB"))
            return frames


# ======================================================================
# BACKEND SELECTION (shared by `py16 art sd` and the MCP tool)
# ======================================================================
NO_BACKEND_MESSAGE = """no Stable Diffusion backend available.
  (a) point at your own SD server: set PY16_SD_SERVER=http://host:8188 or pass --server URL (ComfyUI or AUTOMATIC1111-family)
  (b) or use the bundled local driver: set PY16_SD_VENV + PY16_SD_DRIVER and download the models (docs/art_sd_models.md)"""


def pick_backend(kind="auto", server_url=None, checkpoint=None,
                 sd_venv=None, driver=None):
    """Choose the generation backend.

    'fake'       -> FakeBackend (explicit only)
    'server'     -> ServerBackend(server_url or env PY16_SD_SERVER,
                                  checkpoint), forced - the PRIMARY
                                  path: your own SD server on the LAN
    'subprocess' -> SubprocessBackend(sd_venv, driver), forced
                    (DEPRECATED - the bundled SD runtime duplicates
                    the server's work; kept for existing workflows)
    'auto'       -> server when a server URL is configured and
                    detect_server() succeeds, else subprocess when
                    the local driver is available (deprecation
                    warning), else RuntimeError naming both setup
                    options (never a silent fallback to fake art).
    """
    if kind == "fake":
        return FakeBackend()
    if kind == "subprocess":
        return SubprocessBackend(sd_venv=sd_venv, driver=driver)
    url = server_url or os.environ.get("PY16_SD_SERVER") or ""
    if kind == "server":
        if not url:
            raise RuntimeError(
                "--backend server needs a server URL: set "
                "PY16_SD_SERVER=http://host:8188 or pass --server URL "
                "(ComfyUI or AUTOMATIC1111-family)")
        return ServerBackend(url, checkpoint=checkpoint)
    if kind == "auto":
        if url and detect_server(url):
            return ServerBackend(url, checkpoint=checkpoint)
        warnings.warn(
            "pick_backend('auto') falling back to the deprecated "
            "SubprocessBackend (bundled SD runtime).  Set "
            "PY16_SD_SERVER=http://host:8188 to generate through your "
            "Stable Diffusion server instead.",
            DeprecationWarning, stacklevel=2)
        probe = SubprocessBackend(sd_venv=sd_venv, driver=driver)
        if probe.available():
            return probe
        lines = [NO_BACKEND_MESSAGE]
        if url:
            lines.append(f"  server: {url} did not answer as ComfyUI or "
                         f"an AUTOMATIC1111-family server (GET "
                         f"/object_info or /sdapi/v1/sd-models)")
        lines.append(f"  PY16_SD_VENV={probe.venv!r} (needs bin/python), "
                     f"PY16_SD_DRIVER={probe.driver!r} (needs the script). "
                     "Refusing to fall back to fake art; pass "
                     "--backend fake explicitly if that is what you want.")
        raise RuntimeError("\n".join(lines))
    raise ValueError(f"pick_backend: unknown kind {kind!r}")


# ======================================================================
# POST-PROCESS (fixed order: bg-removal -> grid-snap -> quantize)
# ======================================================================
def remove_background(img, tolerance=32, keep_bg=False):
    """Flood border-connected pixels near the corner color (RGB
    distance <= tolerance) to alpha 0; everything else alpha 255.
    Binary alpha only, returns RGBA. keep_bg=True skips the whole
    stage (RGB in / same mode out)."""
    _require_pil()
    if keep_bg:
        return img.copy()
    rgba = img.convert("RGBA")
    w, h = rgba.size
    if w == 0 or h == 0:
        return rgba
    px = rgba.load()
    cr, cg, cb = px[0, 0][:3]
    tol2 = tolerance * tolerance

    def near(x, y):
        r, g, b = px[x, y][:3]
        return ((r - cr) * (r - cr) + (g - cg) * (g - cg)
                + (b - cb) * (b - cb)) <= tol2

    seen = bytearray(w * h)
    flooded = bytearray(w * h)
    stack = []
    for x in range(w):
        stack.append((x, 0))
        stack.append((x, h - 1))
    for y in range(h):
        stack.append((0, y))
        stack.append((w - 1, y))
    while stack:
        x, y = stack.pop()
        i = y * w + x
        if seen[i]:
            continue
        seen[i] = 1
        if not near(x, y):
            continue                    # barrier pixel: opaque
        flooded[i] = 1
        if x > 0:
            stack.append((x - 1, y))
        if x < w - 1:
            stack.append((x + 1, y))
        if y > 0:
            stack.append((x, y - 1))
        if y < h - 1:
            stack.append((x, y + 1))

    out = Image.new("RGBA", (w, h))
    out.putdata([(r, g, b, 0 if flooded[i] else 255)
                 for i, (r, g, b, _a) in enumerate(_pixels(rgba))])
    return out


def grid_snap(img, tolerance=8):
    """Recover the native grid of an integer-upscaled image.

    Detects the greatest upscale factor s (s divides w and h; every
    aligned s-length row AND column run is uniform within RGB
    distance <= tolerance) and majority-votes each s x s block down to
    its most common color (no resampling filters; fully transparent
    pixels count as one color; ties -> first pixel of the block in
    row-major order). s == 1 -> pixel-identical copy."""
    _require_pil()
    if img.mode not in ("RGB", "RGBA"):
        img = img.convert("RGBA")
    w, h = img.size
    if w == 0 or h == 0:
        return img.copy()
    data = _pixels(img)
    tol2 = tolerance * tolerance

    def rgb_at(x, y):
        return data[y * w + x][:3]

    def run_uniform(get, n, s):
        for start in range(0, n, s):
            rr, rg, rb = get(start)
            for k in range(start + 1, start + s):
                r, g, b = get(k)
                if ((r - rr) * (r - rr) + (g - rg) * (g - rg)
                        + (b - rb) * (b - rb)) > tol2:
                    return False
        return True

    s_found = 1
    for s in range(min(w, h), 1, -1):
        if w % s or h % s:
            continue
        if not all(run_uniform(lambda x, y=y: rgb_at(x, y), w, s)
                   for y in range(h)):
            continue
        if not all(run_uniform(lambda y, x=x: rgb_at(x, y), h, s)
                   for x in range(w)):
            continue
        s_found = s
        break

    if s_found == 1:
        return img.copy()

    s = s_found
    ow, oh = w // s, h // s
    has_alpha = (img.mode == "RGBA")
    out_data = []
    for by in range(oh):
        for bx in range(ow):
            counts = {}
            first = {}
            order = 0
            for dy in range(s):
                base = (by * s + dy) * w + bx * s
                for dx in range(s):
                    p = data[base + dx]
                    if has_alpha:
                        key = (0, 0, 0, 0) if p[3] == 0 else tuple(p[:4])
                    else:
                        key = tuple(p[:3])
                    if key in counts:
                        counts[key] += 1
                    else:
                        counts[key] = 1
                        first[key] = order
                    order += 1
            out_data.append(min(counts,
                                key=lambda k: (-counts[k], first[k])))
    out = Image.new(img.mode, (ow, oh))
    out.putdata(out_data)
    return out


def quantize(img, palette=None):
    """Nearest-RGB palette snap (squared Euclidean; ties -> lowest
    index) to ``palette`` or the effective py16 palette. Alpha is kept
    as a mask; transparent pixels carry palette entry 0 (index 0 in
    the writers' index outputs). Returns RGBA."""
    _require_pil()
    pal = (_live_palette() if palette is None
           else [tuple(c[:3]) for c in palette])
    if not pal:
        raise ValueError("quantize: palette must not be empty")
    rgba = img.convert("RGBA")
    cache = {}
    p0 = pal[0]
    out_data = []
    for r, g, b, a in _pixels(rgba):
        if a == 0:
            out_data.append((p0[0], p0[1], p0[2], 0))
            continue
        key = (r, g, b)
        idx = cache.get(key)
        if idx is None:
            idx = _nearest_index(key, pal)
            cache[key] = idx
        pr, pg, pb = pal[idx]
        out_data.append((pr, pg, pb, a))
    out = Image.new("RGBA", rgba.size)
    out.putdata(out_data)
    return out


def generate(request, backend=None, keep_bg=False):
    """The pipeline entry: backend.render(request) then, per frame,
    the fixed chain bg-removal -> grid-snap -> quantize.
    Returns post-processed RGBA frames. backend=None -> FakeBackend
    (deterministic; the CLI picks SubprocessBackend explicitly).
    The request may carry an optional 'driving' list; it is passed
    through to the backend untouched (FakeBackend ignores it, and it
    is ignored for anchor != 'pose')."""
    _require_pil()
    if backend is None:
        backend = FakeBackend()
    out = []
    for frame in backend.render(request):
        img = remove_background(frame, keep_bg=keep_bg)   # 1
        img = grid_snap(img)                              # 2
        img = quantize(img)                               # 3
        out.append(img)
    return out


# ======================================================================
# OUTPUT WRITERS
# ======================================================================
def _build_sheet(frames, sprite_start=0, size=None):
    """Shared sheet geometry of write_sheet_png / write_cart:
    fresh 256x256 RGB sheet (background = PALETTE[0]), frames laid out
    row-major. Each frame (square, side=size; default = frame width)
    occupies (size//8)x(size//8) sprite slots; transparent pixels ->
    PALETTE[0]. Returns (sheet PIL RGB image, slot id list) where each
    slot id is the frame's TOP-LEFT slot."""
    _require_pil()
    frames = list(frames)
    if not frames:
        raise ValueError("artgen sheet: need at least one frame")
    if size is None:
        size = frames[0].width
    size = int(size)
    if size < SPRITE_PIX or size > SHEET_SIZE or size % SPRITE_PIX:
        raise ValueError(
            f"artgen sheet: size must be a multiple of 8 in "
            f"{SPRITE_PIX}..{SHEET_SIZE}, got {size}")
    sprite_start = int(sprite_start)
    if not 0 <= sprite_start <= 1023:
        raise ValueError(
            f"artgen sheet: sprite_start must be 0..1023, "
            f"got {sprite_start}")
    sps = size // SPRITE_PIX                       # slots per side
    fpr = SPRITES_PER_ROW // sps                   # frames per row
    pal0 = tuple(_live_palette()[0])
    sheet = Image.new("RGB", (SHEET_SIZE, SHEET_SIZE), pal0)
    slots = []
    for i, fr in enumerate(frames):
        slot = (sprite_start
                + (i % fpr) * sps
                + (i // fpr) * sps * SPRITES_PER_ROW)
        col, row = slot % SPRITES_PER_ROW, slot // SPRITES_PER_ROW
        if (slot > 1023 or col + sps > SPRITES_PER_ROW
                or row + sps > SPRITES_PER_ROW):
            raise ValueError(
                f"artgen sheet: frame {i} (slot {slot}, size {size}) "
                f"does not fit the {SHEET_SIZE}x{SHEET_SIZE} sheet")
        slots.append(slot)
        img = fr.convert("RGBA")
        if img.size != (size, size):
            img = img.resize((size, size), _NEAREST)
        px = img.load()
        ox, oy = col * SPRITE_PIX, row * SPRITE_PIX
        for y in range(size):
            for x in range(size):
                r, g, b, a = px[x, y]
                sheet.putpixel((ox + x, oy + y),
                               pal0 if a == 0 else (r, g, b))
    return sheet, slots


def write_sheet_png(frames, out, sprite_start=0, size=None):
    """Lay frames row-major into a fresh 256x256 RGB sheet and save it
    as PNG. Slot ids (one per frame, its top-left slot):
    sprite_start + (i % frames_per_row)*(size//8)
                + (i // frames_per_row)*(size//8)*32."""
    sheet, slots = _build_sheet(frames, sprite_start, size)
    sheet.save(out)
    return slots


P16IMG_HEADER = "# P16IMG 32x32"


def write_p16img(frame, out):
    """One 32x32 .p16img icon (see
    ai_cheatsheets/ai_cheatsheet(.p16img).md): header line
    '# P16IMG 32x32', then 32 rows of 32 uppercase hex chars, one
    digit per pixel = PALETTE[0:16] index. Transparency rule of the
    format: index 7 (white) IS transparent, so alpha-0 pixels are
    written as '7' and opaque pixels are quantized against the other
    15 entries only (an opaque near-white pixel must not land on the
    sentinel and silently vanish in py16OS). Downscale to 32x32
    nearest, quantize to the effective palette's first 16 entries."""
    _require_pil()
    pal = _live_palette()[:16]
    img = frame.convert("RGBA")
    if img.size != (32, 32):
        img = img.resize((32, 32), _NEAREST)
    img = quantize(img, palette=pal)
    idxs = _pixel_indices(img, pal, transparent_index=7, opaque_skip=7)
    lines = [P16IMG_HEADER]
    for y in range(32):
        row = idxs[y * 32:(y + 1) * 32]
        lines.append("".join("%X" % i for i in row))
    with open(out, "w", newline="\n") as f:
        f.write("\n".join(lines) + "\n")


P16CANVAS_HEADER = "# P16CANVAS 256x224 v2"
CANVAS_W, CANVAS_H = 256, 224

def write_p16canvas(img, out):
    """One 256x224 .p16canvas v2 (see
    ai_cheatsheets/p16canvas_cheatsheet.md): header
    '# P16CANVAS 256x224 v2', then 224 rows of 512 uppercase hex
    chars, 2 digits per pixel = full 0..255 palette index. The image
    is fitted at native pixel scale (center-crop when a dimension
    exceeds the canvas, centered transparent pad when smaller - no
    rescaling) and quantized to the effective palette; transparent
    pixels -> index 0 (the canvas' empty slot). Deliberate divergence
    from the cheatsheet's 'resize/crop to exactly 256x224' guidance:
    pixel art is never rescaled at this seam - crop/pad keeps native
    pixels and the 2x2-block look intact."""
    _require_pil()
    pal = _live_palette()
    rgba = img.convert("RGBA")
    w, h = rgba.size
    x0 = max(0, (w - CANVAS_W) // 2)
    y0 = max(0, (h - CANVAS_H) // 2)
    crop = rgba.crop((x0, y0, min(w, x0 + CANVAS_W), min(h, y0 + CANVAS_H)))
    canvas = Image.new("RGBA", (CANVAS_W, CANVAS_H), (0, 0, 0, 0))
    canvas.paste(crop, ((CANVAS_W - crop.width) // 2,
                        (CANVAS_H - crop.height) // 2))
    canvas = quantize(canvas, palette=pal)
    idxs = _pixel_indices(canvas, pal, transparent_index=0)
    with open(out, "w", newline="\n") as f:
        f.write(P16CANVAS_HEADER + "\n")
        for y in range(CANVAS_H):
            row = idxs[y * CANVAS_W:(y + 1) * CANVAS_W]
            f.write("".join("%02X" % i for i in row) + "\n")


def write_cart(frames, out_path, anim_name=None, fps=8, sprite_start=0,
               size=16, code=""):
    """Build a data-first .p16 cart from generated frames via
    py16.cart.save_cart (also writes the <name>.sheet.png sidecar).

    The sheet uses the write_sheet_png geometry; when anim_name is
    given the cart's "anims" entry is
    {frames: slot ids, frame_ms: round(1000/fps), loop: 'loop'}.
    The rest of the cart state is reset to empty (map/flags/tracker
    data) so the cart holds exactly the generated art + anim + code.
    Round-trips through cart.load_cart (sheet pixels + anims survive).
    Returns the slot id list."""
    _require_pil()
    import pygame
    from . import anims, samples, tracker
    from . import cart as cart_mod
    from . import state
    from .core import MAP_W, MAP_H

    sheet, slots = _build_sheet(frames, sprite_start, size)

    # data-first cart state: generated art only
    state.map_data = [[0] * MAP_W for _ in range(MAP_H)]
    state.map_layers = [[[0] * MAP_W for _ in range(MAP_H)]
                        for _ in range(3)]
    state.sprite_flags = [0] * 1024
    state.cart_code = code or ""
    # Unconditional reset: a previously loaded cart's meta/code_file
    # must never leak into this data-first cart.
    state.cart_code_file = None
    state.cart_meta = {}
    tracker.init_tracker_state()
    samples.init_state()
    anims.init_state()
    state.sprite_sheet = pygame.image.frombytes(
        sheet.tobytes(), (SHEET_SIZE, SHEET_SIZE), "RGB")
    if anim_name is not None:
        anims.anim_set(anim_name, slots, fps=fps, loop="loop")

    # keep save_cart's "Cart saved:" chatter off stdout (the CLI's
    # stdout contract is one JSON summary line)
    saved_ce = getattr(state, "ce_lines", None)
    if saved_ce is not None:
        del state.ce_lines
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            cart_mod.save_cart(str(out_path))
    finally:
        if saved_ce is not None:
            state.ce_lines = saved_ce
    return slots


# ----------------------------------------------------------------------
# CLI styles (py16 art sd --style ...)
# ----------------------------------------------------------------------
STYLES = {
    "sprite": {"model": "psd16", "size": 16},
    "hero":   {"model": "sdxl",  "size": 64},
    "icon":   {"model": "psd16", "size": 16, "out_format": "p16img"},
}


# ======================================================================
# CANDIDATE SELECTION (best-of-N: single centered subject scores highest;
# sprite sheets, piles and empty frames score low)
# ======================================================================
def score_frame(img):
    """Quality score for one generated frame: a single dominant,
    centered subject with sane fill fraction scores highest. Used to
    pick among candidate generations (validated against real failure
    cases: sprite sheets, subject piles, empty frames)."""
    from collections import deque
    _require_pil()
    from PIL import ImageFilter
    im = img.convert("RGB")
    w, h = im.size
    px = im.load()
    cols = {}
    for y in range(h):
        for x in range(w):
            cols[px[x, y]] = cols.get(px[x, y], 0) + 1
    bg = max(cols, key=cols.get)
    mask = Image.new("L", (w, h), 0)
    mp = mask.load()
    for y in range(h):
        for x in range(w):
            r, g, b = px[x, y]
            mp[x, y] = 255 if max(abs(r-bg[0]), abs(g-bg[1]),
                                  abs(b-bg[2])) > 60 else 0
    closed = mask.filter(ImageFilter.MaxFilter(7)).filter(ImageFilter.MinFilter(7))
    cp = closed.load()
    seen = [[False]*w for _ in range(h)]
    comps = []
    for y0 in range(h):
        for x0 in range(w):
            if seen[y0][x0] or cp[x0, y0] == 0:
                seen[y0][x0] = True
                continue
            q = deque([(x0, y0)])
            seen[y0][x0] = True
            n = 0; sx = 0; sy = 0
            while q:
                x, y = q.popleft()
                n += 1; sx += x; sy += y
                for nx, ny in ((x+1, y), (x-1, y), (x, y+1), (x, y-1)):
                    if 0 <= nx < w and 0 <= ny < h and not seen[ny][nx]:
                        seen[ny][nx] = True
                        if cp[nx, ny]:
                            q.append((nx, ny))
            if n >= w*h*0.02:
                comps.append((n, sx/n, sy/n))
    if not comps:
        return -1.0
    total = sum(c[0] for c in comps)
    biggest = max(comps)
    frac = biggest[0] / float(w*h)
    centr = 1 - min(1.0, (((biggest[1]-w/2)**2 + (biggest[2]-h/2)**2) ** 0.5)
                    / (w*0.7))
    dominance = biggest[0] / float(max(1, total))
    window = max(0.0, 1 - ((frac - 0.5) / 0.5) ** 2)
    return dominance * (0.25 + 0.75*centr) * window


def pick_candidate(frame_sets):
    """Pick the best frame set from candidate generations: highest mean
    score_frame across its frames. Returns (index, scores)."""
    scored = []
    for i, frames in enumerate(frame_sets):
        if not frames:
            scored.append(-1.0)
        else:
            scored.append(sum(score_frame(f) for f in frames) / len(frames))
    best = max(range(len(scored)), key=lambda i: scored[i])
    return best, scored


def generate_candidates(request, backend=None, keep_bg=False, candidates=1):
    """Run generate() `candidates` times (candidate c uses seed+10000*c
    so sets never overlap) and pick the best-scoring frame set via
    pick_candidate. Returns (frames, chosen_index, scores)."""
    if candidates < 1:
        raise ValueError("candidates must be >= 1")
    if candidates == 1:
        return generate(request, backend=backend, keep_bg=keep_bg), 0, None
    sets = []
    for c in range(candidates):
        req = dict(request)
        req["seed"] = int(request.get("seed", 0)) + 10000 * c
        sets.append(generate(req, backend=backend, keep_bg=keep_bg))
    best, scores = pick_candidate(sets)
    return sets[best], best, scores
