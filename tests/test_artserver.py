"""py16.artserver - ServerBackend / detect_server tests.

Two stdlib stub servers in threads (a fake ComfyUI, a fake
AUTOMATIC1111-family server) serve canned JSON/pngs and every request
they receive is asserted structurally (mapping shapes, seeds, anchor
semantics, pose fallback chain, error contract). Plus a live smoke
test against a real ComfyUI on 127.0.0.1:8188 (skipped when absent)
and `py16 art sd --check` doctor tests.
"""
import base64
import io
import json
import threading
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import pytest
from PIL import Image

from py16 import artgen, artserver
from py16.artserver import ServerBackend, detect_server

LIVE_URL = "http://127.0.0.1:8188"
live_comfy = pytest.mark.skipif(
    detect_server(LIVE_URL) != "comfy",
    reason="no live ComfyUI at 127.0.0.1:8188")


# ----------------------------------------------------------------------
# canned content
# ----------------------------------------------------------------------
def _png(w, h, rgb):
    buf = io.BytesIO()
    Image.new("RGB", (w, h), rgb).save(buf, "PNG")
    return buf.getvalue()


COLORS = [(200, 30, 30), (30, 200, 30), (30, 30, 200)]   # per-call frames
DRIVING_RGB = (10, 20, 200)
DRIVING_PNG = _png(64, 64, DRIVING_RGB)


def _png_pixels(data):
    return Image.open(io.BytesIO(data)).convert("RGB")


def _b64_png(rgb):
    return base64.b64encode(_png(512, 512, rgb)).decode("ascii")


def _b64_rgb(b64):
    """base64 png -> the decoded image's (0,0) pixel."""
    return _png_pixels(base64.b64decode(b64)).getpixel((0, 0))


def _multipart_png(body):
    """Pull the image/png file part out of artserver's multipart
    upload body (fields-first layout, see artserver._multipart)."""
    head = body.index(b"image/png\r\n\r\n") + len(b"image/png\r\n\r\n")
    tail = body.rindex(b"\r\n--")          # the closing boundary
    return body[head:tail]


# ----------------------------------------------------------------------
# stub server (stdlib http.server in a thread)
# ----------------------------------------------------------------------
class _Stub:
    """Threaded HTTP stub. routes[(method, path)] = fn(stub, body) ->
    (status, content_type, body_bytes); path keys may end in '*' for
    prefix matching. Every request lands in stub.log."""

    def __init__(self, routes):
        self.routes = routes
        self.log = []
        stub = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):        # keep pytest output clean
                pass

            def _serve(self, method):
                n = int(self.headers.get("Content-Length") or 0)
                body = self.rfile.read(n) if n else b""
                parsed = urlparse(self.path)
                stub.log.append({"method": method, "path": parsed.path,
                                 "query": parse_qs(parsed.query),
                                 "body": body})
                fn = stub.routes.get((method, parsed.path))
                if fn is None:
                    for (m, pat), cand in stub.routes.items():
                        if m == method and pat.endswith("*") and \
                                parsed.path.startswith(pat[:-1]):
                            fn = cand
                            break
                if fn is None:
                    self.send_response(404)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                status, ctype, data = fn(stub, body)
                self.send_response(status)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                self._serve("GET")

            def do_POST(self):
                self._serve("POST")

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}"
        threading.Thread(target=self.server.serve_forever,
                         daemon=True).start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()

    def requests(self, method, path):
        return [r for r in self.log
                if r["method"] == method and r["path"] == path]

    def json_bodies(self, method, path):
        return [json.loads(r["body"]) for r in self.requests(method, path)]


@contextmanager
def _running(routes):
    stub = _Stub(routes)
    try:
        yield stub
    finally:
        stub.close()


# ----------------------------------------------------------------------
# fake ComfyUI stub
# ----------------------------------------------------------------------
def _comfy_routes(ckpt_names=("base.safetensors", "sdxlBig.safetensors"),
                  preproc=False,
                  cn_models=("control_openpose.safetensors",),
                  lora_names=("pixel-art-xl.safetensors",),
                  colors=COLORS):
    """Canned ComfyUI. Each /prompt submission k (1-based) resolves to
    /history/pid{k} -> out{k-1}.png -> /view returns colors[k-1]."""
    state = {"submits": 0, "uploads": []}

    def object_info(stub, body):
        table = {
            "ControlNetApplyAdvanced": {
                "input": {"required": {
                    "positive": ["CONDITIONING"], "negative": ["CONDITIONING"],
                    "control_net": ["CONTROL_NET"], "image": ["IMAGE"],
                    "strength": ["FLOAT", {"default": 1.0, "min": 0.0,
                                           "max": 10.0, "step": 0.01}],
                    "start_percent": ["FLOAT", {"default": 0.0}],
                    "end_percent": ["FLOAT", {"default": 1.0}]}}},
            "LoraLoader": {
                "input": {"required": {
                    "model": ["MODEL"], "clip": ["CLIP"],
                    "lora_name": [["pixel-art-xl.safetensors"]],
                    "strength_model": ["FLOAT", {"default": 1.0}],
                    "strength_clip": ["FLOAT", {"default": 1.0}]}}},
        }
        if preproc:
            table["DWPreprocessor"] = {
                "input": {"required": {
                    "image": ["IMAGE"],
                    "resolution": ["INT", {"default": 512, "min": 64,
                                           "max": 2048, "step": 64}]}}}
        return 200, "application/json", json.dumps(table).encode()

    def ckpt_info(stub, body):
        spec = {"CheckpointLoaderSimple": {"input": {"required": {
            "ckpt_name": [list(ckpt_names), {"tooltip": "x"}]}}}}
        return 200, "application/json", json.dumps(spec).encode()

    def cn_info(stub, body):
        spec = {"ControlNetLoader": {"input": {"required": {
            "control_net_name": [list(cn_models), {"tooltip": "x"}]}}}}
        return 200, "application/json", json.dumps(spec).encode()

    def lora_info(stub, body):
        spec = {"LoraLoader": {"input": {"required": {
            "lora_name": [list(lora_names), {"tooltip": "x"}]}}}}
        return 200, "application/json", json.dumps(spec).encode()

    def prompt(stub, body):
        state["submits"] += 1
        return (200, "application/json",
                json.dumps({"prompt_id": f"pid{state['submits']}",
                            "node_errors": {}}).encode())

    def history_prefix(stub, body):
        # routed as /history/* by the wildcard; figure N from the path
        path = stub.log[-1]["path"]
        k = int(path.rsplit("pid", 1)[1])
        name = f"out{k - 1}.png"
        entry = {f"pid{k}": {
            "outputs": {"7": {"images": [{"filename": name, "subfolder": "",
                                          "type": "output"}]}},
            "status": {"status_str": "success", "completed": True,
                       "messages": []}}}
        return 200, "application/json", json.dumps(entry).encode()

    def view(stub, body):
        name = stub.log[-1]["query"].get("filename", [""])[0]
        k = int(name.replace("out", "").replace(".png", ""))
        return 200, "image/png", _png(512, 512, colors[k])

    def upload(stub, body):
        state["uploads"].append(_multipart_png(body))
        n = len(state["uploads"])
        return (200, "application/json",
                json.dumps({"name": f"upload_{n}.png", "subfolder": "",
                            "type": "input"}).encode())

    routes = {
        ("GET", "/object_info"): object_info,
        ("GET", "/object_info/CheckpointLoaderSimple"): ckpt_info,
        ("GET", "/object_info/ControlNetLoader"): cn_info,
        ("GET", "/object_info/LoraLoader"): lora_info,
        ("POST", "/prompt"): prompt,
        ("GET", "/history/*"): history_prefix,
        ("GET", "/view"): view,
        ("POST", "/upload/image"): upload,
    }
    return routes, state


# ----------------------------------------------------------------------
# fake ComfyUI stub for Wan image-to-video
# ----------------------------------------------------------------------
def _comfy_video_routes(unets=("wan2.1-i2v-14b-480p-Q4_0.gguf",),
                        clips=("umt5_xxl_fp16.safetensors",),
                        vaes=("wan_2.1_vae.safetensors",),
                        n_frames=5, colors=COLORS):
    """Canned Wan I2V server: /prompt -> history with n_frames
    images -> /view returns colors[i%len]."""
    state = {"submits": 0, "uploads": [], "graphs": []}

    def object_info(stub, body):
        table = {
            "UnetLoaderGGUF": {"input": {"required": {
                "unet_name": [list(unets)]}}},
            "UNETLoader": {"input": {"required": {
                "unet_name": [["other.safetensors"]],
                "weight_dtype": [["default"]]}}},
            "CLIPLoader": {"input": {"required": {
                "clip_name": [list(clips)],
                "type": [["stable_diffusion", "wan"]]}}},
            "VAELoader": {"input": {"required": {
                "vae_name": [list(vaes)]}}},
            "WanImageToVideo": {
                "input": {"required": {
                    "positive": ["CONDITIONING"],
                    "negative": ["CONDITIONING"], "vae": ["VAE"],
                    "width": ["INT"], "height": ["INT"],
                    "length": ["INT"], "batch_size": ["INT"]},
                    "optional": {"start_image": ["IMAGE"]}}},
            "LoraLoader": {"input": {"required": {
                "model": ["MODEL"], "clip": ["CLIP"],
                "lora_name": [["pixel-art-xl.safetensors"]],
                "strength_model": ["FLOAT", {"default": 1.0}],
                "strength_clip": ["FLOAT", {"default": 1.0}]}}},
        }
        return 200, "application/json", json.dumps(table).encode()

    def model_info(node, key, names):
        def handler(stub, body):
            spec = {node: {"input": {"required": {key: [list(names)]}}}}
            return 200, "application/json", json.dumps(spec).encode()
        return handler

    def prompt(stub, body):
        state["submits"] += 1
        state["graphs"].append(json.loads(body)["prompt"])
        return (200, "application/json",
                json.dumps({"prompt_id": f"vpid{state['submits']}",
                            "node_errors": {}}).encode())

    def history(stub, body):
        path = stub.log[-1]["path"]
        k = int(path.rsplit("vpid", 1)[1])
        imgs = [{"filename": f"vf{k - 1}_{j}.png", "subfolder": "",
                 "type": "output"} for j in range(n_frames)]
        entry = {f"vpid{k}": {
            "outputs": {"9": {"images": imgs}},
            "status": {"status_str": "success", "completed": True,
                       "messages": []}}}
        return 200, "application/json", json.dumps(entry).encode()

    def view(stub, body):
        name = stub.log[-1]["query"].get("filename", [""])[0]
        j = int(name.rsplit("_", 1)[1].replace(".png", ""))
        return 200, "image/png", _png(64, 64, colors[j % len(colors)])

    def upload(stub, body):
        state["uploads"].append(_multipart_png(body))
        n = len(state["uploads"])
        return (200, "application/json",
                json.dumps({"name": f"kf_{n}.png", "subfolder": "",
                            "type": "input"}).encode())

    routes = {
        ("GET", "/object_info"): object_info,
        ("GET", "/object_info/UnetLoaderGGUF"): model_info(
            "UnetLoaderGGUF", "unet_name", unets),
        ("GET", "/object_info/CLIPLoader"): model_info(
            "CLIPLoader", "clip_name", clips),
        ("GET", "/object_info/VAELoader"): model_info(
            "VAELoader", "vae_name", vaes),
        ("GET", "/object_info/LoraLoader"): model_info(
            "LoraLoader", "lora_name", ("pixel-art-xl.safetensors",)),
        ("POST", "/prompt"): prompt,
        ("GET", "/history/*"): history,
        ("GET", "/view"): view,
        ("POST", "/upload/image"): upload,
    }
    return routes, state


# ----------------------------------------------------------------------
# fake a1111 stub
# ----------------------------------------------------------------------
def _a1111_routes(ckpt_titles=("base.safetensors", "sdxlBig.safetensors"),
                  cn_models=("control_v11p_sd15_openpose.pth",),
                  colors=COLORS):
    state = {"calls": 0}

    def sd_models(stub, body):
        return (200, "application/json",
                json.dumps([{"title": t} for t in ckpt_titles]).encode())

    def generate(stub, body):
        state["calls"] += 1
        rgb = colors[(state["calls"] - 1) % len(colors)]
        return (200, "application/json",
                json.dumps({"images": [_b64_png(rgb)]}).encode())

    def cn_list(stub, body):
        return (200, "application/json",
                json.dumps(list(cn_models)).encode())

    routes = {
        ("GET", "/sdapi/v1/sd-models"): sd_models,
        ("POST", "/sdapi/v1/txt2img"): generate,
        ("POST", "/sdapi/v1/img2img"): generate,
        ("GET", "/sdapi/v1/controlnet/model_list"): cn_list,
    }
    return routes, state


def _req(**kw):
    req = {"model": "psd16", "prompt": "red potion", "negative": "blurry",
           "width": 64, "height": 64, "frames": 1, "seed": 5,
           "steps": 9, "cfg": 2.5, "anchor": "none"}
    req.update(kw)
    return req


def _graph_klass(graph, class_type):
    return [(nid, n) for nid, n in graph.items()
            if n["class_type"] == class_type]


# ======================================================================
# family detection
# ======================================================================
def test_detect_comfy():
    routes, _ = _comfy_routes()
    with _running(routes) as stub:
        assert detect_server(stub.url) == "comfy"


def test_detect_a1111():
    routes, _ = _a1111_routes()
    with _running(routes) as stub:
        # /object_info 404s on this stub -> falls through to sd-models
        assert detect_server(stub.url) == "a1111"


def test_detect_unreachable_is_none():
    assert detect_server("http://127.0.0.1:1") is None


def test_detect_wrong_shape_is_none():
    routes = {
        ("GET", "/object_info"): lambda s, b: (
            200, "application/json", json.dumps([1, 2]).encode()),
        ("GET", "/sdapi/v1/sd-models"): lambda s, b: (
            200, "application/json", json.dumps({"oops": 1}).encode()),
    }
    with _running(routes) as stub:
        assert detect_server(stub.url) is None


# ======================================================================
# txt2img mapping
# ======================================================================
def test_comfy_txt2img_graph_and_seeds():
    routes, state = _comfy_routes()
    with _running(routes) as stub:
        be = ServerBackend(stub.url)
        assert be.family == "comfy"
        frames = be.render(_req(frames=2, seed=5))
        assert [f.size for f in frames] == [(64, 64)] * 2
        assert all(f.mode == "RGB" for f in frames)
        bodies = stub.json_bodies("POST", "/prompt")
        assert len(bodies) == 2
        for k, body in enumerate(bodies):
            assert set(body) == {"prompt", "client_id"}
            g = body["prompt"]
            # numeric-string node ids, one class each
            assert all(nid.isdigit() for nid in g)
            (smp_id, smp), = _graph_klass(g, "KSampler")
            assert smp["inputs"]["seed"] == 5 + k        # seed+i
            assert smp["inputs"]["steps"] == 9
            assert smp["inputs"]["cfg"] == 2.5
            assert smp["inputs"]["denoise"] == 1.0
            (lat_id, lat), = _graph_klass(g, "EmptyLatentImage")
            assert lat["inputs"]["width"] == 512          # server-native
            assert lat["inputs"]["height"] == 512
            assert smp["inputs"]["latent_image"] == [lat_id, 0]
            (ckpt_id, ckpt), = _graph_klass(g, "CheckpointLoaderSimple")
            assert ckpt["inputs"]["ckpt_name"] == "base.safetensors"
            assert _graph_klass(g, "SaveImage")
            assert not _graph_klass(g, "LoadImage")       # plain txt2img
            texts = [n["inputs"]["text"] for _, n in
                     _graph_klass(g, "CLIPTextEncode")]
            assert "red potion, pixel art" in texts        # + psd16 suffix
            assert "blurry" in texts


# ======================================================================
# LoRA loading (style is LOADED through the API, never prompted for)
# ======================================================================
def test_comfy_lora_splices_loader():
    routes, _ = _comfy_routes()
    with _running(routes) as stub:
        be = ServerBackend(stub.url)
        be.render(_req(lora={"name": "pixel-art-xl.safetensors",
                             "strength_model": 0.8, "strength_clip": 0.6}))
        g = stub.json_bodies("POST", "/prompt")[0]["prompt"]
        (lor_id, lor), = _graph_klass(g, "LoraLoader")
        assert lor["inputs"]["lora_name"] == "pixel-art-xl.safetensors"
        assert lor["inputs"]["strength_model"] == 0.8
        assert lor["inputs"]["strength_clip"] == 0.6
        (ckpt_id, _), = _graph_klass(g, "CheckpointLoaderSimple")
        assert lor["inputs"]["model"] == [ckpt_id, 0]
        assert lor["inputs"]["clip"] == [ckpt_id, 1]
        # downstream model/clip MUST come from the LoRA, not the ckpt
        (smp_id, smp), = _graph_klass(g, "KSampler")
        assert smp["inputs"]["model"] == [lor_id, 0]
        for _, n in _graph_klass(g, "CLIPTextEncode"):
            assert n["inputs"]["clip"] == [lor_id, 1]
        # vae stays on the checkpoint
        (_, dec), = _graph_klass(g, "VAEDecode")
        assert dec["inputs"]["vae"] == [ckpt_id, 2]


def test_comfy_lora_str_shorthand_defaults_full_strength():
    routes, _ = _comfy_routes()
    with _running(routes) as stub:
        be = ServerBackend(stub.url)
        be.render(_req(lora="pixel-art-xl"))
        g = stub.json_bodies("POST", "/prompt")[0]["prompt"]
        (_, lor), = _graph_klass(g, "LoraLoader")
        assert lor["inputs"]["lora_name"] == "pixel-art-xl.safetensors"
        assert lor["inputs"]["strength_model"] == 1.0
        assert lor["inputs"]["strength_clip"] == 1.0


def test_comfy_lora_absent_splices_nothing():
    routes, _ = _comfy_routes()
    with _running(routes) as stub:
        be = ServerBackend(stub.url)
        be.render(_req())
        g = stub.json_bodies("POST", "/prompt")[0]["prompt"]
        assert not _graph_klass(g, "LoraLoader")
        (_, smp), = _graph_klass(g, "KSampler")
        (ckpt_id, _), = _graph_klass(g, "CheckpointLoaderSimple")
        assert smp["inputs"]["model"] == [ckpt_id, 0]


def test_comfy_lora_unknown_name_lists_available():
    routes, _ = _comfy_routes(lora_names=("pixel-art-xl.safetensors",))
    with _running(routes) as stub:
        be = ServerBackend(stub.url)
        try:
            be.render(_req(lora="nope.safetensors"))
        except RuntimeError as e:
            assert "nope.safetensors" in str(e)
            assert "pixel-art-xl.safetensors" in str(e)
        else:
            raise AssertionError("unknown LoRA must raise")


def test_a1111_lora_native_prompt_syntax():
    routes, _ = _a1111_routes()
    with _running(routes) as stub:
        be = ServerBackend(stub.url)
        assert be.family == "a1111"
        be.render(_req(lora={"name": "pixel-art-xl.safetensors",
                             "strength_model": 0.9, "strength_clip": 0.7}))
        body = stub.json_bodies("POST", "/sdapi/v1/txt2img")[0]
        assert body["prompt"].endswith(
            "<lora:pixel-art-xl.safetensors:0.9:0.7>")


# ======================================================================
# image-to-video: the MODEL makes the motion (Wan 2.1 I2V)
# ======================================================================
def _vid_req(**kw):
    req = {"prompt": "a cat running", "negative": "deformed",
           "width": 64, "height": 64, "length": 5, "seed": 7,
           "steps": 4, "cfg": 6.0,
           "start_image": Image.new("RGB", (64, 64), (200, 60, 20))}
    req.update(kw)
    return req


def test_comfy_render_video_graph_and_frames():
    routes, state = _comfy_video_routes(n_frames=5)
    with _running(routes) as stub:
        be = ServerBackend(stub.url)
        frames = be.render_video(_vid_req())
        assert [f.size for f in frames] == [(64, 64)] * 5
        assert state["uploads"], "keyframe must be uploaded"
        g = state["graphs"][0]
        (unet_id, unet), = _graph_klass(g, "UnetLoaderGGUF")
        assert unet["inputs"]["unet_name"] == \
            "wan2.1-i2v-14b-480p-Q4_0.gguf"     # auto-prefers i2v
        (_, clip), = _graph_klass(g, "CLIPLoader")
        assert clip["inputs"]["type"] == "wan"
        (wan_id, wan), = _graph_klass(g, "WanImageToVideo")
        assert wan["inputs"]["length"] == 5
        assert wan["inputs"]["width"] == 64
        (init_id, init), = _graph_klass(g, "LoadImage")
        assert wan["inputs"]["start_image"] == [init_id, 0]
        (smp_id, smp), = _graph_klass(g, "KSampler")
        assert smp["inputs"]["denoise"] == 1.0    # keyframe lives in
        assert smp["inputs"]["seed"] == 7          # the Wan latent
        assert smp["inputs"]["positive"] == [wan_id, 0]
        assert smp["inputs"]["negative"] == [wan_id, 1]
        assert smp["inputs"]["latent_image"] == [wan_id, 2]
        assert _graph_klass(g, "SaveImage")


def test_render_video_requires_start_image():
    routes, _ = _comfy_video_routes()
    with _running(routes) as stub:
        be = ServerBackend(stub.url)
        req = _vid_req()
        del req["start_image"]
        try:
            be.render_video(req)
        except ValueError as e:
            assert "start_image" in str(e)
        else:
            raise AssertionError("missing keyframe must raise")


def test_render_video_prefers_quantized_text_encoder():
    """Memory-safe default: a fp8/q4 encoder must win over fp16 -
    a fp16 umt5 beside the 14B unet OOM-killed the box
    (2027-01-01)."""
    routes, state = _comfy_video_routes(
        clips=("umt5_xxl_fp16.safetensors",
               "umt5_xxl_fp8_e4m3fn_scaled.safetensors"))
    with _running(routes) as stub:
        be = ServerBackend(stub.url)
        be.render_video(_vid_req())
        g = state["graphs"][0]
        (_, clip), = _graph_klass(g, "CLIPLoader")
        assert clip["inputs"]["clip_name"] == \
            "umt5_xxl_fp8_e4m3fn_scaled.safetensors"


def test_render_video_a1111_rejected():
    routes, _ = _a1111_routes()
    with _running(routes) as stub:
        be = ServerBackend(stub.url)
        try:
            be.render_video(_vid_req())
        except RuntimeError as e:
            assert "ComfyUI" in str(e)
        else:
            raise AssertionError("a1111 has no I2V - must raise")


def test_render_video_unknown_unet_lists_available():
    routes, _ = _comfy_video_routes()
    with _running(routes) as stub:
        be = ServerBackend(stub.url)
        try:
            be.render_video(_vid_req(unet="nope.gguf"))
        except RuntimeError as e:
            assert "nope.gguf" in str(e)
            assert "wan2.1-i2v-14b-480p-Q4_0.gguf" in str(e)
        else:
            raise AssertionError("unknown unet must raise")


def test_render_video_lora_splices():
    routes, state = _comfy_video_routes()
    with _running(routes) as stub:
        be = ServerBackend(stub.url)
        be.render_video(_vid_req(lora="pixel-art-xl"))
        g = state["graphs"][0]
        (lor_id, lor), = _graph_klass(g, "LoraLoader")
        (smp_id, smp), = _graph_klass(g, "KSampler")
        assert smp["inputs"]["model"] == [lor_id, 0]


def test_a1111_txt2img_payload_and_seeds():
    routes, _ = _a1111_routes()
    with _running(routes) as stub:
        be = ServerBackend(stub.url)
        assert be.family == "a1111"
        frames = be.render(_req(frames=2, seed=5))
        assert [f.size for f in frames] == [(64, 64)] * 2
        payloads = stub.json_bodies("POST", "/sdapi/v1/txt2img")
        assert len(payloads) == 2
        for k, p in enumerate(payloads):
            assert p["prompt"] == "red potion, pixel art"   # + psd16 suffix
            assert p["negative_prompt"] == "blurry"
            assert p["width"] == 512 and p["height"] == 512
            assert p["steps"] == 9
            assert p["cfg_scale"] == 2.5
            assert p["seed"] == 5 + k                     # seed+i
            assert p["override_settings"] == {
                "sd_model_checkpoint": "base.safetensors"}
            assert "init_images" not in p
            assert "alwayson_scripts" not in p


def test_a1111_size_is_server_native_then_downscaled():
    routes, _ = _a1111_routes()
    with _running(routes) as stub:
        be = ServerBackend(stub.url)
        frames = be.render(_req(width=20, height=12, frames=1))
        assert frames[0].size == (20, 12)                 # request w x h
        p = stub.json_bodies("POST", "/sdapi/v1/txt2img")[0]
        assert (p["width"], p["height"]) == (512, 512)    # native square


# ======================================================================
# img2img mapping (anchor 'img2img' + 'driving' ignored)
# ======================================================================
def test_comfy_img2img_uses_frame0_init():
    routes, state = _comfy_routes()
    with _running(routes) as stub:
        be = ServerBackend(stub.url)
        frames = be.render(_req(frames=2, anchor="img2img"))
        assert [f.size for f in frames] == [(64, 64)] * 2
        graphs = [b["prompt"] for b in stub.json_bodies("POST", "/prompt")]
        # frame 0: txt2img
        assert _graph_klass(graphs[0], "EmptyLatentImage")
        # frame 1: img2img from the frame-0 image, denoise 0.45
        g = graphs[1]
        assert not _graph_klass(g, "EmptyLatentImage")
        (init_id, init), = _graph_klass(g, "LoadImage")
        assert init["inputs"]["image"] == "upload_1.png"
        (vae_id, vae), = _graph_klass(g, "VAEEncode")
        assert vae["inputs"]["pixels"] == [init_id, 0]
        (smp_id, smp), = _graph_klass(g, "KSampler")
        assert smp["inputs"]["denoise"] == 0.45
        # the uploaded init IS the frame-0 output image
        assert len(state["uploads"]) == 1                 # init only, no hint
        init_img = _png_pixels(state["uploads"][0])
        assert init_img.size == (512, 512)
        assert init_img.getpixel((0, 0)) == COLORS[0]
        # deterministic frame suffix on later frames
        pos = [n["inputs"]["text"] for _, n in
               _graph_klass(g, "CLIPTextEncode")]
        assert "red potion, pixel art, walking pose, frame 1 of 2" in pos


def test_a1111_img2img_uses_frame0_init():
    routes, _ = _a1111_routes()
    with _running(routes) as stub:
        be = ServerBackend(stub.url)
        frames = be.render(_req(frames=2, anchor="img2img"))
        assert [f.size for f in frames] == [(64, 64)] * 2
        assert len(stub.requests("POST", "/sdapi/v1/txt2img")) == 1
        img2, = stub.json_bodies("POST", "/sdapi/v1/img2img")
        assert img2["denoising_strength"] == 0.45
        assert _b64_rgb(img2["init_images"][0]) == COLORS[0]   # frame 0
        assert "alwayson_scripts" not in img2
        assert img2["prompt"] == (
            "red potion, pixel art, walking pose, frame 1 of 2")
        assert img2["seed"] == 6                           # seed+i


def test_driving_is_ignored_for_anchor_none():
    routes, state = _comfy_routes()
    with _running(routes) as stub:
        be = ServerBackend(stub.url)
        be.render(_req(frames=1, anchor="none",
                       driving=["/nonexistent/pose.png"]))
        bodies = [b["prompt"] for b in stub.json_bodies("POST", "/prompt")]
        assert len(bodies) == 1                  # one txt2img submission
        assert not _graph_klass(bodies[0], "LoadImage")
        assert state["uploads"] == []


# ======================================================================
# pose mapping (anchor 'pose')
# ======================================================================
def _driving_file(tmp_path, name="pose.png", rgb=DRIVING_RGB):
    p = tmp_path / name
    p.write_bytes(_png(64, 64, rgb))
    return str(p)


def test_pose_without_driving_raises():
    routes, _ = _comfy_routes()
    with _running(routes) as stub:
        be = ServerBackend(stub.url)
        with pytest.raises(ValueError, match="driving"):
            be.render(_req(frames=2, anchor="pose"))
        with pytest.raises(ValueError, match="driving"):
            be.render(_req(frames=2, anchor="pose", driving=[]))


def test_a1111_pose_controlnet_unit(tmp_path):
    d1 = _driving_file(tmp_path, "p1.png", (1, 2, 3))
    d2 = _driving_file(tmp_path, "p2.png", (4, 5, 6))
    routes, _ = _a1111_routes(
        cn_models=("control_v11p_sd15_openpose.pth", "other.pth"))
    with _running(routes) as stub:
        be = ServerBackend(stub.url)
        frames = be.render(_req(frames=3, anchor="pose",
                                driving=[d1, d2]))
        assert [f.size for f in frames] == [(64, 64)] * 3
        assert len(stub.requests("POST", "/sdapi/v1/txt2img")) == 1
        img2s = stub.json_bodies("POST", "/sdapi/v1/img2img")
        assert len(img2s) == 2
        for k, p in enumerate(img2s):
            assert p["denoising_strength"] == 0.55       # latent anchoring
            assert _b64_rgb(p["init_images"][0]) == COLORS[0]   # identity
            unit, = p["alwayson_scripts"]["controlnet"]["args"]
            assert unit["module"] == "openpose"          # raw image in
            assert unit["model"] == "control_v11p_sd15_openpose.pth"
            # frame i posed by driving[min(i, len-1)]: frames 1 and 2
            # both clamp to driving[1] (a 2-entry list with 3 frames)
            assert _b64_rgb(unit["input_image"]) == (4, 5, 6)


def test_a1111_pose_missing_controlnet_model_list(tmp_path):
    d1 = _driving_file(tmp_path)
    routes, _ = _a1111_routes()
    del routes[("GET", "/sdapi/v1/controlnet/model_list")]
    with _running(routes) as stub:
        be = ServerBackend(stub.url)
        with pytest.raises(RuntimeError,
                           match="controlnet/model_list"):
            be.render(_req(frames=2, anchor="pose", driving=[d1]))


def test_comfy_pose_preprocessor_wired(tmp_path):
    d1 = _driving_file(tmp_path)
    routes, state = _comfy_routes(preproc=True)
    with _running(routes) as stub:
        be = ServerBackend(stub.url)
        frames = be.render(_req(frames=2, anchor="pose", driving=[d1]))
        assert [f.size for f in frames] == [(64, 64)] * 2
        g = [b["prompt"] for b in stub.json_bodies("POST", "/prompt")][1]
        loads = {n["inputs"]["image"]: nid
                 for nid, n in _graph_klass(g, "LoadImage")}
        init_id, hint_id = loads["upload_1.png"], loads["upload_2.png"]
        (pose_id, pose), = _graph_klass(g, "DWPreprocessor")
        assert pose["inputs"]["image"] == [hint_id, 0]   # image -> preproc
        assert pose["inputs"]["resolution"] == 512        # spec default
        (apply_id, apply), = _graph_klass(g, "ControlNetApplyAdvanced")
        assert apply["inputs"]["image"] == [pose_id, 0]   # -> ControlNet
        (cn_id, _), = _graph_klass(g, "ControlNetLoader")
        assert apply["inputs"]["control_net"] == [cn_id, 0]
        (vae_id, vae), = _graph_klass(g, "VAEEncode")
        assert vae["inputs"]["pixels"] == [init_id, 0]    # init = frame 0
        (smp_id, smp), = _graph_klass(g, "KSampler")
        assert smp["inputs"]["denoise"] == 0.55
        assert smp["inputs"]["positive"] == [apply_id, 0]
        # uploads: init (frame 0) then hint (driving)
        assert len(state["uploads"]) == 2
        init_img = _png_pixels(state["uploads"][0])
        hint_img = _png_pixels(state["uploads"][1])
        assert init_img.getpixel((0, 0)) == COLORS[0]
        assert hint_img.getpixel((0, 0)) == DRIVING_RGB
        assert be.notes == []


def test_comfy_pose_raw_hint_fallback(tmp_path):
    """No openpose/dwpose preprocessor on the server -> the driving
    image goes in as an already-rendered pose map (bring your own
    skeleton map), with a note recorded on the backend."""
    d1 = _driving_file(tmp_path)
    routes, state = _comfy_routes(preproc=False)
    with _running(routes) as stub:
        be = ServerBackend(stub.url)
        frames = be.render(_req(frames=2, anchor="pose", driving=[d1]))
        assert [f.size for f in frames] == [(64, 64)] * 2
        g = [b["prompt"] for b in stub.json_bodies("POST", "/prompt")][1]
        assert not _graph_klass(g, "DWPreprocessor")
        loads = {n["inputs"]["image"]: nid
                 for nid, n in _graph_klass(g, "LoadImage")}
        hint_id = loads["upload_2.png"]
        (_, apply), = _graph_klass(g, "ControlNetApplyAdvanced")
        assert apply["inputs"]["image"] == [hint_id, 0]   # raw hint path
        assert any("pose map" in n for n in be.notes)
        assert _png_pixels(state["uploads"][1]).getpixel((0, 0)) == \
            DRIVING_RGB


# ======================================================================
# checkpoint auto-pick
# ======================================================================
def test_comfy_checkpoint_autopick():
    routes, _ = _comfy_routes(ckpt_names=("pixelBase.safetensors",
                                          "sdxlGiant.safetensors"))
    with _running(routes) as stub:
        be = ServerBackend(stub.url)
        be.render(_req(model="sdxl"))
        g = stub.json_bodies("POST", "/prompt")[0]["prompt"]
        assert _graph_klass(g, "CheckpointLoaderSimple")[0][1]["inputs"][
            "ckpt_name"] == "sdxlGiant.safetensors"       # 'xl' preferred
        be.render(_req(model="psd16"))
        g = stub.json_bodies("POST", "/prompt")[1]["prompt"]
        assert _graph_klass(g, "CheckpointLoaderSimple")[0][1]["inputs"][
            "ckpt_name"] == "pixelBase.safetensors"       # first entry


def test_comfy_checkpoint_explicit_wins():
    routes, _ = _comfy_routes()
    with _running(routes) as stub:
        be = ServerBackend(stub.url, checkpoint="myCustom.safetensors")
        be.render(_req(model="sdxl"))
        g = stub.json_bodies("POST", "/prompt")[0]["prompt"]
        assert _graph_klass(g, "CheckpointLoaderSimple")[0][1]["inputs"][
            "ckpt_name"] == "myCustom.safetensors"
        # explicit pick never consults the checkpoint list
        assert not stub.requests(
            "GET", "/object_info/CheckpointLoaderSimple")


def test_comfy_checkpoint_none_installed_errors():
    routes, _ = _comfy_routes(ckpt_names=())
    with _running(routes) as stub:
        be = ServerBackend(stub.url)
        with pytest.raises(RuntimeError, match="no checkpoints"):
            be.render(_req())


def test_a1111_checkpoint_autopick():
    routes, _ = _a1111_routes(ckpt_titles=("pixelBase.safetensors",
                                           "sdxlGiant.safetensors"))
    with _running(routes) as stub:
        be = ServerBackend(stub.url)
        be.render(_req(model="sdxl"))
        assert stub.json_bodies("POST", "/sdapi/v1/txt2img")[0][
            "override_settings"]["sd_model_checkpoint"] == \
            "sdxlGiant.safetensors"


# ======================================================================
# error contract
# ======================================================================
def test_unreachable_server_names_url():
    routes, _ = _comfy_routes()
    with _running(routes) as stub:
        url = stub.url
    # stub closed -> nothing listens there any more
    with pytest.raises(RuntimeError) as exc:
        ServerBackend(url)
    assert url in str(exc.value)


def test_shape_mismatch_names_endpoint_comfy():
    routes, _ = _comfy_routes()
    routes[("POST", "/prompt")] = lambda s, b: (
        200, "application/json", json.dumps({"oops": 1}).encode())
    with _running(routes) as stub:
        be = ServerBackend(stub.url)
        with pytest.raises(RuntimeError) as exc:
            be.render(_req())
        assert "/prompt" in str(exc.value)
        assert stub.url in str(exc.value)


def test_shape_mismatch_names_endpoint_a1111():
    routes, _ = _a1111_routes()
    routes[("POST", "/sdapi/v1/txt2img")] = lambda s, b: (
        200, "application/json", json.dumps({"images": "oops"}).encode())
    with _running(routes) as stub:
        be = ServerBackend(stub.url)
        with pytest.raises(RuntimeError) as exc:
            be.render(_req())
        assert "/sdapi/v1/txt2img" in str(exc.value)
        assert stub.url in str(exc.value)


# ======================================================================
# pick_backend integration
# ======================================================================
def test_pick_backend_auto_prefers_server(monkeypatch):
    routes, _ = _comfy_routes()
    with _running(routes) as stub:
        monkeypatch.setenv("PY16_SD_SERVER", stub.url)
        be = artgen.pick_backend("auto")
        assert isinstance(be, ServerBackend)
        assert be.family == "comfy"
        forced = artgen.pick_backend("server", server_url=stub.url)
        assert isinstance(forced, ServerBackend)


def test_pick_backend_server_without_url_errors(monkeypatch):
    monkeypatch.delenv("PY16_SD_SERVER", raising=False)
    with pytest.raises(RuntimeError, match="PY16_SD_SERVER"):
        artgen.pick_backend("server")


# ======================================================================
# `py16 art sd --check` doctor
# ======================================================================
def test_cli_check_reports_all_three_paths(monkeypatch, capsys):
    from py16.__main__ import _cmd_art_sd
    routes, _ = _comfy_routes()
    with _running(routes) as stub:
        monkeypatch.setenv("PY16_SD_SERVER", stub.url)
        monkeypatch.setenv("PY16_SD_VENV", "/nonexistent-venv")
        monkeypatch.setenv("PY16_SD_DRIVER", "/nonexistent-driver.py")
        rc = _cmd_art_sd(["--check"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "server" in out and "comfy" in out and stub.url in out
    assert "local driver" in out
    assert "PY16_SD_VENV" in out and "PY16_SD_DRIVER" in out
    assert "fake" in out


def test_cli_check_with_nothing_configured(monkeypatch, capsys):
    from py16.__main__ import _cmd_art_sd
    monkeypatch.delenv("PY16_SD_SERVER", raising=False)
    monkeypatch.setenv("PY16_SD_VENV", "/nonexistent-venv")
    monkeypatch.setenv("PY16_SD_DRIVER", "/nonexistent-driver.py")
    rc = _cmd_art_sd(["--check"])
    assert rc == 0
    out = capsys.readouterr().out
    # both setup options presented as equal one-liners
    assert "PY16_SD_SERVER" in out and "--server" in out
    assert "PY16_SD_VENV" in out and "PY16_SD_DRIVER" in out
    assert "docs/art_sd_models.md" in out
    assert "fake" in out


# ======================================================================
# live smoke (real ComfyUI at 127.0.0.1:8188)
# ======================================================================
@live_comfy
def test_live_comfy_smoke():
    assert detect_server(LIVE_URL) == "comfy"
    be = ServerBackend(LIVE_URL)
    req = _req(model="psd16", prompt="a red potion, pixel art",
               width=64, height=64, frames=1, seed=7,
               steps=4, cfg=1.5, anchor="none")
    frames = be.render(req)
    assert len(frames) == 1
    assert frames[0].size == (64, 64)      # 512 server-native downscaled
    assert frames[0].mode == "RGB"
