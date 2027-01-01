"""A2 art pipeline (py16.artgen + `py16 art sd`) - regression tests.

FakeBackend determinism, post-process stages (bg-removal, grid-snap,
quantize) and their fixed order, the output writers (.sheet.png
geometry, .p16img / .p16canvas specs, .p16 cart round-trip), the
SubprocessBackend driver contract (with a fake driver script), and
in-process CLI smokes with --backend fake.
"""
import json
import sys
from pathlib import Path

import pytest
from PIL import Image

from py16 import artgen, cart, state
from py16.core import PALETTE


# ----------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------
def _req(**kw):
    req = {"model": "fake", "prompt": "red potion", "negative": "",
           "width": 16, "height": 16, "frames": 1, "seed": 0,
           "steps": 32, "cfg": 1.5, "anchor": "none"}
    req.update(kw)
    return req


class _StubBackend:
    """Hands back prepared frames (pipeline-order tests)."""

    def __init__(self, frames):
        self._frames = frames

    def render(self, request):
        return list(self._frames)


def _rgba(w, h, color):
    return Image.new("RGBA", (w, h), color)


# ----------------------------------------------------------------------
# FakeBackend: deterministic procedural frames
# ----------------------------------------------------------------------
def test_fake_backend_deterministic_byte_identical():
    req = _req(prompt="red potion", seed=7, width=16, height=16, frames=2)
    f1 = artgen.FakeBackend().render(req)
    f2 = artgen.FakeBackend().render(req)
    assert len(f1) == 2 and len(f2) == 2
    for a, b in zip(f1, f2):
        assert a.mode == "RGB" and a.size == (16, 16)
        assert a.tobytes() == b.tobytes()


def test_fake_backend_seed_changes_output():
    base = dict(prompt="red potion", width=16, height=16, frames=1)
    f0 = artgen.FakeBackend().render(_req(seed=0, **base))
    f1 = artgen.FakeBackend().render(_req(seed=1, **base))
    assert f0[0].tobytes() != f1[0].tobytes()


def test_fake_backend_respects_size_and_frames():
    frames = artgen.FakeBackend().render(_req(width=32, height=32, frames=3))
    assert len(frames) == 3
    assert all(f.size == (32, 32) and f.mode == "RGB" for f in frames)


# ----------------------------------------------------------------------
# grid_snap: exact native-grid recovery from a synthetic 4x upscale
# ----------------------------------------------------------------------
def test_fake_backend_ignores_driving_and_pose_anchor():
    """Pinned 'ignored' rule: FakeBackend output is byte-identical
    with and without 'driving' / anchor 'pose'."""
    base = _req(prompt="red potion", seed=7, width=16, height=16, frames=2)
    posed = dict(base, anchor="pose", driving=["a.png", "b.png"])
    plain = artgen.FakeBackend().render(base)
    driven = artgen.FakeBackend().render(posed)
    assert len(plain) == len(driven) == 2
    for a, b in zip(plain, driven):
        assert a.tobytes() == b.tobytes()


def test_grid_snap_recovers_4x_upscale_pixel_exact():
    colors = [(0, 0, 0), (255, 0, 0), (0, 255, 0), (0, 0, 255)]
    native = Image.new("RGB", (8, 8))
    for y in range(8):
        for x in range(8):
            native.putpixel((x, y), colors[(x + 3 * y) % 4])
    up = Image.new("RGB", (32, 32))
    npx, upx = native.load(), up.load()
    for y in range(32):
        for x in range(32):
            upx[x, y] = npx[x // 4, y // 4]
    out = artgen.grid_snap(up)
    assert out.size == (8, 8)
    assert out.tobytes() == native.tobytes()          # pixel-exact


def test_grid_snap_s1_unchanged():
    img = _rgba(7, 5, (10, 20, 30, 255))              # coprime dims
    out = artgen.grid_snap(img)
    assert out.size == (7, 5) and out.tobytes() == img.tobytes()


# ----------------------------------------------------------------------
# remove_background: flat corner flood, binary alpha, sprite intact
# ----------------------------------------------------------------------
def test_remove_background_flat_corner_binary_alpha():
    img = Image.new("RGB", (16, 16), (0, 0, 0))
    px = img.load()
    for y in range(4, 12):
        for x in range(4, 12):
            px[x, y] = (255, 0, 77)
    px[7, 7] = (0, 0, 0)                # enclosed bg pixel (sprite hole)
    out = artgen.remove_background(img)
    assert out.mode == "RGBA"
    o = out.load()
    assert o[0, 0] == (0, 0, 0, 0)                     # corner flooded
    assert o[15, 15] == (0, 0, 0, 0)                   # border flooded
    assert o[4, 4] == (255, 0, 77, 255)                # sprite intact
    assert o[11, 11] == (255, 0, 77, 255)
    assert o[7, 7] == (0, 0, 0, 255)                   # not border-connected
    assert out.getchannel("A").getextrema() == (0, 255)  # binary alpha


def test_remove_background_keep_bg_is_passthrough():
    img = Image.new("RGB", (8, 8), (0, 0, 0))
    out = artgen.remove_background(img, keep_bg=True)
    assert out.mode == "RGB" and out.tobytes() == img.tobytes()


# ----------------------------------------------------------------------
# quantize: in-palette unchanged, ties -> lowest index, alpha kept
# ----------------------------------------------------------------------
def test_quantize_in_palette_colors_unchanged():
    pal = [(10, 0, 0), (0, 10, 0), (0, 0, 10)]
    img = _rgba(3, 1, (0, 0, 0, 255))
    px = img.load()
    px[0, 0] = (10, 0, 0, 255)
    px[1, 0] = (0, 10, 0, 255)
    px[2, 0] = (0, 0, 10, 255)
    out = artgen.quantize(img, palette=pal)
    assert [out.getpixel((x, 0)) for x in range(3)] == [
        (10, 0, 0, 255), (0, 10, 0, 255), (0, 0, 10, 255)]


def test_quantize_tie_breaks_to_lowest_index():
    pal = [(10, 0, 0), (0, 10, 0), (0, 0, 10)]
    img = _rgba(2, 1, (0, 0, 0, 255))
    px = img.load()
    px[0, 0] = (5, 5, 0, 255)            # equidistant from idx 0 and 1
    px[1, 0] = (0, 5, 5, 255)            # equidistant from idx 1 and 2
    out = artgen.quantize(img, palette=pal)
    assert out.getpixel((0, 0)) == (10, 0, 0, 255)     # idx 0 wins
    assert out.getpixel((1, 0)) == (0, 10, 0, 255)     # idx 1 wins


def test_quantize_default_palette_and_alpha_mask():
    img = _rgba(2, 1, (0, 0, 0, 255))
    px = img.load()
    px[0, 0] = (0, 135, 81, 255)         # PALETTE[3], in-palette
    px[1, 0] = (200, 50, 50, 0)          # transparent: index 0 output
    out = artgen.quantize(img)           # effective py16 palette
    assert out.getpixel((0, 0)) == (0, 135, 81, 255)
    assert out.getpixel((1, 0)) == (PALETTE[0][0], PALETTE[0][1],
                                   PALETTE[0][2], 0)


# ----------------------------------------------------------------------
# pipeline order: bg-removal -> grid-snap -> quantize (never reversed)
# ----------------------------------------------------------------------
def _order_image():
    """8x8 image = 2x upscale of a 4x4 native grid. Native (1,0) is a
    noise block of four distinct colors within grid-snap tolerance but
    on BOTH sides of a palette Voronoi boundary (c1 -> idx 7,
    c2/c3/c4 -> idx 29); everything else is flat (0,0,0) background."""
    c1 = (241, 238, 213)     # quantizes to PALETTE[7]  (255, 241, 232)
    c2 = (234, 238, 213)     # quantizes to PALETTE[29] (221, 221, 221)
    c3 = (235, 235, 211)     # quantizes to PALETTE[29]
    c4 = (229, 235, 211)     # quantizes to PALETTE[29]
    img = Image.new("RGB", (8, 8), (0, 0, 0))
    px = img.load()
    px[2, 0] = c1
    px[3, 0] = c2
    px[2, 1] = c3
    px[3, 1] = c4
    return img


def test_pipeline_order_bg_grid_quantize():
    img = _order_image()
    good = artgen.generate(_req(), backend=_StubBackend([img]))
    assert len(good) == 1
    good = good[0]
    # good path: bg flood -> grid snap (2x) -> quantize -> 4x4 native
    assert good.size == (4, 4)
    assert good.getpixel((1, 0)) == (255, 241, 232, 255)   # PALETTE[7]
    for y in range(4):
        for x in range(4):
            if (x, y) != (1, 0):
                assert good.getpixel((x, y))[3] == 0
    # generate() == the fixed order applied by hand
    manual_good = artgen.quantize(artgen.grid_snap(
        artgen.remove_background(img)))
    assert good.tobytes() == manual_good.tobytes()
    # reversed order (quantize first) differs: quantized noise colors
    # are > 8 apart, grid detection collapses, no native recovery
    reversed_frames = artgen.remove_background(
        artgen.grid_snap(artgen.quantize(img)))
    assert reversed_frames.size == (8, 8)
    assert reversed_frames.tobytes() != good.tobytes()
    # and the reversed path really keeps the wrong (block-voted) color
    assert reversed_frames.getpixel((2, 0)) == (255, 241, 232, 255)
    assert reversed_frames.getpixel((3, 0)) == (221, 221, 221, 255)


# ----------------------------------------------------------------------
# write_sheet_png: slot-id layout + pixels
# ----------------------------------------------------------------------
def test_sheet_layout_slots_size16(tmp_path):
    c0, c1, c2 = (255, 0, 77), (0, 228, 54), (41, 173, 255)
    f0 = _rgba(16, 16, (c0[0], c0[1], c0[2], 255))
    f0.putpixel((0, 0), (0, 0, 0, 0))            # transparent corner
    frames = [f0,
              _rgba(16, 16, (c1[0], c1[1], c1[2], 255)),
              _rgba(16, 16, (c2[0], c2[1], c2[2], 255))]
    path = str(tmp_path / "sheet.png")
    slots = artgen.write_sheet_png(frames, path)
    assert slots == [0, 2, 4]                 # row-major, 2 slots wide
    sheet = Image.open(path)
    assert sheet.size == (256, 256) and sheet.mode == "RGB"
    assert sheet.getpixel((0, 0)) == PALETTE[0]     # transparent -> PAL[0]
    assert sheet.getpixel((8, 8)) == c0
    assert sheet.getpixel((15, 15)) == c0
    assert sheet.getpixel((16, 0)) == c1            # frame 1, slot 2
    assert sheet.getpixel((31, 15)) == c1
    assert sheet.getpixel((32, 0)) == c2            # frame 2, slot 4
    assert sheet.getpixel((255, 255)) == PALETTE[0]

def test_sheet_layout_slots_size32_and_wrap(tmp_path):
    frames = [_rgba(32, 32, (255, 0, 77, 255)) for _ in range(9)]
    path = str(tmp_path / "s32.png")
    slots = artgen.write_sheet_png(frames, path, size=32)
    assert slots == [0, 4, 8, 12, 16, 20, 24, 28, 128]   # 8 per row
    sheet = Image.open(path)
    assert sheet.getpixel((32, 0)) == (255, 0, 77)        # frame 1 at x=32
    assert sheet.getpixel((0, 32)) == (255, 0, 77)        # frame 8 at y=32


def test_sheet_sprite_start_offset(tmp_path):
    frames = [_rgba(16, 16, (255, 0, 77, 255))]
    path = str(tmp_path / "off.png")
    slots = artgen.write_sheet_png(frames, path, sprite_start=5)
    assert slots == [5]                            # col 5 -> x = 40
    assert Image.open(path).getpixel((40, 0)) == (255, 0, 77)


def test_sheet_rejects_bad_size(tmp_path):
    with pytest.raises(ValueError):
        artgen.write_sheet_png([_rgba(16, 16, (0, 0, 0, 255))],
                               str(tmp_path / "x.png"), size=7)


# ----------------------------------------------------------------------
# write_p16img: 32x32 hex icon per ai_cheatsheet(.p16img).md
# ----------------------------------------------------------------------
def test_p16img_shape_and_header(tmp_path):
    img = _rgba(32, 32, (255, 0, 77, 255))         # PALETTE[8] -> '8'
    for y in range(4):
        for x in range(4):
            img.putpixel((x, y), (0, 0, 0, 0))     # transparent -> '7'
    img.putpixel((5, 5), (41, 173, 255, 255))      # PALETTE[12] -> 'C'
    path = tmp_path / "icon.p16img"
    artgen.write_p16img(img, str(path))
    lines = path.read_text().splitlines()
    assert lines[0] == "# P16IMG 32x32"            # exact header
    assert len(lines) == 33                        # 32 matrix rows
    for row in lines[1:]:
        assert len(row) == 32                      # 32 hex chars
        assert set(row) <= set("0123456789ABCDEF")  # 1 digit/pixel 0..15
    assert lines[1][0] == "7"                      # transparency rule
    assert lines[1][4] == "8"
    assert lines[6][5] == "C"


def test_p16img_downscales_to_32(tmp_path):
    img = Image.new("RGB", (64, 64), (255, 0, 77))
    px = img.load()
    for y in range(64):
        for x in range(32, 64):
            px[x, y] = (41, 173, 255)
    path = tmp_path / "wide.p16img"
    artgen.write_p16img(img, str(path))
    rows = path.read_text().splitlines()[1:]
    assert len(rows) == 32
    for row in rows:
        assert row[:16] == "8" * 16
        assert row[16:] == "C" * 16


# ----------------------------------------------------------------------
# write_p16canvas: 256x224 v2 canvas per p16canvas_cheatsheet.md
# ----------------------------------------------------------------------
def test_p16canvas_header_and_rows(tmp_path):
    img = Image.new("RGB", (256, 224), (41, 173, 255))   # PALETTE[12]
    path = tmp_path / "canvas.p16canvas"
    artgen.write_p16canvas(img, str(path))
    lines = path.read_text().splitlines()
    assert lines[0] == "# P16CANVAS 256x224 v2"
    assert len(lines) == 225                     # 224 data rows
    for row in lines[1:]:
        assert len(row) == 512                   # 256 px * 2 hex digits
        assert set(row) <= set("0123456789ABCDEF")
        assert row == "0C" * 256


def test_p16canvas_pad_and_crop(tmp_path):
    # small transparent image: padded with index 0, opaque at center
    img = _rgba(2, 2, (0, 0, 0, 0))
    img.putpixel((0, 0), (255, 0, 77, 255))      # PALETTE[8] -> 08
    path = tmp_path / "pad.p16canvas"
    artgen.write_p16canvas(img, str(path))
    rows = path.read_text().splitlines()[1:]
    assert rows[0][:2] == "00"                   # pad = transparent
    assert rows[111][254:256] == "08"            # pasted at (127, 111)
    # oversize image: center-cropped, no rescale
    wide = Image.new("RGB", (512, 224), (255, 0, 77))
    px = wide.load()
    for y in range(224):
        for x in range(256, 512):
            px[x, y] = (0, 228, 54)              # PALETTE[11] -> 0B
    path2 = tmp_path / "crop.p16canvas"
    artgen.write_p16canvas(wide, str(path2))
    rows2 = path2.read_text().splitlines()[1:]
    for row in rows2:
        assert row == "08" * 128 + "0B" * 128    # middle 256 columns kept


# ----------------------------------------------------------------------
# write_cart: data-first .p16 round-trips through cart.load_cart
# ----------------------------------------------------------------------
def test_write_cart_roundtrip_pixels_and_anims(engine, tmp_path):
    f0 = _rgba(16, 16, (255, 0, 77, 255))
    f1 = _rgba(16, 16, (41, 173, 255, 255))
    f1.putpixel((0, 0), (0, 0, 0, 0))            # transparent corner
    out = tmp_path / "game.p16"
    slots = artgen.write_cart([f0, f1], str(out), anim_name="walk",
                              fps=8, size=16,
                              code="def draw():\n    pass\n")
    assert slots == [0, 2]                       # 16px frames = 2 slots
    sidecar = tmp_path / "game.sheet.png"
    assert sidecar.exists()                      # sheet.png sidecar

    engine.reset()
    assert cart.load_cart(str(out)) is True
    assert state.anims == {"walk": {"frames": [0, 2], "frame_ms": 125,
                                   "loop": "loop"}}
    sheet = state.sprite_sheet
    assert sheet.get_at((0, 0))[:3] == (255, 0, 77)      # frame 0
    assert sheet.get_at((15, 15))[:3] == (255, 0, 77)
    assert sheet.get_at((16, 0))[:3] == PALETTE[0]       # f1 transparent
    assert sheet.get_at((24, 8))[:3] == (41, 173, 255)   # frame 1, slot 2
    assert sheet.get_at((255, 255))[:3] == PALETTE[0]
    assert state.cart_code == "def draw():\n    pass\n"


def test_write_cart_without_anim(engine, tmp_path):
    artgen.write_cart([_rgba(16, 16, (255, 0, 77, 255))],
                      str(tmp_path / "plain.p16"))
    engine.reset()
    assert cart.load_cart(str(tmp_path / "plain.p16")) is True
    assert state.anims == {}


# ----------------------------------------------------------------------
# generate(): keep_bg=True leaves opaque RGB
# ----------------------------------------------------------------------
def test_keep_bg_leaves_opaque_rgb():
    img = Image.new("RGB", (16, 16), (0, 0, 0))
    px = img.load()
    for y in range(1, 7):                       # odd origin -> no grid
        for x in range(1, 7):
            px[x, y] = (255, 0, 77)
    keep = artgen.generate(_req(), backend=_StubBackend([img]),
                           keep_bg=True)[0]
    assert keep.getchannel("A").getextrema() == (255, 255)  # all opaque
    assert keep.getpixel((0, 0)) == (0, 0, 0, 255)      # bg kept
    assert keep.getpixel((3, 3)) == (255, 0, 77, 255)   # sprite kept
    rm = artgen.generate(_req(), backend=_StubBackend([img]),
                         keep_bg=False)[0]
    assert rm.getpixel((0, 0))[3] == 0                  # bg removed
    assert rm.getpixel((3, 3)) == (255, 0, 77, 255)     # same sprite


# ----------------------------------------------------------------------
# SubprocessBackend: fixed driver contract (fake driver script)
# ----------------------------------------------------------------------
_VENV_ROOT = str(Path(sys.executable).parent.parent)

_DRIVER_OK = """\
import argparse, json, os
from PIL import Image
p = argparse.ArgumentParser()
p.add_argument("--request")
p.add_argument("--outdir")
a = p.parse_args()
req = json.load(open(a.request))
with open(os.path.join(a.outdir, "request_seen.json"), "w") as f:
    json.dump(req, f)
paths = []
for i in range(req["frames"]):
    img = Image.new("RGB", (req["width"], req["height"]), (10 + i, 20, 30))
    path = os.path.abspath(os.path.join(a.outdir, "frame_%03d.png" % i))
    img.save(path)
    paths.append(path)
print(json.dumps({"ok": True, "frames": paths}))
"""

_DRIVER_FAIL = """\
import sys
sys.stderr.write("boom-detail\\n")
sys.exit(3)
"""

_DRIVER_NOJSON = """\
print("this is not json")
"""


def _write_driver(tmp_path, code):
    p = tmp_path / "driver.py"
    p.write_text(code)
    return str(p)


def test_subprocess_backend_driver_contract(tmp_path):
    driver = _write_driver(tmp_path, _DRIVER_OK)
    backend = artgen.SubprocessBackend(sd_venv=_VENV_ROOT, driver=driver)
    req = _req(frames=2, width=8, height=8)
    frames = backend.render(req)
    assert len(frames) == 2
    assert frames[0].size == (8, 8) and frames[0].mode == "RGB"
    assert frames[0].getpixel((0, 0)) == (10, 20, 30)
    assert frames[1].getpixel((0, 0)) == (11, 20, 30)


def test_subprocess_backend_request_json_exact(tmp_path):
    """The driver receives the fixed request contract keys verbatim."""
    driver = _write_driver(tmp_path, _DRIVER_OK)
    # capture what the driver saw by writing into a known outdir
    seen_holder = tmp_path / "seen.json"
    code = _DRIVER_OK.replace(
        'json.dump(req, f)',
        'json.dump(req, open(%r, "w"))' % str(seen_holder))
    driver = _write_driver(tmp_path, code)
    backend = artgen.SubprocessBackend(sd_venv=_VENV_ROOT, driver=driver)
    req = _req(model="psd16", prompt="a", negative="b", width=8, height=8,
               frames=1, seed=5, steps=9, cfg=2.5, anchor="img2img")
    backend.render(req)
    seen = json.loads(seen_holder.read_text())
    assert seen == req
    assert set(seen) == {"model", "prompt", "negative", "width", "height",
                         "frames", "seed", "steps", "cfg", "anchor"}


def test_subprocess_backend_request_json_driving_resolved_when_given(
        tmp_path, monkeypatch):
    """'driving' lands in the request JSON exactly when non-empty,
    as absolute strings (relative paths resolved against the cwd at
    call time); the caller's request is left untouched."""
    seen_holder = tmp_path / "seen.json"
    code = _DRIVER_OK.replace(
        'json.dump(req, f)',
        'json.dump(req, open(%r, "w"))' % str(seen_holder))
    driver = _write_driver(tmp_path, code)
    backend = artgen.SubprocessBackend(sd_venv=_VENV_ROOT, driver=driver)
    abs_pose = str(tmp_path / "pose_abs.png")
    monkeypatch.chdir(tmp_path)
    req = _req(model="psd16", anchor="pose",
               driving=["pose_rel.png", abs_pose])
    backend.render(req)
    seen = json.loads(seen_holder.read_text())
    assert seen["driving"] == [str(tmp_path / "pose_rel.png"), abs_pose]
    assert set(seen) == {"model", "prompt", "negative", "width", "height",
                         "frames", "seed", "steps", "cfg", "anchor",
                         "driving"}
    assert req["driving"] == ["pose_rel.png", abs_pose]  # not mutated


def test_subprocess_backend_request_json_omits_driving_when_empty(tmp_path):
    """Empty 'driving' is omitted: the request keeps the pinned 10-key
    shape (same as absent)."""
    seen_holder = tmp_path / "seen.json"
    code = _DRIVER_OK.replace(
        'json.dump(req, f)',
        'json.dump(req, open(%r, "w"))' % str(seen_holder))
    driver = _write_driver(tmp_path, code)
    backend = artgen.SubprocessBackend(sd_venv=_VENV_ROOT, driver=driver)
    req = _req(anchor="pose", driving=[])
    backend.render(req)
    seen = json.loads(seen_holder.read_text())
    assert "driving" not in seen
    assert seen == {k: v for k, v in req.items() if k != "driving"}


def test_subprocess_backend_nonzero_exit_carries_stderr_tail(tmp_path):
    driver = _write_driver(tmp_path, _DRIVER_FAIL)
    backend = artgen.SubprocessBackend(sd_venv=_VENV_ROOT, driver=driver)
    with pytest.raises(RuntimeError, match="boom-detail"):
        backend.render(_req())


def test_subprocess_backend_bad_json_raises(tmp_path):
    driver = _write_driver(tmp_path, _DRIVER_NOJSON)
    backend = artgen.SubprocessBackend(sd_venv=_VENV_ROOT, driver=driver)
    with pytest.raises(RuntimeError):
        backend.render(_req())


def test_subprocess_backend_available(tmp_path):
    ok = artgen.SubprocessBackend(
        sd_venv=_VENV_ROOT,
        driver=_write_driver(tmp_path, _DRIVER_OK))
    assert ok.available() is True
    missing = artgen.SubprocessBackend(
        sd_venv=str(tmp_path / "nope"),
        driver=str(tmp_path / "missing.py"))
    assert missing.available() is False


# ----------------------------------------------------------------------
# STYLES
# ----------------------------------------------------------------------
def test_styles_table():
    assert artgen.STYLES["sprite"] == {"model": "psd16", "size": 16}
    assert artgen.STYLES["hero"] == {"model": "sdxl", "size": 64}
    assert artgen.STYLES["icon"]["model"] == "psd16"
    assert artgen.STYLES["icon"]["size"] == 16
    assert artgen.STYLES["icon"]["out_format"] == "p16img"


# ----------------------------------------------------------------------
# CLI handler smoke (in-process, --backend fake)
# ----------------------------------------------------------------------
def test_cli_art_sd_fake_smoke(capsys, tmp_path):
    from py16.__main__ import _cmd_art_sd
    out = tmp_path / "t.png"
    rc = _cmd_art_sd(["--prompt", "red potion", "--backend", "fake",
                      "--out", str(out)])
    assert rc == 0
    lines = capsys.readouterr().out.strip().splitlines()
    assert len(lines) == 1                       # one JSON summary line
    summary = json.loads(lines[0])
    assert summary["ok"] is True
    assert summary["frames"] == 1
    assert summary["anim"] is None
    assert Path(summary["paths"]["out"]) == out.resolve()
    img = Image.open(out)
    assert img.size == (256, 256) and img.mode == "RGB"


def test_cli_art_sd_icon_style_defaults_to_p16img(capsys, tmp_path):
    from py16.__main__ import _cmd_art_sd
    out = tmp_path / "i.p16img"
    rc = _cmd_art_sd(["--prompt", "red potion", "--style", "icon",
                      "--backend", "fake", "--out", str(out)])
    assert rc == 0
    summary = json.loads(capsys.readouterr().out.strip())
    assert Path(summary["paths"]["out"]) == out.resolve()
    assert out.read_text().splitlines()[0] == "# P16IMG 32x32"


def test_cli_art_sd_cart_smoke(engine, capsys, tmp_path):
    from py16.__main__ import _cmd_art_sd
    out = tmp_path / "game.p16"
    rc = _cmd_art_sd(["--prompt", "walk cycle", "--backend", "fake",
                      "--frames", "2", "--out-format", "cart",
                      "--cart-out", str(out)])
    assert rc == 0
    summary = json.loads(capsys.readouterr().out.strip())
    assert summary["ok"] is True and summary["frames"] == 2
    assert summary["anim"] == "walk"             # default anim, frames>1
    assert Path(summary["paths"]["cart"]) == out.resolve()
    assert Path(summary["paths"]["sheet"]) == \
        (tmp_path / "game.sheet.png").resolve()
    assert out.exists() and (tmp_path / "game.sheet.png").exists()
    engine.reset()
    assert cart.load_cart(str(out)) is True
    assert state.anims == {"walk": {"frames": [0, 2], "frame_ms": 125,
                                   "loop": "loop"}}


def test_cli_art_sd_auto_backend_fails_without_env(monkeypatch, capsys,
                                                   tmp_path):
    from py16.__main__ import _cmd_art_sd
    monkeypatch.delenv("PY16_SD_SERVER", raising=False)
    monkeypatch.setenv("PY16_SD_VENV", str(tmp_path / "no-venv"))
    monkeypatch.setenv("PY16_SD_DRIVER", str(tmp_path / "no-driver.py"))
    out = tmp_path / "o.png"
    rc = _cmd_art_sd(["--prompt", "red potion", "--out", str(out)])
    assert rc == 1                               # no silent fallback
    err = capsys.readouterr().err
    assert "PY16_SD_VENV" in err and "PY16_SD_DRIVER" in err
    assert "PY16_SD_SERVER" in err               # both options, equal
    assert not out.exists()


# ------------------------------------------- phase3 review fixes (F1-F5)

def test_fake_frames_keep_requested_size(engine):
    """Review F1: later random regions could overwrite the odd-origin
    guard and let grid_snap collapse 16x16 fakes to 8x8 (counterexample
    seed 254). The post-region guard pixel must keep every fake frame
    at the requested size."""
    for seed in [254] + list(range(0, 300)):
        req = {"model": "fake", "prompt": "p", "negative": "",
               "width": 16, "height": 16, "frames": 1, "seed": seed,
               "steps": 32, "cfg": 1.5, "anchor": "none"}
        out = artgen.generate(req, backend=artgen.FakeBackend())
        assert out[0].size == (16, 16), f"seed {seed} collapsed to {out[0].size}"


def test_fake_backend_seed_scheme_matches_driver(engine):
    """Review F3: frame i derives from seed+i for BOTH backends
    (the driver scheme is frame i = seed+i; the fake hash must use
    seed+i too, not (seed, i))."""
    base = {"model": "fake", "prompt": "p", "negative": "",
            "width": 16, "height": 16, "steps": 32, "cfg": 1.5,
            "anchor": "none"}
    be = artgen.FakeBackend()
    batch = be.render(dict(base, seed=0, frames=2))
    single = be.render(dict(base, seed=1, frames=1))
    assert batch[1].tobytes() == single[0].tobytes()
    assert batch[0].tobytes() == be.render(dict(base, seed=0, frames=1))[0].tobytes()


def test_write_p16img_opaque_white_is_not_transparent(engine, tmp_path):
    """Review F4: index 7 is the transparency sentinel, so opaque
    near-white must quantize to a non-7 entry (was: an opaque
    (245,245,245) frame wrote an all-'7' matrix = blank icon)."""
    img = Image.new("RGBA", (32, 32), (245, 245, 245, 255))
    out = tmp_path / "w.p16img"
    artgen.write_p16img(img, out)
    rows = out.read_text().splitlines()[1:]
    assert len(rows) == 32
    cells = set("".join(rows))
    assert cells and cells != {"7"}, "opaque near-white became fully transparent"
    assert "7" not in cells, "opaque pixels must never land on the sentinel"
    # alpha-0 keeps writing the sentinel
    half = Image.new("RGBA", (32, 32), (0, 0, 0, 0))
    half.putpixel((0, 0), (30, 30, 30, 255))
    artgen.write_p16img(half, out)
    rows = out.read_text().splitlines()[1:]
    assert rows[0][0] != "7"
    assert set("".join(rows[1:])) == {"7"}


def test_write_cart_resets_stale_meta(engine, tmp_path):
    """Review F5: meta/code_file of a previously loaded cart must not
    leak into a freshly generated data-first cart."""
    from py16 import cart, state
    state.cart_meta = {"stale": True}
    state.cart_code_file = "/tmp/stale.p16"
    out = tmp_path / "fresh.p16"
    frames = artgen.FakeBackend().render(_req(frames=2))
    artgen.write_cart(frames, str(out), anim_name="walk", fps=8)
    assert state.cart_meta == {}
    assert state.cart_code_file is None
    cart.load_cart(str(out))
    assert state.cart_meta in ({}, None) or state.cart_meta == {}
    assert not state.cart_meta.get("stale"), "stale meta leaked into the cart"


def test_subprocess_backend_timeout(engine, tmp_path, monkeypatch):
    """Review NICE 8: a wedged driver must not hang the MCP loop."""
    import subprocess as sp
    script = tmp_path / "sleepy_driver.py"
    script.write_text("import time, sys\ntime.sleep(10)\n")
    venv = tmp_path / "venv"
    (venv / "bin").mkdir(parents=True)
    sp.run(["ln", "-sf", sys.executable, str(venv / "bin" / "python")])
    monkeypatch.setattr(artgen, "DRIVER_TIMEOUT_S", 0.5)
    be = artgen.SubprocessBackend(sd_venv=str(venv), driver=str(script))
    req = {"model": "psd16", "prompt": "p", "negative": "",
           "width": 16, "height": 16, "frames": 1, "seed": 0,
           "steps": 8, "cfg": 1.5, "anchor": "none"}
    with pytest.raises(RuntimeError, match="timed out"):
        be.render(req)


def test_cli_art_sd_rejects_bad_seed_and_frames(capsys, tmp_path):
    """Review F2/NICE 9: --seed must be >= 0, --frames 1..32,
    and --model fake refuses --backend subprocess clearly."""
    from py16.__main__ import _cmd_art_sd
    assert _cmd_art_sd(["--prompt", "p", "--seed", "-1",
                        "--out", str(tmp_path / "o.png")]) == 2
    assert "--seed must be >= 0" in capsys.readouterr().err
    assert _cmd_art_sd(["--prompt", "p", "--frames", "33",
                        "--out", str(tmp_path / "o.png")]) == 2
    assert "--frames must be 1..32" in capsys.readouterr().err
    assert _cmd_art_sd(["--prompt", "p", "--model", "fake",
                        "--backend", "subprocess",
                        "--out", str(tmp_path / "o.png")]) == 2
    assert "--model fake requires --backend fake" in capsys.readouterr().err


# ------------------------------------------- pose anchor / --driving

def _capture_requests(monkeypatch):
    """Patch artgen.FakeBackend with a request recorder; returns the
    dict the recorded request lands in."""
    captured = {}

    class _Recorder(artgen.FakeBackend):
        def render(self, request):
            captured["request"] = dict(request)
            return super().render(request)

    monkeypatch.setattr(artgen, "FakeBackend", _Recorder)
    return captured


def test_cli_anchor_pose_requires_driving(capsys, tmp_path):
    """--anchor pose without --driving is a usage error (exit 2) whose
    message names --driving."""
    from py16.__main__ import _cmd_art_sd
    out = tmp_path / "o.png"
    rc = _cmd_art_sd(["--prompt", "p", "--anchor", "pose",
                      "--backend", "fake", "--out", str(out)])
    assert rc == 2
    err = capsys.readouterr().err
    assert "--driving" in err
    assert not out.exists()


def test_cli_pose_with_driving_builds_request(monkeypatch, capsys, tmp_path):
    """--anchor pose --driving f1 f2 hands both paths into the
    request the CLI builds."""
    from py16.__main__ import _cmd_art_sd
    captured = _capture_requests(monkeypatch)
    d1, d2 = tmp_path / "pose1.png", tmp_path / "pose2.png"
    d1.touch()
    d2.touch()
    out = tmp_path / "o.png"
    rc = _cmd_art_sd(["--prompt", "p", "--anchor", "pose",
                      "--driving", str(d1), str(d2),
                      "--backend", "fake", "--out", str(out)])
    assert rc == 0
    assert captured["request"]["anchor"] == "pose"
    assert captured["request"]["driving"] == [str(d1), str(d2)]
    summary = json.loads(capsys.readouterr().out.strip())
    assert summary["ok"] is True and out.exists()


def test_cli_driving_with_anchor_none_still_works(monkeypatch, capsys,
                                                  tmp_path):
    """--driving without --anchor pose is allowed (ignored rule): no
    error, the key is still passed through to the backend."""
    from py16.__main__ import _cmd_art_sd
    captured = _capture_requests(monkeypatch)
    d1 = tmp_path / "pose1.png"
    d1.touch()
    out = tmp_path / "o.png"
    rc = _cmd_art_sd(["--prompt", "p", "--anchor", "none",
                      "--driving", str(d1),
                      "--backend", "fake", "--out", str(out)])
    assert rc == 0
    assert captured["request"]["anchor"] == "none"
    assert captured["request"]["driving"] == [str(d1)]
    assert out.exists()


def test_cli_request_omits_driving_when_not_given(monkeypatch, capsys,
                                                  tmp_path):
    """Without --driving the CLI request carries no 'driving' key at
    all (default 10-key shape)."""
    from py16.__main__ import _cmd_art_sd
    captured = _capture_requests(monkeypatch)
    out = tmp_path / "o.png"
    rc = _cmd_art_sd(["--prompt", "p", "--backend", "fake",
                      "--out", str(out)])
    assert rc == 0
    assert "driving" not in captured["request"]


# ------------------------------------------- candidate selection (system fix)

def test_score_frame_prefers_single_subject(engine):
    """Composition scorer: one centered subject outscores an empty frame
    (validated externally against sheet/pile failure cases)."""
    from PIL import Image
    solo = Image.new("RGB", (64, 64), (0, 0, 0))
    for y in range(16, 48):
        for x in range(16, 48):
            solo.putpixel((x, y), (200, 200, 200))
    empty = Image.new("RGB", (64, 64), (0, 0, 0))
    assert artgen.score_frame(solo) > artgen.score_frame(empty)


def test_generate_candidates_picks_best_seed(engine):
    """Best-of-N: candidate seeds are seed+10000*c and the returned set
    is the highest-scoring one."""
    req = _req(frames=1)
    frames, chosen, scores = artgen.generate_candidates(
        req, backend=artgen.FakeBackend(), candidates=3)
    assert len(scores) == 3
    assert chosen == max(range(3), key=lambda i: scores[i])
    assert len(frames) == 1


def test_generate_candidates_one_is_plain_generate(engine):
    req = _req(frames=2)
    frames, chosen, scores = artgen.generate_candidates(
        req, backend=artgen.FakeBackend(), candidates=1)
    assert chosen == 0 and scores is None
    assert frames[0].size == (16, 16)


def test_optional_frame_suffix_and_denoise_passthrough(engine, tmp_path):
    """frame_suffix/denoise ride the request only when set (same pattern
    as driving); absent keys keep the pinned 10-key shape."""
    calls = []
    artgen.SubprocessBackend  # (imported symbol exists)
    req = artgen._driver_request({
        "model": "fake", "prompt": "p", "negative": "", "width": 16,
        "height": 16, "frames": 1, "seed": 0, "steps": 8, "cfg": 1.5,
        "anchor": "img2img", "frame_suffix": "flames flickering",
        "denoise": 0.35})
    assert req["frame_suffix"] == "flames flickering"
    assert req["denoise"] == 0.35
    bare = artgen._driver_request({
        "model": "fake", "prompt": "p", "negative": "", "width": 16,
        "height": 16, "frames": 1, "seed": 0, "steps": 8, "cfg": 1.5,
        "anchor": "img2img"})
    assert "frame_suffix" not in bare and "denoise" not in bare
    assert len(bare) == 10
