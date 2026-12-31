"""A3 import pipeline (py16.sprites.load_spritesheet) - regression tests.

Both quantization paths (_load_numpy and _load_python) are forced
(monkeypatched _HAS_NUMPY and direct private-loader calls), and pinned:
quantize correctness against the palette, quantization against the
EFFECTIVE palette (factory + pal_rgb deltas), sub-256-sized images
placed at the origin, oversized images clipped to the sheet, the
missing-file warning path, headless operation without a video mode, and
numpy/python parity (same PNG -> identical sheet contents).
"""
import pygame
import pytest

import py16
from py16 import sprites, state
from py16.core import PALETTE, DEFAULT_PALETTE


@pytest.fixture(autouse=True)
def _palette_guard():
    """Quantization resolves against the palette - make it deterministic
    (factory table) and keep pal_rgb() mutations from leaking into other
    test modules."""
    saved = list(PALETTE)
    saved_custom = dict(getattr(state, "pal_custom", {}) or {})
    for i, c in enumerate(DEFAULT_PALETTE):
        PALETTE[i] = c
    state.pal_custom = {}
    yield
    for i, c in enumerate(saved):
        PALETTE[i] = c
    state.pal_custom = saved_custom


def _write_png(path, w, h, fn):
    """fn(x, y) -> (r, g, b); written as PNG via pygame (headless-safe)."""
    surf = pygame.Surface((w, h))
    for y in range(h):
        for x in range(w):
            surf.set_at((x, y), fn(x, y))
    pygame.image.save(surf, str(path))
    return path


def _fill_sheet(rgb):
    state.sprite_sheet.fill(rgb)


def _sheet_rgb(x, y):
    return tuple(state.sprite_sheet.get_at((x, y))[:3])


def _sheet_bytes():
    return pygame.image.tobytes(state.sprite_sheet, "RGB")


def _force_path(monkeypatch, use_numpy):
    monkeypatch.setattr(sprites, "_HAS_NUMPY", use_numpy)


# ----------------------------------------------------------------------
# quantize correctness (both paths, forced via _HAS_NUMPY)
# ----------------------------------------------------------------------
@pytest.mark.parametrize("use_numpy", [False, True])
def test_quantize_exact_palette_colors(engine, monkeypatch, tmp_path,
                                       use_numpy):
    _force_path(monkeypatch, use_numpy)
    colors = [PALETTE[8], PALETTE[3], PALETTE[12], PALETTE[7]]
    png = _write_png(tmp_path / "exact.png", 4, 1,
                     lambda x, y: colors[x])
    _fill_sheet(PALETTE[0])
    sprites.load_spritesheet(str(png))
    for x, rgb in enumerate(colors):
        assert _sheet_rgb(x, 0) == rgb


@pytest.mark.parametrize("use_numpy", [False, True])
def test_off_palette_color_maps_to_nearest(engine, monkeypatch, tmp_path,
                                           use_numpy):
    _force_path(monkeypatch, use_numpy)
    png = _write_png(tmp_path / "near.png", 1, 1, lambda x, y: (250, 10, 70))
    _fill_sheet(PALETTE[0])
    sprites.load_spritesheet(str(png))
    assert _sheet_rgb(0, 0) == PALETTE[8]        # nearest factory entry


@pytest.mark.parametrize("use_numpy", [False, True])
def test_quantize_uses_effective_palette(engine, monkeypatch, tmp_path,
                                         use_numpy):
    """pal_rgb() deltas participate in PNG quantization (custom-palette
    carts import correctly)."""
    from py16.graphics import pal_rgb
    _force_path(monkeypatch, use_numpy)
    pal_rgb(5, 12, 34, 56)                       # entry 5: custom color
    png = _write_png(tmp_path / "custom.png", 1, 1, lambda x, y: (13, 33, 55))
    _fill_sheet(PALETTE[0])
    sprites.load_spritesheet(str(png))
    assert _sheet_rgb(0, 0) == (12, 34, 56)      # the custom entry's RGB
    assert _sheet_rgb(0, 0) == PALETTE[5]
    # the factory color for entry 5 is NOT what lands in the sheet
    assert _sheet_rgb(0, 0) != DEFAULT_PALETTE[5]


@pytest.mark.parametrize("use_numpy", [False, True])
def test_small_image_placed_at_origin(engine, monkeypatch, tmp_path,
                                      use_numpy):
    _force_path(monkeypatch, use_numpy)
    png = _write_png(tmp_path / "small.png", 4, 2, lambda x, y: PALETTE[8])
    _fill_sheet(PALETTE[2])                      # sentinel elsewhere
    sprites.load_spritesheet(str(png))
    for y in range(2):
        for x in range(4):
            assert _sheet_rgb(x, y) == PALETTE[8]
    assert _sheet_rgb(4, 0) == PALETTE[2]        # untouched
    assert _sheet_rgb(0, 2) == PALETTE[2]        # untouched
    assert _sheet_rgb(255, 255) == PALETTE[2]    # untouched


def test_oversized_image_clipped_to_sheet(engine, tmp_path):
    png = _write_png(tmp_path / "big.png", 300, 300, lambda x, y: PALETTE[7])
    _fill_sheet(PALETTE[0])
    sprites.load_spritesheet(str(png))           # must not raise
    assert _sheet_rgb(0, 0) == PALETTE[7]
    assert _sheet_rgb(255, 255) == PALETTE[7]


# ----------------------------------------------------------------------
# missing file + headless
# ----------------------------------------------------------------------
def test_missing_file_warns_and_leaves_sheet(engine, tmp_path, capsys):
    _fill_sheet(PALETTE[2])
    before = _sheet_bytes()
    ret = sprites.load_spritesheet(str(tmp_path / "missing.png"))
    out = capsys.readouterr().out
    assert ret is None
    assert "WARNUNG" in out and "missing.png" in out
    assert _sheet_bytes() == before              # sheet untouched


def test_load_spritesheet_needs_no_video_mode(engine, tmp_path):
    """Headless import: no pygame.display.set_mode() is ever called in
    this suite - the PNG must still load and quantize."""
    if pygame.display.get_surface() is not None:
        pytest.skip("a video mode already exists in this process")
    png = _write_png(tmp_path / "hl.png", 2, 1,
                     lambda x, y: (PALETTE[8], PALETTE[12])[x])
    _fill_sheet(PALETTE[0])
    sprites.load_spritesheet(str(png))
    assert _sheet_rgb(0, 0) == PALETTE[8]
    assert _sheet_rgb(1, 0) == PALETTE[12]


# ----------------------------------------------------------------------
# numpy/python parity
# ----------------------------------------------------------------------
def test_numpy_python_parity(engine, tmp_path):
    """Same PNG through both quantization paths -> identical sheet
    contents (private loaders called directly)."""
    np = pytest.importorskip("numpy")            # noqa: F841
    from py16.graphics import pal_rgb
    pal_rgb(5, 12, 34, 56)

    colors = [PALETTE[8], PALETTE[3], PALETTE[12], PALETTE[7],
              (250, 10, 70), (13, 33, 55), (200, 200, 200), (1, 2, 3)]

    def px(x, y):
        return colors[(x + 3 * y) % len(colors)]

    png = _write_png(tmp_path / "mix.png", 37, 23, px)
    img = pygame.image.load(str(png))

    _fill_sheet(PALETTE[0])
    sprites._load_python(img)
    py_bytes = _sheet_bytes()

    _fill_sheet(PALETTE[0])
    sprites._load_numpy(img)
    np_bytes = _sheet_bytes()

    assert py_bytes == np_bytes


def test_private_loaders_agree_on_sub256_regions(engine, tmp_path):
    png = _write_png(tmp_path / "tiny.png", 5, 3,
                     lambda x, y: PALETTE[(x + y) % 16])
    img = pygame.image.load(str(png))
    _fill_sheet(PALETTE[2])
    sprites._load_python(img)
    py_bytes = _sheet_bytes()
    _fill_sheet(PALETTE[2])
    sprites._load_numpy(img)
    assert _sheet_bytes() == py_bytes
