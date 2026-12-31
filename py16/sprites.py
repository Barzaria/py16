"""
py16.sprites
============
Sprite-Sheet: Pixel-Setzen, Sprite-Zeichnen mit Flip/Multi-Cel,
Bildfile-Quantisierung mit numpy-Beschleunigung.

M6 (A2) z-band priority: ``fset(sprite, 7, True)`` moves a sprite into
the priority band - it draws OVER map layers 0-1 and UNDER map layers
2-3 regardless of call order. Full semantics: docs/cart_api.md
("Sprite priority").

A1 (art pipeline): ``sprite(sid, grid, colors=None)`` paints a cel from
a character-grid sprite literal (one char = one pixel, ``.`` = keep the
existing pixel); grids up to 64x64 spill right/down across slots.
"""

import os
import pygame

from . import state
from .core import (PALETTE, SHEET_SIZE, SPRITES_PER_ROW, SPRITE_PIX,
                   WIDTH, HEIGHT)

try:
    import numpy as np
    _HAS_NUMPY = True
except ImportError:
    _HAS_NUMPY = False

# ======================================================================
# PIXELZUGRIFF
# ======================================================================

def sset(x, y, color_index):
    if 0 <= x < SHEET_SIZE and 0 <= y < SHEET_SIZE:
        state.sprite_sheet.set_at((int(x), int(y)),
                                  PALETTE[color_index & 0xFF])

def sget(x, y):
    """Paletten-Index am Sheet-Pixel (Naehe)."""
    if 0 <= x < SHEET_SIZE and 0 <= y < SHEET_SIZE:
        r, g, b = state.sprite_sheet.get_at((int(x), int(y)))[:3]
        best, bd = 0, 1 << 30
        for i, (pr, pg, pb) in enumerate(PALETTE):
            d = (r-pr)**2 + (g-pg)**2 + (b-pb)**2
            if d < bd:
                bd, best = d, i
        return best
    return 0

# ======================================================================
# SPRITE LITERAL (A1)
# ======================================================================
# ``sprite(sid, grid)`` paints a cel from characters, one char = one
# sheet pixel at the slot origin ((sid % 32) * 8, (sid // 32) * 8).
# Grids up to MAX_CEL_PIX square spill right/down across adjacent slots
# exactly like the wiki's 16x16 cel examples.

MAX_CEL_PIX = 64        # larger cels spill right/down across slots

# Default char -> palette index map: hex digits, case-insensitive.
_DEFAULT_LITERAL_COLORS = {ch: i for i, ch in enumerate("0123456789abcdef")}
_DEFAULT_LITERAL_COLORS.update(
    {ch: i for i, ch in enumerate("0123456789ABCDEF")})


def _literal_rows(grid):
    """grid -> list of equal-length row strings (validated)."""
    if isinstance(grid, str):
        rows = grid.split()             # one string: split on whitespace
    elif isinstance(grid, (list, tuple)):
        rows = list(grid)
    else:
        raise ValueError(
            f"grid must be a string or a sequence of row strings, got {grid!r}")
    if not rows:
        raise ValueError("grid is empty")
    for row in rows:
        if not isinstance(row, str):
            raise ValueError(f"grid rows must be strings, got {row!r}")
        if not row:
            raise ValueError("grid rows must not be empty")
    width = len(rows[0])
    for row in rows:
        if len(row) != width:
            raise ValueError(
                f"ragged grid rows: row widths differ ({width} vs {len(row)})")
    return rows


def _literal_colors(colors):
    """colors map validation -> char -> palette index dict."""
    if colors is None:
        return _DEFAULT_LITERAL_COLORS
    if not isinstance(colors, dict):
        raise ValueError(
            f"colors must be a dict of char -> palette index, got {colors!r}")
    out = {}
    for ch, idx in colors.items():
        if not isinstance(ch, str) or len(ch) != 1:
            raise ValueError(f"colors keys must be single chars, got {ch!r}")
        try:
            i = int(idx)
        except (TypeError, ValueError):
            raise ValueError(
                f"colors[{ch!r}] must be an int palette index, got {idx!r}")
        if not 0 <= i <= 255:
            raise ValueError(f"colors[{ch!r}] must be 0..255, got {i}")
        out[ch] = i
    return out


def sprite(sid, grid, colors=None):
    """A1: paint sprite ``sid``'s cel from a character-grid literal.

    grid: equal-length row strings (list/tuple), or one string split on
    whitespace/newlines. One char = one sheet pixel at the slot origin;
    grids up to 64x64 spill right/down across adjacent slots. colors
    maps char -> palette index (default: hex digits 0-9/a-f,
    case-insensitive -> 0-15). '.' always keeps the sheet's existing
    pixel. Returns sid (inline use: ``spr(py16.sprite(12, (...)))``).
    """
    try:
        sid = int(sid)
    except (TypeError, ValueError):
        raise ValueError(f"sprite id must be an int 0..1023, got {sid!r}")
    if not 0 <= sid < 1024:
        raise ValueError(f"sprite id must be 0..1023, got {sid}")
    rows = _literal_rows(grid)
    w, h = len(rows[0]), len(rows)
    if w > MAX_CEL_PIX or h > MAX_CEL_PIX:
        raise ValueError(
            f"grid is {w}x{h}; cels larger than "
            f"{MAX_CEL_PIX}x{MAX_CEL_PIX} are not supported")
    sx = (sid % SPRITES_PER_ROW) * SPRITE_PIX
    sy = (sid // SPRITES_PER_ROW) * SPRITE_PIX
    if sx + w > SHEET_SIZE or sy + h > SHEET_SIZE:
        raise ValueError(
            f"grid ({w}x{h} at sheet {sx},{sy}) extends beyond the "
            f"{SHEET_SIZE}x{SHEET_SIZE} sheet")
    cmap = _literal_colors(colors)
    # validate the whole grid before writing: no partial cels on error
    for row in rows:
        for ch in row:
            if ch != "." and ch not in cmap:
                raise ValueError(
                    f"grid char {ch!r} is not in the colors map and not '.'")
    for dy, row in enumerate(rows):
        for dx, ch in enumerate(row):
            if ch != ".":
                sset(sx + dx, sy + dy, cmap[ch])
    return sid

# ======================================================================
# Z-BAND PRIORITY (M6 A2)
# ======================================================================
# The frame's z-band composite (docs/cart_api.md "Sprite priority"):
#
#   band 0: map layers 0-1   (background)
#   band 1: priority sprites (sprite flag bit 7, fset(sprite, 7, True))
#   band 2: map layers 2-3   (foreground)
#
# Two per-frame claim masks make the composite call-order independent:
#
#   fg_claim  - pixels painted by draw_map(layer>=2). Priority sprites
#               never paint there (they stay UNDER the foreground).
#   pri_claim - pixels painted by priority sprites. draw_map(layer<=1)
#               tiles never paint there (the sprites stay OVER the
#               background).
#
# Everything else (direct spr() without the flag, pset/rect/rectfill/
# line/circ/text/cls...) is immediate-mode and paints over everything
# at call time - exactly as before M6.
#
# Claims are render scratch (like font_cache, NOT machine state): they
# reset on cls(), at the start of every core.step() frame, and
# automatically when the screen surface is replaced (engine reset,
# snapshot restore - the claims are keyed to the screen object).

PRIORITY_BIT = 0x80    # sprite flag bit 7 = priority band


def _z_claims():
    """(fg_claim, pri_claim) masks, lazily created; auto-reset when the
    screen surface is replaced."""
    screen = state.screen
    fg = getattr(state, "fg_claim", None)
    pri = getattr(state, "pri_claim", None)
    if (fg is None or pri is None
            or getattr(state, "claims_screen", None) is not screen):
        fg = pygame.mask.Mask((WIDTH, HEIGHT))
        pri = pygame.mask.Mask((WIDTH, HEIGHT))
        state.fg_claim = fg
        state.pri_claim = pri
        state.claims_screen = screen
    return fg, pri


def z_claims_reset():
    """Clear the frame's z-claims (frame boundary / cls())."""
    fg, pri = _z_claims()
    fg.clear()
    pri.clear()


def _clip_rect():
    """Effective clip rect of the screen as a pygame.Rect."""
    clip = state.screen.get_clip()
    if clip is None:
        return pygame.Rect(0, 0, WIDTH, HEIGHT)
    return clip


def _blend_masked_pixels(screen, src, mask, origin, mode):
    """Per-pixel masked draw with the blend formulas (rare path: masked
    sprite draws while blend_mode != "normal")."""
    x, y = origin
    w, h = mask.get_size()
    alpha = int(getattr(state, "blend_alpha", 128))
    inv = 255 - alpha
    for py in range(h):
        for px in range(w):
            if not mask.get_at((px, py)):
                continue
            sr, sg, sb = src.get_at((px, py))[:3]
            sx, sy = x + px, y + py
            if mode == "alpha":
                dr, dg, db = screen.get_at((sx, sy))[:3]
                sr = (dr * inv + sr * alpha) // 255
                sg = (dg * inv + sg * alpha) // 255
                sb = (db * inv + sb * alpha) // 255
            elif mode == "add":
                dr, dg, db = screen.get_at((sx, sy))[:3]
                sr, sg, sb = (min(255, dr + sr), min(255, dg + sg),
                              min(255, db + sb))
            elif mode == "sub":
                dr, dg, db = screen.get_at((sx, sy))[:3]
                sr, sg, sb = (max(0, dr - sr), max(0, dg - sg),
                              max(0, db - sb))
            screen.set_at((sx, sy), (sr, sg, sb))


def _masked_blit(src, vis, dest):
    """Draw only the vis-set pixels of src at screen dest; every other
    screen pixel keeps its current color (vis: mask in src coords).
    Honors screen bounds and the clip rect. Returns the painted
    (mask, screen_origin) for claim recording, or None."""
    x, y = int(dest[0]), int(dest[1])
    w, h = vis.get_size()
    clip = _clip_rect()
    vx0, vy0 = max(x, clip.left, 0), max(y, clip.top, 0)
    vx1 = min(x + w, clip.right, WIDTH)
    vy1 = min(y + h, clip.bottom, HEIGHT)
    if vx0 >= vx1 or vy0 >= vy1:
        return None
    full = (vx0, vy0, vx1, vy1) == (x, y, x + w, y + h)
    if full:
        sub, srcsub, px, py = vis, src, x, y
    else:
        ox, oy = vx0 - x, vy0 - y
        sub = pygame.mask.Mask((vx1 - vx0, vy1 - vy0))
        sub.draw(vis, (-ox, -oy))
        srcsub = src.subsurface((ox, oy, vx1 - vx0, vy1 - vy0))
        px, py = vx0, vy0
    if not sub.count():
        return None
    screen = state.screen
    mode = getattr(state, "blend_mode", "normal")
    if mode == "normal":
        # Exact masked blit: set pixels from src, unset pixels restored
        # from the pre-blit screen region (to_surface + unsetsurface).
        mw, mh = sub.get_size()
        under = screen.subsurface((px, py, mw, mh)).copy()
        sub.to_surface(surface=screen, setsurface=srcsub,
                       unsetsurface=under, dest=(px, py))
    else:
        _blend_masked_pixels(screen, srcsub, sub, (px, py), mode)
    return sub, (px, py)


def _claim_paint(claim, src, dest):
    """Record src's opaque pixels at screen dest into a claim mask
    (honoring the clip rect)."""
    m = pygame.mask.from_surface(src)
    x, y = int(dest[0]), int(dest[1])
    w, h = m.get_size()
    clip = _clip_rect()
    vx0, vy0 = max(x, clip.left, 0), max(y, clip.top, 0)
    vx1 = min(x + w, clip.right, WIDTH)
    vy1 = min(y + h, clip.bottom, HEIGHT)
    if vx0 >= vx1 or vy0 >= vy1:
        return
    if (vx0, vy0, vx1, vy1) == (x, y, x + w, y + h):
        claim.draw(m, (x, y))
    else:
        sub = pygame.mask.Mask((vx1 - vx0, vy1 - vy0))
        sub.draw(m, (x - vx0, y - vy0))
        claim.draw(sub, (vx0, vy0))


# ======================================================================
# SPRITE ZEICHNEN
# ======================================================================

def spr(sprite_id, x, y, w=1, h=1, flip_x=False, flip_y=False,
        _map_layer=None):
    """Zeichnet Sprite (0-1023). w/h in 8x8-Cels. flip_x/y spiegelt.

    M6 (A2): a sprite with flag bit 7 set (fset(sprite, 7, True)) draws
    in the priority band - OVER map layers 0-1, UNDER map layers 2-3 -
    whatever the call order is (docs/cart_api.md "Sprite priority").
    ``_map_layer`` is engine-internal (set by draw_map): map tiles draw
    at their layer's band and IGNORE the priority bit.
    """
    sprite_id = int(sprite_id) % 1024
    sx = (sprite_id % SPRITES_PER_ROW) * SPRITE_PIX
    sy = (sprite_id // SPRITES_PER_ROW) * SPRITE_PIX
    pw, ph = int(w) * SPRITE_PIX, int(h) * SPRITE_PIX

    pw = min(pw, SHEET_SIZE - sx)
    ph = min(ph, SHEET_SIZE - sy)
    if pw <= 0 or ph <= 0:
        return

    src = state.sprite_sheet.subsurface((sx, sy, pw, ph))
    if flip_x or flip_y:
        src = pygame.transform.flip(src, flip_x, flip_y)

    dest = (x - state.cam_x, y - state.cam_y)

    priority = (_map_layer is None and state.sprite_flags
                and state.sprite_flags[sprite_id] & PRIORITY_BIT)
    fg = pri = None
    if priority or _map_layer is not None:
        fg, pri = _z_claims()

    if priority:
        # Priority band: never paint over fg-claimed pixels.
        vis = pygame.mask.from_surface(src)
        if fg.count():
            vis.erase(fg, (-dest[0], -dest[1]))
        painted = _masked_blit(src, vis, dest)
        if painted is not None:
            pri.draw(painted[0], painted[1])
        return

    if (_map_layer is not None and _map_layer <= 1 and pri.count()):
        # Background map tile: never paint over priority-claimed pixels.
        vis = pygame.mask.from_surface(src)
        vis.erase(pri, (-dest[0], -dest[1]))
        _masked_blit(src, vis, dest)
        return

    m = getattr(state, "blend_mode", "normal")
    if m == "normal":
        state.screen.blit(src, dest)
    elif m == "alpha":
        # Need a copy because set_alpha modifies the surface globally
        tmp = src.copy()
        tmp.set_alpha(state.blend_alpha)
        state.screen.blit(tmp, dest)
    else:
        from .graphics import _blend_flag
        state.screen.blit(src, dest, special_flags=_blend_flag())

    if _map_layer is not None and _map_layer >= 2:
        # Foreground map tile: claim coverage for priority sprites.
        _claim_paint(fg, src, dest)

# ======================================================================
# BILDLADUNG MIT FARBQUANTISIERUNG
# ======================================================================

def load_spritesheet(filename):
    """Loads PNG/Bild und quantisiert auf die EFFECTIVE palette (the
    factory colors plus the live pal_rgb() deltas - see
    ``_effective_palette``)."""
    if not os.path.exists(filename):
        print(f"WARNUNG: Bild '{filename}' not found!")
        return
    try:
        img = pygame.image.load(filename)
        try:
            img = img.convert()          # display format; colors unchanged
        except pygame.error:
            pass                         # headless: no video mode, keep format
        if _HAS_NUMPY:
            _load_numpy(img)
        else:
            _load_python(img)
    except Exception as e:
        print(f"Fehler beim Bildload: {e}")

def _effective_palette():
    """The quantization table: factory colors plus the live pal_rgb()
    deltas (pal_rgb mutates core.PALETTE in place). Read at call time so
    PNG import matches the cart's rendered colors after palette edits."""
    from . import core
    return core.PALETTE

def _load_numpy(img):
    w = min(SHEET_SIZE, img.get_width())
    h = min(SHEET_SIZE, img.get_height())
    arr = pygame.surfarray.array3d(img)[:w, :h].astype(np.int32)
    pal = np.array(_effective_palette(), dtype=np.int32)
    diff = arr[..., None, :] - pal[None, None, :, :]
    dist = (diff * diff).sum(-1)
    idx = dist.argmin(-1)
    new_colors = pal[idx].astype(np.uint8)
    full = pygame.surfarray.array3d(state.sprite_sheet)
    full[:w, :h] = new_colors
    pygame.surfarray.blit_array(state.sprite_sheet, full)

def _load_python(img):
    for y in range(min(SHEET_SIZE, img.get_height())):
        for x in range(min(SHEET_SIZE, img.get_width())):
            r, g, b = img.get_at((x, y))[:3]
            best, bd = 0, 1 << 30
            for i, (pr, pg, pb) in enumerate(_effective_palette()):
                d = (r-pr)**2 + (g-pg)**2 + (b-pb)**2
                if d < bd:
                    bd, best = d, i
            sset(x, y, best)
