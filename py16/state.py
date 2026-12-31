"""
py16.state
==========
Zentraler, mutabler Zustand der Engine. Alle Module greifen auf diese
Variablen ueber `from py16 import state` and `state.<name>` zu.
Das stellt sicher, dass alle Module dieselbe Instanz sehen.
"""

# ----------------------------------------------------------------------
# Pygame-Surfaces and Clock
# ----------------------------------------------------------------------
screen        = None    # 256x224 Logik-Surface
sprite_sheet  = None    # 256x256 Sprite-Sheet
clock         = None    # pygame.time.Clock
sound_enabled = False

# ----------------------------------------------------------------------
# input
# ----------------------------------------------------------------------
keys          = {}
keys_prev     = {}

mouse_x       = 0
mouse_y       = 0
mouse_btn     = [False, False, False]
mouse_btn_prev = [False, False, False]

# ----------------------------------------------------------------------
# Kamera & Clipping
# ----------------------------------------------------------------------
cam_x         = 0
cam_y         = 0
clip_rect     = None
frame_count   = 0
blend_mode    = "normal"   # "normal" | "add" | "sub" | "alpha"
blend_alpha   = 128        # 0..255, used when blend_mode == "alpha"

# ----------------------------------------------------------------------
# Map and Sprite-Flags
# Werden in core._init_engine() initialisiert, weil constants dort wohnen
# ----------------------------------------------------------------------
map_data      = None    # Liste von Listen, [MAP_H][MAP_W]
sprite_flags  = None    # Liste with 1024 Eintraegen

# ----------------------------------------------------------------------
# A2 (art pipeline): named frame animations (py16.anims)
# name -> {"frames": [sprite id], "frame_ms": int,
#          "loop": "loop"|"once"|"pingpong"}; plain data, serialized
# in carts ("anims" key) and snapshots ("anims" section).
# ----------------------------------------------------------------------
anims          = {}

# ----------------------------------------------------------------------
# Caches
# ----------------------------------------------------------------------
font_cache    = {}      # (char, color_idx) -> Surface
sfx_cache     = {}      # (pitch, dur, wave) -> Sound

# ----------------------------------------------------------------------
# Palette-Remap (for pal()) and Transparenz-Set (for palt())
# ----------------------------------------------------------------------
pal_remap     = list(range(256))
transparent   = {0}

# ----------------------------------------------------------------------
# M6 A3+: custom palette entries set via pal_rgb(). The RENDERED colors
# live in core.PALETTE (mutated in place - snapstate captures/restores
# them as "palette.base"); this dict mirrors the custom entries as a
# read view for agents (state_get("pal_custom")).
# ----------------------------------------------------------------------
pal_custom    = {}

# ----------------------------------------------------------------------
# M6 A2: z-band priority claim masks (per-frame render scratch, like
# font_cache: not machine state). See sprites._z_claims().
# ----------------------------------------------------------------------
fg_claim      = None    # pixels painted by draw_map(layer>=2)
pri_claim     = None    # pixels painted by priority sprites (flag bit 7)
claims_screen = None    # screen surface the claims belong to

# ----------------------------------------------------------------------
# Editor-State
# ----------------------------------------------------------------------
editor_mode       = None    # None | "sprite" | "map"
edit_sprite       = 1
edit_color        = 7
edit_tile         = 1
edit_map_cam      = [0, 0]
edit_map_layer    = 0       # active map layer in editor (0..3)
edit_picker_page  = 0

# ----------------------------------------------------------------------
# Deterministic / scripted stepping (M2)
# ----------------------------------------------------------------------
frame_hook = None               # optional callable, run once per step() after
                                # the update/draw dispatch (used e.g. by
                                # `py16 run --hashes` for per-frame hashing)
controller_poll_enabled = True  # False = never touch real gamepads/joysticks
                                # (headless programmatic runs, determinism)
