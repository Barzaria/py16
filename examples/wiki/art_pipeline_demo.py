"""Art-pipeline demo: sprite literals, anims, and the note-string SFX DSL.

Everything here is plain cart code using the A1/A2/B3 APIs — no per-pixel
loops, no F1/F3 editor sessions:
  * two 8x8 frames as sprite-literal strings (py16.sprite)
  * a named animation driven by the frame counter (py16.anim_set/anim)
  * a two-note SFX built from text (py16.sfx_from_notes + set_sfx_patch)

Controls: LEFT/RIGHT to walk, Z to blip.
"""
import py16

x, ticks = 112, 0

# A1: art as readable string grids (default hex map: chars 0-9a-f -> 0-15,
# '.' keeps the background). Two 8x8 walk frames at sprite ids 2 and 3.
FRAME_GRIDS = (
    (   # frame 0: left foot forward
        "...7777.",
        "..777777",
        "..7a77a7",
        "..777777",
        "...7777.",
        "..cc88cc",
        ".cc.8.cc",
        ".8.....8",
    ),
    (   # frame 1: right foot forward
        "...7777.",
        "..777777",
        "..7a77a7",
        "..777777",
        "...7777.",
        "..cc88cc",
        ".cc8..cc",
        ".8.....8",
    ),
)
FRAMES = (2, 3)


def init():
    for sid, grid in zip(FRAMES, FRAME_GRIDS):
        py16.sprite(sid, grid)

    # A2: a named animation instead of an id-list convention.
    py16.anim_set("walk", list(FRAMES), fps=6)
    py16.anim_set("idle", [FRAMES[0]], fps=1)

    # B3: a melody in one line of text -> a playable SFX patch.
    patch = py16.sfx_from_notes("c4 - e4 - g4 - - -", inst=0, vol=6,
                               speed=3, attack_ms=2, decay_ms=60,
                               sustain=0.3, release_ms=40)
    py16.set_sfx_patch(0, patch)


def update():
    global x, ticks
    dx = int(py16.btn('right')) - int(py16.btn('left'))
    if dx:
        x = max(0, min(240, x + dx * 2))
        ticks += 1
    else:
        ticks = 0
    if py16.btnp('z'):
        py16.sfx(0)


def draw():
    py16.cls(1)
    py16.rectfill(0, 152, 256, 72, 3)
    anim = "walk" if ticks else "idle"
    py16.anim(anim, ticks, x, 136)
    py16.text('ART PIPELINE DEMO', 8, 8)
    py16.text('LEFT/RIGHT: WALK  Z: BLIP', 8, 16)


if __name__ == '__main__':
    py16.run(update, draw, init)
