import py16

x, facing, moving, ticks = 120, False, False, 0
FRAMES = [2, 4, 6, 8]

# Four 16x16 frames as A1 sprite literals (default hex color map:
# 7 -> 7, 8 -> 8, a -> 10, c -> 12). Every pixel is written explicitly,
# exactly like the original per-pixel sset loops.
FRAME_GRIDS = (
    (   # frame 0: legs apart
        "0000000000000000",
        "0000777777770000",
        "0000777777770000",
        "0000777777a70000",
        "0000777777770000",
        "0000777777770000",
        "0000777777770000",
        "0000777777770000",
        "000cccccccccc000",
        "000cccccccccc000",
        "000cccccccccc000",
        "000cccccccccc000",
        "0008880000888000",
        "0008880000888000",
        "0008880000888000",
        "0000000000000000",
    ),
    (   # frame 1
        "0000000000000000",
        "0000777777770000",
        "0000777777770000",
        "0000777777a70000",
        "0000777777770000",
        "0000777777770000",
        "0000777777770000",
        "0000777777770000",
        "000cccccccccc000",
        "000cccccccccc000",
        "000cccccccccc000",
        "000cccccccccc000",
        "0000888008880000",
        "0000888008880000",
        "0000888008880000",
        "0000000000000000",
    ),
    (   # frame 2: legs together
        "0000000000000000",
        "0000777777770000",
        "0000777777770000",
        "0000777777a70000",
        "0000777777770000",
        "0000777777770000",
        "0000777777770000",
        "0000777777770000",
        "000cccccccccc000",
        "000cccccccccc000",
        "000cccccccccc000",
        "000cccccccccc000",
        "0000088888800000",
        "0000088888800000",
        "0000088888800000",
        "0000000000000000",
    ),
    (   # frame 3
        "0000000000000000",
        "0000777777770000",
        "0000777777770000",
        "0000777777a70000",
        "0000777777770000",
        "0000777777770000",
        "0000777777770000",
        "0000777777770000",
        "000cccccccccc000",
        "000cccccccccc000",
        "000cccccccccc000",
        "000cccccccccc000",
        "0000008888000000",
        "0000008888000000",
        "0000008888000000",
        "0000000000000000",
    ),
)


def init():
    # Each 16x16 frame starts on an even tile ID and spills across the
    # adjacent slots (like the original sset loop).
    for sid, grid in zip(FRAMES, FRAME_GRIDS):
        py16.sprite(sid, grid)


def update():
    global x, facing, moving, ticks
    dx = int(py16.btn('right')) - int(py16.btn('left'))
    moving = dx != 0
    if moving:
        facing = dx < 0
        x = max(0, min(240, x + dx * 2))
        ticks += 1
    else:
        ticks = 0


def draw():
    py16.cls(1)
    py16.rectfill(0, 144, 256, 80, 3)
    py16.spr(FRAMES[(ticks // 5) % 4], x, 128, 2, 2, flip_x=facing)
    py16.text('LEFT/RIGHT: WALK', 8, 8)


if __name__ == '__main__':
    py16.run(update, draw, init)
