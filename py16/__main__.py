"""
Entry point for 'python -m py16' and the 'py16' command.

Behavior:
  py16                  -> starts without cart, opens BIOS or boot cart
  py16 cart.p16         -> starts the given cart directly
  py16 cart.pdf         -> dito
  py16 run CART [opts]  -> headless programmatic run (CI/agents):
                           --headless --frames N --screenshot OUT.png
                           --quiet --seed N --hash --hashes
  py16 mcp              -> JSON-RPC 2.0 / MCP server over stdio (agents)
  py16 --cleanup-cache  -> cleans the PDF cover cache
  py16 --cache-stats    -> shows cache stats
"""

import sys
import os

def _format_bytes(n):
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024:
            return f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} TB"

def _cmd_cache_stats():
    from py16 import cart_covers
    stats = cart_covers.cache_stats()
    print(f"Cache directory: {cart_covers._cache_dir()}")
    print(f"  Files:      {stats['count']}")
    print(f"  Total size: {_format_bytes(stats['total_bytes'])}")
    if stats['oldest']:
        import datetime
        oldest = datetime.datetime.fromtimestamp(stats['oldest']).isoformat(' ', 'seconds')
        newest = datetime.datetime.fromtimestamp(stats['newest']).isoformat(' ', 'seconds')
        print(f"  Oldest:     {oldest}")
        print(f"  Newest:     {newest}")
    return 0

def _cmd_cleanup_cache(args):
    """Parse remaining args after --cleanup-cache."""
    from py16 import cart_covers

    max_age = None
    max_size = None
    no_orphans = False
    dry_run = False

    i = 0
    while i < len(args):
        a = args[i]
        if a == "--age" and i + 1 < len(args):
            max_age = int(args[i + 1]); i += 2
        elif a == "--size" and i + 1 < len(args):
            max_size = int(args[i + 1]); i += 2
        elif a == "--no-orphans":
            no_orphans = True; i += 1
        elif a == "--dry-run":
            dry_run = True; i += 1
        else:
            print(f"Unknown option: {a}")
            print("Usage: py16 --cleanup-cache [--age N] [--size N] [--no-orphans] [--dry-run]")
            return 1

    print(f"Running cleanup (dry_run={dry_run})...")
    if not no_orphans:
        print("  - removing orphans (cache entries whose source PDF is gone)")
    if max_age is not None:
        print(f"  - removing entries older than {max_age} days")
    if max_size is not None:
        print(f"  - keeping total cache below {max_size} MB")

    result = cart_covers.cleanup_cache(
        max_age_days=max_age,
        max_size_mb=max_size,
        remove_orphans=not no_orphans,
        dry_run=dry_run,
    )

    action = "Would remove" if dry_run else "Removed"
    print(f"\n{action}: {result['removed']} files ({_format_bytes(result['freed_bytes'])} freed)")
    print(f"Kept:    {result['kept']} files")
    if dry_run and result['removed_files']:
        print("\nFiles that would be removed:")
        for f in result['removed_files'][:20]:
            print(f"  {f}")
        if len(result['removed_files']) > 20:
            print(f"  ... and {len(result['removed_files']) - 20} more")
    return 0

def _cmd_run(argv):
    """Headless programmatic run: `py16 run CART [--frames N] ...`.

    Never opens a window. Exit codes: 0 ok, 1 cart error / no frames,
    2 usage error (bad --frames, cart not found).
    `--seed N` seeds the engine RNG (py16.seed) for reproducible runs;
    `--hash` prints a sha256 of the final frame, `--hashes` one per
    frame plus the final-hash line (same semantics as
    tools/frame_hash.py: sha256 over pygame.image.tobytes(screen, "RGB")).
    """
    import argparse
    p = argparse.ArgumentParser(
        prog="py16 run",
        description="Run a cart headless for N frames (programmatic entry).")
    p.add_argument("cart", help="Python cart (.py) or engine cart (.p16/.pdf)")
    p.add_argument("--headless", action="store_true",
                   help="run without a window (always the case for 'run')")
    p.add_argument("--frames", type=int, default=600,
                   help="number of frames to run (default 600)")
    p.add_argument("--screenshot", metavar="OUT.PNG",
                   help="save the last frame as a PNG")
    p.add_argument("--quiet", action="store_true",
                   help="suppress non-error output")
    p.add_argument("--seed", type=int, default=None, metavar="N",
                   help="seed the engine RNG (py16.seed) before running")
    p.add_argument("--hash", action="store_true",
                   help="print 'final-hash <sha256>' of the final frame")
    p.add_argument("--hashes", action="store_true",
                   help="print one sha256 per frame, then 'final-hash <sha256>'")
    a = p.parse_args(argv)
    if a.frames < 1:
        print("py16 run: --frames must be >= 1", file=sys.stderr)
        return 2
    cart = os.path.abspath(a.cart)
    if not os.path.exists(cart):
        print(f"Cart not found: {cart}", file=sys.stderr)
        return 2

    # Headless before any pygame display init.
    os.environ["SDL_VIDEODRIVER"] = "dummy"
    os.environ["SDL_AUDIODRIVER"] = "dummy"
    os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

    import contextlib
    import io
    import runpy

    # Per-frame hashes (`--hash` / `--hashes`), sha256 over the logic
    # screen's RGB bytes like tools/frame_hash.py. Collected via the
    # engine's per-frame hook and printed after the run so `--quiet`
    # can suppress the cart's own output without eating the hashes.
    hashes = []

    def _hash_frame():
        import hashlib
        import pygame
        from py16 import state as _st
        hashes.append(hashlib.sha256(
            pygame.image.tobytes(_st.screen, "RGB")).hexdigest())

    def _go():
        import py16
        from py16 import state
        state.max_frames = a.frames
        # Programmatic runs must never pick up real gamepads: a physical
        # controller would inject nondeterministic input (M2 audit).
        state.controller_poll_enabled = False
        if a.seed is not None:
            py16.seed(a.seed)
        if a.hash or a.hashes:
            state.frame_hook = _hash_frame
        if cart.lower().endswith((".p16", ".pdf")):
            py16.run_cart(cart)
            py16.run()
        else:
            runpy.run_path(cart, run_name="__main__")
        return getattr(state, "frame_count", 0)

    buf = io.StringIO()
    try:
        if a.quiet:
            with contextlib.redirect_stdout(buf):
                frames = _go()
        else:
            frames = _go()
    except SystemExit as e:                    # engine quit paths (e.g. countdown)
        frames = 0
        if isinstance(e.code, int) and e.code != 0:
            return e.code
    except Exception as e:
        print(f"cart error: {type(e).__name__}: {e}", file=sys.stderr)
        return 1

    if not frames:
        print("py16 run: cart never produced a frame", file=sys.stderr)
        return 1

    if a.screenshot:
        import pygame
        from py16 import state
        if getattr(state, "screen", None) is None:
            print("py16 run: no screen to save", file=sys.stderr)
            return 1
        pygame.image.save(state.screen, a.screenshot)

    if not a.quiet:
        print(f"py16 run: {frames} frames")
    if a.hashes:
        for h in hashes:
            print(h)
    if a.hash or a.hashes:
        print(f"final-hash {hashes[-1]}")
    return 0


def main():
    args = sys.argv[1:]

    # Maintenance commands - don't open a window
    if args and args[0] == "--cleanup-cache":
        sys.exit(_cmd_cleanup_cache(args[1:]))
    if args and args[0] == "--cache-stats":
        sys.exit(_cmd_cache_stats())
    if args and args[0] in ("--help", "-h"):
        print(__doc__)
        sys.exit(0)
    if args and args[0] == "run":
        sys.exit(_cmd_run(args[1:]))
    if args and args[0] == "mcp":
        from py16 import mcp
        sys.exit(mcp.main(args[1:]))

    import py16

    if not args:
        # No cart - BIOS / Auto-boot
        py16.run()
        return

    cart_path = args[0]
    if not os.path.exists(cart_path):
        print(f"Cart not found: {cart_path}")
        sys.exit(1)

    # The cart is loaded by the main loop, once the engine is initialized.
    py16.run_cart(cart_path)
    py16.run()

if __name__ == "__main__":
    main()
