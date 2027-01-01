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
  py16 art sd [opts]    -> deterministic art-generation pipeline
                           (py16.artgen; --backend fake|subprocess|
                           server|auto; --check reports which
                           generation paths are available)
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


def _cmd_art_sd_check(server_url):
    """`py16 art sd --check` doctor: report which generation paths are
    available right now - server (URL, detected family, reachable or
    not), local driver (DEPRECATED; venv+driver found or not, the
    missing env var named), fake (always available) - plus a one-line
    hint for enabling each missing one. Reuses detect_server() and
    SubprocessBackend.available(); exit 0 always."""
    import warnings

    from py16 import artgen
    from py16.artserver import detect_server

    print("py16 art sd --check: generation paths")
    url = (server_url or os.environ.get("PY16_SD_SERVER") or "").strip()
    if not url:
        print("  server       : not configured - point at your own SD "
              "server: set PY16_SD_SERVER=http://host:8188 or pass "
              "--server URL (ComfyUI or AUTOMATIC1111-family)")
    else:
        family = detect_server(url)
        if family:
            print(f"  server       : available - {url} "
                  f"(detected: {family})")
        else:
            print(f"  server       : unreachable - {url} did not answer "
                  "as ComfyUI or an AUTOMATIC1111-family server - "
                  "check the URL and that the server is running")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        probe = artgen.SubprocessBackend()
    if probe.available():
        print(f"  local driver : available but DEPRECATED - "
              f"PY16_SD_VENV={probe.venv!r}, "
              f"PY16_SD_DRIVER={probe.driver!r}")
        print("                 (bundled SD runtime duplicates a "
              "server's work; prefer the server path above)")
    else:
        missing = []
        if not os.path.isfile(probe.python_bin()):
            missing.append(f"PY16_SD_VENV={probe.venv!r} (needs bin/python)")
        if not os.path.isfile(probe.driver):
            missing.append(f"PY16_SD_DRIVER={probe.driver!r} "
                           "(needs the script)")
        print("  local driver : not available (DEPRECATED) - missing "
              + " and ".join(missing))
        print("                 hint: prefer the server path above; the "
              "bundled local driver is deprecated (models and setup "
              "record: docs/art_sd_models.md)")
    print("  fake         : available - deterministic placeholder art "
          "(--backend fake)")
    return 0


def _cmd_art_sd(argv):
    """Art-generation pipeline: `py16 art sd --prompt ... [opts]`.

    Builds a py16.artgen request from the flags (style sets defaults,
    explicit flags win), runs generate() through the chosen backend
    and writes the output per --out-format. Prints one JSON summary
    line on stdout: {'ok': true, 'frames': N, 'paths': {...},
    'anim': name-or-null}. Exit codes: 0 ok, 1 backend/driver error,
    2 usage error.
    """
    import argparse
    import json

    # Never open a window (write_cart touches pygame).
    os.environ["SDL_VIDEODRIVER"] = "dummy"
    os.environ["SDL_AUDIODRIVER"] = "dummy"
    os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

    p = argparse.ArgumentParser(
        prog="py16 art sd",
        description="Deterministic art generation (sprite sheets, "
                    ".p16img, .p16canvas, .p16 carts).",
        epilog=(
            "generation paths:\n"
            "  (a) PRIMARY: point at your own SD server: set "
            "PY16_SD_SERVER=http://host:8188 or pass --server URL "
            "(ComfyUI or AUTOMATIC1111-family)\n"
            "  (b) DEPRECATED: the bundled local driver "
            "(--backend subprocess; PY16_SD_VENV + PY16_SD_DRIVER, "
            "models in docs/art_sd_models.md) - it duplicates a "
            "server's work; prefer (a)\n"
            "  --backend fake generates deterministic placeholder art "
            "(explicit only); --check reports what is available now."),
        formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--prompt", default=None,
                   help="generation prompt (required unless --check)")
    p.add_argument("--style", choices=("sprite", "hero", "icon"),
                   default="sprite",
                   help="preset defaults (explicit flags win)")
    p.add_argument("--model", choices=("psd16", "sdxl", "fake"),
                   default=None,
                   help="model (default: from style)")
    p.add_argument("--size", type=int, default=None, metavar="N",
                   help="frame size in pixels (default: from style)")
    p.add_argument("--frames", type=int, default=1,
                   help="number of frames to generate (default 1)")
    p.add_argument("--fps", type=float, default=8,
                   help="animation speed for cart output (default 8)")
    p.add_argument("--seed", type=int, default=0,
                   help="generation seed (default 0)")
    p.add_argument("--candidates", type=int, default=1, metavar="N",
                   help="generate N sets and keep the best-scoring one "
                        "(single centered subject wins; default 1)")
    p.add_argument("--frame-suffix", default=None, metavar="TEXT",
                   help="prompt suffix for frames after the first "
                        "({i}/{n} placeholders; default 'walking pose, "
                        "frame {i} of {n}')")
    p.add_argument("--denoise", type=float, default=None, metavar="X",
                   help="anchor strength 0..1 (default 0.45 img2img / "
                        "0.55 pose; lower holds frames closer)")
    p.add_argument("--steps", type=int, default=32,
                   help="sampling steps (default 32)")
    p.add_argument("--cfg", type=float, default=1.5,
                   help="CFG scale (default 1.5)")
    p.add_argument("--negative", default="",
                   help="negative prompt (default '')")
    p.add_argument("--anchor", choices=("none", "img2img", "pose"),
                   default="none",
                   help="anchoring mode: none = independent frames, "
                        "img2img = identity anchor (sdxl), pose = "
                        "driving-image pose anchor (requires --driving; "
                        "default none)")
    p.add_argument("--driving", nargs="+", default=None, metavar="PATH",
                   help="driving pose image(s) for --anchor pose: frame "
                        "i is posed by driving[min(i, len-1)] (ignored "
                        "unless --anchor pose)")
    p.add_argument("--keep-bg", action="store_true",
                   help="skip background removal (keep opaque RGB)")
    p.add_argument("--out", default="out.png", metavar="PATH",
                   help="output file for sheet/p16img/p16canvas "
                        "(default out.png)")
    p.add_argument("--out-format",
                   choices=("sheet", "p16img", "p16canvas", "cart"),
                   default=None,
                   help="output format (default: p16img for --style "
                        "icon, else sheet)")
    p.add_argument("--cart-out", default=None, metavar="PATH",
                   help="also write a .p16 cart here "
                        "(default game.p16 when --out-format cart)")
    p.add_argument("--anim", default=None, metavar="NAME",
                   help="cart animation name (default 'walk' when "
                        "frames>1 and a cart is written)")
    p.add_argument("--backend",
                   choices=("auto", "fake", "subprocess", "server"),
                   default="auto",
                   help="fake = FakeBackend; server = SD server on your "
                        "network (--server / PY16_SD_SERVER) - the "
                        "primary path; subprocess = bundled local SD "
                        "driver - DEPRECATED (duplicates a server's "
                        "work); auto = server when one is configured "
                        "and reachable, else the deprecated local "
                        "driver when venv+driver exist, else fail (never "
                        "silently fakes)")
    p.add_argument("--server", default=None, metavar="URL",
                   help="SD server URL, e.g. http://host:8188 (ComfyUI "
                        "or AUTOMATIC1111-family; default from env "
                        "PY16_SD_SERVER)")
    p.add_argument("--checkpoint", default=None, metavar="NAME",
                   help="checkpoint/model name on the SD server "
                        "(default: auto-picked from the server's list)")
    p.add_argument("--check", action="store_true",
                   help="report which generation paths are available "
                        "right now (server / local driver / fake) and "
                        "exit")
    a = p.parse_args(argv)

    if a.check:
        return _cmd_art_sd_check(a.server)
    if not a.prompt:
        p.error("--prompt is required unless --check")

    from py16 import artgen

    style = artgen.STYLES[a.style]
    model = a.model or style["model"]
    size = a.size if a.size is not None else style["size"]
    out_format = (a.out_format or style.get("out_format")
                  or ("p16img" if a.style == "icon" else "sheet"))

    if a.frames < 1 or a.frames > 32:
        print("py16 art sd: --frames must be 1..32", file=sys.stderr)
        return 2
    if a.seed < 0:
        print("py16 art sd: --seed must be >= 0", file=sys.stderr)
        return 2
    if a.steps < 1:
        print("py16 art sd: --steps must be >= 1", file=sys.stderr)
        return 2
    if not a.fps > 0:
        print("py16 art sd: --fps must be > 0", file=sys.stderr)
        return 2
    if not 1 <= size <= 256:
        print("py16 art sd: --size must be 1..256", file=sys.stderr)
        return 2
    if out_format in ("sheet", "cart") and size % 8:
        print("py16 art sd: --size must be a multiple of 8 for "
              "sheet/cart output", file=sys.stderr)
        return 2

    if model == "fake" and a.backend in ("subprocess", "server"):
        print("py16 art sd: --model fake requires --backend fake "
              "(the fake model is not an SD backend)", file=sys.stderr)
        return 2

    if a.anchor == "pose" and not a.driving:
        print("py16 art sd: --anchor pose requires --driving "
              "(one or more pose image paths)", file=sys.stderr)
        return 2

    # ---- backend: three EQUAL paths, no silent fallback to fake art ----
    # (--model fake explicitly asks for fake art: auto pins fake.)
    if a.backend == "fake" or model == "fake":
        backend = artgen.FakeBackend()
    else:
        try:
            backend = artgen.pick_backend(
                kind=a.backend, server_url=a.server,
                checkpoint=a.checkpoint)
        except (RuntimeError, ValueError) as e:
            print(f"py16 art sd: {e}", file=sys.stderr)
            return 1

    request = {
        "model": model, "prompt": a.prompt, "negative": a.negative,
        "width": size, "height": size, "frames": a.frames,
        "seed": a.seed, "steps": a.steps, "cfg": a.cfg,
        "anchor": a.anchor,
    }
    if a.driving:            # optional key: only when provided (non-empty)
        request["driving"] = list(a.driving)
    if a.frame_suffix is not None:   # optional: overrides the legacy suffix
        request["frame_suffix"] = a.frame_suffix
    if a.denoise is not None:        # optional: overrides anchor defaults
        request["denoise"] = a.denoise

    write_cart = (out_format == "cart") or (a.cart_out is not None)
    anim = a.anim if a.anim else ("walk" if write_cart and a.frames > 1
                                  else None)

    try:
        frames, chosen, scores = artgen.generate_candidates(
            request, backend=backend, keep_bg=a.keep_bg,
            candidates=a.candidates)
        paths = {}
        if out_format == "sheet":
            artgen.write_sheet_png(frames, a.out, size=size)
            paths["out"] = os.path.abspath(a.out)
        elif out_format == "p16img":
            artgen.write_p16img(frames[0], a.out)
            paths["out"] = os.path.abspath(a.out)
        elif out_format == "p16canvas":
            artgen.write_p16canvas(frames[0], a.out)
            paths["out"] = os.path.abspath(a.out)
        if write_cart:
            from py16 import cart as cart_mod
            cart_path = a.cart_out or "game.p16"
            artgen.write_cart(frames, cart_path, anim_name=anim,
                              fps=a.fps, size=size)
            paths["cart"] = os.path.abspath(cart_path)
            paths["sheet"] = os.path.abspath(
                cart_mod.sheet_sidecar_path(cart_path))
    except (RuntimeError, ValueError) as e:
        print(f"py16 art sd: {e}", file=sys.stderr)
        return 1

    summary = {"ok": True, "frames": len(frames),
               "paths": paths, "anim": anim}
    if a.candidates > 1:
        summary["candidates"] = a.candidates
        summary["chosen"] = chosen
        summary["scores"] = [round(s, 3) for s in scores]
    print(json.dumps(summary))
    return 0


def _cmd_art(argv):
    if argv and argv[0] == "sd":
        return _cmd_art_sd(argv[1:])
    print("usage: py16 art sd [options] (art subcommands: sd)",
          file=sys.stderr)
    return 2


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
    if args and args[0] == "art":
        sys.exit(_cmd_art(args[1:]))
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
