# py16 agent-stack release — release notes

First release of the py16 fork with the Luna-class agent contract built in:
a GPL-3.0 16-bit fantasy console you can boot, step, inspect, snapshot and
mod programmatically — headless, deterministic, MCP-native.

> Status: **internal staging copy — nothing here is pushed or published.**
> The release tag (`vX.Y-agent`, per `MILESTONES.md`) is created by the
> release process, not by this file. Every external action is user-gated.

## What landed (M0–M6)

- **M0 — test ground floor** (`d59d280`, `1f90c8d`): pytest suite (unit +
  red-listed contract tests = the spec) and `tools/frame_hash.py`, the
  headless determinism probe.
- **M1 — headless CLI** (`81ee178`): `py16 run <cart> --headless --frames N
  --screenshot out.png`, exit 0/1/2 — CI-runnable carts, no window.
- **M2 — step API + determinism** (`290c55c`): `py16.step()` split out of
  `run()`, `py16.seed(n)`, `--hash`/`--hashes` — identical hash sequences
  across runs and processes.
- **M3 — strict machine** (`07ad5c5`): cart code strings execute in a
  sandbox (AST whitelist + stripped builtins at the single exec choke);
  `docs/cart_api.md` is the legal surface. Malicious carts fail closed.
- **M4 — serializable snapshots** (`a828d7c`): `py16.snapshot()`/`restore()`
  as JSON-safe machine state — exact-continuity save states across boots.
- **M5 — MCP server** (`dfcdc4f`): `python -m py16 mcp`, JSON-RPC 2.0 over
  stdio with the 9-method Luna surface (`boot`, `step`, `screenshot`,
  `state_get`, `state_set`, `input_inject`, `reset`, `snapshot`, `restore`)
  plus a real MCP tool layer; `tests/agent_contract.py` is the scripted
  acceptance client. Contract: `docs/agent_api.md`.
- **M6 — spec polish** (`be42cd9`): sprite priority band (flag bit 7),
  `pal_rgb(i, r, g, b)` custom-RGB palette, diffable `sheet.png` sidecar
  (loader-preferred) — the moddable cart artifact.

Suite at release: **128 passed, 0 xfailed** — the contract red list is
empty; every spec item is a permanent regression test.

## M7 — docs, modding proof, release staging

- `docs/modding.md` — how to mod a cart with data only (sheet.png sidecar,
  `pal_rgb`, map/flags JSON), and what is not data (sandboxed code strings).
- `examples/modding/` — TOXIC CAVERNS: a data-only total conversion of
  `examples/wiki/layered_rpg.py` (identical code string; palette, sheet,
  map and flag edits) with before/after screenshots and the exact edit
  table. The D2 "total conversion by data" worked example.
- `ai_cheatsheets/` refreshed for the post-M6 API surface; CI runs the
  agent-contract acceptance (`python tests/agent_contract.py`).

## Deferred: B1 (FM/wavetable) — waiver

B1 (FM/wavetable synthesis, the optional "Genesis flavor" of spec §2) is
**deferred by decision, waived 2026-12-30**: square/triangle/saw/noise
waveforms + ADSR + PWM pulse control + PCM sample slots (B2) cover the
SNES-class sound spec the console targets. Revisit only if a game needs FM.
The formal waiver is recorded in `RESEARCH.md` §8 (orchestrator).

## Provenance

- Copyright (C) 2026 Barzarian Scholars and contributors.
- Authored by **Barzarian Scholars**, 2026-12-30.
- License: **GPL-3.0** (`LICENSE`, inherited and retained).
- Built on **ProfPlanloz/py16 v1.2.1** (baseline `f2c954e`); upstream is
  unmodified GPL-3.0 work — every fork addition is a separate commit on
  top of the upstream history (`d59d280`..`be42cd9` + M7 docs).

## Distribution policy

- **NOT published to PyPI.** The `py-16` PyPI name belongs to upstream;
  this fork will not claim, shadow or squat it. Git distribution only
  (clone/fork) until a naming/distribution agreement is coordinated with
  upstream.
- No mirrors, releases, tags or store pages are created by this staging
  copy; those are external actions and remain **user-gated**.

## Upstream contribution plan

Every milestone is designed to land upstream as reviewable PRs to
`ProfPlanloz/py16` (tests + feature + docs per PR). **PRs are planned but
user-gated** — nothing has been sent to upstream; the user approves each
submission. If a PR is refused or stalls, GPL-3.0 permits continuing on
this fork; upstream merges are tracked opportunistically.
