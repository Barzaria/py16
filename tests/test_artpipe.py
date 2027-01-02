"""Tests for py16.artpipe - the generic game-art pipeline.

The tool takes a MANIFEST (pure data: what to draw) and produces
layered, auditable art.  These tests use a toy manifest + fake
backend - no SD server needed.
"""
import os
import sys

import pytest
from PIL import Image

from py16 import artpipe


TOY_MANIFEST = '''
NAME = "toy"
ASSETS = [
    dict(name="ball", group="item", model="psd16", size_gen=16,
         size_out=16, seed=1, frames=["a red ball, pixel art"],
         fps=1),
    dict(name="walker", group="cat", model="sdxl", size_gen=16,
         size_out=16, seed=2, prompt="a red ball creature",
         neg="person", motion="a ball rolling", frames=2, fps=6,
         anchor_candidates=1),
]
ENDINGS = []
'''


class FakeBackend:
    """Deterministic 'SD server': flat-color squares."""

    def render(self, req):
        n = int(req.get("frames", 1))
        return [Image.new("RGB", (64, 64), (200, 40, 40))
                for _ in range(n)]

    def render_video(self, req):
        n = int(req["length"])
        return [Image.new("RGB", (64, 64), (200, 40, 40))
                for _ in range(n)]


@pytest.fixture
def toy(tmp_path):
    p = tmp_path / "manifest.py"
    p.write_text(TOY_MANIFEST)
    return artpipe.load_manifest(str(p))


def test_load_manifest_requires_assets(tmp_path):
    p = tmp_path / "bad.py"
    p.write_text("ASSETS = []")
    with pytest.raises(ValueError):
        artpipe.load_manifest(str(p))


def test_pipeline_layers_differ_by_model(toy):
    static = [n for n, _ in artpipe.pipeline_for(toy.ASSETS[0])]
    video = [n for n, _ in artpipe.pipeline_for(toy.ASSETS[1])]
    assert static[:2] == ["sd_cands", "sd_pick"]
    assert video[:4] == ["keyframe_cands", "keyframe",
                         "clip_raw", "sampled"]
    assert static[-1] == video[-1] == "final"


def test_run_pipeline_produces_final_frames(toy):
    for spec in toy.ASSETS:
        frames = artpipe.run_pipeline(spec, FakeBackend())
        fr = spec.get("frames", 1)
        n = fr if isinstance(fr, int) else len(fr)
        assert len(frames) == n
        assert frames[0].size == (spec["size_out"], spec["size_out"])


def test_negs_merge_into_request(tmp_path, toy, monkeypatch):
    artpipe._set_paths(str(tmp_path / "assets"))
    os.makedirs(artpipe.NEG_DIR, exist_ok=True)
    with open(os.path.join(artpipe.NEG_DIR, "ball.json"), "w") as f:
        f.write('["potion"]')
    req = artpipe._request(toy.ASSETS[0], frames=1, seed=1,
                           prompt="x")
    assert "potion" in req["negative"]


def test_paths_follow_manifest(tmp_path):
    artpipe._set_paths(str(tmp_path / "assets"))
    assert artpipe.FRAMES_DIR.endswith("_frames")
    assert artpipe.NEG_DIR.endswith("_negs")
