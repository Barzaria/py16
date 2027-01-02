#!/usr/bin/env python3
"""Semantic gait + pose-readability probe (process step 9 input).

Runs in the ComfyUI venv (onnxruntime + custom_controlnet_aux live
there; the engine venv has neither):

    /mnt/1TBInstalledDrive/ComfyUI/.venv/bin/python \
        spikes/pose_gait_probe.py            # reads JSON on stdin

stdin  {"human":  {"setName": [frame, ...], ...},
        "animal": {"setName": [frame, ...], ...}}
stdout {"human":  {"setName": {"detected": bool, "kps": [n...],
                               "gait": float, "max_travel": float,
                               "scale": float}}, ...}

Method per frame: sprite frames are 16-64px kawaii art that NO
detector accepts (yolox wants photo humans/animals - verified: 0
detections both families).  So bypass the detector: take the alpha
silhouette bbox, composite on white at 512px, feed the bbox straight
to the pose estimator.  Human joints = DWPose dw-ll_ucoco (133 kps,
COCO-18 subset used); animal joints = RTMPose ap10k (17 kps).

Gait = mean over joints (confident in >= 1 pair) of
max consecutive-pair travel / body-diagonal scale.  Frozen pose ~0
(measured: 0.014 on a static pair), real stride swings ankles far.
A set with < 3 confident joints in any frame reports detected=false
-> caller falls back to silhouette articulation and says so.
"""
import contextlib
import json
import sys

import numpy as np
from PIL import Image

DW_DET = "/mnt/1TBInstalledDrive/pixel-art-models/dwpose/yolox_l.onnx"
DW_POSE = "/mnt/1TBInstalledDrive/pixel-art-models/dwpose/dw-ll_ucoco_384.onnx"
AN_POSE = "/mnt/1TBInstalledDrive/pixel-art-models/animalpose/rtmpose-m_ap10k_256.onnx"
MIN_SCORE = 0.3
MIN_KPS = 3
# OpenPose body-18 order: wrists 4,7; ankles 10,13.  ap10k: paws
# 7,10,13,16.  Gait = extremity travel; that is what walking means.
EXTREMITIES_HUMAN = frozenset((4, 7, 10, 13))
EXTREMITIES_ANIMAL = frozenset((7, 10, 13, 16))


def load_frame(path):
    """RGBA sprite -> (image, alpha-bbox) on a white 512 canvas."""
    im = Image.open(path).convert("RGBA")
    W, H = im.size
    a = np.array(im.getchannel("A"))
    ys, xs = np.nonzero(a)
    if len(xs) == 0:
        return None, None
    x0, y0, x1, y1 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
    S = 512
    flat = Image.new("RGB", (S, S), (255, 255, 255))
    big = im.resize((S, S), Image.NEAREST)
    flat.paste(big, (0, 0), big)
    sx, sy = S / W, S / H
    bbox = np.array([[x0 * sx, y0 * sy, x1 * sx, y1 * sy]], dtype=np.float32)
    return np.array(flat), bbox


def measure(pose_sess, pose_size, dtype, paths, body_kps=None):
    """Keypoint travel across a frame set -> metric dict.
    body_kps: count of leading BODY joints to measure (DWPose emits
    133 = 18 body + feet + face + hands; face joints never walk and
    dilute the mean - measure limbs only).  None = all joints."""
    frames = []
    kps_counts = []
    for p in paths:
        img, bbox = load_frame(p)
        if img is None:
            return {"detected": False, "kps": [0], "gait": 0.0,
                    "max_travel": 0.0, "scale": 0.0}
        from custom_controlnet_aux.dwpose.dw_onnx.cv_ox_pose import (
            inference_pose)
        kps, scores = inference_pose(pose_sess, bbox, img, pose_size,
                                     dtype=dtype)
        rec = np.concatenate((kps[0], scores[0][..., None]), axis=-1)
        frames.append(rec)
        kps_counts.append(int((rec[:, 2] >= MIN_SCORE).sum()))

    if any(n < MIN_KPS for n in kps_counts):
        return {"detected": False, "kps": kps_counts, "gait": 0.0,
                "max_travel": 0.0, "scale": 0.0}

    n = len(frames)
    scales = []
    for rec in frames:
        conf = rec[rec[:, 2] >= MIN_SCORE]
        scales.append(float(np.hypot(conf[:, 0].max() - conf[:, 0].min(),
                                     conf[:, 1].max() - conf[:, 1].min())))
    scale = max(scales) or 1.0

    nj = frames[0].shape[0] if not body_kps else min(body_kps,
                                                     frames[0].shape[0])
    # GAIT LIVES IN THE EXTREMITIES: wrists + ankles.  Mean travel
    # over all body joints dilutes real walking (a walking head
    # barely moves -> mean 0.11 on a real stride vs 0.02 static).
    # Extremity mean separates cleanly: static ~0.03, stride ~0.3.
    ext = (EXTREMITIES_HUMAN if body_kps == 18 else
           EXTREMITIES_ANIMAL if body_kps else range(nj))
    travels = []
    all_travels = []
    for j in range(nj):
        best = 0.0
        for t in range(n):
            a, b = frames[t][j], frames[(t + 1) % n][j]
            if a[2] >= MIN_SCORE and b[2] >= MIN_SCORE:
                best = max(best, float(np.hypot(a[0] - b[0], a[1] - b[1])))
        if best > 0:
            all_travels.append(best / scale)
        if best > 0 and j in ext:
            travels.append(best / scale)
    gait = float(np.mean(travels)) if travels else 0.0
    return {"detected": True, "kps": kps_counts,
            "gait": round(gait, 3),
            "max_travel": round(max(travels), 3) if travels else 0.0,
            "scale": round(scale, 1)}


def main():
    spec = json.load(sys.stdin)
    out = {}
    # custom_controlnet_aux prints model-cache chatter to STDOUT;
    # it would poison the JSON.  Send all library prints to stderr.
    with contextlib.redirect_stdout(sys.stderr):
        out = _measure_all(spec)
    json.dump(out, sys.stdout)
    return 0


def _measure_all(spec):
    out = {}

    if spec.get("human"):
        from custom_controlnet_aux.dwpose.wholebody import Wholebody
        from custom_controlnet_aux.dwpose.util import (
            guess_onnx_input_shape_dtype)
        wb = Wholebody(det_model_path=DW_DET, pose_model_path=DW_POSE)
        _, dt = guess_onnx_input_shape_dtype("dw-ll_ucoco_384.onnx")
        out["human"] = {name: measure(wb.pose, wb.pose_input_size, dt, ps,
                                      body_kps=18)  # skip face/hands
                        for name, ps in spec["human"].items()}

    if spec.get("animal"):
        from custom_controlnet_aux.dwpose.animalpose import AnimalPoseImage
        from custom_controlnet_aux.dwpose.util import (
            guess_onnx_input_shape_dtype)
        ap = AnimalPoseImage(det_model_path=DW_DET,
                             pose_model_path=AN_POSE,
                             torchscript_device="cpu")
        _, dt = guess_onnx_input_shape_dtype("rtmpose-m_ap10k_256.onnx")
        out["animal"] = {name: measure(ap.pose, ap.pose_input_size, dt, ps,
                                      body_kps=17)  # ap10k = all body
                         for name, ps in spec["animal"].items()}
    return out


if __name__ == "__main__":
    sys.exit(main())
