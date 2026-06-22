"""Phase 5 helper - synthesise the documented in-cab failure modes from a clean
clip, so the unknown layer can be exercised without access to the gated NTHU-DDD
/ UTA-RLDD datasets (see docs/final_report.md, Evaluation).

Modes:
  night       : strong luminance cut + sensor noise (night / no-IR degradation)
  occlusion   : face leaves frame for ~40% of the clip (head turned to mirror,
                reaching for documents, out of frame)
  sunglasses  : opaque bar over the eye region (face still detects; eyelids do
                NOT) -- the deliberate FALSE-CONFIDENCE failure case.
"""
from __future__ import annotations

import argparse
import os

import cv2
import numpy as np

import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

from .camera_features import MODEL_PATH
from . import config as C


def _eye_band(landmarker, frame_bgr, ts_ms):
    """Return a y-band (y0,y1) covering both eyes, or None."""
    h, w = frame_bgr.shape[:2]
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    res = landmarker.detect_for_video(
        mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), ts_ms)
    if not res.face_landmarks:
        return None
    lm = res.face_landmarks[0]
    ys = [lm[i].y * h for i in (*C.RIGHT_EYE, *C.LEFT_EYE)]
    xs = [lm[i].x * w for i in (*C.RIGHT_EYE, *C.LEFT_EYE)]
    pad = 0.04 * h
    return (int(min(ys) - pad), int(max(ys) + pad),
            int(min(xs) - pad), int(max(xs) + pad))


def degrade(src, dst, mode):
    cap = cv2.VideoCapture(src)
    fps = cap.get(cv2.CAP_PROP_FPS) or 12.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(dst, fourcc, fps, (w, h))

    landmarker = None
    if mode == "sunglasses":
        options = vision.FaceLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=MODEL_PATH),
            running_mode=vision.RunningMode.VIDEO, num_faces=1)
        landmarker = vision.FaceLandmarker.create_from_options(options)

    idx = 0
    rng = np.random.default_rng(0)
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        ts = int(idx / fps * 1000)
        if mode == "night":
            fr = (fr.astype(np.float32) * 0.18).astype(np.uint8)
            noise = rng.normal(0, 12, fr.shape).astype(np.int16)
            fr = np.clip(fr.astype(np.int16) + noise, 0, 255).astype(np.uint8)
        elif mode == "occlusion":
            # face out of frame for the middle ~40%
            if 0.30 * n <= idx <= 0.70 * n:
                fr = np.full_like(fr, 30)
        elif mode == "sunglasses":
            band = _eye_band(landmarker, fr, ts)
            if band:
                y0, y1, x0, x1 = band
                cv2.rectangle(fr, (max(0, x0), max(0, y0)),
                              (min(w, x1), min(h, y1)), (10, 10, 10), -1)
        out.write(fr)
        idx += 1
    cap.release()
    out.release()
    if landmarker:
        landmarker.close()
    print(f"wrote {dst} ({mode}, {idx} frames)")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("--outdir", default="data/sample_input")
    ap.add_argument("--modes", nargs="+",
                    default=["night", "occlusion", "sunglasses"])
    args = ap.parse_args(argv)
    os.makedirs(args.outdir, exist_ok=True)
    for m in args.modes:
        degrade(args.src, os.path.join(args.outdir, f"degraded_{m}.mp4"), m)


if __name__ == "__main__":
    main()
