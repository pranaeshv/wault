"""Phase 1 - Core feature extraction.

Runs MediaPipe FaceLandmarker (Tasks API) over a video and emits a per-frame
table of:
    frame, t_sec, face_detected, ear, mar, head_pitch_deg,
    eye_closed, blink, microsleep_candidate, landmark_quality, brightness,
    bs_eyeblink, bs_jawopen        (blendshape cross-checks, validation only)

Design notes
------------
* EAR (eye-aspect-ratio) and MAR (mouth-aspect-ratio) are computed
  geometrically from landmark coordinates, NOT from MediaPipe blendshapes, so
  every downstream decision is transparent and auditable. The blendshape
  columns are emitted only as an independent cross-check during validation.
* "Eye closed" is decided against a per-clip calibrated baseline (see config),
  because absolute EAR depends on face size / camera distance. Calibration uses
  the whole clip, which is fine: this is an OFFLINE labeller, not real-time.
* Head pitch comes from the facial transformation matrix (cleaner than
  solvePnP). Sign convention: positive pitch = head tilted DOWN (nod).

Usage:
    python -m src.camera_features data/sample_input/face_clip.mp4 \
        -o data/sample_output/face_clip_frames.csv
"""
from __future__ import annotations

import argparse
import math
import os
import sys

import cv2
import numpy as np
import pandas as pd

import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

from . import config as C

MODEL_PATH = os.path.join(os.path.dirname(__file__), "..", "models", "face_landmarker.task")


# ---------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------
def _pt(landmarks, idx, w, h):
    lm = landmarks[idx]
    return np.array([lm.x * w, lm.y * h], dtype=np.float64)


def _ear(landmarks, eye, w, h):
    """Eye-aspect-ratio = (|p2-p6| + |p3-p5|) / (2*|p1-p4|)."""
    p1, p2, p3, p4, p5, p6 = (_pt(landmarks, i, w, h) for i in eye)
    v = np.linalg.norm(p2 - p6) + np.linalg.norm(p3 - p5)
    hdist = np.linalg.norm(p1 - p4)
    if hdist < 1e-6:
        return np.nan
    return v / (2.0 * hdist)


def _mar(landmarks, w, h):
    """Mouth-aspect-ratio = vertical lip gap / mouth width."""
    top = _pt(landmarks, C.MOUTH_TOP, w, h)
    bot = _pt(landmarks, C.MOUTH_BOTTOM, w, h)
    left = _pt(landmarks, C.MOUTH_LEFT, w, h)
    right = _pt(landmarks, C.MOUTH_RIGHT, w, h)
    width = np.linalg.norm(left - right)
    if width < 1e-6:
        return np.nan
    return np.linalg.norm(top - bot) / width


def _pitch_deg(matrix):
    """Extract pitch (x-axis rotation) from a 4x4 facial transform matrix.
    Positive = head down. Returns NaN if matrix missing."""
    if matrix is None:
        return np.nan
    R = np.array(matrix)[:3, :3]
    # pitch about camera x-axis
    sy = math.sqrt(R[0, 0] ** 2 + R[1, 0] ** 2)
    if sy < 1e-6:
        pitch = math.atan2(-R[1, 2], R[1, 1])
    else:
        pitch = math.atan2(R[2, 1], R[2, 2])
    deg = math.degrees(pitch)
    # Normalise so that looking straight ahead ~ 0; the model frame has the
    # face looking down the -z axis, giving ~180deg; fold to [-90, 90].
    if deg > 90:
        deg -= 180
    elif deg < -90:
        deg += 180
    return deg


def _face_bbox_fraction(landmarks):
    xs = [lm.x for lm in landmarks]
    ys = [lm.y for lm in landmarks]
    return max(1e-6, (max(xs) - min(xs)) * (max(ys) - min(ys)))


def _blendshape(result, name):
    if not result.face_blendshapes:
        return np.nan
    for cat in result.face_blendshapes[0]:
        if cat.category_name == name:
            return cat.score
    return np.nan


# ---------------------------------------------------------------------------
# Main extraction
# ---------------------------------------------------------------------------
def extract(video_path: str) -> pd.DataFrame:
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"Model not found at {MODEL_PATH}. Run scripts/download_model.sh"
        )
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0

    options = vision.FaceLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=vision.RunningMode.VIDEO,
        num_faces=1,
        output_face_blendshapes=True,
        output_facial_transformation_matrixes=True,
        min_face_detection_confidence=0.5,
        min_face_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    rows = []
    frame_idx = 0
    with vision.FaceLandmarker.create_from_options(options) as landmarker:
        while True:
            ok, frame_bgr = cap.read()
            if not ok:
                break
            h, w = frame_bgr.shape[:2]
            t_sec = frame_idx / fps
            ts_ms = int(t_sec * 1000)
            rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            brightness = float(np.mean(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)) / 255.0)

            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            result = landmarker.detect_for_video(mp_img, ts_ms)

            if result.face_landmarks:
                lm = result.face_landmarks[0]
                ear = np.nanmean([_ear(lm, C.RIGHT_EYE, w, h), _ear(lm, C.LEFT_EYE, w, h)])
                mar = _mar(lm, w, h)
                matrix = (result.facial_transformation_matrixes[0]
                          if result.facial_transformation_matrixes else None)
                pitch = _pitch_deg(matrix)
                size = _face_bbox_fraction(lm)
                # quality proxy: face must be reasonably sized AND well-lit
                size_factor = min(1.0, size / 0.06)
                bright_factor = min(1.0, max(0.0, (brightness - 0.10) / 0.30))
                quality = float(np.clip(0.5 * size_factor + 0.5 * bright_factor, 0, 1))
                rows.append(dict(
                    frame=frame_idx, t_sec=round(t_sec, 4), face_detected=1,
                    ear=ear, mar=mar, head_pitch_deg=pitch,
                    landmark_quality=round(quality, 4), brightness=round(brightness, 4),
                    bs_eyeblink=round(np.nanmean([_blendshape(result, "eyeBlinkLeft"),
                                                  _blendshape(result, "eyeBlinkRight")]), 4),
                    bs_jawopen=round(_blendshape(result, "jawOpen"), 4),
                ))
            else:
                rows.append(dict(
                    frame=frame_idx, t_sec=round(t_sec, 4), face_detected=0,
                    ear=np.nan, mar=np.nan, head_pitch_deg=np.nan,
                    landmark_quality=0.0, brightness=round(brightness, 4),
                    bs_eyeblink=np.nan, bs_jawopen=np.nan,
                ))
            frame_idx += 1
    cap.release()

    df = pd.DataFrame(rows)
    df = _calibrate_and_detect(df, fps)
    return df


def _calibrate_and_detect(df: pd.DataFrame, fps: float) -> pd.DataFrame:
    """Per-clip calibration of the eye-closed threshold, then blink /
    microsleep event detection. Offline two-pass is acceptable here."""
    valid_ear = df.loc[df["face_detected"] == 1, "ear"].dropna()
    if len(valid_ear) >= 10:
        ear_open = np.percentile(valid_ear, C.EAR_OPEN_PERCENTILE)
    else:
        ear_open = 0.30  # fallback if face barely seen
    closed_thresh = ear_open * C.EAR_CLOSED_FRACTION

    df["eye_closed"] = ((df["face_detected"] == 1) & (df["ear"] < closed_thresh)).astype(int)

    # Detect contiguous closed runs -> blink vs microsleep candidate.
    df["blink"] = 0
    df["microsleep_candidate"] = 0
    min_blink_f = max(1, int(C.BLINK_MIN_S * fps))
    max_blink_f = max(1, int(C.BLINK_MAX_S * fps))
    micro_f = max(1, int(C.MICROSLEEP_S * fps))

    closed = df["eye_closed"].values
    i = 0
    n = len(closed)
    while i < n:
        if closed[i] == 1:
            j = i
            while j < n and closed[j] == 1:
                j += 1
            run = j - i
            if min_blink_f <= run <= max_blink_f:
                df.iat[i, df.columns.get_loc("blink")] = 1
            if run >= micro_f:
                df.iloc[i:j, df.columns.get_loc("microsleep_candidate")] = 1
            i = j
        else:
            i += 1

    df.attrs["ear_open"] = float(ear_open)
    df.attrs["closed_thresh"] = float(closed_thresh)
    df.attrs["fps"] = float(fps)
    return df


def main(argv=None):
    ap = argparse.ArgumentParser(description="Per-frame fatigue feature extraction")
    ap.add_argument("video")
    ap.add_argument("-o", "--out", default="data/sample_output/frames.csv")
    args = ap.parse_args(argv)

    df = extract(args.video)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    df.to_csv(args.out, index=False)

    fps = df.attrs.get("fps", float("nan"))
    print(f"frames           : {len(df)}")
    print(f"fps              : {fps}")
    print(f"face-detected    : {int(df['face_detected'].sum())} "
          f"({100*df['face_detected'].mean():.1f}%)")
    print(f"EAR open baseline: {df.attrs.get('ear_open'):.3f}  "
          f"closed<{df.attrs.get('closed_thresh'):.3f}")
    print(f"blinks           : {int(df['blink'].sum())}")
    print(f"microsleep frames: {int(df['microsleep_candidate'].sum())}")
    print(f"mean EAR / MAR   : {df['ear'].mean():.3f} / {df['mar'].mean():.3f}")
    print(f"pitch range      : {df['head_pitch_deg'].min():.1f}..{df['head_pitch_deg'].max():.1f} deg")
    print(f"wrote            : {args.out}")
    return df


if __name__ == "__main__":
    main()
