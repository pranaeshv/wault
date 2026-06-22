"""Phase 2 - Windowing and PERCLOS.

Aggregates the per-frame table from camera_features into per-window measures:
    PERCLOS, blink_rate, mean_blink_dur_s, yawn_count, nod_count,
    microsleep_count, max_closure_s, face_fraction, mean_quality.

The pilot uses 30-minute windows (config.PILOT_WINDOW_S). Test clips are short,
so window length is a parameter -- THE AGGREGATION LOGIC IS IDENTICAL at any
length. PERCLOS is the literature measure: fraction of (face-detected) frames in
which the eyes are >=80% closed.

Events (blinks, microsleeps, yawns, nods) are detected once over the whole clip
as contiguous runs and binned into the window in which each run STARTS, so a run
straddling a boundary is counted once.
"""
from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd

from . import config as C


def _runs(mask: np.ndarray):
    """Yield (start_idx, end_idx_exclusive) for each contiguous True run."""
    i, n = 0, len(mask)
    while i < n:
        if mask[i]:
            j = i
            while j < n and mask[j]:
                j += 1
            yield i, j
            i = j
        else:
            i += 1


def _infer_fps(df: pd.DataFrame) -> float:
    dt = np.median(np.diff(df["t_sec"].values))
    return float(1.0 / dt) if dt > 0 else 25.0


def aggregate(df: pd.DataFrame, window_s: float) -> pd.DataFrame:
    fps = _infer_fps(df)
    t = df["t_sec"].values
    df = df.copy()
    df["window_id"] = (t // window_s).astype(int)

    # --- detect events globally, tag each with its start window ---------------
    face = df["face_detected"].values == 1
    closed = (df["eye_closed"].values == 1)
    mar = df["mar"].values
    pitch = df["head_pitch_deg"].values

    blink_events, micro_events = [], []
    for a, b in _runs(closed):
        dur = (t[b - 1] - t[a]) + 1.0 / fps
        win = int(t[a] // window_s)
        if C.BLINK_MIN_S <= dur <= C.BLINK_MAX_S:
            blink_events.append((win, dur))
        if dur >= C.MICROSLEEP_S:
            micro_events.append((win, dur))

    yawn_events = []
    mar_mask = np.nan_to_num(mar, nan=0.0) >= C.MAR_YAWN
    for a, b in _runs(mar_mask):
        dur = (t[b - 1] - t[a]) + 1.0 / fps
        if dur >= C.YAWN_MIN_S:
            yawn_events.append((int(t[a] // window_s), dur))

    nod_events = []
    nod_mask = np.nan_to_num(pitch, nan=0.0) >= C.NOD_PITCH_DEG
    for a, b in _runs(nod_mask):
        dur = (t[b - 1] - t[a]) + 1.0 / fps
        if dur >= C.NOD_MIN_S:
            nod_events.append((int(t[a] // window_s), dur))

    # --- per-window aggregation ----------------------------------------------
    out = []
    for win, g in df.groupby("window_id"):
        n = len(g)
        n_face = int((g["face_detected"] == 1).sum())
        face_frac = n_face / n if n else 0.0
        gface = g[g["face_detected"] == 1]
        n_closed = int((gface["eye_closed"] == 1).sum())
        perclos = (n_closed / n_face) if n_face else np.nan

        w_blinks = [d for (wi, d) in blink_events if wi == win]
        w_micro = [d for (wi, d) in micro_events if wi == win]
        w_yawn = [d for (wi, d) in yawn_events if wi == win]
        w_nod = [d for (wi, d) in nod_events if wi == win]
        dur_min = (g["t_sec"].iloc[-1] - g["t_sec"].iloc[0] + 1.0 / fps) / 60.0

        out.append(dict(
            window_id=int(win),
            start=round(float(g["t_sec"].iloc[0]), 3),
            end=round(float(g["t_sec"].iloc[-1] + 1.0 / fps), 3),
            n_frames=n,
            face_fraction=round(face_frac, 4),
            mean_quality=round(float(gface["landmark_quality"].mean()) if n_face else 0.0, 4),
            mean_brightness=round(float(g["brightness"].mean()), 4),
            perclos=round(perclos, 4) if not np.isnan(perclos) else np.nan,
            blink_rate=round(len(w_blinks) / dur_min, 2) if dur_min > 0 else 0.0,
            mean_blink_dur_s=round(float(np.mean(w_blinks)), 4) if w_blinks else 0.0,
            yawn_count=len(w_yawn),
            nod_count=len(w_nod),
            microsleep_count=len(w_micro),
            max_closure_s=round(max(w_micro), 3) if w_micro else round(
                max([d for (wi, d) in blink_events if wi == win], default=0.0), 3),
        ))
    return pd.DataFrame(out).sort_values("window_id").reset_index(drop=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Aggregate per-frame features into windows")
    ap.add_argument("frames_csv")
    ap.add_argument("-o", "--out", default="data/sample_output/windows.csv")
    ap.add_argument("-w", "--window-s", type=float, default=C.DEFAULT_TEST_WINDOW_S)
    args = ap.parse_args(argv)

    df = pd.read_csv(args.frames_csv)
    win = aggregate(df, args.window_s)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    win.to_csv(args.out, index=False)
    print(f"window length    : {args.window_s}s  "
          f"(pilot uses {C.PILOT_WINDOW_S}s, identical logic)")
    print(f"windows          : {len(win)}")
    print(win[["window_id", "start", "end", "perclos", "blink_rate",
               "yawn_count", "nod_count", "microsleep_count",
               "face_fraction", "mean_quality"]].to_string(index=False))
    print(f"wrote            : {args.out}")
    return win


if __name__ == "__main__":
    main()
