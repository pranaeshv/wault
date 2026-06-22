"""Fast self-contained tests for the deterministic core (windowing, stage
mapping, unknown layer, anchors). No video / MediaPipe needed -- we synthesise a
per-frame table, so this also documents the expected feature schema.

Run:  python -m pytest tests/  (or)  python tests/test_pipeline.py
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src import windowing, stage_map, config as C
from src import anchor_stub


def _frames(specs, fps=10.0):
    """specs: list of (duration_s, ear, mar, pitch, face) per segment."""
    rows, t = [], 0.0
    dt = 1.0 / fps
    for dur, ear, mar, pitch, face in specs:
        for _ in range(int(dur * fps)):
            rows.append(dict(frame=len(rows), t_sec=round(t, 4),
                             face_detected=face,
                             ear=ear if face else np.nan,
                             mar=mar if face else np.nan,
                             head_pitch_deg=pitch if face else np.nan,
                             landmark_quality=0.9 if face else 0.0,
                             brightness=0.6))
            t += dt
    df = pd.DataFrame(rows)
    # mimic camera_features calibration (open EAR ~0.30 here)
    ear_open = np.percentile(df.loc[df.face_detected == 1, "ear"].dropna(),
                             C.EAR_OPEN_PERCENTILE)
    closed_thresh = ear_open * C.EAR_CLOSED_FRACTION
    df["eye_closed"] = ((df.face_detected == 1) & (df.ear < closed_thresh)).astype(int)
    df["blink"] = 0
    df["microsleep_candidate"] = 0
    return df


def test_alert_window():
    df = _frames([(10, 0.30, 0.02, 0.0, 1)])          # eyes wide open
    win = windowing.aggregate(df, 10)
    lab = stage_map.label_window(win.iloc[0])
    assert lab["label"] == 0 and "alert" in lab["reason"]


def test_microsleep_window():
    # 9s open then 1s fully closed -> sustained closure >=0.5s -> stage 4
    df = _frames([(9, 0.30, 0.02, 0.0, 1), (1.0, 0.05, 0.02, 0.0, 1)])
    win = windowing.aggregate(df, 10)
    lab = stage_map.label_window(win.iloc[0])
    assert lab["label"] == 4
    assert "sustained eye-closure" in lab["reason"]


def test_nod_window():
    df = _frames([(9, 0.30, 0.02, 0.0, 1), (1.0, 0.30, 0.02, 25.0, 1)])
    win = windowing.aggregate(df, 10)
    lab = stage_map.label_window(win.iloc[0])
    assert lab["label"] == 4 and "nod-off" in lab["reason"]


def test_unknown_no_face():
    # face present <60% of the window -> unknown
    df = _frames([(3, 0.30, 0.02, 0.0, 1), (7, 0.30, 0.02, 0.0, 0)])
    win = windowing.aggregate(df, 10)
    lab = stage_map.label_window(win.iloc[0])
    assert lab["label"] == -1 and "unknown" in lab["reason"]


def test_reason_always_present():
    df = _frames([(10, 0.18, 0.02, 0.0, 1)])          # partial closures
    win = windowing.aggregate(df, 10)
    lab = stage_map.label_window(win.iloc[0])
    assert isinstance(lab["reason"], str) and len(lab["reason"]) > 10


def test_anchor_conflict_override(tmp_path=None):
    # camera confidently says alert; PVT says severe -> conflict override
    labels = pd.DataFrame([dict(window_id=0, start=0.0, end=30.0, label=0,
                                stage_name="alert", confidence=0.9,
                                reason="...")])
    windows = pd.DataFrame([dict(window_id=0, start=0.0, end=30.0, perclos=0.02)])
    apath = "tests/_anchors_tmp.csv"
    pd.DataFrame([dict(driver_id="D9", t_sec=15, type="pvt", value=16)]).to_csv(apath, index=False)
    out = anchor_stub.apply_anchors(labels, windows, apath, half_life_s=60)
    os.remove(apath)
    assert out.iloc[0]["label"] == 4 and out.iloc[0]["anchor_applied"] == 1


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    passed = 0
    for fn in fns:
        fn()
        print(f"PASS {fn.__name__}")
        passed += 1
    print(f"\n{passed}/{len(fns)} tests passed")
