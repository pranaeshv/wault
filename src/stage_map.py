"""Phase 3 + 4 - Stage mapping with defensible reasons, and the
confidence / unknown layer.

For each window we emit: window_id, start, end, label, stage_name,
confidence, reason.

Rules (in priority order)
-------------------------
1. UNKNOWN (label -1) if the camera could not read the eyes:
     * face detected in < MIN_FACE_FRACTION of frames (sunglasses, occlusion,
       out of frame, head fully turned to the mirror), OR
     * mean landmark quality < LOW_QUALITY_FRACTION (night glare, vibration).
   An honest unknown is preferred over a wrong label.
2. Stage 4 (microsleep risk) if there is >=1 sustained closure (>=0.5 s) OR a
   clear head nod-off -- these are high-signal events that override the PERCLOS
   band.
3. Otherwise map PERCLOS onto the literature bands (config.PERCLOS_BANDS).

Confidence in [0,1] is built from face coverage and landmark quality, then
downgraded when the window sits on a band boundary (ambiguous) or quality is
marginal. A window counts toward "confident coverage" if confidence >=
CONF_CONFIDENT.
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import pandas as pd

from . import config as C

CONF_CONFIDENT = 0.60   # at/above this, a labelled window is "confident"
BOUNDARY_EPS = 0.02     # PERCLOS this close to a band edge -> ambiguous


def _perclos_stage(perclos: float):
    for label, lo, hi in C.PERCLOS_BANDS:
        if lo <= perclos < hi:
            return label, lo, hi
    # at/above the top band floor -> severe (stage 3 cap)
    return 3, C.PERCLOS_STAGE3_FLOOR, 1.01


def _near_boundary(perclos: float) -> bool:
    edges = [hi for (_, lo, hi) in C.PERCLOS_BANDS]
    return any(abs(perclos - e) <= BOUNDARY_EPS for e in edges)


def label_window(w: pd.Series) -> dict:
    face_frac = float(w["face_fraction"])
    quality = float(w["mean_quality"])
    perclos = float(w["perclos"]) if not pd.isna(w["perclos"]) else np.nan

    # ---- 1. unknown gate ----------------------------------------------------
    if face_frac < C.MIN_FACE_FRACTION:
        return dict(
            label=-1, stage_name=C.STAGE_NAMES[-1], confidence=round(face_frac, 3),
            reason=(f"face detected in only {face_frac*100:.0f}% of frames "
                    f"(<{C.MIN_FACE_FRACTION*100:.0f}% required: sunglasses / "
                    f"occlusion / out of frame); eyelids unreadable -> unknown"))
    if quality < C.LOW_QUALITY_FRACTION or np.isnan(perclos):
        return dict(
            label=-1, stage_name=C.STAGE_NAMES[-1], confidence=round(quality, 3),
            reason=(f"mean landmark quality {quality:.2f} "
                    f"(<{C.LOW_QUALITY_FRACTION:.2f}: night glare / vibration / "
                    f"poor light); landmarks unreliable -> unknown"))

    # ---- base confidence from coverage + quality ----------------------------
    conf = 0.5 * face_frac + 0.5 * min(1.0, quality)

    micro = int(w["microsleep_count"])
    nods = int(w["nod_count"])
    yawns = int(w["yawn_count"])
    max_clos = float(w["max_closure_s"])
    blink_rate = float(w["blink_rate"])

    # ---- 2. stage 4: sustained closures or nod-offs -------------------------
    if micro > 0 or nods > 0:
        bits = []
        if micro > 0:
            bits.append(f"{micro} sustained eye-closure(s) >="
                        f"{C.MICROSLEEP_S}s (max {max_clos:.1f}s)")
        if nods > 0:
            bits.append(f"{nods} head nod-off(s) (pitch>={C.NOD_PITCH_DEG:.0f} deg)")
        reason = (f"{' and '.join(bits)} with PERCLOS {perclos:.2f} "
                  f"-> microsleep risk")
        # high-signal event: confidence stays governed by quality only
        if quality < C.QUALITY_DOWNGRADE:
            conf *= 0.9
        return dict(label=4, stage_name=C.STAGE_NAMES[4],
                    confidence=round(float(np.clip(conf, 0, 1)), 3), reason=reason)

    # ---- 3. PERCLOS bands ---------------------------------------------------
    label, lo, hi = _perclos_stage(perclos)
    open_pct = (1.0 - perclos) * 100.0
    extra = []
    if yawns > 0:
        extra.append(f"{yawns} yawn(s)")
    if blink_rate > 0:
        extra.append(f"blink rate {blink_rate:.0f}/min")
    extra_s = ("; " + ", ".join(extra)) if extra else ""
    reason = (f"PERCLOS {perclos:.2f} in [{lo:.2f},{hi:.2f}) "
              f"(eyes open ~{open_pct:.0f}% of frames){extra_s} "
              f"-> {C.STAGE_NAMES[label]}")

    # ---- 4. confidence downgrades ------------------------------------------
    if quality < C.QUALITY_DOWNGRADE:
        conf *= 0.85
        reason += f" [conf down: quality {quality:.2f}]"
    if _near_boundary(perclos):
        conf -= 0.15
        reason += f" [conf down: PERCLOS near band edge]"

    return dict(label=int(label), stage_name=C.STAGE_NAMES[label],
                confidence=round(float(np.clip(conf, 0, 1)), 3), reason=reason)


def map_windows(win: pd.DataFrame) -> pd.DataFrame:
    recs = []
    for _, w in win.iterrows():
        res = label_window(w)
        recs.append(dict(
            window_id=int(w["window_id"]),
            start=float(w["start"]), end=float(w["end"]),
            label=res["label"], stage_name=res["stage_name"],
            confidence=res["confidence"], reason=res["reason"],
        ))
    return pd.DataFrame(recs)


def coverage_report(labels: pd.DataFrame) -> dict:
    n = len(labels)
    unknown = int((labels["label"] == -1).sum())
    confident = int(((labels["label"] != -1) &
                     (labels["confidence"] >= CONF_CONFIDENT)).sum())
    low_conf = int(((labels["label"] != -1) &
                    (labels["confidence"] < CONF_CONFIDENT)).sum())
    return dict(
        windows=n, unknown=unknown,
        confident=confident, low_confidence=low_conf,
        confident_coverage=round(confident / n, 3) if n else 0.0,
        unknown_fraction=round(unknown / n, 3) if n else 0.0,
    )


def main(argv=None):
    ap = argparse.ArgumentParser(description="Map windows to fatigue stages")
    ap.add_argument("windows_csv")
    ap.add_argument("-o", "--out", default="data/sample_output/labels.csv")
    ap.add_argument("--json", default="data/sample_output/labels.json")
    args = ap.parse_args(argv)

    win = pd.read_csv(args.windows_csv)
    labels = map_windows(win)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    labels.to_csv(args.out, index=False)
    labels.to_json(args.json, orient="records", indent=2)

    rep = coverage_report(labels)
    print(labels.to_string(index=False))
    print()
    print("=== coverage ===")
    for k, v in rep.items():
        print(f"  {k:20s}: {v}")
    print(f"wrote {args.out} and {args.json}")
    return labels


if __name__ == "__main__":
    main()
