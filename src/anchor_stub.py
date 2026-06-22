"""Phase 6 - Anchor layer (DESIGNED STUB).

The camera measures *behaviour* (eyelids, head). It cannot see a "blank starer":
a driver whose eyes are open and head is up while vigilance has collapsed. It
also uses population-default PERCLOS thresholds that are not tuned to an
individual. The ANCHOR layer fixes both, using sparse, high-trust ground-truth
probes taken at scheduled breaks:

  * PVT  (Psychomotor Vigilance Task): a 3-5 min reaction-time test; the number
    of LAPSES (RT > 500 ms) is a gold-standard objective fatigue measure.
  * KSS  (Karolinska Sleepiness Scale): a 1-9 self-report.

This module is a STUB: it ingests *simulated* anchors and shows two mechanisms.
It is intentionally small. The real version would persist per-driver state and
validate the mapping against on-road incidents.

Mechanism 1 - per-driver threshold recalibration
    If a driver's PVT/KSS at a break says "moderately drowsy" but the camera
    PERCLOS for the surrounding window is low, that driver's eyelids run "tight"
    -- their personal PERCLOS bands should shift DOWN so the same drowsiness
    trips a higher stage next time. We nudge a per-driver PERCLOS scale factor.

Mechanism 2 - override of a low-confidence camera label
    For any window near an anchor in time, if the camera label is LOW CONFIDENCE
    or UNKNOWN, the anchor's stage wins (and the reason records that). A
    high-confidence camera label is NOT overridden by a distant anchor -- the
    camera is the continuous signal; the anchor only rescues the weak spots.

Input CSV columns: driver_id, t_sec, type(pvt|kss), value
    value = PVT lapse count, or KSS score (1-9).
"""
from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd

from . import config as C
from . import stage_map

# Anchor influence window: an anchor speaks for +/- this many seconds of shift.
ANCHOR_HALF_LIFE_S = 15 * 60
# Below this camera confidence, an anchor may override the camera label.
OVERRIDE_BELOW_CONF = 0.55
# A gold-standard anchor disagreeing by >= this many stages overrides EVEN a
# high-confidence camera label -- this catches the false-confidence failures
# (e.g. sunglasses read as "alert") that the camera cannot self-detect.
CONFLICT_STAGE_GAP = 2


def anchor_to_stage(row) -> int:
    """Map a single PVT/KSS reading to a fatigue stage 0-4."""
    if row["type"] == "kss":
        kss = float(row["value"])
        # KSS 1-3 alert, 4-5 mild, 6-7 moderate, 8 severe, 9 microsleep-risk
        return (0 if kss <= 3 else 1 if kss <= 5 else
                2 if kss <= 7 else 3 if kss < 9 else 4)
    # PVT lapses: 0-1 alert, 2-4 mild, 5-9 moderate, 10-14 severe, 15+ microsleep
    lap = float(row["value"])
    return (0 if lap <= 1 else 1 if lap <= 4 else
            2 if lap <= 9 else 3 if lap <= 14 else 4)


def recalibrate_driver_scale(anchors: pd.DataFrame, windows: pd.DataFrame) -> dict:
    """Mechanism 1: return per-driver PERCLOS scale factors.
    scale > 1  => eyelids run 'tight', shift bands down (more sensitive)."""
    scales = {}
    for drv, g in anchors.groupby("driver_id"):
        ratios = []
        for _, a in g.iterrows():
            anchor_stage = anchor_to_stage(a)
            near = windows[(windows["start"] <= a["t_sec"]) &
                           (windows["end"] >= a["t_sec"])]
            if near.empty or pd.isna(near.iloc[0]["perclos"]):
                continue
            perclos = float(near.iloc[0]["perclos"])
            # expected PERCLOS at the anchor-implied stage (band midpoint)
            band = next((b for b in C.PERCLOS_BANDS if b[0] == anchor_stage), None)
            if band is None:
                continue
            expected = (band[1] + band[2]) / 2
            if perclos > 1e-3:
                ratios.append(expected / perclos)
        scales[drv] = float(np.clip(np.median(ratios), 0.5, 2.0)) if ratios else 1.0
    return scales


def apply_anchors(labels: pd.DataFrame, windows: pd.DataFrame,
                  anchor_csv: str,
                  half_life_s: float = ANCHOR_HALF_LIFE_S) -> pd.DataFrame:
    """Mechanism 2: override low-confidence / unknown camera labels near an
    anchor. Adds columns anchor_applied, and rewrites label/stage/reason.

    half_life_s: how far (in seconds) an anchor's influence reaches. Defaults to
    the pilot value (15 min, anchors taken at breaks). Pass a smaller value for
    short test clips."""
    anchors = pd.read_csv(anchor_csv)
    scales = recalibrate_driver_scale(anchors, windows)
    labels = labels.copy()
    labels["anchor_applied"] = 0

    for i, row in labels.iterrows():
        mid = (row["start"] + row["end"]) / 2
        near = anchors[(anchors["t_sec"] - mid).abs() <= half_life_s]
        if near.empty:
            continue
        a = near.iloc[(near["t_sec"] - mid).abs().argmin()]
        astage = anchor_to_stage(a)
        cam_conf = float(row["confidence"])
        cam_label = int(row["label"])

        weak = cam_label == -1 or cam_conf < OVERRIDE_BELOW_CONF
        conflict = (cam_label != -1 and
                    abs(astage - cam_label) >= CONFLICT_STAGE_GAP)
        if not (weak or conflict):
            continue

        if conflict and not weak:
            why = (f"CONFLICT with confident camera (camera={C.STAGE_NAMES[cam_label]} "
                   f"@{cam_conf:.2f}, gap>={CONFLICT_STAGE_GAP})")
            new_conf = round(min(0.8, 0.6 + 0.05 * len(near)), 3)
        else:
            why = ("camera was unknown" if cam_label == -1
                   else f"camera was low-confidence ({cam_conf:.2f})")
            new_conf = round(min(0.85, 0.6 + 0.05 * len(near)), 3)

        labels.at[i, "label"] = astage
        labels.at[i, "stage_name"] = C.STAGE_NAMES[astage]
        labels.at[i, "confidence"] = new_conf
        labels.at[i, "reason"] = (
            f"ANCHOR override: {why}; "
            f"{a['type'].upper()}={a['value']:g} at t={a['t_sec']:.0f}s "
            f"-> {C.STAGE_NAMES[astage]} "
            f"(driver {a['driver_id']} PERCLOS scale {scales.get(a['driver_id'],1.0):.2f})")
        labels.at[i, "anchor_applied"] = 1
    return labels


def main(argv=None):
    ap = argparse.ArgumentParser(description="Apply simulated PVT/KSS anchors (stub)")
    ap.add_argument("labels_csv")
    ap.add_argument("windows_csv")
    ap.add_argument("anchor_csv")
    ap.add_argument("-o", "--out", default="data/sample_output/labels_anchored.csv")
    ap.add_argument("--half-life-s", type=float, default=ANCHOR_HALF_LIFE_S,
                    help="anchor reach in seconds (pilot default 900 = 15 min)")
    args = ap.parse_args(argv)

    labels = pd.read_csv(args.labels_csv)
    windows = pd.read_csv(args.windows_csv)
    out = apply_anchors(labels, windows, args.anchor_csv, args.half_life_s)
    out.to_csv(args.out, index=False)
    changed = int(out["anchor_applied"].sum())
    print(out[["window_id", "label", "stage_name", "confidence",
               "anchor_applied"]].to_string(index=False))
    print(f"\nanchors overrode {changed} window(s); wrote {args.out}")
    print("coverage after anchors:", stage_map.coverage_report(out))
    return out


if __name__ == "__main__":
    main()
