"""One-command pipeline: video -> per-frame features -> windows -> labels.

    python -m src.run data/sample_input/face_clip.mp4 --window-s 10 \
        --outdir data/sample_output --name face_clip

Writes <name>_frames.csv, <name>_windows.csv, <name>_labels.csv/.json.
"""
from __future__ import annotations

import argparse
import os

from . import camera_features, windowing, stage_map
from . import config as C


def run(video, outdir, name, window_s, anchor_csv=None):
    os.makedirs(outdir, exist_ok=True)
    frames = camera_features.extract(video)
    fpath = os.path.join(outdir, f"{name}_frames.csv")
    frames.to_csv(fpath, index=False)

    win = windowing.aggregate(frames, window_s)
    wpath = os.path.join(outdir, f"{name}_windows.csv")
    win.to_csv(wpath, index=False)

    labels = stage_map.map_windows(win)

    if anchor_csv:
        from . import anchor_stub
        labels = anchor_stub.apply_anchors(labels, win, anchor_csv)

    lpath = os.path.join(outdir, f"{name}_labels.csv")
    jpath = os.path.join(outdir, f"{name}_labels.json")
    labels.to_csv(lpath, index=False)
    labels.to_json(jpath, orient="records", indent=2)

    rep = stage_map.coverage_report(labels)
    print(f"[{name}] frames={len(frames)} face={100*frames['face_detected'].mean():.0f}% "
          f"windows={len(win)}")
    print(f"[{name}] confident_coverage={rep['confident_coverage']} "
          f"unknown_fraction={rep['unknown_fraction']}")
    print(f"[{name}] wrote {lpath}")
    return labels, rep


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--outdir", default="data/sample_output")
    ap.add_argument("--name", default="clip")
    ap.add_argument("--window-s", type=float, default=C.DEFAULT_TEST_WINDOW_S)
    ap.add_argument("--anchor-csv", default=None,
                    help="optional simulated PVT/KSS anchors (Phase 6 stub)")
    args = ap.parse_args(argv)
    run(args.video, args.outdir, args.name, args.window_s, args.anchor_csv)


if __name__ == "__main__":
    main()
