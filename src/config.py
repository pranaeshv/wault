"""Central configuration: thresholds, landmark indices, and the citations that
justify each threshold. Kept in one place so the stage-mapping reasons and the
written doc cite the *same* numbers.

Citations (see docs/final_report.md for full references):
  [Wierwille1994]  PERCLOS as the most reliable single fatigue measure (DOT/FHWA).
  [Dinges1998]     PERCLOS-P80 (eyelid covers >=80% of pupil) validated vs PVT.
  [NHTSA1998]      PERCLOS bands tied to driver lane-keeping degradation.
  [Schleicher2008] Blink duration / rate lengthen with sleepiness.
  [AAMI/KSS]       Karolinska Sleepiness Scale anchor mapping.
"""

# ---- MediaPipe Face Mesh landmark indices ----------------------------------
# 6-point eye sets in the order (corner, top1, top2, corner, bottom1, bottom2)
# used by the canonical Eye-Aspect-Ratio formula (Soukupova & Cech 2016).
RIGHT_EYE = [33, 160, 158, 133, 153, 144]
LEFT_EYE = [362, 385, 387, 263, 373, 380]

# Mouth: inner upper / inner lower lip, and the two mouth corners.
MOUTH_TOP = 13
MOUTH_BOTTOM = 14
MOUTH_LEFT = 61
MOUTH_RIGHT = 291

# Points used for head-pose solvePnP (image landmarks must match MODEL_POINTS).
POSE_LANDMARKS = {
    "nose_tip": 1,
    "chin": 152,
    "left_eye_outer": 263,
    "right_eye_outer": 33,
    "left_mouth": 291,
    "right_mouth": 61,
}

# ---- Eye-closure calibration ------------------------------------------------
# "Eyes >=80% closed" is defined relative to a per-clip open-eye baseline so the
# measure survives differing face sizes / camera distance. closed if
# EAR < EAR_CLOSED_FRACTION * baseline_open_EAR.
EAR_OPEN_PERCENTILE = 85      # robust estimate of the open-eye EAR
EAR_CLOSED_FRACTION = 0.50    # EAR at ~80% lid closure ~= half of open EAR

# ---- Blink / microsleep timing (seconds) -----------------------------------
BLINK_MIN_S = 0.05            # shorter -> noise, not a blink
BLINK_MAX_S = 0.40            # a normal blink tops out here   [Schleicher2008]
MICROSLEEP_S = 0.50           # sustained closure >= this -> microsleep candidate

# ---- Yawn / nod detection ---------------------------------------------------
MAR_YAWN = 0.55               # mouth opening / width; sustained -> yawn
YAWN_MIN_S = 0.8              # a yawn lasts longer than a speech "ah"
NOD_PITCH_DEG = 18.0          # head pitch beyond this (downward) -> nod candidate
NOD_MIN_S = 0.4               # sustained downward pitch -> nod-off

# ---- PERCLOS stage bands ----------------------------------------------------
# label : (perclos_low_inclusive, perclos_high_exclusive)
#   0 alert, 1 mild, 2 moderate vigilance decline, 3 severe drowsy.
# Stage 4 (microsleep risk) is set by the closure/nod detectors, not PERCLOS.
PERCLOS_BANDS = [
    (0, 0.00, 0.08),          # alert                               [NHTSA1998]
    (1, 0.08, 0.15),          # mild drowsy
    (2, 0.15, 0.25),          # moderate vigilance decline
    (3, 0.25, 0.40),          # severe drowsy
]
PERCLOS_STAGE3_FLOOR = 0.40   # >= this and not stage 4 -> still severe (cap)

STAGE_NAMES = {
    0: "alert",
    1: "mild_drowsy",
    2: "moderate_vigilance_decline",
    3: "severe_drowsy",
    4: "microsleep_risk",
    -1: "unknown",
}

# ---- Confidence / unknown layer --------------------------------------------
# A window is unknown if the face is detected in too few of its frames, or if
# mean landmark quality is too low (glare / night / vibration).
MIN_FACE_FRACTION = 0.60      # need a face in >=60% of frames to label at all
LOW_QUALITY_FRACTION = 0.50   # mean quality below this -> unknown
QUALITY_DOWNGRADE = 0.75      # below this (but above unknown) -> confidence down

# ---- Windowing --------------------------------------------------------------
# The pilot uses 30-minute windows. Test clips are short, so the runner accepts
# a window length in seconds; the AGGREGATION LOGIC IS IDENTICAL at any length.
PILOT_WINDOW_S = 30 * 60
DEFAULT_TEST_WINDOW_S = 10
