# Framing — Independent Ground-Truth Fatigue Labeling

*Wualt driver-fatigue pilot · IOCL tanker drivers, Tamil Nadu*

## What "ground truth" means here (half page)

The Wualt pilot puts a physiological wristband (HR, HRV, EDA, skin temperature)
on tanker drivers and predicts a fatigue stage from those signals. To know
whether that prediction is any good, we need a *reference label* — a "this is
what the driver's fatigue actually was in this 30-minute window" — to compare
against. That reference is what we call **ground truth** in this project.

The word "truth" is doing less work than it sounds. We cannot open a driver's
skull and read a sleepiness scalar. What we *can* do is build a label from an
**independent, fatigue-correlated signal** whose error modes are different from
the wristband's. The label is "ground truth" only in the operational sense that
it is (a) defensible — every label points at a measured feature that justifies
it — and (b) **not derived from the thing it is meant to validate**.

That second property is the whole point. If we built the reference label out of
HR/HRV/EDA — or out of any model trained on them — then "the wristband agrees
with the reference" would be circular: the wristband would be grading its own
homework. So the hard constraint is **signal independence**: the ground-truth
label must come from a channel the wristband does not see. We use a
**driver-facing camera**. Eyelid and head behavior (PERCLOS, blink dynamics,
yawns, head-nods) are visible, mechanical, and — in the case of PERCLOS — the
single most literature-validated continuous correlate of fatigue. Camera error
modes (sunglasses, glare, occlusion, head turned to the mirror) are unrelated to
wristband error modes (motion artifact, poor skin contact, sensor drift), so the
two signals fail independently. When they *agree*, that agreement is
informative rather than circular.

One more honesty rule shapes the whole design: **a wrong reference label is
worse than no label**. A wrong "alert" label for a window where the driver was
actually nodding off would teach us to trust a dangerous wristband prediction.
So the system is allowed — required — to emit `unknown` for any window it cannot
confidently read, and we accept lower coverage in exchange. The target is
**~60% confident coverage**, with the remaining windows honestly marked
`unknown` rather than guessed.

## Approach (one paragraph)

A **tiered hybrid**. The primary continuous signal is a driver-facing camera:
MediaPipe Face Mesh per frame yields eye-aspect-ratio (EAR), mouth-aspect-ratio
(MAR), and head pitch; these aggregate per window into PERCLOS (fraction of
frames with eyes ≥80% closed), blink rate, mean blink duration, yawn count, and
nod count. Threshold bands on PERCLOS plus sustained-closure / nod-off detectors
map each window to a fatigue stage 0–4, and every label carries a **reason
string built from the actual triggering numbers**. A **confidence/unknown
layer** marks a window `unknown` when the face is undetected or landmark quality
is low, and downgrades confidence on ambiguity, so the system prefers honest
unknowns over wrong labels. An **anchor layer** (PVT reaction-time lapses / KSS
self-report at scheduled breaks) is designed to catch "blank starers" whose eyes
stay open while vigilance collapses, and to personalize per-driver thresholds and
override low-confidence camera labels — this layer is *designed and stubbed*, not
fully built. Everything runs offline; output is a standalone per-window label
file (`window_id, start, end, label, confidence, reason`).

## Honest scope cut

**Implemented:** the camera core (Phases 1–3), the confidence/unknown layer
(Phase 4), public-dataset failure testing (Phase 5), and the anchor layer as a
designed, runnable stub (Phase 6).

**Argued but not fully built:** the full hybrid. Specifically — (1) the anchor
layer ingests *simulated* PVT/KSS, not real break-time tests; the recalibration
and override logic is demonstrated but not validated against real anchors.
(2) Per-driver threshold calibration is designed (the anchor stub shows the
mechanism) but ships with population-default thresholds — no driver has been
individually calibrated. (3) The camera core is single-camera, daylight-biased;
night/IR robustness is a known gap documented in the evaluation, not solved.

This is a deliberate single-signal-implemented / hybrid-argued cut. The single
signal we chose (camera/PERCLOS) is the one with the strongest standalone
literature support, so the implemented core is the defensible part and the
stubbed anchor is the honest "here's how it grows" part.
