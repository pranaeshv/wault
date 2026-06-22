# Solution Document — Independent Ground-Truth Fatigue Labelling

*Wualt driver-fatigue pilot · IOCL tanker drivers, Tamil Nadu*
*A detailed walk-through of the problem, the solution, and every step taken to
build and validate it. Companion to [`framing.md`](framing.md) (framing) and
[`final_report.md`](final_report.md) (design & evaluation reference).*

---

## Table of contents

1. [The problem, stated precisely](#1-the-problem-stated-precisely)
2. [Why this is hard — the traps](#2-why-this-is-hard--the-traps)
3. [Solution overview](#3-solution-overview)
4. [Solution architecture and data flow](#4-solution-architecture-and-data-flow)
5. [Step-by-step: how it was built](#5-step-by-step-how-it-was-built)
6. [Key engineering decisions and why](#6-key-engineering-decisions-and-why)
7. [What the validation actually showed](#7-what-the-validation-actually-showed)
8. [Failure modes discovered](#8-failure-modes-discovered)
9. [The anchor layer in detail](#9-the-anchor-layer-in-detail)
10. [Results summary](#10-results-summary)
11. [How to reproduce every result](#11-how-to-reproduce-every-result)
12. [Limitations and next steps](#12-limitations-and-next-steps)
13. [Appendix: file-by-file map](#13-appendix-file-by-file-map)

---

## 1. The problem, stated precisely

Wualt is running a pilot in which IOCL tanker drivers wear a **physiological
wristband** (heart rate, heart-rate variability, electrodermal activity, skin
temperature). A model on the wristband predicts a **fatigue stage**. The
business question is simple and unforgiving: **can we trust that prediction?**

To answer it we need a **reference label** — an independent statement of "how
fatigued was this driver in this window" — to compare the wristband against. That
reference is what this project produces. The label space is five fatigue stages
plus an explicit unknown:

| label | name | meaning |
|------:|------|---------|
| 0 | `alert` | eyes open, normal blink, no drowsiness signs |
| 1 | `mild_drowsy` | early eyelid heaviness |
| 2 | `moderate_vigilance_decline` | sustained partial closure |
| 3 | `severe_drowsy` | frequent/long closures |
| 4 | `microsleep_risk` | a sustained closure ≥0.5 s or a clear head nod-off |
| −1 | `unknown` | the signal could not be read reliably |

**The hard constraint.** The reference label must be built from a signal the
wristband **does not see**. If we built it from HR/HRV/EDA (or any model trained
on them), then "wristband agrees with reference" would be circular — the device
grading its own homework. So the label must come from an *independent channel*.

**The output** is a single standalone file: one row per time window, each row
carrying `window_id, start, end, label, confidence, reason`. It must run
**offline** (no per-second cloud calls — the cab has no reliable connectivity)
and every label must carry a **defensible reason** naming the feature that
justified it.

**The honesty rule that shapes everything.** A *wrong* reference label is worse
than *no* label: a wrong "alert" on a window where the driver was nodding off
would teach us to trust a dangerous wristband prediction. So the system is
required to output `unknown` when it cannot read the driver confidently. We
target roughly **60% confident coverage** and accept honest unknowns for the
rest.

---

## 2. Why this is hard — the traps

Three traps make this harder than "run a drowsiness detector":

1. **The circularity trap.** The obvious cheap signals (steering behaviour, the
   wristband itself) are either correlated with what we are validating or
   confounded by the road. The reference must be *genuinely independent*.

2. **The false-confidence trap.** A drowsiness detector that always emits a label
   will, on degraded footage (night, sunglasses, head turned away), emit
   *confident wrong labels*. Those are more dangerous than gaps, because they are
   silent. The system must know when it does **not** know.

3. **The blank-starer trap.** Some fatigued drivers keep their eyes open and head
   up while their vigilance collapses. A camera cannot see this. Any camera-only
   system has a blind spot that must be acknowledged and, ideally, covered by a
   second modality.

The design is organised around defusing these three traps: an independent visual
signal (trap 1), an explicit unknown layer (trap 2), and a designed anchor layer
(trap 3).

---

## 3. Solution overview

A **tiered hybrid** with three layers:

* **Primary — camera (implemented).** A driver-facing camera is the continuous
  signal. Per frame, MediaPipe Face Mesh yields eye-aspect-ratio (EAR),
  mouth-aspect-ratio (MAR) and head pitch. These aggregate per window into
  **PERCLOS** (the fraction of frames with eyes ≥80% closed — the single most
  literature-validated continuous fatigue correlate), blink rate, blink duration,
  and yawn/nod counts. Threshold bands plus sustained-closure/nod-off detectors
  map each window to a stage 0–4. This signal is independent of the wristband by
  construction (defuses trap 1).

* **Safety — confidence/unknown layer (implemented).** Before any window is
  labelled, the system checks whether it could actually read the driver. If the
  face is undetected in too many frames (sunglasses, occlusion, out of frame) or
  landmark quality is too low (night, glare, vibration), the window is marked
  `unknown`. Marginal windows get a confidence downgrade. This defuses trap 2.

* **Anchor — PVT/KSS at breaks (designed stub).** Sparse, high-trust probes at
  rest stops — a Psychomotor Vigilance Task (objective reaction-time lapses) and
  the Karolinska Sleepiness Scale (self-report) — recalibrate per-driver
  thresholds and override low-confidence or *conflicting* camera labels. This is
  the path to defusing trap 3 (blank-starer) and personalising the population
  defaults. It is built as a runnable but clearly-labelled stub.

Everything is deterministic, offline, and auditable: every label string is built
from the numbers that produced it.

---

## 4. Solution architecture and data flow

```
            ┌──────────────────────────────────────────────────────────┐
            │  driver-facing camera video (offline file)                │
            └──────────────────────────────────────────────────────────┘
                                │
        ┌───────────────────────┴────────────────────────┐
        │  src/camera_features.py                          │
        │  MediaPipe FaceLandmarker (Tasks API)            │
        │  per frame → EAR, MAR, head_pitch_deg,           │
        │  eye_closed, blink, microsleep_candidate,        │
        │  face_detected, landmark_quality, brightness     │
        │  + per-clip EAR calibration, blink/microsleep    │
        │    run detection                                 │
        └───────────────────────┬──────────────────────────┘
                                │  per-frame table (CSV)
        ┌───────────────────────┴──────────────────────────┐
        │  src/windowing.py                                 │
        │  aggregate frames → window measures:              │
        │  PERCLOS, blink_rate, mean_blink_dur_s,           │
        │  yawn_count, nod_count, microsleep_count,         │
        │  face_fraction, mean_quality                      │
        │  (test: seconds; pilot: 1800 s — identical logic) │
        └───────────────────────┬──────────────────────────┘
                                │  per-window table (CSV)
        ┌───────────────────────┴──────────────────────────┐
        │  src/stage_map.py                                 │
        │  1. unknown gate (face_fraction / quality)        │
        │  2. event override → stage 4                      │
        │  3. PERCLOS band → stage 0–3                       │
        │  4. confidence + reason string                    │
        └───────────────────────┬──────────────────────────┘
                                │  LABELS (CSV + JSON)  ← deliverable
        ┌───────────────────────┴──────────────────────────┐
        │  src/anchor_stub.py   (optional, designed stub)   │
        │  simulated PVT/KSS → per-driver recalibration +   │
        │  low-confidence / conflict override               │
        └───────────────────────────────────────────────────┘

   src/run.py orchestrates the whole chain in one command.
   src/config.py holds every threshold + its citation (single source of truth).
```

The chain is intentionally **linear and inspectable**: each stage writes a CSV,
so a reviewer can open the intermediate at any point and check the next stage's
work by hand.

---

## 5. Step-by-step: how it was built

This section records the actual build order and what each step produced — the
"steps taken to solve" the problem.

### Step 0 — Framing and environment
- Wrote the problem framing first ([`framing.md`](framing.md)): what "ground
  truth" means here, why independence from the wristband is the non-negotiable
  constraint, and the explicit scope cut (single-signal implemented, hybrid
  argued).
- Created the repo skeleton (`src/ data/ docs/ tests/ scripts/`) and installed
  MediaPipe, OpenCV, NumPy, pandas on Python 3.12 (Windows 11). Versions pinned
  into [`requirements.txt`](../requirements.txt).

### Step 1 — Core feature extraction (and an API surprise)
- **Surprise:** mediapipe 0.10.35 has **dropped the legacy `mp.solutions.face_mesh`
  API** and ships only the new **Tasks API** (`FaceLandmarker`), which requires a
  downloadable `face_landmarker.task` model file (~3.7 MB). Handled by adding
  `scripts/download_model.sh` / `.ps1` and writing the extractor against the Tasks
  API. The 478-landmark topology is the same Face Mesh, so the standard EAR/MAR
  indices still apply.
- Implemented [`camera_features.py`](../src/camera_features.py):
  - **EAR** from the canonical 6-point eye sets (both eyes, averaged).
  - **MAR** = vertical inner-lip gap / mouth width.
  - **Head pitch** from the facial transformation matrix (cleaner than solvePnP);
    sign convention "positive = head down".
  - **Quality proxy** from face size × brightness, and a **brightness** column,
    both feeding the unknown layer.
  - **Per-clip EAR calibration**: because absolute EAR depends on face size and
    camera distance, "eyes ≥80% closed" is defined as `EAR < 0.50 × open-EAR
    baseline`, where the baseline is the 85th percentile of valid EAR over the
    clip. Offline two-pass is acceptable — this is a batch labeller, not real-time.
  - **Blink / microsleep detection** as contiguous closed-eye runs: 0.05–0.40 s →
    blink, ≥0.5 s → microsleep candidate.
- Ran it on a public CC-licensed face clip (134 s, 12 fps, 768×432) downloaded as
  the sample input.

### Step 2 — Windowing and PERCLOS
- Implemented [`windowing.py`](../src/windowing.py): aggregates per-frame features
  into per-window PERCLOS, blink rate, mean blink duration, and yawn/nod/microsleep
  counts, plus `face_fraction` and `mean_quality` for the unknown layer.
- Events (blinks, microsleeps, yawns, nods) are detected once over the whole clip
  as runs and binned into the window in which each run **starts**, so a run
  crossing a boundary is counted once.
- Window length is a parameter; the pilot value (1800 s) and the test value are
  the *same code path* — documented explicitly so the short-clip demo transfers
  to the 30-minute pilot windows unchanged.

### Step 3 — Stage mapping with defensible reasons
- Implemented [`stage_map.py`](../src/stage_map.py): PERCLOS threshold bands
  (0: <0.08, 1: 0.08–0.15, 2: 0.15–0.25, 3: 0.25–0.40), with stage 4 set by the
  sustained-closure / nod-off detectors regardless of average PERCLOS.
- Each label carries a **reason string assembled from the actual numbers**, e.g.
  `PERCLOS 0.23 in [0.15,0.25) (eyes open ~77% of frames); blink rate 18/min ->
  moderate_vigilance_decline`.

### Step 4 — Confidence and unknown layer
- Added the unknown gate (face in <60% of frames, or mean quality <0.50 → `unknown`)
  and confidence scoring (coverage × quality, downgraded for marginal quality or a
  PERCLOS value sitting on a band edge). A window counts as "confident" at ≥0.60.

### Step 5 — Failure testing on degraded footage
- The named research datasets (NTHU-DDD, UTA-RLDD) require registration/EULA that
  could not be completed headlessly. Rather than claim a metric on data we could
  not lawfully pull, wrote [`degrade.py`](../src/degrade.py) to **synthesise the
  documented in-cab failure modes** from the sample clip: night (−82% luminance +
  noise), occlusion (face out of frame for 40% of the clip), and sunglasses
  (opaque bar over the detected eye region). Ran the pipeline on each.

### Step 6 — Anchor layer as a designed stub
- Implemented [`anchor_stub.py`](../src/anchor_stub.py): ingests simulated PVT/KSS,
  derives a per-driver PERCLOS scale factor (recalibration), and overrides
  low-confidence/unknown camera labels — plus a **conflict rule**: a gold-standard
  anchor disagreeing with a *confident* camera label by ≥2 stages overrides it
  anyway. Demonstrated it correcting the sunglasses false-confidence failure.

### Step 7 — Hygiene and writeup
- Finalised `README.md`, pinned `requirements.txt`, kept sample input/output in the
  repo, added 6 fast tests ([`tests/test_pipeline.py`](../tests/test_pipeline.py))
  that exercise stages 0/4/unknown/anchor with no video needed, wrote the
  [`final_report.md`](final_report.md), initialised git, and committed.

---

## 6. Key engineering decisions and why

| Decision | Alternative considered | Why this choice |
|---|---|---|
| PERCLOS as the primary stage driver | blink rate, yawns | PERCLOS is the most validated continuous fatigue correlate; the others are noisier and used only as corroboration |
| Geometric EAR/MAR | MediaPipe blendshape blink/jawOpen | Geometry is transparent and auditable; blendshapes are a black box. Blendshapes were used only as an *independent cross-check during validation* |
| Per-clip EAR calibration | fixed EAR threshold | Absolute EAR varies with face size/camera distance; a relative threshold survives different drivers and mountings |
| Head pitch from transform matrix | solvePnP with a 3D model | Fewer moving parts, no manual 3D correspondence, directly available from the Tasks API |
| Events override the windowed average | pure PERCLOS banding | A single sustained closure is a microsleep even if the window's average PERCLOS is low (proven on clean-clip window 9: PERCLOS 0.07 → still stage 4) |
| Explicit `unknown` over best-guess | always emit a stage | The honesty rule: a wrong reference label corrupts the validation it exists to support |
| Reasons built from live numbers | static per-stage text | A reviewer can verify the label against the feature without rerunning the model |
| Synthetic degradation for failure testing | wait for gated datasets | Lawful, reproducible, and targets the *specific* documented failure modes; honestly flagged as not a benchmark |
| Anchor layer as a stub | full anchor implementation | Scope honesty — the mechanism is the deliverable; real PVT/KSS integration and validation is a month of work |

---

## 7. What the validation actually showed

Before trusting any number, the features were validated against the video — this
is the step that separates "it runs" from "it's correct".

**EAR (eye closure) — strong.** Geometric EAR was correlated against MediaPipe's
*independent* `eyeBlink` blendshape (a separate model output the EAR computation
never touches):
- `corr(EAR, eyeBlink) = −0.87` (strong negative, exactly as expected).
- Frames flagged eyes-closed had mean blink score **0.465** vs **0.077** for open
  frames — a 6× separation.
- A pulled frame at the most-closed moment (EAR 0.04) shows the eyes plainly shut.
→ The closure signal is real, not landmark noise.

**Head pitch — sign confirmed.** The maximum-pitch frame (+33°) shows the head
clearly tilted *down* (chin toward chest), confirming "positive pitch = nod
direction". Annotated frames are saved in [`validation/`](validation/).

**MAR (mouth/yawn) — weak, used accordingly.** `corr(MAR, jawOpen) = 0.54`
(positive but moderate), and the sample clip never crossed the yawn threshold (it
is a head-pose clip with no yawns). MAR has a small denominator (mouth width) so
it is noisy; it is therefore corroboration-only and never a sole trigger.

The conclusion drawn — and acted on — was: **trust EAR and head pitch; treat MAR
as supporting evidence only.**

---

## 8. Failure modes discovered

Running on the three degraded clips produced the honest picture of where the
camera-only signal breaks:

1. **Night → correct total abstention.** With luminance cut ~82% plus sensor
   noise, landmark quality collapses and **all 14 windows** are marked `unknown`
   (0% confident coverage). The system refuses to emit noise. The cost: a
   night leg yields *no* camera ground truth and must lean on the anchor layer or
   IR hardware.

2. **Out of frame / head to mirror → correct partial abstention.** When the face
   leaves frame for the middle 40% of the clip, exactly those windows go `unknown`
   (50% coverage) while in-frame windows are still labelled. Graceful degradation.

3. **Sunglasses → false-confidence mislabel (the dangerous one).** With the eye
   region blacked out, the face **still detects** (81% of frames), so the unknown
   gate does *not* fire. The blacked region reads as a constant EAR that the
   calibration treats as "open", so windows that were **stage-4 microsleep on
   clean footage are confidently labelled stage-0 `alert` (confidence
   0.84–0.93)**. Agreement with the clean ground truth drops to **50%, silently.**
   This is the most important failure class — *confidently wrong*, not honestly
   unknown — and it directly motivates two mitigations: an **eye-region quality
   check** (the clean fix, listed in next steps) and the **anchor conflict
   override** (which already corrects it when a break PVT/KSS disagrees).

The decision to favour honest failure notes over a manufactured metric is
deliberate and follows the project's stated cut-lines.

---

## 9. The anchor layer in detail

The camera measures *behaviour*; it cannot see a blank-starer and it ships with
population thresholds. The anchor layer
([`anchor_stub.py`](../src/anchor_stub.py)) closes both gaps using sparse,
high-trust probes taken at breaks. Input is a CSV of
`driver_id, t_sec, type(pvt|kss), value`.

**Mapping a probe to a stage** (`anchor_to_stage`):
- **KSS** (1–9): ≤3 alert, 4–5 mild, 6–7 moderate, 8 severe, 9 microsleep-risk.
- **PVT lapses** (RT>500 ms): ≤1 alert, 2–4 mild, 5–9 moderate, 10–14 severe,
  ≥15 microsleep-risk.

**Mechanism 1 — per-driver recalibration.** If a break probe says "drowsy" while
the surrounding-window PERCLOS is low, that driver's eyelids run "tight"; the
module computes a per-driver PERCLOS scale factor (clamped to [0.5, 2.0]) to shift
their bands so the same true drowsiness trips a higher stage next time.

**Mechanism 2 — override.** For windows within an anchor's reach (`--half-life-s`,
pilot default 15 min):
- a **low-confidence or `unknown`** camera label is replaced by the anchor stage
  (rescue);
- a **gold-standard anchor disagreeing with a *confident* camera label by ≥2
  stages** overrides it anyway (conflict) — because PVT is more trustworthy than a
  possibly-spoofed camera;
- a high-confidence camera label the anchor agrees with is left untouched. The
  camera stays the continuous spine.

**Demonstrated behaviour:**
- *Sunglasses clip*: two simulated anchors (`KSS=2 @15 s`, `PVT=15 @80 s`) flip the
  falsely-`alert` drowsy region (windows 5–10) to `microsleep_risk` via the
  conflict rule, while leaving the genuinely-alert windows alone.
- *Night clip*: anchors near the probe times rescue all-`unknown` windows.
- *Clean clip*: anchors override only the already-weak windows; the 13 confident
  labels are unchanged.

It is deliberately a **stub**: the anchors are simulated, the recalibration is not
validated against on-road incidents, and the influence half-life is a tunable, not
a learned quantity.

---

## 10. Results summary

Coverage across conditions (10 s windows; "confident" = labelled at confidence
≥0.60):

| Clip | windows | unknown | confident coverage | interpretation |
|---|---:|---:|---:|---|
| clean | 14 | 1 | **92.9%** | studio-clean footage; high coverage is honest |
| night | 14 | 14 | **0%** | layer correctly refuses all of it |
| occlusion | 14 | 7 | **50%** | exactly the out-of-frame portion → `unknown` |
| sunglasses | 14 | 2 | 85.7% | *confidently wrong* — the documented failure |
| **realistic mix (all 4)** | **56** | **24** | **57.1%** | lands at the ~60% honest-coverage target |

Representative labels from the clean clip, each with its generated reason:

| window | label | confidence | reason (abridged) |
|---:|---|---:|---|
| 1 | alert (0) | 0.948 | PERCLOS 0.00 (eyes open ~100%) → alert |
| 5 | microsleep_risk (4) | 0.903 | 2 closures ≥0.5 s (max 4.3 s) + 1 nod-off; PERCLOS 0.52 → microsleep |
| 9 | microsleep_risk (4) | 0.927 | 1 closure ≥0.5 s (max 1.3 s); PERCLOS 0.07 → microsleep (event overrides low average) |
| 11 | unknown (−1) | 0.525 | face in only 52% of frames (<60%) → unknown |

---

## 11. How to reproduce every result

```bash
# 1. environment
python -m venv .venv && source .venv/Scripts/activate
pip install -r requirements.txt
bash scripts/download_model.sh          # or powershell scripts/download_model.ps1

# 2. full pipeline on the sample clip (Phases 1–4)
python -m src.run data/sample_input/face_clip.mp4 --name face_clip --window-s 10
#   -> data/sample_output/face_clip_labels.csv / .json

# 3. feature validation numbers (EAR vs blendshape, head-pitch frames)
#    were produced by reading face_clip_frames.csv; annotated frames are in
#    docs/validation/

# 4. failure testing (Phase 5): regenerate degraded clips, then run pipeline
python -m src.degrade data/sample_input/face_clip.mp4
for m in night occlusion sunglasses; do \
  python -m src.run data/sample_input/degraded_$m.mp4 --name deg_$m --window-s 10; done

# 5. anchor layer (Phase 6) — demonstrate conflict override on sunglasses
python -m src.anchor_stub data/sample_output/deg_sunglasses_labels.csv \
  data/sample_output/deg_sunglasses_windows.csv \
  data/sample_input/anchors_sample.csv --half-life-s 30 \
  -o data/sample_output/deg_sunglasses_labels_anchored.csv

# 6. tests
python tests/test_pipeline.py           # or python -m pytest tests/
```

> Test clips use a short `--window-s`; **the pilot uses 30-minute windows
> (`config.PILOT_WINDOW_S`) with identical aggregation logic.**

---

## 12. Limitations and next steps

**Limitations (stated plainly):**
- Single signal implemented; the hybrid is argued and stubbed. No real PVT/KSS
  data has touched the system.
- No per-driver calibration yet — population PERCLOS bands ship as defaults.
- Daylight bias: the night case abstains entirely without IR hardware.
- Sunglasses false-confidence: the current gate does not catch occluded eyes
  behind a detected face.
- MAR/yawn is a weak, corroboration-only channel.
- Validation is one CC clip plus synthetic degradations, not the gated research
  datasets — coverage figures are indicative, not benchmarked.

**With another month (priority order):**
1. **Eye-region quality gate** to close the sunglasses hole — mark `unknown` when
   intra-eye landmark dispersion/texture is abnormal even with a detected face.
2. **Land the gated datasets** (NTHU-DDD, UTA-RLDD) with proper EULAs; report a
   real per-stage confusion matrix and a PERCLOS-vs-PVT correlation.
3. **Real anchor integration** — tablet PVT at each break, persistent per-driver
   scale factors, recalibration validated against logged near-miss events.
4. **Night hardware** — IR illuminator and re-tuned quality thresholds.
5. **The actual validation study** — run this independent label against the
   wristband's predictions across a fleet-week and report where they agree,
   diverge, and which signal the divergences vindicate.

---

## 13. Appendix: file-by-file map

| Path | Role |
|---|---|
| `src/config.py` | Single source of truth: all thresholds, landmark indices, and the citation for each threshold |
| `src/camera_features.py` | Phase 1 — MediaPipe per-frame EAR/MAR/pitch + calibration + blink/microsleep detection |
| `src/windowing.py` | Phase 2 — per-frame → per-window PERCLOS and event counts |
| `src/stage_map.py` | Phases 3–4 — stage bands, event overrides, unknown gate, confidence, reason strings |
| `src/degrade.py` | Phase 5 — synthesise night/occlusion/sunglasses failure footage |
| `src/anchor_stub.py` | Phase 6 — simulated PVT/KSS recalibration + override (designed stub) |
| `src/run.py` | One-command orchestrator (video → labels) |
| `tests/test_pipeline.py` | 6 fast tests for the deterministic core (no video needed) |
| `data/sample_input/` | `face_clip.mp4`, `anchors_sample.csv` |
| `data/sample_output/` | per-frame, per-window, and label files for clean + degraded clips |
| `docs/framing.md` | Problem framing (half page) |
| `docs/final_report.md` | Design & evaluation reference (rejected alternatives, citations, failures) |
| `docs/solution_document.md` | This document |
| `docs/validation/` | Annotated frames proving EAR/pitch correctness |
| `scripts/download_model.*` | Fetch the MediaPipe `face_landmarker.task` model |
| `requirements.txt` | Pinned dependency versions |
