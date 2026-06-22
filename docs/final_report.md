# Independent Ground-Truth Fatigue Labelling — Design & Evaluation

*Wualt driver-fatigue pilot · IOCL tanker drivers, Tamil Nadu*
*Companion to `framing.md`; covers approach, data flow, rejected alternatives,
thresholds with citations, failure handling, evaluation, and limitations.*

---

## 1. Framing (summary)

The pilot predicts driver fatigue from a physiological wristband
(HR/HRV/EDA/skin temperature). To judge whether that prediction is trustworthy
we need a **reference label** built from a signal the wristband does not see — a
**driver-facing camera**. "Ground truth" here means *defensible and independent*,
not omniscient: each label points at a measured visual feature, and it is never
derived from the wristband, so "wristband agrees with reference" is informative
rather than circular. Camera failures (sunglasses, glare, occlusion) and
wristband failures (motion artefact, poor contact) are uncorrelated, which is
exactly what an independent validator needs. Guiding rule: **a wrong reference
label is worse than no label**, so the system is allowed to emit `unknown`.
Full framing in [`framing.md`](framing.md).

## 2. Approach and data flow

```
 video (driver-facing)
    │  MediaPipe FaceLandmarker  (Tasks API, 478 landmarks, per frame)
    ▼
 PER-FRAME  : ear, mar, head_pitch_deg, eye_closed, blink,
   (src/camera_features.py)   microsleep_candidate, face_detected,
                              landmark_quality, brightness
    │  aggregate over a window (test: seconds; pilot: 30 min — same logic)
    ▼
 PER-WINDOW : PERCLOS, blink_rate, mean_blink_dur_s, yawn_count,
   (src/windowing.py)         nod_count, microsleep_count, face_fraction,
                              mean_quality
    │  threshold bands + event overrides + confidence/unknown gate
    ▼
 LABELS     : window_id, start, end, label(0–4/-1), stage_name,
   (src/stage_map.py)        confidence, reason         ← standalone CSV/JSON
    │  (optional) sparse PVT/KSS anchors at breaks
    ▼
 ANCHORED   : per-driver recalibration + low-conf / conflict override
   (src/anchor_stub.py — designed stub)
```

Three design choices carry the system:

* **PERCLOS as the spine.** PERCLOS (percentage of time the eyes are ≥80%
  closed) is the single most validated continuous correlate of fatigue in the
  driving literature, which is why it — not blink rate or yawns — sets the
  stage bands. Blink/yawn/nod features add corroboration and catch the
  microsleep events PERCLOS averages over.
* **Events can override the average.** A single sustained eye-closure (≥0.5 s)
  or a clear head nod-off jumps the window straight to stage 4 even if
  windowed PERCLOS is modest — a microsleep is dangerous regardless of the
  average (see clean-clip window 9: PERCLOS 0.07 but a 1.3 s closure → stage 4).
* **Every label is auditable.** The `reason` string is generated from the actual
  triggering numbers (e.g. `PERCLOS 0.23 in [0.15,0.25) ... -> moderate_vigilance_decline`),
  so a reviewer can check the label against the feature without rerunning the
  model.

**Feature validation (before trusting the numbers).** Geometric EAR was
cross-checked against MediaPipe's independent `eyeBlink` blendshape:
`corr(EAR, eyeBlink) = −0.87`, and frames flagged eyes-closed had 6× the blink
score of open frames. MAR tracked `jawOpen` (`r = 0.54`). Head-pitch sign was
confirmed visually: the maximum-pitch frame (+33°) shows the head clearly tilted
down (annotated frames in [`validation/`](validation/)). EAR and head-pitch are
trustworthy; MAR/yawn is the weakest channel (small denominator → noisy) and is
used only as corroboration, never as a sole trigger.

## 3. Two rejected alternatives

**(a) Driving-behaviour-only (CAN-bus / steering / lane-keeping).**
Steering-reversal rate, lane-position variance and speed variance are classic
fatigue proxies and need no camera. Rejected as the *primary* ground truth
because they are **confounded by road and traffic**: a tanker on a smooth IOCL
highway run produces almost no steering activity whether the driver is fresh or
fading, while rough roads inject variance unrelated to fatigue. They also lag —
behaviour degrades *after* drowsiness onset, exactly when we most want an early
label. Most importantly they measure *consequences of the vehicle*, not the
*driver's state*, so they are a weaker independent reference than direct ocular
measurement. (Worth keeping as a future corroborating channel, not the spine.)

**(b) Self-report-only (KSS / on-demand button).**
A periodic Karolinska Sleepiness Scale prompt is cheap and directly about the
driver's felt state. Rejected as the primary signal because it is **sparse,
subjective, and self-serving**: a driver paid by the delivery underreports
sleepiness to avoid being pulled off, and a 1-question scale every 30 min cannot
label the windows in between. Crucially, self-report is *most unreliable exactly
when fatigue is worst* — the drowsier a person is, the worse their insight into
their own drowsiness. So self-report is demoted to an **anchor** (§6): high-value
at the moment it is taken, used to calibrate and cross-check the continuous
camera signal, never to label every window.

## 4. Thresholds and citations

Thresholds live in [`src/config.py`](../src/config.py) so the code, the reasons,
and this table cite the *same* numbers.

| Quantity | Value | Basis |
|---|---|---|
| Eyes "≥80% closed" | EAR < 0.50 × per-clip open-EAR baseline | PERCLOS-P80 definition (eyelid covers ≥80% of pupil) [Dinges & Grace 1998] |
| PERCLOS → stage 0 | < 0.08 | Alert band; PERCLOS as primary fatigue measure [Wierwille et al. 1994] |
| PERCLOS → stage 1 | 0.08 – 0.15 | Mild; early degradation [NHTSA 1998] |
| PERCLOS → stage 2 | 0.15 – 0.25 | Moderate vigilance decline [NHTSA 1998] |
| PERCLOS → stage 3 | 0.25 – 0.40 | Severe; strongly correlated with lane-keeping failure [NHTSA 1998] |
| Stage 4 (microsleep) | sustained closure ≥ 0.5 s **or** head nod-off | Microsleeps defined as 0.5–several-s lapses [Schleicher et al. 2008] |
| Blink window | 0.05 – 0.40 s normal; > 0.5 s → microsleep | Blink duration lengthens with sleepiness [Schleicher et al. 2008] |
| Nod-off | head pitch ≥ 18° down, ≥ 0.4 s sustained | Head-drop as fatigue indicator (driver-monitoring practice) |
| Yawn | MAR ≥ 0.55 sustained ≥ 0.8 s | Corroborating only (noisy channel) |
| Unknown gate | face in < 60% of frames, or mean quality < 0.50 | Project rule: refuse rather than guess |

The PERCLOS band edges are population defaults; per-driver calibration (§6) is
designed to shift them. EAR/MAR geometry follows the canonical aspect-ratio
formulation [Soukupová & Čech 2016].

**References.** Wierwille, W. et al. (1994), *Research on Vehicle-Based Driver
Status/Performance Monitoring*, NHTSA/DOT HS 808 247. · Dinges, D. & Grace, R.
(1998), *PERCLOS: A Valid Psychophysiological Measure of Alertness*, FHWA-MCRT-98-006.
· NHTSA (1998), drowsy-driver PERCLOS field studies. · Schleicher, R. et al.
(2008), "Blinks and saccades as indicators of fatigue," *Ergonomics* 51(7). ·
Soukupová, T. & Čech, J. (2016), "Real-Time Eye Blink Detection using Facial
Landmarks," *CVWW*.

## 5. Failure-mode handling

The confidence/unknown layer ([`stage_map.py`](../src/stage_map.py)) is the
safety mechanism. Priority order: (1) **unknown gate** — too few face frames, or
low landmark quality → `label = -1` with a reason; (2) **event override** →
stage 4; (3) **PERCLOS band**; then **confidence downgrades** for marginal
quality or a PERCLOS value sitting on a band edge. Confidence ∈ [0,1] combines
face coverage and landmark quality; a window counts as "confident" at ≥ 0.60.

| Failure mode | What happens | Handling |
|---|---|---|
| Out of frame / head fully to mirror | face_fraction drops | `unknown` when < 60% |
| Night / no IR / glare | low brightness → low quality | `unknown` when quality < 0.50 |
| Vibration, motion blur | unstable landmarks → low quality | confidence downgrade → `unknown` |
| PERCLOS near a band edge | ambiguous stage | confidence downgrade (still labelled) |
| **Sunglasses** | **face still detects; eyes unreadable** | **NOT caught by current gate — see §6, §7** |

## 6. Evaluation — named failure cases

**Dataset access (honest note).** NTHU-DDD and UTA-RLDD both require
registration / signed EULA that could not be completed in this headless build,
so no rigorous per-frame metric against them is claimed. Instead we (a) validate
on a public CC-licensed face clip (134 s, 12 fps) and (b) **synthesise the
documented in-cab failure modes** from it with `src/degrade.py`. This favours
honest failure characterisation over a metric on data we could not lawfully pull.

**Coverage across conditions** (10 s windows; confident = labelled at conf ≥ 0.60):

| Clip | windows | unknown | confident coverage | note |
|---|---|---|---|---|
| clean | 14 | 1 | **92.9%** | studio-clean; high coverage is honest |
| night (−82% luma + noise) | 14 | 14 | **0%** | layer correctly refuses *all* of it |
| occlusion (40% out of frame) | 14 | 7 | **50%** | exactly the out-of-frame portion → `unknown` |
| sunglasses (eyes blacked) | 14 | 2 | 85.7% | **dangerous: confidently WRONG** (see below) |
| **realistic mix (all 4)** | **56** | **24** | **57.1%** | lands at the ~60% honest-coverage target |

**Named failures:**

1. **Night degradation → total abstention (correct).** With luminance cut ~82%
   and sensor noise, landmark quality collapses and **every** window is marked
   `unknown`. The system refuses to label rather than emit noise — the intended
   behaviour, but it means an all-night leg yields *no* camera ground truth and
   must lean on the anchor layer or IR hardware.

2. **Head turned / out of frame → partial abstention (correct).** When the face
   leaves frame for the middle 40% of the clip, exactly those windows go
   `unknown` (50% coverage) while the in-frame windows are still labelled. Graceful.

3. **Sunglasses → false-confidence mislabel (the important failure).** With the
   eye region blacked out, the face *still detects* (81% of frames), so the
   unknown gate does **not** fire. The blacked region reads as a constant EAR
   that per-clip calibration treats as "open," so windows that were **stage-4
   microsleep on clean footage are confidently labelled stage-0 `alert`
   (confidence 0.84–0.93)**. Agreement with the clean ground truth drops to 50%
   — and silently. This is the most dangerous error class: *confidently wrong*,
   not honestly unknown. Two mitigations: (i) an **eye-region quality check**
   (variance/landmark dispersion inside the eye box) to drive these windows to
   `unknown` — the cleanest fix, listed in §8; (ii) the **anchor layer's conflict
   override** (§7), which already corrects them when a break-time PVT/KSS
   disagrees.

## 7. Anchor layer (designed stub)

The camera measures *behaviour*; it cannot see a **blank-starer** (eyes open,
head up, vigilance gone) and it ships with population thresholds. The anchor
layer ([`anchor_stub.py`](../src/anchor_stub.py)) ingests sparse, high-trust
probes at breaks — **PVT** lapse counts (objective) and **KSS** scores
(self-report) — and does two things:

* **Mechanism 1 — per-driver recalibration.** If a break PVT/KSS says
  "drowsy" while the surrounding-window PERCLOS is low, that driver's eyelids run
  "tight"; the module derives a per-driver PERCLOS scale factor to shift their
  bands so the same true drowsiness trips a higher stage next time.
* **Mechanism 2 — override.** For windows near an anchor in time: a
  **low-confidence or `unknown`** camera label is replaced by the anchor's stage
  (rescue); and a **gold-standard anchor that disagrees with a *confident* camera
  label by ≥ 2 stages** overrides it anyway (conflict) — because PVT is more
  trustworthy than a possibly-spoofed camera. High-confidence camera labels that
  the anchor agrees with are left untouched; the camera stays the continuous
  spine.

**Demonstrated.** On the sunglasses clip, two simulated anchors
(`KSS=2 @15 s`, `PVT=15 @80 s`) flip the falsely-`alert` drowsy region
(windows 5–10) to `microsleep_risk` via the conflict rule, while leaving the
genuinely-alert windows alone. On the all-`unknown` night clip, anchors near the
probe times rescue those windows. On the clean clip, anchors override only the
already-weak windows and leave the 13 confident labels unchanged.

It is deliberately a **stub**: anchors are simulated, the recalibration is not
validated against on-road incidents, and the influence half-life (`--half-life-s`,
pilot default 15 min) is a tunable, not a learned quantity. The mechanism is
the deliverable, not a production calibrator.

## 8. Honest limitations

* **Single signal implemented.** Only the camera core is built; the hybrid is
  argued and stubbed. No real PVT/KSS data has touched the system.
* **No per-driver calibration yet.** Ships with population PERCLOS bands; the
  recalibration mechanism exists but no driver has been individually tuned.
* **Daylight bias / night gap.** Without IR the night case abstains entirely.
* **Sunglasses false-confidence.** The current gate does not catch occluded eyes
  behind a detected face (§6.3); needs the eye-region quality check.
* **MAR/yawn is weak.** Noisy channel, corroboration-only.
* **Thresholds are literature defaults**, calibrated on lab/road studies, not on
  IOCL tanker drivers specifically; the anchor layer is the intended path to fix
  this.
* **Validation breadth.** One CC clip plus synthetic degradations, not the gated
  research datasets — coverage numbers are indicative, not benchmarked.

## 9. With another month

* **Eye-region quality gate** to close the sunglasses false-confidence hole
  (highest-priority, ~days): mark `unknown` when intra-eye landmark dispersion or
  texture variance is abnormal even with a detected face.
* **Land the gated datasets** (NTHU-DDD glasses/night/yawn, UTA-RLDD real-life)
  with proper EULAs and report a real per-stage confusion matrix and a
  PERCLOS-vs-PVT correlation.
* **Real anchor integration**: a tablet PVT at each break, persistence of
  per-driver scale factors across shifts, and validation of the recalibration
  against logged near-miss / harsh-braking events.
* **Night hardware**: IR illuminator + re-tuned quality thresholds so night legs
  yield labels instead of abstaining.
* **Then, and only then, the actual validation study**: run this independent
  label against the wristband's predictions across a fleet-week and report where
  they agree, where they diverge, and which signal the divergences vindicate.
