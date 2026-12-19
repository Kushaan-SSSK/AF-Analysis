# Model card: AF-EKG

## What it is
A classifier that scores mouse surface EKG recordings for atrial fibrillation (AF). It is a gradient-boosted tree model (XGBoost, 200 trees, depth 4) on beat-to-beat interval features. It does not use waveform shape.

Version 1.0, released September 2026. Code: https://github.com/Kushaan-SSSK/AF-Analysis. Developed by Kushaan Sharma with Xuezhu Wang and William T. Pu (Boston Children's Hospital).

## Intended use
Research screening of mouse EKG recordings, so that a person reviews the flagged recordings and makes the final call. It is not a clinical tool and has not been tested on human EKG.

## Input and output
Input is a LabScribe (iWorx) text export with a time column and one or two EKG leads, at least 40 s long. Sampling rates of 500 Hz to 5 kHz were used in training.

Each recording gets a score from 0 to 1 and a call in two modes.

| Mode | Reads | Threshold | Purpose |
|---|---|---|---|
| Balanced | seconds 10 to 40 | 0.961 | most accurate single call |
| Sensitive | every 30 s block | 0.865 | screening; set to keep 97% of AF |

## How it works
The recording is filtered (3 Hz high-pass, 45 Hz low-pass) and read at 1 kHz. Beats are detected, and features are computed in 10 s windows every 2 s. Noise bursts are found per lead from beat shape and amplitude; each window is read from the cleaner lead, and windows that are noisy in both leads are dropped. A recording's score is its highest window score.

The model relies mostly on pRR3.25 (the share of beat-to-beat changes of 3.25% or more), the longest RR interval, heart rate variability and the mean RR interval.

## Training data
245 recordings from 127 mice in three labs, all anesthetized and recorded on iWorx systems.

| Lab | Recordings | AF | Not AF |
|---|---|---|---|
| JJ | 125 | 25 | 100 |
| SF | 99 | 95 | 4 |
| MS | 21 | 15 | 6 |

Labels are each lab's own rhythm calls. JJ labels cover seconds 10 to 40. SF and MS labels cover the whole recording. Dataset: Zenodo, doi:10.5281/zenodo.23019834 (released on publication).

## Evaluation
Cross-validation with 5 folds and 3 repeats, split by animal so that no mouse is in both training and test. Thresholds were chosen inside each training fold. Intervals come from resampling animals.

| Mode | AUC [95% CI] | Recall | Specificity |
|---|---|---|---|
| Balanced | 0.959 [0.933-0.980] | 0.84 | 0.95 |
| Sensitive | 0.961 [0.934-0.983] | 0.98 | 0.72 |

Balanced-mode AUC by lab: JJ 0.997, SF 0.966, MS 0.878.

Trained without one lab and tested on it, AUC was 0.84 to 0.98, but recall fell to 0.40 to 0.67 in the balanced mode on SF and MS because the threshold did not carry over.

On six recordings from an outside lab, the sensitive mode made all six calls correctly (one AF, two sinus rhythm, and one each with PVCs, PACs and second-degree AV block). The balanced mode missed the AF recording.

## Limitations
- It was trained on anesthetized mice only. On public recordings of healthy awake mice, the sensitive mode flagged 65% as AF and the balanced mode 6%.
- It needs at least 40 s and does not score the first 10 s of a recording.
- AF with regular RR intervals, such as flutter with fixed conduction, is missed. So is AF much shorter than a 10 s window.
- Irregular rhythms that are not AF can be flagged, including irregular sinus rhythm, frequent ectopic beats and junctional rhythm.
- SF and MS contribute only 10 non-AF recordings, so specificity in those labs is uncertain.
- Part of what the model learned is heart rate, since AF mice in the training data had faster hearts.
- External testing is limited to six recordings from one lab.

## Using it in a new lab
Check the thresholds on your own labelled recordings before relying on the calls. `calibrate.py` does this with at least 10 AF and 10 non-AF recordings and keeps a new threshold only if it does better on mice left out of the tuning.
