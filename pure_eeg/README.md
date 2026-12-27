# Pure EEG analysis: how to run it, what it writes, and how it departs from the protocol it copies

This folder holds the pure EEG analysis of the spec `docs/superpowers/specs/2026-11-25-pure-eeg-analysis-design.md`:

1. **Interpretability.** Does a pure EEG model (the EEG-only transformer and graph attention network, with no
   kinematic data anywhere) have attention maps that pass criteria C1 to C5, fixed before any result (spec 5.2)?
2. **Their protocol.** How do a timing-only ridge (no brain signal) and the pure model score under the evaluation
   protocol of Amiri and Shalchyan, "Decoding Muscle Activity via CNN-LSTM from 3D Spatiotemporal EEG", CMPB
   271:108983, 2025 (their Table 2, overall CC: CNN-LSTM 0.58, mLR 0.56, MLP 0.52)?

The pure model never sees kinematic data: not as input, teacher, loss (the per-hold term has weight 0, the guide is
off), hold detection, sample weighting, normalisation, early stopping or model selection.
`pure_eeg.config.check_kinematics_free` runs before every training. Task events (`P{p}_AllLifts.mat`) are used only for
evaluation and analysis: event-locked maps, the phase-matched swap and the timing ridge.

## How to run

Every step runs from the repository root, from the command line or from the notebook `pure_eeg.ipynb` (one cell per
step; rebuild it with `env/Scripts/python.exe tools/build_pure_eeg_notebook.py`). Steps that train are run by the user.

| order | step | what | trains |
|---|---|---|---|
| 1 | `g0_maps`, `g0_criteria` | G0: maps and criteria of the existing EEG-only checkpoints (exploratory) | no |
| 2 | `train_strict` | G1: the pure model under the strict protocol, 18 runs | yes |
| 3 | `strict_eval`, `strict_maps`, `strict_criteria` | G1: accuracy, nulls, phase-matched swap, maps, criteria | no |
| 4 | `b_data`, `b_timing` | protocol B: data, and the timing-only ridge (ridge fits only) | no |
| 5 | `train_b` | protocol B: the pure model, 60 runs | yes |
| 6 | `b_eval` | protocol B: metrics, summary next to their Table 2, and whether B is positive | no |
| 7 | `a_data`, `a_mlr`, `a_timing`, `train_a`, `a_eval`, `a_strict_linear` | protocol A, only if B is positive | `train_a` |

```
env/Scripts/python.exe -m pure_eeg.run --step g0_maps,g0_criteria
env/Scripts/python.exe -m pure_eeg.run --step train_strict --participants all
env/Scripts/python.exe -m pure_eeg.run --step strict_eval,strict_maps,strict_criteria
env/Scripts/python.exe -m pure_eeg.run --step b_data,b_timing
env/Scripts/python.exe -m pure_eeg.run --step train_b --participants all
env/Scripts/python.exe -m pure_eeg.run --step b_eval
# only if b_eval logs "B positive (pure model CC >= their CNN-LSTM, and G1 meaningful): True":
env/Scripts/python.exe -m pure_eeg.run --step a_data,a_mlr
env/Scripts/python.exe -m pure_eeg.run --step a_timing
env/Scripts/python.exe -m pure_eeg.run --step train_a --participants all
env/Scripts/python.exe -m pure_eeg.run --step a_eval,a_strict_linear
```

Options:
- `--dry-run` prints what each step would do and where it would write, and runs nothing.
- `--step all` runs `setup` to `b_eval` (it includes `train_strict` and `train_b`); protocol A runs only when named.
- `--participants 1-4` or `1,3,5` selects participants. The criteria steps always read all 12 participants' maps.
- `--allow-missing` lets `strict_eval`, `b_eval` and `a_eval` evaluate the finished runs when planned runs are missing
  (they are listed; `strict_eval` writes `missing_runs.csv`). Without it these steps refuse.
- `--ignore-gate` runs `a_timing`, `train_a`, `a_eval` and `a_strict_linear` although the mLR reproduction gate has not
  passed: for investigation only.
- `--rebuild-data` rebuilds the data caches (`protocol_B/cache`, `protocol_A/cache` and the strict token cache
  `data/cache`) even when they exist. Use it after changing bands, envelope or feature settings: the protocol caches do
  not record them, so without the flag a stale cache is reused.
- `--device cpu` or `cuda` (default: cuda when available).

Finished training runs (a `history.json` in the run folder) are skipped, so every step can be re-run after an
interruption. A map file stores the epoch and a hash of the `best.pt` it came from; it is skipped only when that is the
current `best.pt`, and recomputed when the run was retrained. The map steps' dry run names any missing checkpoint.

Every checkpoint that is loaded as pure (strict, B and A) must have a stored config that passes
`check_kinematics_free`; otherwise the step stops and names the file. G0's checkpoints are not checked: they were
trained with the per-hold term and are exploratory.

In the notebook, `RUN_TRAINING = False` (setup cell) keeps "Run All" from training: each training cell then prints the
command line that runs its step.

### Runs

- **G1, strict protocol** (whole series held out: the strict stratified split, 2 test series, 1 validation series):
  seed 0 for P1 to P12, plus seeds 1 and 2 for P2, P6 and P9 (lowest, median and highest offline EEG-only r): 18 runs,
  50 Hz tokens as the earlier EEG-only runs.
- **Protocols B and A:** one run per participant and repeat r = 0 to 4, seed = r: 60 runs each. 10 Hz tokens: window
  80 (8 s), stride 20, inference hop 40.

### Decision rules (fixed before any result)

- **Meaningful interpretability:** C1, C2, C3 and C4 pass in G1, decided on the gradient-weighted rollout (plain rollout
  is reported and never decides). C5 is reported. G0 never decides: its checkpoints were trained with the per-hold term.
- **Sign-flip reading (ruling R11):** a sign-flip test (C3, and C5 in G0) passes only with a two-sided p < 0.05 and a
  positive mean. This reading was fixed before any result exists and is not switched afterwards.
- **B positive:** the pure model's overall CC under protocol B is at least their CNN-LSTM's 0.58, and G1 is meaningful.
  Only then is protocol A run.
- **Reproduction gate (protocol A):** their mLR, refitted here, must reach an overall CC within 0.05 of their 0.56
  before any other A result is computed or read. `a_mlr` logs it; the later A steps refuse until it passes.
- Both rules are over all 12 participants and repeats 0 to 4. A table that covers fewer (a `--participants` subset, or
  `--allow-missing` with unfinished runs) or has a NaN CC (their eq. 6 on a constant prediction, which the means would
  skip) leaves the rule **not decided**: `b_eval` and `a_mlr` log why, and protocol A stays closed.

## Outputs

Results go to `pure_eeg/results/` (not tracked by git). Checkpoints of the user's runs go to
`outputs/checkpoints_pure_eeg/strict/s{seed}/P{p}/`, `outputs/checkpoints_pure_eeg/B/r{repeat}/P{p}/` and
`outputs/checkpoints_pure_eeg/A/r{repeat}/P{p}/` (`best.pt`, `history.json`, `metrics.csv`).

| file | contents |
|---|---|
| `pure_eeg/results/data/cache/P{p}.pkl` | tokens of the strict protocol (the v3 data loading, training series statistics) |
| `pure_eeg/results/g0_first_look/interp/maps/s{seed}_P{p}_{event}.npz` | maps of one G0 checkpoint at `lift_off` or `first_touch` |
| `pure_eeg/results/g0_first_look/criteria.csv` | C1 to C5 of G0: `criterion`, `value`, `threshold`, `passed`, `detail` |
| `pure_eeg/results/g1_strict/standard.csv` | r, CCC, RMSE, VAF per run, muscle and rate (500 Hz upsampled, 50 Hz tokens) |
| `pure_eeg/results/g1_strict/nulls.csv` | r with the real test EEG, with shuffled and with swapped blocks |
| `pure_eeg/results/g1_strict/phase_swap.csv` | the phase-matched swap (`v3.nulls.evaluate_phase_matched_swap`) |
| `pure_eeg/results/g1_strict/comparison.csv` | per run: `pure_r`, the earlier EEG-only model with the same seed (`e0_r`), the timing models (`phase_r`, `cue_r`), swap deltas |
| `pure_eeg/results/g1_strict/missing_runs.csv` | only after `--allow-missing`: the planned runs that had no checkpoint |
| `pure_eeg/results/g1_strict/interp/maps/s{seed}_P{p}_{event}.npz` | maps of one strict run |
| `pure_eeg/results/g1_strict/criteria.csv` | C1 to C5 of G1 (decides) |
| `pure_eeg/results/protocol_B/cache/P{p}.npz`, `P{p}_strict.npz` | protocol B data at 10 Hz; target and events of all 9 series |
| `pure_eeg/results/protocol_B/timing.csv` | timing ridge: `subject`, `repeat` (-1: whole series held out), `variant` (`phase`, `cue`), `gap_s` (0 or 5), `muscle`, `cc`, `r2`, `nrmse` |
| `pure_eeg/results/protocol_B/model.csv` | pure model: `subject`, `repeat`, `muscle`, `cc`, `r2`, `nrmse` |
| `pure_eeg/results/protocol_B/summary.csv` | overall CC (`cc`, `cc_sd`), R2, nRMSE of the pure model and the timing ridge (gap 0), next to their Table 2 (`cnn_lstm_cc`, `mlr_cc`, `mlp_cc`, `cc_minus_cnn_lstm`); coverage `n_subjects`, `n_runs`, and `n_nan` (rows with a NaN CC, left out of the means) |
| `pure_eeg/results/protocol_A/cache/...` | protocol A data (one z-scored feature copy per repeat) and strict data |
| `pure_eeg/results/protocol_A/mlr.csv` | their mLR per participant, repeat and muscle |
| `pure_eeg/results/protocol_A/timing.csv`, `model.csv`, `summary.csv` | as under B; the summary adds the mLR row |
| `pure_eeg/results/protocol_A/strict_linear.csv` | mLR and the timing ridge with whole series held out: `subject`, `model`, `muscle`, `cc`, `r2`, `nrmse` |

A map file holds, for both methods (plain rollout and gradient-weighted rollout of E), the electrode map, the time
curve, the time x electrode map, the electrode-graph layer matrices and the muscle-graph matrix, averaged over all test
events whose 8 s window fits; the deletion curves (5, 10, 20, 40% of cells, against the mean of 10 random draws); the
weight-shuffle Spearman; and the rest contrast (paired t and max-T corrected p per electrode). Overall CC under their
protocol = mean over participants and muscles of the mean over the 5 repeats. Their Table 2 is typed into
`pure_eeg/amiri2025_table2.csv` (printed pages 12 and 13 of the accepted manuscript; their muscles B and CED are this
repo's BR and ED).

## Deviations from their protocol and from the spec, stated

These are calls made where their paper or the spec cannot be followed exactly or says nothing. Each is a deliberate
choice, not an oversight, and must be reported with the results.

### Deviations from their protocol

- **Cached ICA under protocol B.** The EEG band power used under B comes from the existing cache, cleaned with ICA
  fitted per whole series. The test and validation parts sit inside those series, so the unmixing saw their EEG. ICA is
  unsupervised and uses only EEG (no EMG, no events), so this is accepted and reported, not fixed. Their pipeline has
  no ICA; protocol A has none either.
- **Train-only z-score.** Their paper z-scores the whole recording. Here every normalisation uses training data only:
  under A the z-score and the band mean-centring use the repeat's 38 training parts (one feature copy per repeat);
  under B the EEG mean and SD and the EMG scale come from the training parts; under the strict protocol from the
  training series.
- **Zero-phase filters.** Their paper does not state the filter direction. Every Butterworth filter here is zero-phase
  (`sosfiltfilt`): the 0.7 Hz low-pass of their EMG envelope, the 0.5 to 50 Hz band-pass, the five band filters and the
  1 Hz low-pass of their EEG features. Filters run within one series.
- **Gamma band (ruling R9).** Their gamma band is 30 to 50 Hz, but at 100 Hz the Nyquist frequency is 50 Hz, so a 50 Hz
  band edge is not a valid Butterworth design. Gamma is a 4th-order high-pass at 30 Hz; the earlier 0.5 to 50 Hz
  band-pass and the anti-aliased 500 to 100 Hz resampling bound it from above. The gamma envelope may differ slightly
  from theirs near Nyquist.
- **Guard gap (timing ridge only).** The pure model and the main timing-ridge rows follow their split exactly, with no
  gap. The timing ridge is also run with a 5 s guard gap (training samples within 5 s of the test and validation parts
  dropped), to measure how much boundary leakage inflates scores under their protocol.
- **Filter leakage near held-out parts.** The zero-phase filters run over whole series, so training rows within a few
  seconds of a held-out part carry some of that part's EEG (also through the smoothing of B's band power).
- **mLR training parts.** Their mLR here is fitted on the 38 training parts; their section 2.6 trains on every part but
  the test part (39 parts).
- **EMG mean removal.** The first step of their EMG envelope removes the mean of the whole series, test parts included.
- **Series crops.** Protocol A crops each series to the target's length; protocol B crops it to the shorter of the band
  power and the target.

### Strict counterparts (spec 5.6)

- **Strict test series for B's timing ridge and for A (ruling R7).** The strict counterparts (the timing ridge on the
  0.7 Hz, 10 Hz target, and A's mLR and timing ridge on A's features) hold out whole series with the project's strict
  stratified split over all 9 series (`main.dataloader.stratified_split`: test = the 2nd weight series among series 1
  to 6 and the 2nd mixed series, validation = series 9, training = the rest), not "the last two protocol series". This
  matches G1 and the earlier strict timing results (`phase` 0.814, `cue` 0.576) and avoids training on a single series.
  Under A the strict features use the training series' statistics.
- The pure model on A's features is not run under the strict protocol unless asked; G1 (50 Hz, all 9 series) is the
  strict counterpart of the B model: the same architecture under two protocols, not an identical configuration.

### Choices where their paper is silent

- EMG target: 4 kHz to 500 Hz with an anti-aliasing polyphase filter; the 20-point moving average is centred;
  500 Hz to 10 Hz by taking every 50th sample (after the 0.7 Hz low-pass). The zero-phase envelope can dip slightly
  below 0.
- EEG features (A): 500 to 100 Hz with an anti-aliasing polyphase filter, 100 to 10 Hz by taking every 10th sample
  (after the 1 Hz low-pass); the raw EEG is taken to be 500 Hz.
- EEG features (B): our log band power (4 bands, 50 Hz tokens) reduced to 10 Hz with anti-aliased decimation.
- The 40 parts hold about the same number of lifts and start at a lift's LED-on (the first at 0). Lifts without an
  LED-on are dropped. A test or validation part can span a series boundary; training segments are always cut at
  series bounds, and segments shorter than one window (80 tokens) give no training windows.
- Timing ridge: features standardised with the training rows, alpha chosen per muscle from 10^-4 to 10^4 on the
  validation rows, the final fit on the training rows only. Their mLR: ordinary least squares with an intercept on the
  160 features, fitted on the training rows, with no use of the validation rows.
- The muscle-graph prior of the pure model is the co-activation of the training envelope (training parts under B and A,
  training series under the strict protocol).

### Interpretability choices (spec 5.2 and 5.2b)

- Maps use all test events whose 8 s window fits (no cap on the number of events). The rest window of a lift is centred
  between its release and the next lift's LED-on (gaps of at least 1 s).
- Events whose 8 s window does not fit in the test series are skipped; each map file stores how many (`n_skipped`).
- C1's top deletion uses each muscle's own gradient-weighted map for that muscle's output, then the mean over muscles.
- In `criteria.csv`, C2's `value` is the split-half reliability only (`passed` also needs the seed part, given in
  `detail`); C5's `value` is a count of participants in G1 and a sign-flip p in G0.
- Strict seeds 1 and 2 use seed 0's training-window offsets (as in the earlier EEG-only runs); the seed changes the
  training randomness (initialisation, dropout, batch order), not which windows are cut.
- C1's random deletion is the mean of 10 draws per fraction. Each participant's criterion map is scaled to sum 1
  before any group mean. G0 averages its three seeds per participant; G1's group maps use seed 0 only. Sign-flip tests
  are two-sided and a pass also needs the mean above 0. Only lift-off decides; first touch is reported.

## The paper stage (main model, from 2026-12-25)

`main_eeg_decoder.ipynb` (generator: `tools/build_eeg_decoder_notebook.py`, steps: `pure_eeg/paper.py`) runs everything
paper 1 needs on our EEG features and our whole-series split: three seeds for all 12 participants, accuracy, onset and
offset (`pure_eeg/edges.py`), maps, criteria C1 to C5, removed bands and regions (`pure_eeg/occlusion.py`), and the
comparison with Amiri and Shalchyan from our split. Results: `pure_eeg/results/paper/`. Checkpoints: the same
`outputs/checkpoints_pure_eeg/strict/` folders, so the 18 earlier runs are reused. The stages above stay as they were.

    env/Scripts/python.exe -m pure_eeg.paper --step train
    env/Scripts/python.exe -m pure_eeg.paper --step accuracy,onset_offset,maps,criteria,occlusion,amiri,summary
    env/Scripts/python.exe -m pure_eeg.paper --step electrodes        # each electrode removed alone, for Figure 6a
