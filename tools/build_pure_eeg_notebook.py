"""Builds pure_eeg.ipynb: the whole pure EEG analysis, one section per stage (G0, G1, protocol B, protocol A) and one
cell per run step of pure_eeg/run.py, each with its explanation, its tables and its figures. The notebook is written
with no outputs. Run from the repo root:
env/Scripts/python.exe tools/build_pure_eeg_notebook.py

Every code cell starts with a marker "# PURE-{stage} {step}"; a cell that trains says so: "# PURE-{stage}-TRAIN {step}".
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pure_eeg.run import STEPS  # noqa: E402

TITLE = """# Pure EEG model: interpretability, and the protocol of Amiri and Shalchyan (2025)

This notebook runs and shows the pure EEG analysis (spec `docs/superpowers/specs/2026-11-25-pure-eeg-analysis-design.md`)
in four stages. Each step is one section: a short explanation of what it does and what to look for, then one cell that
runs it and shows its tables and figures. Every cell can be re-run on its own: finished training runs, map files and
saved tables are reused, and each cell re-reads its step's saved tables, so the notebook also works after a kernel
restart.

## The two questions

1. Does a pure EEG model (the EEG-only transformer and graph attention network, with kinematic data nowhere) have
   attention maps that are meaningful by criteria fixed before any result?
2. How do a model with no brain signal (a timing-only ridge) and our pure EEG model score under the evaluation protocol
   of Amiri and Shalchyan, CMPB 271:108983, 2025 (their Table 2, overall CC: CNN-LSTM 0.58, mLR 0.56, MLP 0.52)?

**The pure model never sees kinematic data:** not as input, teacher, loss (the per-hold term has weight 0), hold
detection, sample weighting, normalisation, early stopping or model selection. Task events are used only for
evaluation and analysis (event-locked maps, the phase-matched swap, the timing ridge). No test data enter any fit.

## The stages

| stage | what | trains? |
|---|---|---|
| G0 | criteria on the existing EEG-only checkpoints (trained with the per-hold term): exploratory, never decides | no |
| G1 | the pure model under our strict protocol (whole series held out): accuracy, swaps, maps, criteria | 18 runs |
| B | their EMG target, series and 40-part split, with our EEG band power: timing ridge and the pure model | 60 runs |
| A | their full preprocessing from the raw files (EEG and EMG): their mLR, timing ridge, the pure model | 60 runs, only if B is positive |

## The criteria (spec 5.2, fixed before any result)

Decided on the **gradient-weighted rollout** of the prediction E at lift-off; plain rollout is reported next to it and
never decides.

| # | criterion | pass if |
|---|---|---|
| C1 | faithful | deleting the top 5% of (time, electrode) cells changes E more than 10 random deletions, in at least 10 of 12 participants |
| C2 | reproducible | split-half reliability of the group map at least 0.6, and seed-to-seed Spearman above its label-shuffle null in 2 of the 3 three-seed participants (G0: 9 of 12) |
| C3 | physiological | sign-flip p < 0.05 for the Spearman with beta ERD before lift-off, and the group top 3 electrodes all sensorimotor |
| C4 | not artifact | the group share of 13 frontal, temporal and occipital edge electrodes at most 13/32 |
| C5 | muscle-specific | between-muscle map distance above between-seed distance in all 3 three-seed participants (G0: sign-flip p < 0.05) |

"Meaningful interpretability" = C1 to C4 pass; C5 is reported. **B is positive** (`b_positive`) when the pure model's
overall CC under their protocol is at least their CNN-LSTM's 0.58 and G1 is meaningful. Protocol A runs only then.

## Run order

1. G0: `g0_maps` (inference only), `g0_criteria`.
2. G1: `train_strict` (the user trains: 18 runs, seed 0 for P1 to P12, seeds 1 and 2 for P2, P6, P9), `strict_eval`,
   `strict_maps`, `strict_criteria`.
3. Protocol B: `b_data`, `b_timing` (ridge fits only), `train_b` (the user trains: 60 runs, repeats 0 to 4), `b_eval`.
4. Protocol A, only if `b_positive`: `a_data`, `a_mlr` (the reproduction gate: their mLR within 0.05 of 0.56),
   `a_timing`, `train_a` (the user trains: 60 runs), `a_eval`, `a_strict_linear`.

The same steps run from the command line, for example `env/Scripts/python.exe -m pure_eeg.run --step train_strict`.
Results go to `pure_eeg/results/`, checkpoints to `outputs/checkpoints_pure_eeg/{strict,B,A}/`. Every output, and every
deviation from their protocol, is described in `pure_eeg/README.md`.
"""

SETUP = """# PURE-SETUP setup
%matplotlib inline
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
from IPython.display import display, Markdown

from pure_eeg import run, plots
from pure_eeg.config import strict_run_dir
from pure_eeg.criteria import meaningful
from pure_eeg.maps import EVENTS
from v2.tokens import FS_TOK

pd.set_option("display.max_columns", 40); pd.set_option("display.width", 200)

PARTICIPANTS = "all"          # "all", "1-4" or "1,3,5"; the criteria steps always read all 12
DEVICE = None                 # None: cuda when available, else cpu; or "cpu", "cuda"
ALLOW_MISSING = False         # True: strict_eval, b_eval and a_eval evaluate the finished runs when some are missing
RUN_TRAINING = False          # True: the TRAIN cells train here; False: they print the command and show what exists

def train_command(step):
    \"\"\"The command line that runs a training step with this notebook's settings.\"\"\"
    device = f" --device {DEVICE}" if DEVICE else ""
    return f"env/Scripts/python.exe -m pure_eeg.run --step {step} --participants {PARTICIPANTS}{device}"

def show(fig):
    \"\"\"Show a figure inside this cell and free it.\"\"\"
    display(fig); plt.close(fig)

def table(stage, filename):
    \"\"\"A table a step saved in pure_eeg/results/{stage}/ (None until the step has written it).\"\"\"
    path = ctx.folder(stage) / filename
    return pd.read_csv(path) if path.exists() else None

def b_verdict():
    \"\"\"Spec 5.3 from the saved tables: True or False, or None while protocol_B/summary.csv or g1_strict/criteria.csv
    is missing, or the summary does not cover P1 to P12 x repeats 0..4 or has a NaN CC (run.b_not_decided).\"\"\"
    summary, criteria = table("protocol_B", "summary.csv"), table("g1_strict", "criteria.csv")
    return None if summary is None or criteria is None else run.b_positive(summary, criteria)

def protocol_a_allowed():
    \"\"\"Spec 5.4: protocol A runs only if B is positive. Says why not, and returns whether the cell may run.\"\"\"
    verdict = b_verdict()
    if verdict is not True:
        print("protocol A not run: B is " + ("not decided yet (run strict_criteria, and b_eval over all 12 "
                                             "participants and 5 repeats)" if verdict is None else "not positive"))
    return verdict is True

def data_summary(data, source):
    \"\"\"One row per participant of a protocol data step: series, length, lifts, parts and the strict split.\"\"\"
    return pd.DataFrame([{"participant": k, "series": d["protocol"]["series"].tolist(),
                          "tokens (10 Hz)": len(d["protocol"]["emg"]), "minutes": round(len(d["protocol"]["emg"]) / 600, 1),
                          "lifts": len(d["protocol"]["lifts"]), "parts": len(d["protocol"]["part_starts"]),
                          "strict split": d["strict"]["split"]} for k, d in data.items()]).assign(protocol=source)

def protocol_tables(source):
    \"\"\"Model table and summary of b_eval or a_eval: overall next to their Table 2, and per participant.\"\"\"
    folder = f"protocol_{source}"
    model, summary = table(folder, "model.csv"), table(folder, "summary.csv")
    if summary is not None:
        display(Markdown(f"**Protocol {source}, overall (mean over participants and muscles of the mean over repeats), "
                         "next to their Table 2 (`cnn_lstm_cc`, `mlr_cc`, `mlp_cc`)**"))
        display(summary.round(3))
    if model is not None:
        display(Markdown(f"**Protocol {source}, CC per participant: our pure model against their Table 2**"))
        display(plots.table2_participants(model).round(3))
        show(plots.table2_figure(model))
        display(Markdown("**CC per participant and muscle (mean over repeats)**"))
        display(model.groupby(["subject", "muscle"]).cc.mean().unstack("muscle").round(3))

ctx = run.PureContext(participants=PARTICIPANTS, device=torch.device(DEVICE) if DEVICE else None,
                      allow_missing=ALLOW_MISSING)
run.step_setup(ctx)"""

STAGE_TEXT = {
    "G0": """# G0: first look at the existing EEG-only checkpoints

The EEG-only checkpoints of the earlier analysis (`outputs/checkpoints_v3/E0/s{0,1,2}/P{1..12}`), inference only. These
runs used the per-hold loss term (its holds come from the force sensors) in the loss and in epoch selection, so **G0
is exploratory and never counts toward any decision**. It shows early whether the maps look like anything at all.""",
    "G1": """# G1: the pure EEG model under the strict protocol

The same EEG-only network with the per-hold term at weight 0 and no teacher, trained by the user on the strict split
(whole series held out: 2 test series, 1 validation series, the rest for training). 18 runs: seed 0 for all 12
participants, seeds 1 and 2 for P2, P6 and P9 (lowest, median and highest offline EEG-only r). G1 decides the
interpretability question.""",
    "B": """# Protocol B: their target, series and split, our EEG features

Their EMG envelope (from the raw 4 kHz EMG, as their section 2.3) of the surface and mixed series, cut into 40 parts
at LED-on; per repeat r = 0 to 4 (seed r) one random part is the test part and one the validation part. Our cached
EEG band power (ICA-cleaned per whole series: a stated deviation) at 10 Hz. Two models: a timing-only ridge (no brain
signal) and the pure EEG model at 10 Hz tokens (window 80, stride 20, inference hop 40).""",
    "A": """# Protocol A: their full preprocessing (only if B is positive)

Their EEG features from the raw 500 Hz EEG (common average reference, 0.5 to 50 Hz, 100 Hz, five band envelopes at
10 Hz: 160 features, z-scored with training parts only) and their target and split as in B. **Every cell below runs
only if `b_positive` is True**; otherwise it says why it did not run. Their mLR is the reproduction check: no other A
result is read unless its overall CC is within 0.05 of their 0.56.""",
}

SECTIONS = {
    "g0_maps": ("G0", """Plain and gradient-weighted attention rollout of the prediction E, on a window of 8 s centred on every test
lift-off and first touch, for each existing EEG-only checkpoint (seeds 0, 1, 2 of all 12 participants). One map file
per checkpoint and event in `pure_eeg/results/g0_first_look/interp/maps/`; files that exist are skipped. About 80 s per
checkpoint and event on the GPU.

**Look for:** group maps over sensorimotor electrodes (C3, Cz, CP1) rather than the edge of the cap, and a time curve
that peaks near the event.""",
                """# PURE-G0 g0_maps
run.step_g0_maps(ctx)
for event in EVENTS:
    maps = plots.stage_maps(ctx.results, "g0", event, seeds=run.G0_SEEDS)
    if not maps:
        print(f"G0 {event}: no map files yet"); continue
    display(Markdown(f"### G0 at {event}: {len(maps)} checkpoints (seeds averaged per participant)"))
    show(plots.scalp_figure(maps, f"G0, group electrode maps at {event}"))
    show(plots.time_figure(maps, f"G0, share of each token of the window at {event}", rate=FS_TOK))"""),
    "g0_criteria": ("G0", """C1 to C5 on the G0 lift-off maps (all 12 participants, the three seeds averaged per participant), written to
`pure_eeg/results/g0_first_look/criteria.csv`: one row per criterion with its value, threshold and pass.

**Look for:** a first impression only. Whatever this table says, the decision waits for G1.""",
                    """# PURE-G0 g0_criteria
run.step_g0_criteria(ctx)
criteria = table("g0_first_look", "criteria.csv")
if criteria is not None:
    display(criteria)
    print(f"C1 to C4 all pass: {meaningful(criteria)} (G0 is exploratory: it never decides)")"""),
    "train_strict": ("G1", """**Training (long; the user runs it).** The pure model under the strict protocol for every run of the seed plan.
Early stopping and the best epoch use the validation loss of E alone. Finished runs are skipped, so the cell can be
re-run after an interruption. Checkpoints: `outputs/checkpoints_pure_eeg/strict/s{seed}/P{p}/`.

**Look for:** validation curves that flatten, and similar curves across the seeds of P2, P6 and P9.""",
                     """# PURE-G1-TRAIN train_strict
if RUN_TRAINING:
    run.step_train_strict(ctx)
else:
    print(train_command("train_strict"))
hist = plots.history_table({(f"seed {s}", f"P{p}"): strict_run_dir(s, p, ctx.checkpoints) for s, p in run.strict_runs(ctx)})
if len(hist):
    display(hist.groupby(["run", "subject"]).agg(epochs=("epochs_run", "first"), best_epoch=("best_epoch", "first"),
                                                 best_val_loss=("val_e", "min")).round(4))
show(plots.training_figure(hist))"""),
    "strict_eval": ("G1", """Every strict run on its test series: accuracy (r, VAF, CCC at 500 Hz and at 50 Hz), the shuffle and swap nulls
of the test EEG, and the **phase-matched swap** (`v3.nulls.evaluate_phase_matched_swap`: the EEG of another trial of
the same weight and surface, time-warped so all task events line up). `comparison.csv` puts each run next to the
earlier EEG-only model with the same seed (trained with the per-hold term) and the timing models `phase` and `cue`.

**Look for:** the pure model close to the earlier EEG-only model (the per-hold term was not what made it work);
points above the diagonal in the swap plot (trial-specific EEG); both against `phase`, the task clock alone.""",
                    """# PURE-G1 strict_eval
run.step_strict_eval(ctx)
standard, nulls = table("g1_strict", "standard.csv"), table("g1_strict", "nulls.csv")
phase_swap, comparison = table("g1_strict", "phase_swap.csv"), table("g1_strict", "comparison.csv")
if standard is not None:
    display(Markdown("**Accuracy on the test series: mean r, VAF and CCC per rate and muscle (mean over runs)**"))
    display(standard.groupby(["rate", "muscle"])[["r", "vaf", "ccc"]].mean().unstack("rate").round(3))
if nulls is not None:
    display(Markdown("**Nulls: r with the real test EEG, with shuffled blocks and with swapped blocks (mean over runs)**"))
    display(nulls.groupby("muscle")[["E_r", "E_r_shuffle_mean", "E_r_swap_mean", "E_p_swap"]].mean().round(3))
if phase_swap is not None:
    display(Markdown("**Phase-matched swap per participant (mean over muscles and seeds)**"))
    display(phase_swap.groupby("subject")[["r_true", "r_swap", "delta"]].mean().round(3))
    show(plots.swap_figure(phase_swap))
if comparison is not None:
    display(Markdown("**Pure model against the earlier EEG-only model (same seed) and the timing models, per run**"))
    display(comparison.round(3))
    show(plots.accuracy_figure(comparison))"""),
    "strict_maps": ("G1", """The maps of every strict run, as in G0, in `pure_eeg/results/g1_strict/interp/maps/`. The group maps use seed 0
only, so every participant counts once with the same training (spec 5.2b); the method checks cover all 18 runs.
- group electrode maps and time curves, both methods; the muscle graph and the electrode-graph layers;
- deletion curves: deleting 5, 10, 20 and 40% of the (time, electrode) cells each method ranks highest, against random cells;
- the weight-shuffle check: Spearman between the map of the trained model and of a weight-shuffled copy (good: near 0);
- the rest contrast: the lift-off map minus the map of a rest window after the same lift, paired t per electrode with
  max-T correction.

**Look for:** deletion curves of the gradient-weighted rollout above the random curve, shuffle correlations near 0, and
a rest contrast over sensorimotor electrodes.""",
                    """# PURE-G1 strict_maps
run.step_strict_maps(ctx)
for event in EVENTS:
    every = plots.stage_maps(ctx.results, "g1_strict", event)                 # all runs: the method checks
    maps = plots.stage_maps(ctx.results, "g1_strict", event, seeds=[0])       # seed 0: the group maps
    if not maps:
        print(f"G1 {event}: no map files yet"); continue
    display(Markdown(f"### G1 at {event}: {len(maps)} participants (seed 0), {len(every)} checkpoints"))
    show(plots.scalp_figure(maps, f"G1, group electrode maps at {event}"))
    show(plots.time_figure(maps, f"G1, share of each token of the window at {event}", rate=FS_TOK))
    show(plots.graph_figure(maps, f"G1, muscle graph at {event}"))
    show(plots.graph_figure(maps, f"G1, electrode-graph layers at {event}", kind="electrode"))
    show(plots.deletion_figure(maps, f"G1, deletion at {event}"))
    display(Markdown("**Weight-shuffle check, every checkpoint (Spearman; good: near 0)**"))
    display(plots.shuffle_table(every).round(3))
    display(Markdown("**Rest contrast, every checkpoint (max-T corrected p < 0.05)**"))
    display(plots.rest_table(every))
    show(plots.rest_figure(maps, f"G1, {event} minus rest"))"""),
    "strict_criteria": ("G1", """C1 to C5 on the G1 lift-off maps, written to `pure_eeg/results/g1_strict/criteria.csv`. **This table decides the
interpretability question**, and its C1 to C4 enter the B verdict.""",
                        """# PURE-G1 strict_criteria
run.step_strict_criteria(ctx)
criteria = table("g1_strict", "criteria.csv")
if criteria is not None:
    display(criteria)
    print(f"meaningful interpretability (C1 to C4 all pass): {meaningful(criteria)}")"""),
    "b_data": ("B", """Builds and caches, per participant, the protocol B data (our band power and their envelope of the surface and
mixed series at 10 Hz, the lifts and the 40 parts) and the target and events of all 9 series for the strict
counterpart, in `pure_eeg/results/protocol_B/cache/`. No fitting.

**Look for:** 4 series and about 124 lifts per participant (their "124 trials"; the actual count is used), 40 parts.""",
               """# PURE-B b_data
data = run.step_b_data(ctx)
if data:
    display(data_summary(data, "B"))"""),
    "b_timing": ("B", """The timing-only ridge: event-locked Gaussian bumps of all 8 task events (`phase`) or of the LED only (`cue`), no
EEG and no movement signal. Under their protocol (repeats 0 to 4) without a gap, and with a **5 s guard gap** (training
samples within 5 s of the test and validation parts dropped) to measure how much boundary leakage inflates the score;
and with whole series held out (the strict split). Ridge fits only.

**Look for:** how close a model with no brain signal gets to their 0.58, and how much the guard gap takes away.""",
                 """# PURE-B b_timing
run.step_b_timing(ctx)
timing = table("protocol_B", "timing.csv")
if timing is not None:
    timing = timing.assign(split=np.where(timing["repeat"] < 0, "whole series held out", "their 40 parts"))
    display(Markdown("**Timing-only ridge, overall (mean over muscles, participants and repeats); their Table 2: "
                     "CNN-LSTM 0.58, mLR 0.56, MLP 0.52**"))
    display(timing.groupby(["split", "variant", "gap_s"])[["cc", "r2", "nrmse"]].mean().round(3))
    display(Markdown("**CC per participant: their parts without and with the 5 s guard gap (`gap_s`), and whole series held out**"))
    display(timing.groupby(["subject", "variant", "split", "gap_s"]).cc.mean().unstack(["variant", "split", "gap_s"]).round(3))"""),
    "train_b": ("B", """**Training (long; the user runs it).** The pure model under their protocol at 10 Hz: one run per participant and
repeat (seed = repeat), trained on the 38 training parts, early stopping on the validation part. Finished runs are
skipped. Checkpoints: `outputs/checkpoints_pure_eeg/B/r{repeat}/P{p}/`.""",
                """# PURE-B-TRAIN train_b
if RUN_TRAINING:
    run.step_train_b(ctx)
else:
    print(train_command("train_b"))
hist = plots.history_table({(f"repeat {r}", f"P{p}"): folder for r, p, folder in run.b_runs(ctx, "B")})
if len(hist):
    display(hist.groupby(["run", "subject"]).agg(epochs=("epochs_run", "first"), best_epoch=("best_epoch", "first"),
                                                 best_val_loss=("val_e", "min")).round(4))
show(plots.training_figure(hist))"""),
    "b_eval": ("B", """CC, R2 and nRMSE (their eqs. 6 to 8) of every B run on its test part, `model.csv`, and the overall summary next to
their Table 2 with the timing ridge rows, `summary.csv`. Then the verdict `b_positive`: the pure model's overall CC at
least their CNN-LSTM's 0.58, and G1 meaningful (C1 to C4).

**Look for:** the pure model against their CNN-LSTM, and against the timing ridge under the same protocol.""",
               """# PURE-B b_eval
run.step_b_eval(ctx)
protocol_tables("B")
verdict = b_verdict()
display(Markdown("**B positive** (`b_positive`: overall CC at least their CNN-LSTM's 0.58, and G1 meaningful): "
                 + {True: "yes, protocol A may run", False: "no, protocol A is not run",
                    None: "not decided yet (needs g1_strict/criteria.csv and protocol_B/summary.csv over all 12 "
                          "participants and 5 repeats with no NaN CC; see the b_eval log)"}[verdict]))"""),
    "a_data": ("A", """Builds and caches their EEG features from the raw files (one z-scored copy per repeat, statistics from that
repeat's training parts) and the strict data of all 9 series, in `pure_eeg/results/protocol_A/cache/`. About 40 s per
participant.""",
               """# PURE-A a_data
if protocol_a_allowed():
    data = run.step_a_data(ctx)
    if data:
        display(data_summary(data, "A"))"""),
    "a_mlr": ("A", """Their mLR (least squares on the 160 features) per participant and repeat, and **the reproduction gate**: its
overall CC must be within 0.05 of their 0.56. If it fails, stop and investigate before reading any other A result;
the later A steps refuse to run until it passes.""",
              """# PURE-A a_mlr
if protocol_a_allowed():
    run.step_a_mlr(ctx)
    mlr = table("protocol_A", "mlr.csv")
    if mlr is not None:
        passed, cc, why = run.mlr_reproduction_gate(mlr)
        display(mlr.groupby("subject")[["cc", "r2", "nrmse"]].mean().round(3))
        print(f"reproduction gate (overall CC {cc:.3f} within 0.05 of their 0.56): "
              + {True: "passed", False: "FAILED, investigate before reading any other A result",
                 None: f"not decided ({why})"}[passed])"""),
    "a_timing": ("A", """The timing-only ridge on protocol A's target (repeats 0 to 4, gap 0 and 5 s). Ridge fits only.""",
                 """# PURE-A a_timing
if protocol_a_allowed():
    run.step_a_timing(ctx)
    timing = table("protocol_A", "timing.csv")
    if timing is not None:
        display(timing.groupby(["variant", "gap_s"])[["cc", "r2", "nrmse"]].mean().round(3))"""),
    "train_a": ("A", """**Training (long; the user runs it).** The pure model on their 160 features (5 bands as the band axis), one run
per participant and repeat. Checkpoints: `outputs/checkpoints_pure_eeg/A/r{repeat}/P{p}/`.""",
                """# PURE-A-TRAIN train_a
if protocol_a_allowed():
    if RUN_TRAINING:
        run.step_train_a(ctx)
    else:
        print(train_command("train_a"))
    hist = plots.history_table({(f"repeat {r}", f"P{p}"): folder for r, p, folder in run.b_runs(ctx, "A")})
    if len(hist):
        display(hist.groupby(["run", "subject"]).agg(epochs=("epochs_run", "first"), best_epoch=("best_epoch", "first"),
                                                     best_val_loss=("val_e", "min")).round(4))
    show(plots.training_figure(hist))"""),
    "a_eval": ("A", """As `b_eval` for protocol A, with their mLR in the summary: the only clean "different model, same input" comparison
with their CNN-LSTM.""",
               """# PURE-A a_eval
if protocol_a_allowed():
    run.step_a_eval(ctx)
    protocol_tables("A")"""),
    "a_strict_linear": ("A", """The strict counterparts of protocol A (spec 5.6): their mLR and the timing ridge on A's features and target with
whole series held out (the strict stratified split). Fits only.""",
                        """# PURE-A a_strict_linear
if protocol_a_allowed():
    run.step_a_strict_linear(ctx)
    strict = table("protocol_A", "strict_linear.csv")
    if strict is not None:
        display(strict.groupby("model", sort=False)[["cc", "r2", "nrmse"]].mean().round(3))"""),
}

ORDER = ["g0_maps", "g0_criteria", "train_strict", "strict_eval", "strict_maps", "strict_criteria", "b_data", "b_timing",
         "train_b", "b_eval", "a_data", "a_mlr", "a_timing", "train_a", "a_eval", "a_strict_linear"]

CLOSING = """## Reading it

- Interpretability: G1's criteria table, with the maps, deletion curves, weight-shuffle and rest contrast behind it.
  G0 is a first look only.
- Their protocol: the timing ridge with and without the guard gap (what their split lets a model with no brain signal
  reach), the pure model next to their Table 2, and the strict counterparts (G1, the strict timing rows) beside them.
- B positive: protocol A is run, and its mLR must reproduce their 0.56 before anything else in A is read. B negative:
  back to the paper design with the audit framing and the B timing table.
"""


def _cell(kind, src):
    lines = src.rstrip("\n").split("\n")
    source = [line + "\n" for line in lines[:-1]] + [lines[-1]]
    if kind == "markdown":
        return {"cell_type": "markdown", "metadata": {}, "source": source}
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": source}


def build() -> dict:
    trains = {name: t for name, _, t in STEPS}
    cells = [_cell("markdown", TITLE),
             _cell("markdown", "## Setup\n\nImports, the run context and the notebook's helpers. Change the "
                               "settings below to run a subset or on another device. `RUN_TRAINING` is False, so "
                               "\"Run All\" starts no training: each training cell prints its command line instead "
                               "and shows the runs that exist."),
             _cell("code", SETUP)]
    stage = None
    for name in ORDER:
        st, text, code = SECTIONS[name]
        if st != stage:
            cells.append(_cell("markdown", STAGE_TEXT[st]))
            stage = st
        cells.append(_cell("markdown", f"## {st}: {name} ({'trains' if trains[name] else 'no training'})\n\n{text}"))
        cells.append(_cell("code", code))
    cells.append(_cell("markdown", CLOSING))
    return {"cells": cells,
            "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                         "language_info": {"name": "python"}},
            "nbformat": 4, "nbformat_minor": 5}


if __name__ == "__main__":
    Path("pure_eeg.ipynb").write_text(json.dumps(build(), indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print("wrote pure_eeg.ipynb")
