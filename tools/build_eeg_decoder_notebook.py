"""Builds main_eeg_decoder.ipynb: every run and result paper 1 needs from the pure EEG decoder, on our features and our
whole-series split, one section per step of pure_eeg/paper.py. The notebook is written with no outputs. Run from the
repo root:
env/Scripts/python.exe tools/build_eeg_decoder_notebook.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pure_eeg.paper import STEP_NAMES  # noqa: E402

NOTEBOOK = "main_eeg_decoder.ipynb"

TITLE = """# The EEG decoder: runs and results for paper 1

The main model: EEG in, the envelope of five muscles out. No kinematic or force signal is used anywhere, not in
training, selection or normalisation. Everything here uses **our EEG features** (log band power of 32 electrodes in
theta, alpha, beta and low gamma, 50 values per second) and **our split** (two whole recording series held out for
testing, series 9 for validation, the other six for training). Amiri and Shalchyan (2025) is a comparison made from
that same split.

**How to run:** Run All. Training comes first and is the long part. Everything resumes: finished runs, maps and per-run
results are skipped, so you can stop at any time and run the notebook again.

| section | what it answers | time on the GTX 1660 Ti |
|---|---|---|
| 1 train | 18 new runs: seeds 1 and 2 for the nine participants that had one seed | about 15 h (48 min per run on average so far) |
| 2 accuracy | how well is the envelope predicted, against chance, another trial's EEG and task timing? | about 1.5 h |
| 3 onset and offset | does each muscle switch on and off at the right time? | minutes |
| 4 maps | where and when does the decoder look? | about 1 h |
| 5 criteria | are the maps faithful, reproducible, physiological, free of artefacts, muscle-specific? | seconds |
| 6 occlusion | which bands and regions does it need? | about 1.5 h |
| 7 Amiri | how does it compare on their EMG target? | seconds |
| 8 summary | every headline number and whether its rule holds | seconds |

Evaluation times are estimates from a short test. Results go to `pure_eeg/results/paper/`, checkpoints to
`outputs/checkpoints_pure_eeg/strict/`. The same steps run from the command line:
`env/Scripts/python.exe -m pure_eeg.paper --step train`.

## Rules fixed before these runs

The unit is the participant: muscles are averaged, then seeds. Tests are two-sided Wilcoxon over 12 participants.

| rule | claim | holds if |
|---|---|---|
| C1 | maps are faithful | removing the top 5% of cells changes the output more than random cells in at least 10 of 12 |
| C2 | maps are reproducible | split-half at least 0.6, and seeds agree above chance in at least 9 of 12 |
| C3 | maps are physiological | they follow beta desynchronisation (p < 0.05) and the top 3 electrodes are sensorimotor |
| C4 | maps are not artefact | the 13 edge electrodes get at most their even share, 13/32 |
| C5 | maps are muscle-specific | muscles differ more than seeds do (p < 0.05) |
| O1 | beta matters most | r falls more without beta than without each other band (Holm) |
| O2 | sensorimotor electrodes matter | r falls more than for random sets of 11, in at least 10 of 12 and p < 0.05 |
| O3 | edge electrodes do not drive it | r falls less than for random sets of 13, p < 0.05 |
| T1 | it knows active from rest | balanced accuracy above the model that only knows the LED |
| T2 | it follows offsets lift by lift | correlation above the null and above 0, also after removing what LED-off explains |

Onset error is reported next to a fixed delay after the LED, with no claim: on the seed-0 runs the fixed delay was
closer. A rule that fails is a result too, and the summary says so."""

SETUP = """# DECODER setup
%matplotlib inline
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from IPython.display import Markdown, display

from pure_eeg import edges, paper, paper_plots as figures, plots
from pure_eeg.config import strict_run_dir
from pure_eeg.run import strict_runs
from v2.tokens import FS_TOK

pd.set_option("display.max_columns", 40); pd.set_option("display.width", 220); pd.set_option("display.max_colwidth", 90)

PARTICIPANTS = "all"          # "all", "1-4" or "1,3,5"; the criteria and the summary need all 12
RUN_TRAINING = True           # False: skip training and show the results of the runs that exist
DEVICE = None                 # None: cuda when available, else cpu

def show(fig):
    display(fig); plt.close(fig)

def say(text):
    display(Markdown(text))

ctx = paper.PaperContext(participants=PARTICIPANTS, device=torch.device(DEVICE) if DEVICE else None)
done = paper.finished_runs(ctx)
print(f"device {ctx.device}; {len(done)} of {len(strict_runs(ctx))} runs finished")"""

SECTIONS = {
    "train": ("1. Training", """Seeds 0, 1 and 2 for all 12 participants, 36 runs; the 18 that exist are skipped. Early stopping and the best epoch use
the validation series only.

**Look for:** curves that flatten, and three seeds that end at a similar loss.""", """if RUN_TRAINING:
    paper.step_train(ctx)
hist = plots.history_table({(f"seed {s}", f"P{p}"): strict_run_dir(s, p, ctx.checkpoints) for s, p in strict_runs(ctx)})
if len(hist):
    display(hist.groupby(["subject", "run"]).val_e.min().unstack("run").round(4))
show(plots.training_figure(hist))"""),
    "accuracy": ("2. Envelope prediction", """The correlation r and VAF on the two held-out series. Three references give the r its meaning:
- **shuffled EEG**: the same EEG with its time order destroyed inside 8 s blocks;
- **another trial's EEG**: a trial of the same weight and surface, stretched so the task events line up. What survives is
  what the task's timing alone explains;
- **timing models with no EEG**: one knows only when the LED came on, one knows all eight task events from the sensors (an
  upper reference no EEG system has).

The step also recomputes the 18 earlier runs and prints the largest difference from their saved values, which should be
near 0.

**Look for:** the decoder above shuffled EEG and above cue timing in most participants, and seeds close together.""",
                 """paper.step_accuracy(ctx)
accuracy, timing = paper.read(ctx, "accuracy.csv"), paper.read(ctx, "timing.csv")
if accuracy is not None:
    say("**Per muscle (mean over participants and seeds)**")
    display(accuracy.groupby("muscle")[["r", "vaf", "ccc", "r_null", "r_swap"]].mean().loc[paper.MUSCLES].round(3))
    show(figures.accuracy_figure(accuracy, timing))
    show(figures.seed_figure(accuracy))
    recorded = {}
    for (seed, p, _) in paper.finished_runs(ctx):
        if seed == 0:
            pred = paper.predictions(ctx, seed, p)
            for t in ctx.data[f"P{p}"]["tokens"]["test"]:
                recorded[f"P{p}", int(t["series"])] = (t["emg"], pred[int(t["series"])], t["lifts"])
    if recorded:
        show(figures.trace_figure(recorded, paper.MUSCLES))"""),
    "onset_offset": ("3. Muscle onset and offset", """When does each muscle switch on and off in each lift? The same rule reads the recorded and the predicted envelope: half
height, first active run that starts within 3 s of the LED. The rule uses no other event, because a window that ends with
the lift would hand the lift's length to the prediction.

- **balanced accuracy**: is the muscle active or at rest, moment by moment? Chance is 0.5;
- **median error** of onset and offset, next to a fixed delay after LED-on and LED-off learned from the training series;
- **r, lift by lift**: when this lift's muscle stops late, does the prediction stop late too? `r_given_led_off` removes
  what LED-off already explains. *decoder moved in time* is the null and must be near 0.

The decoder also reads EEG from after each moment, so this is timing accuracy, not advance warning.

**Look for:** balanced accuracy well above cue timing; be ready for onset errors larger than the fixed delay.""",
                     """paper.step_onset_offset(ctx)
table, activity, lifts = (paper.read(ctx, f"{n}.csv") for n in ("edges", "activity", "edge_lifts"))
if table is not None:
    main = table[table.frac == edges.PRIMARY]
    per = main.groupby(["edge", "source", "subject"])[edges.SCORES[1:]].mean()
    say("**Mean over participants, half-height rule**")
    display(per.groupby(["edge", "source"]).mean().round(3))
    say("**Decoder, per muscle: median error in s**")
    display(main[main.source == paper.DECODER].groupby(["edge", "muscle"]).abs_error.mean().unstack("muscle")[paper.MUSCLES].round(3))
    show(figures.edge_figure(table, activity, lifts))
    say("**Does the choice of height matter? Median error (s) at 50, 30 and 20% of the way up**")
    display(table.groupby(["edge", "source", "frac"]).abs_error.mean().unstack("frac").round(3))"""),
    "maps": ("4. Attention maps", """Which electrodes and which moments does the decoder draw on? Gradient-weighted attention rollout in an 8 s window centred on
an event, averaged over all test lifts. Lift-off is the main event (all seeds). Hand start and release (seed 0) show
whether the decoder looks elsewhere when the muscles switch on and off.

- scalp maps of the group, per method and per muscle;
- the share of attention over time around the event;
- **deletion check**: removing the cells the map ranks highest should change the output most;
- **weight-shuffle check**: a decoder with scrambled weights should give a different map (Spearman near 0).

**Look for:** C3, CP1 and C4; a deletion curve far above random; and how the time curve moves from hand start to
release.""", """paper.step_maps(ctx)
where = []
for event in paper.MAP_EVENTS:
    maps = plots.stage_maps(ctx.results, paper.STAGE, event, seeds=[0])
    if not maps:
        print(f"{event}: no maps yet"); continue
    show(plots.scalp_figure(maps, f"Attention at {event.replace('_', ' ')}"))
    show(plots.time_figure(maps, f"Attention over time around {event.replace('_', ' ')}", rate=FS_TOK))
    where.append(figures.attention_timing(maps, FS_TOK))
if where:
    say("**When: attention before the event, within 1 s of it, and its centre (mean over participants)**")
    display(pd.concat(where).groupby("event", sort=False)[["share before", "share within 1 s", "centre (s)"]].mean().round(3))
main_maps = plots.stage_maps(ctx.results, paper.STAGE, "lift_off")
if main_maps:
    show(plots.deletion_figure(main_maps, "Deletion check at lift-off"))
    say("**Weight-shuffle check (mean over runs; good: near 0)**")
    display(plots.shuffle_table(main_maps)[["rollout", "grad"]].mean().round(3).to_frame("Spearman").T)"""),
    "criteria": ("5. Interpretability criteria", """C1 to C5 from the lift-off maps. Reproducibility (C2) and muscle specificity (C5) now rest on three seeds for all 12
participants; before, only three participants had them.""", """paper.step_criteria(ctx)
criteria = paper.read(ctx, "criteria.csv")
if criteria is not None:
    display(criteria)"""),
    "occlusion": ("6. What the decoder needs: bands and regions", """The maps say where the decoder looks. This section asks what it loses when that input is taken away, which is stronger
evidence. A band, a group of electrodes, or one band in one region is set to its average, and r is measured again.
Regions are compared with random electrode sets of the same size, so a larger region is not favoured. The last table
repeats the test with time-shuffled EEG as the filling.

**Look for:** the largest loss for beta and for the sensorimotor electrodes. If another band wins, the paper has to say
that instead of beta.""", """paper.step_occlusion(ctx)
occlusion = paper.read(ctx, "occlusion.csv")
if occlusion is not None:
    show(figures.occlusion_figure(occlusion))
    kinds = occlusion[(occlusion["fill"] == "mean") & occlusion.kind.isin(["none", "band_only", "region_only"])]
    say("**r with only one band, or only one region, left**")
    display(kinds.groupby(["kind", "name"], sort=False).r.mean().round(3).to_frame())
    say("**r lost without the left or the right sensorimotor electrodes (the right hand does the task)**")
    display(occlusion[occlusion.kind == "side"].groupby(["name", "muscle"])["drop"].mean().unstack("muscle")[paper.MUSCLES].round(3))
    say("**Same test, two fillings: r lost**")
    both = occlusion[occlusion.kind.isin(["band", "region"])]
    display(both.groupby(["kind", "name", "fill"], sort=False)["drop"].mean().unstack("fill").round(3))"""),
    "amiri": ("7. Comparison with Amiri and Shalchyan (2025)", """Our predictions on our held-out series, scored on **their** EMG target (0.7 Hz envelope at 10 Hz) with **their** metric CC.
Next to them: their linear model fitted on our split, and their published values.

The published values come from their own split, where the test part lies inside a series whose other lifts are in
training. The timing models score higher there than on our split (0.94 against 0.87 for event timing), so this setting
does not favour our decoder. It is a comparison with reported numbers, not a rerun of their network.

**Look for:** the decoder above their linear model and above the published CNN-LSTM in most participants.""",
              """paper.step_amiri(ctx)
amiri = paper.read(ctx, "amiri.csv")
if amiri is not None:
    show(figures.amiri_figure(amiri))
    say("**CC per muscle (mean over participants)**")
    display(amiri.groupby(["model", "muscle"], sort=False).cc.mean().unstack("muscle")[paper.MUSCLES].assign(
        mean=lambda d: d.mean(axis=1)).round(3))"""),
    "summary": ("8. Summary", """Every headline number with its reference, how many participants are above the reference, the p value, and whether the rule
from the top of the notebook holds. While any run is missing the table is marked incomplete: do not quote it then.""",
                """out = paper.step_summary(ctx)
if out:
    say("### All 36 runs are in" if out["complete"] else "### INCOMPLETE: some runs or tables are missing, do not quote these numbers")
    for part, rows in out["summary"].groupby("part", sort=False):
        say(f"**{part.capitalize()}**")
        display(rows.drop(columns=["part", "complete"]).round(4).reset_index(drop=True))"""),
}


def _cell(kind: str, text: str) -> dict:
    cell = {"cell_type": kind, "metadata": {}, "source": text.splitlines(keepends=True)}
    return cell if kind == "markdown" else {**cell, "execution_count": None, "outputs": []}


def build() -> dict:
    cells = [_cell("markdown", TITLE), _cell("markdown", "## Setup\n\nChange a setting here if needed, then Run All."),
             _cell("code", SETUP)]
    for name in STEP_NAMES:
        title, text, code = SECTIONS[name]
        cells += [_cell("markdown", f"## {title}\n\n{text}"), _cell("code", f"# DECODER {name}\n{code}")]
    return {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                         "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}


if __name__ == "__main__":
    Path(NOTEBOOK).write_text(json.dumps(build(), indent=1) + "\n", encoding="utf-8")
    print("wrote", NOTEBOOK)
