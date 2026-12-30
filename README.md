# Decoding arm and hand muscle activity from EEG

Code for a study in preparation on the public WAY-EEG-GAL grasp-and-lift dataset. A decoder reads 32-channel scalp EEG and predicts the envelope of five muscles: anterior deltoid (AD), brachioradialis (BR), flexor digitorum (FD), extensor digitorum (ED) and first dorsal interosseous (FDI). It uses no kinematic or force signal, in training or in testing, and no task trigger. The analyses then ask what the decoder reads (attention maps, removal of frequency bands and electrode groups, retraining without them) and how well it places the onset and offset of muscle activity.

A citation will be added when the paper is published.

## The decoder

- Input: log band power in four bands (4-8, 8-13, 13-30 and 30-40 Hz) at 50 values per second, in windows of 8 s.
- Network: two graph attention layers over the electrodes, pooling, a two-layer transformer over time, and two graph attention layers over the muscles (about 141,000 weights).
- Data split: whole series are held out. Each participant has two test series and one validation series (series 9).
- Each of the 12 participants is trained with three seeds.

## Data

The dataset is not included. It is described in Luciw, Jarocka and Edin (2014), *Scientific Data* 1:140047, and can be downloaded from figshare: <https://doi.org/10.6084/m9.figshare.988376>.

For each participant, put `HS_P{p}_S1.mat` to `HS_P{p}_S9.mat` and `P{p}_AllLifts.mat` in `data/way-eeg/raw/P{p}/`.

## Setup

You need Python 3.13. The figures also need R (4.6 was used) with `ggplot2`, `dplyr`, `tidyr`, `patchwork` and `mgcv`.

```powershell
python -m venv env
env\Scripts\python.exe -m pip install -r requirements.txt
```

`requirements.txt` pins the CUDA 12.6 build of PyTorch. On a machine without an NVIDIA GPU, change that line to `torch==2.8.0`. The commands below are written for Windows; on Linux or macOS the interpreter is `env/bin/python`.

## Running the analyses

Run every command from the repository root, in this order. Data, results and trained models are not stored in the repository, so each step reads what the earlier ones wrote. Steps marked "trains" need a GPU for a reasonable run time. Finished training runs are skipped when a command is repeated.

**1. Prepare the data.** The first command cleans the EEG and computes the EMG envelopes (about 4 GB in `data/`). The second computes the beta-power maps that one of the interpretability rules is tested against.

```powershell
env\Scripts\python.exe -m tools.build_cache
env\Scripts\python.exe -m eeg_controls.reference_maps --participants all
```

The result of the ICA step in a few series depends on the number of CPU threads; the study used 12.

**2. Train the decoder** (trains, 36 runs).

```powershell
env\Scripts\python.exe -m pure_eeg.paper --step train
```

**3. Run the comparison with Amiri and Shalchyan (2025)** (trains: 60 runs with our features, 60 with theirs and 12 for a gap test). The first command evaluates the decoders of step 2 on our split. The next two train and evaluate the decoder under their published split. The last one repeats one of their repeats with 5 s around the held-out parts left out of training.

```powershell
env\Scripts\python.exe -m pure_eeg.run --step strict_eval,strict_maps,strict_criteria
env\Scripts\python.exe -m pure_eeg.run --step b_data,b_timing,train_b,b_eval
env\Scripts\python.exe -m pure_eeg.run --step a_data,a_mlr,a_timing,train_a,a_eval,a_strict_linear
env\Scripts\python.exe -m pure_eeg.run --step train_a,a_eval --repeats 0 --gap-s 5
```

Do not use `--step all`: it includes the `g0` steps, which need checkpoints of an earlier model that are not part of this repository. [`pure_eeg.ipynb`](pure_eeg.ipynb) shows the same steps with their output (skip its G0 cells), and [`pure_eeg/README.md`](pure_eeg/README.md) describes them.

**4. Analyse the trained decoders.** The same steps are in [`main_eeg_decoder.ipynb`](main_eeg_decoder.ipynb). The notebook also trains missing runs unless `RUN_TRAINING = False` is set in its first code cell.

```powershell
env\Scripts\python.exe -m pure_eeg.paper --step accuracy,onset_offset,maps,criteria,occlusion,amiri,summary
env\Scripts\python.exe -m pure_eeg.paper --step electrodes,random_shuffled
```

**5. Train again without a band or a region** (trains, 60 runs; about 37 hours on a GTX 1660 Ti). The same run is in [`main_retrain_without.ipynb`](main_retrain_without.ipynb).

```powershell
env\Scripts\python.exe -m pure_eeg.retrain
```

**6. Make the numbers, tables and figures of the paper.**

```powershell
foreach ($s in "export_traces", "export_layers", "led_full_lift", "beta_drop", "small_analyses", "ica_components") { env\Scripts\python.exe -m paper.eeg_decoder.scripts.$s }
foreach ($w in "data", "null", "hold") { env\Scripts\python.exe -m paper.eeg_decoder.scripts.review_checks $w }
foreach ($s in "review_summary", "figure_data", "workflow_data", "beta_baseline", "numbers", "tables") { env\Scripts\python.exe -m paper.eeg_decoder.scripts.$s }
Rscript paper/eeg_decoder/figures/run_all.R
```

The figure scripts and the drawn figures are in [`paper/eeg_decoder/figures/`](paper/eeg_decoder/figures/). Numbers, captions and tables are in [`paper/eeg_decoder/manuscript/`](paper/eeg_decoder/manuscript/).

## Tests

```powershell
env\Scripts\python.exe -m pytest tests -q
```

Tests that need the dataset, saved results or the manuscript text are skipped when those files are absent.

## Folders

| Path | Contents |
|---|---|
| `pure_eeg/` | the EEG decoder: training, evaluation, maps, interpretability rules, removal tests, retraining |
| `paper/eeg_decoder/` | scripts and R code for the numbers, tables and figures |
| `paper/literature/` | references and the published values used for comparison |
| `main/`, `v2/`, `v3/`, `eeg_controls/` | code from earlier stages of the project that the decoder imports: data loading, preprocessing, network blocks, the training loop and timing references |
| `tools/` | the data preparation step and the notebook builders |
| `tests/` | tests for all of the above |

Some of the shared code can take kinematic signals as options. The EEG decoder does not use them, and `pure_eeg.config.check_kinematics_free` stops a training run that would.

## License

GNU General Public License v3.0. See [`LICENSE`](LICENSE).
