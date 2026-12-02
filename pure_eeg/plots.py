"""Figures and small tables of the pure EEG notebook (pure_eeg.ipynb). Every function takes saved results (the map
files of pure_eeg.maps, or a step's table), returns a Figure or a DataFrame, and neither saves nor shows it. Same look
as v2.interp.plots (style A).

Group maps follow the criteria (pure_eeg.criteria): each checkpoint's map is scaled to sum 1, the seeds of a participant
are averaged first, then the mean over participants. Which seeds enter is the caller's choice (stage_maps): G0 uses
seeds 0, 1, 2; G1 uses seed 0 only (spec 5.2b). Muscle rows are matched by name, since each participant's map file
stores its own EMG channel order.
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from v2.interp import plots as P

from .criteria import stage_seeds
from .maps import load_maps, maps_path
from .protocol import TABLE2_CSV

METHOD_LABELS = {"rollout": "rollout", "grad": "gradient-weighted"}
P_LEVEL = 0.05                                       # rest contrast: max-T corrected p below this counts


def _share(x) -> np.ndarray:
    """x scaled to sum 1 over its last axis."""
    x = np.asarray(x, dtype=float)
    return x / x.sum(axis=-1, keepdims=True)


def _empty(text: str):
    with P.style():
        fig, ax = plt.subplots(figsize=(7.5, 1.2))
        ax.axis("off")
        ax.text(0.5, 0.5, text, ha="center", va="center", color=P.MUTED)
    return fig


# ---- map files -----------------------------------------------------------------------------------------------------

def stage_maps(results, stage: str, event: str, seeds=None) -> dict:
    """{(seed, participant): maps} of every map file of a stage ("g0" or "g1_strict") and event found on disk;
    seeds None reads all seeds of the stage's plan."""
    out = {}
    for s, ps in sorted(stage_seeds(stage).items()):
        for p in ps:
            path = maps_path(results, stage, s, p, event)
            if (seeds is None or s in seeds) and path.exists():
                out[s, p] = load_maps(path)
    return out


def _muscles(maps: dict) -> list:
    return list(next(iter(maps.values()))["muscles"])


def _per_participant(maps: dict, view) -> dict:
    """participant -> the mean over its seeds of view(map, muscle order), muscle order = the first map's."""
    ref, by_p = _muscles(maps), {}
    for (_, p), m in sorted(maps.items()):
        idx = [list(m["muscles"]).index(n) for n in ref]
        by_p.setdefault(p, []).append(view(m, idx))
    return {p: np.mean(v, axis=0) for p, v in by_p.items()}


def _group(maps: dict, view) -> tuple:
    """(mean, SEM) over participants of a view (seeds averaged first)."""
    per = np.stack(list(_per_participant(maps, view).values()))
    sem = per.std(axis=0, ddof=1) / np.sqrt(len(per)) if len(per) > 1 else np.zeros(per.shape[1:])
    return per.mean(axis=0), sem


def group_electrodes(maps: dict) -> tuple:
    """({label: (E,) group map}, electrode names, muscle names). Labels: "rollout", "gradient-weighted" (the criterion
    map: mean over the five muscles) and one gradient-weighted map per muscle."""
    muscles = _muscles(maps)
    group = {"rollout": _group(maps, lambda m, idx: _share(m["rollout_elec"]))[0],
             "gradient-weighted": _group(maps, lambda m, idx: _share(np.asarray(m["grad_elec"], float).mean(0)))[0]}
    per_muscle = _group(maps, lambda m, idx: _share(np.asarray(m["grad_elec"], float)[idx]))[0]
    group.update(zip(muscles, per_muscle))
    return group, list(next(iter(maps.values()))["electrodes"]), muscles


def scalp_figure(maps: dict, title: str):
    """Group scalp maps: plain rollout, gradient-weighted rollout (criterion map) and gradient-weighted per muscle."""
    group, names, _ = group_electrodes(maps)
    return P.plot_scalp(group, names, f"{title} ({len({p for _, p in maps})} participants)", tight=tuple(group))


def time_figure(maps: dict, title: str, rate: float):
    """Share of each token of the window, per muscle panel, both methods (group mean +- SEM); rate: tokens per s."""
    muscles = _muscles(maps)
    roll = _group(maps, lambda m, idx: _share(m["rollout_time"]))
    grad = _group(maps, lambda m, idx: _share(np.asarray(m["grad_time"], float)[idx]))
    n_t = len(roll[0])
    t = (np.arange(n_t) - n_t // 2) / float(rate)
    curves = {"rollout": (t, np.tile(roll[0], (len(muscles), 1)), np.tile(roll[1], (len(muscles), 1))),
              "relevance": (t, grad[0], grad[1])}
    return P.plot_time_views(curves, muscles, title, event_label=str(next(iter(maps.values()))["event"]))


def graph_figure(maps: dict, title: str, kind: str = "muscle"):
    """Group graph matrices of both methods, each scaled to sum 1: the muscle graph (kind "muscle"; gradient-weighted
    row m explains muscle m) or every electrode-graph layer at the centre token (kind "electrode")."""
    if kind == "muscle":
        muscles = _muscles(maps)
        def view(key):                               # rows and columns in the first map's muscle order
            return lambda m, idx: _share(np.asarray(m[key], float)[np.ix_(idx, idx)].ravel())
        mats = {label: _group(maps, view(key))[0].reshape(len(muscles), len(muscles))
                for label, key in (("rollout", "muscle_graph"), ("gradient-weighted", "grad_muscle_graph"))}
        return P.plot_matrices(mats, title, muscles, muscles)
    if kind != "electrode":
        raise ValueError(f"kind is 'muscle' or 'electrode', got {kind!r}")
    names = list(next(iter(maps.values()))["electrodes"])

    def layers(key, mean_muscles):
        def view(m, idx):
            x = np.asarray(m[key], float)
            x = x.mean(0) if mean_muscles else x
            return _share(x.reshape(len(x), -1))
        return _group(maps, view)[0].reshape(-1, len(names), len(names))

    mats = {}
    for label, arr in (("rollout", layers("electrode_layers", False)),
                       ("gradient-weighted", layers("grad_electrode_layers", True))):
        mats.update({f"{label}, layer {i + 1}": a for i, a in enumerate(arr)})
    return P.plot_matrices(mats, title, names, names)


def deletion_figure(maps: dict, title: str):
    """Group deletion curves: change of E when the top-scored (time, electrode) cells of each method are deleted,
    against the same number of random cells (mean of 10 draws)."""
    methods = list(next(iter(maps.values()))["methods"])
    fractions = np.asarray(next(iter(maps.values()))["fractions"], dtype=float)
    top = _group(maps, lambda m, idx: np.asarray(m["deletion"], float))[0]
    rand = _group(maps, lambda m, idx: np.asarray(m["random_deletion"], float))[0]
    views = {"rollout" if k == "rollout" else "relevance": (fractions, top[i], rand) for i, k in enumerate(methods)}
    return P.plot_deletion({f"E, mean over {len({p for _, p in maps})} participants": views}, title)


def shuffle_table(maps: dict) -> pd.DataFrame:
    """Weight-shuffle check per checkpoint: Spearman between the electrode map of the trained model and of a copy with
    shuffled weights, for each method (good: near 0)."""
    rows = [{"seed": s, "subject": f"P{p}", **{k: float(m["shuffle_rho"][k]) for k in ("rollout", "grad")}}
            for (s, p), m in sorted(maps.items())]
    return pd.DataFrame(rows, columns=["seed", "subject", "rollout", "grad"])


def rest_table(maps: dict) -> pd.DataFrame:
    """Rest contrast per checkpoint (lift-off map minus the rest map after the same lift, paired t, max-T corrected):
    the number of pairs, of electrodes with p < 0.05, which they are, and the electrode with the largest t."""
    rows = []
    for (s, p), m in sorted(maps.items()):
        names, t, pv = list(m["electrodes"]), np.asarray(m["rest_t"], float), np.asarray(m["rest_p"], float)
        sig = [n for n, x in zip(names, pv) if x < P_LEVEL]
        rows.append({"seed": s, "subject": f"P{p}", "n_events": int(m["n_events"]),
                     "n_rest_pairs": int(m["n_rest_pairs"]), "n_significant": len(sig), "significant": ", ".join(sig),
                     "top_electrode": names[int(np.nanargmax(t))] if np.isfinite(t).any() else ""})
    return pd.DataFrame(rows)


def rest_figure(maps: dict, title: str):
    """Group mean of the rest-contrast t per electrode (red: larger at the event than at rest); marked electrodes have
    p < 0.05 in at least half of the participants."""
    names = list(next(iter(maps.values()))["electrodes"])
    per = _per_participant(maps, lambda m, idx: np.asarray(m["rest_t"], float))
    sig = _per_participant(maps, lambda m, idx: (np.asarray(m["rest_p"], float) < P_LEVEL).astype(float))
    t = np.nanmean(np.stack(list(per.values())), axis=0)
    mask = np.mean(np.stack(list(sig.values())), axis=0) >= 0.5
    return P.plot_scalp({"mean t, event minus rest": np.nan_to_num(t)}, names, title, signed=True,
                        masks={"mean t, event minus rest": mask})


# ---- training and accuracy -----------------------------------------------------------------------------------------

def history_table(runs: dict) -> pd.DataFrame:
    """runs: {(run label, subject): checkpoint folder}. One row per epoch of every finished run (history.json)."""
    rows = []
    for (label, subject), folder in runs.items():
        f = Path(folder) / "history.json"
        if not f.exists():
            continue
        h = json.loads(f.read_text(encoding="utf-8"))
        n = len(h["val_e"])
        rows.append(pd.DataFrame({"run": label, "subject": subject, "epoch": np.arange(1, n + 1), "val_e": h["val_e"],
                                  "best_epoch": h.get("best_epoch", 0), "epochs_run": h.get("epochs_run", n)}))
    cols = ["run", "subject", "epoch", "val_e", "best_epoch", "epochs_run"]
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(columns=cols)


def training_figure(hist: pd.DataFrame):
    """Validation loss of E per epoch, one line per run (early stopping and the best epoch use only this)."""
    if hist is None or hist.empty:
        return _empty("no finished training run yet")
    with P.style():
        fig, ax = plt.subplots(figsize=(7.5, 3.2))
        for (label, subject), d in hist.groupby(["run", "subject"]):
            ax.plot(d.epoch, d.val_e, color=P.ACCENT, alpha=0.35, linewidth=0.9)
        ax.set_xlabel("epoch"); ax.set_ylabel("validation loss of E")
        ax.set_title(f"{hist.groupby(['run', 'subject']).ngroups} runs", loc="left")
        fig.tight_layout()
    return fig


def accuracy_figure(comparison: pd.DataFrame):
    """Mean r at 500 Hz per participant (mean over seeds): the pure model, v3 E0 (trained with the per-hold term) and
    the timing models phase and cue (g1_strict/comparison.csv)."""
    if comparison is None or comparison.empty:
        return _empty("no strict evaluation yet")
    per = comparison.groupby("subject")[["pure_r", "e0_r", "phase_r", "cue_r"]].mean()
    per = per.loc[sorted(per.index, key=lambda s: int(s[1:]))]
    colors = {"pure_r": P.ACCENT, "e0_r": "#7b4fb5", "phase_r": "#5f5d57", "cue_r": P.CONTEXT}
    with P.style():
        fig, ax = plt.subplots(figsize=(8, 3.2))
        x = np.arange(len(per))
        for col, c in colors.items():
            ax.plot(x, per[col], "o", color=c, label=col[:-2])
        ax.set_xticks(x, per.index); ax.set_ylabel("mean r over muscles (500 Hz)")
        ax.legend(ncol=4, frameon=False)
        fig.tight_layout()
    return fig


def swap_figure(phase_swap: pd.DataFrame):
    """r with the real EEG against r with the EEG of a phase-matched other trial, one point per participant (mean over
    muscles and seeds); above the diagonal = the model uses trial-specific EEG, not the task clock."""
    if phase_swap is None or phase_swap.empty:
        return _empty("no phase-matched swap yet")
    per = phase_swap.groupby("subject")[["r_true", "r_swap"]].mean()
    with P.style():
        fig, ax = plt.subplots(figsize=(4.2, 4))
        ax.scatter(per.r_swap, per.r_true, s=18, color=P.ACCENT)
        lim = [per.min().min() - 0.02, per.max().max() + 0.02]
        ax.plot(lim, lim, color=P.MUTED, linewidth=1)
        ax.set_xlabel("r with a phase-matched other trial's EEG"); ax.set_ylabel("r with the real EEG")
        fig.tight_layout()
    return fig


# ---- their Table 2 -------------------------------------------------------------------------------------------------

def table2_participants(model: pd.DataFrame) -> pd.DataFrame:
    """Per participant: the mean CC (over repeats and muscles) of our model under their protocol, next to their
    Table 2 CNN-LSTM, mLR and MLP (mean over muscles of their per-muscle CC)."""
    ours = model.groupby("subject")["cc"].mean().rename("pure model")
    t = pd.read_csv(TABLE2_CSV)
    t = t[t.participant != "overall"].assign(subject=lambda d: "P" + d.participant.astype(str))
    theirs = t.groupby(["subject", "method"])["cc_mean"].mean().unstack("method")
    out = pd.concat([ours, theirs[["CNN-LSTM", "mLR", "MLP"]]], axis=1).loc[ours.index]
    return out.loc[sorted(out.index, key=lambda s: int(s[1:]))]


def table2_figure(model: pd.DataFrame):
    """Per participant CC of our model under their protocol and their three methods (their Table 2)."""
    per = table2_participants(model)
    colors = {"pure model": P.ACCENT, "CNN-LSTM": "#e34948", "mLR": "#5f5d57", "MLP": P.CONTEXT}
    with P.style():
        fig, ax = plt.subplots(figsize=(8, 3.2))
        x = np.arange(len(per))
        for col, c in colors.items():
            ax.plot(x, per[col], "o", color=c, label=col)
        ax.set_xticks(x, per.index); ax.set_ylabel("CC, mean over muscles")
        ax.legend(ncol=4, frameon=False)
        fig.tight_layout()
    return fig
