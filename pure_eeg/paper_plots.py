"""Figures of main_eeg_decoder.ipynb, from the tables pure_eeg.paper saved. Every function returns a Figure and neither
saves nor shows it. Dots are participants (muscles, then seeds averaged); the black bar is their mean. Scalp maps, time
curves and deletion curves come from pure_eeg.plots."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from v2.interp import plots as P

from . import edges
from .paper import DECODER, DELAY, TIMING, participant_means
from .protocol import MUSCLES

COLORS = {DECODER: "#0072B2", "cue timing": "#999999", "event timing": "#555555", DELAY: "#C9A227",
          "shuffled EEG": "#BBBBBB", "another trial's EEG": "#56B4E9", "their mLR": "#CC79A7",
          "mLR (published)": "#CC79A7", "MLP (published)": "#E69F00", "CNN-LSTM (published)": "#D55E00"}


def _strip(ax, columns: dict, ylabel: str, chance=None):
    """One column of participant dots per entry, thin lines joining each participant."""
    table = pd.DataFrame(columns)
    x = np.arange(len(table.columns))
    for _, row in table.iterrows():
        ax.plot(x, row, color="#dddddd", linewidth=0.7, zorder=1)
    for i, name in enumerate(table):
        ax.scatter(np.full(len(table), i), table[name], s=16, color=COLORS.get(name, P.ACCENT), zorder=2)
        ax.plot([i - 0.22, i + 0.22], [table[name].mean()] * 2, color="black", linewidth=1.8, zorder=3)
        ax.annotate(f"{table[name].mean():.2f}", (i + 0.25, table[name].mean()), va="center", fontsize=7)
    if chance is not None:
        ax.axhline(chance, color=P.MUTED, linestyle=":", linewidth=1)
    ax.set_xticks(x, [c.replace(" ", "\n", 1) for c in table], fontsize=7)
    ax.set_xlim(-0.4, len(x) - 0.4)
    ax.set_ylabel(ylabel)


def accuracy_figure(accuracy: pd.DataFrame, timing: pd.DataFrame):
    """Left: r of the decoder against its nulls and the timing models. Right: r per muscle, one dot per participant."""
    with P.style():
        fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.6), width_ratios=(1.5, 1))
        cue, event = (participant_means(timing[timing.source == n], "r") for n in TIMING.values())
        _strip(a, {"shuffled EEG": participant_means(accuracy, "r_null"), "cue timing": cue,
                   "another trial's EEG": participant_means(accuracy, "r_swap"), DECODER: participant_means(accuracy, "r"),
                   "event timing": event}, "r, mean over muscles")
        _strip(b, {m: participant_means(accuracy[accuracy.muscle == m], "r") for m in MUSCLES}, "r of the decoder")
        fig.tight_layout()
    return fig


def seed_figure(accuracy: pd.DataFrame):
    """r of every run: three seeds per participant."""
    per = accuracy.groupby(["subject", "seed"]).r.mean().unstack("seed")
    per = per.loc[sorted(per.index, key=lambda s: int(s[1:]))]
    with P.style():
        fig, ax = plt.subplots(figsize=(8, 2.8))
        for k, seed in enumerate(per):
            ax.scatter(np.arange(len(per)) + 0.15 * (k - 1), per[seed], s=16, label=f"seed {seed}",
                       color=["#0072B2", "#56B4E9", "#003f63"][k % 3])
        ax.set_xticks(np.arange(len(per)), per.index)
        ax.set_ylabel("r, mean over muscles")
        ax.legend(ncol=3, frameon=False)
        fig.tight_layout()
    return fig


def median_stretch(series: dict, length_s: float = 20.0) -> tuple:
    """(key, start token) of the stretch whose mean r over muscles is the median of all stretches (5 s steps) with at
    least two lift-offs. series: {key: (recorded, predicted, lifts)}. A rule, so the example is never hand-picked."""
    n, found = int(length_s * edges.FS), []
    for key, (y, yhat, lifts) in series.items():
        off = np.array([l["lift_off"] / edges.EVENT_FS * edges.FS for l in lifts if l.get("lift_off") is not None])
        for a in range(0, len(y) - n + 1, int(5 * edges.FS)):
            if ((off > a + edges.FS) & (off < a + n - 3 * edges.FS)).sum() >= 2:
                r = np.mean([np.corrcoef(y[a:a + n, m], yhat[a:a + n, m])[0, 1] for m in range(y.shape[1])])
                found.append((r, key, a))
    found = sorted([f for f in found if np.isfinite(f[0])], key=lambda f: f[0])
    if not found:
        raise ValueError("no stretch with two lift-offs")
    r, key, a = found[len(found) // 2]
    return key, a, r


def trace_figure(series: dict, names):
    """Recorded and predicted envelope of the median stretch; dashed: LED-on, dotted: LED-off."""
    key, a, r = median_stretch(series)
    y, yhat, lifts = series[key]
    n = int(20 * edges.FS)
    t = np.arange(n) / edges.FS
    with P.style():
        fig, axes = plt.subplots(len(names), 1, figsize=(10, 5.2), sharex=True)
        for m, ax in enumerate(axes):
            scale = np.percentile(y[:, m], 95)
            ax.fill_between(t, y[a:a + n, m] / scale, color="#d5d5d5", label="recorded")
            ax.plot(t, yhat[a:a + n, m] / scale, color=COLORS[DECODER], linewidth=1.3, label="decoder")
            for lift in lifts:
                for event, line in (("led_on", "--"), ("led_off", ":")):
                    if lift.get(event) is not None and 0 <= lift[event] / edges.EVENT_FS - a / edges.FS <= 20:
                        ax.axvline(lift[event] / edges.EVENT_FS - a / edges.FS, color="#777777", linestyle=line, linewidth=0.8)
            ax.set_yticks([]); ax.set_ylabel(names[m], rotation=0, ha="right", va="center")
        axes[0].legend(ncol=2, frameon=False, loc="upper right")
        axes[0].set_title(f"{key[0]}, test series {key[1]}, from {a / edges.FS:.0f} s: the median stretch (mean r {r:.2f})", loc="left")
        axes[-1].set_xlabel("time (s); dashed: LED on, dotted: LED off")
        fig.tight_layout()
    return fig


def edge_figure(table: pd.DataFrame, activity: pd.DataFrame, lifts: pd.DataFrame):
    """Active or rest, onset and offset error against the references, and offsets lift by lift (series means removed)."""
    e, act = table[table.frac == edges.PRIMARY], activity[activity.frac == edges.PRIMARY]
    order = [DECODER, DELAY, *TIMING.values()]
    with P.style():
        fig, axes = plt.subplots(1, 4, figsize=(14, 3.6))
        _strip(axes[0], {s: participant_means(act[act.source == s], "balanced_accuracy") for s in order if s != DELAY},
               "balanced accuracy, active or rest", chance=0.5)
        for ax, which in zip(axes[1:3], ("onset", "offset")):
            _strip(ax, {s: participant_means(e[(e.source == s) & (e.edge == which)], "abs_error") for s in order},
                   f"{which}: median error (s)")
        d = lifts[(lifts.source == DECODER) & (lifts.frac == edges.PRIMARY)].dropna(subset=["offset", "offset_pred"])
        keys = ["subject", "seed", "series", "muscle"]
        x, y = (d[c] - d.groupby(keys)[c].transform("mean") for c in ("offset", "offset_pred"))
        axes[3].hexbin(x, y, gridsize=40, extent=(-1.5, 1.5, -1.5, 1.5), cmap="Blues", mincnt=1, bins="log")
        axes[3].plot([-1.5, 1.5], [-1.5, 1.5], color=P.MUTED, linewidth=1)
        axes[3].set_xlabel("recorded offset, from its mean (s)"); axes[3].set_ylabel("predicted offset, from its mean (s)")
        fig.tight_layout()
    return fig


def occlusion_figure(occ: pd.DataFrame):
    """r lost when a band, a region (against random sets of the same size) or one band in one region is removed."""
    main = occ[occ["fill"] == "mean"]
    drop = lambda kind, name: participant_means(main[(main.kind == kind) & (main.name == name)], "drop")
    bands = list(main[main.kind == "band"].name.unique())
    regs = list(main[main.kind == "region"].name.unique())
    with P.style():
        fig, axes = plt.subplots(1, 3, figsize=(13, 3.6), width_ratios=(1, 1.4, 1.1))
        _strip(axes[0], {b: drop("band", b) for b in bands}, "r lost without the band")
        cols = {}
        for name in regs:
            cols[name], cols[f"random {name} size"] = drop("region", name), drop("random", name)
        _strip(axes[1], cols, "r lost without the electrodes")
        grid = np.array([[drop("band_region", f"{b}, {r}").mean() for r in regs] for b in bands])
        im = axes[2].imshow(grid, cmap="Blues", vmin=0, aspect="auto")
        for (i, j), v in np.ndenumerate(grid):
            axes[2].text(j, i, f"{v:.3f}", ha="center", va="center", fontsize=8,
                         color="white" if v > 0.6 * grid.max() else "black")
        axes[2].set_xticks(range(len(regs)), regs); axes[2].set_yticks(range(len(bands)), bands)
        axes[2].grid(False)
        fig.colorbar(im, ax=axes[2], label="r lost")
        fig.tight_layout()
    return fig


def amiri_figure(amiri: pd.DataFrame):
    """CC on their target. Our split: the decoder, their linear model, the timing models. Published: their Table 2."""
    order = [m for m in (DECODER, "their mLR", "cue timing", "event timing", "CNN-LSTM (published)", "mLR (published)",
                         "MLP (published)") if m in set(amiri.model)]
    with P.style():
        fig, ax = plt.subplots(figsize=(9, 3.8))
        _strip(ax, {m: participant_means(amiri[amiri.model == m], "cc") for m in order}, "CC on their EMG target")
        ours = sum("published" not in m for m in order)
        ax.axvline(ours - 0.5, color=P.MUTED, linewidth=1, linestyle=":")
        top = ax.get_ylim()[1]
        ax.text(ours - 0.6, top, "our split", ha="right", va="top", fontsize=8)
        ax.text(ours - 0.4, top, "their split", ha="left", va="top", fontsize=8)
        fig.tight_layout()
    return fig


def attention_timing(maps: dict, rate: float) -> pd.DataFrame:
    """Where in the 8 s window the gradient-weighted attention sits, per participant and event: the share before the
    event, the share within 1 s of it, and the centre of mass (s, negative = before)."""
    rows = []
    for (seed, p), m in sorted(maps.items()):
        w = np.asarray(m["grad_time"], float).mean(0)
        w = w / w.sum()
        t = (np.arange(len(w)) - len(w) // 2) / rate
        rows.append({"subject": f"P{p}", "event": m["event"], "share before": w[t < 0].sum(),
                     "share within 1 s": w[np.abs(t) <= 1].sum(), "centre (s)": (w * t).sum()})
    return pd.DataFrame(rows)
