"""Timing-only ridge under Amiri and Shalchyan's protocol (spec 5.3) and its strict counterpart (spec 5.6, ruling R7).

Features: the event-locked Gaussian bumps of eeg_controls.phase_baseline at 10 Hz, variant "phase" (all 8 task events
plus the phase boxcars) or "cue" (LED-on only), built per series and joined. Target: their envelope at 10 Hz (their
units). The ridge (sklearn) sees standardised features (mean and SD of the training rows), alpha is chosen per muscle
from 10^-4 .. 10^4 by the squared error on the validation rows, and the final model is fitted on the training rows
only. Scores: their CC, R2 and nRMSE on the test rows.

Protocol rows (timing_ridge): repeat r picks the test and validation parts with seed r; training = the other 38
parts, optionally without the tokens within gap_s of a held-out part (the guard gap).
Strict rows (strict_timing_ridge): whole series held out, as the strict stratified split of strict_data.

Their mLR (protocol A, spec 5.4, their eq. 1): ordinary least squares with an intercept on the 160 EEG features
(32 electrodes x 5 bands), fitted on the training rows (38 parts, no gap; strict: the training series), no
regularisation and no use of the validation rows. mlr and strict_mlr score it on the test rows as the ridge.
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from eeg_controls.common import EVENTS
from eeg_controls.phase_baseline import BANKS, phase_features

from .features import repeat_view
from .protocol import FS_PROTOCOL, MUSCLES, pick_parts, their_metrics, train_segments

VARIANTS = ("phase", "cue")
ALPHAS = 10.0 ** np.arange(-4.0, 5.0)
N_REPEATS = 5
GAPS_S = (0.0, 5.0)


def timing_features(data: dict, variant: str) -> np.ndarray:
    """(T10, n_features) timing features of every series of data, from its events table."""
    if variant not in VARIANTS:
        raise ValueError(f"unknown variant {variant!r}; choose from {VARIANTS}")
    events, step, width, boxes = BANKS[variant]
    table = data["events"]
    blocks = []
    for s, (lo, hi) in zip(data["series"], data["series_bounds"]):
        lifts = [{e: None if np.isnan(row[e]) else row[e] for e in EVENTS}
                 for row in table[table["series"] == s].to_dict("records")]
        blocks.append(phase_features(lifts, int(hi - lo), events, step, width, boxes, fs_tok=FS_PROTOCOL))
    return np.concatenate(blocks)


def held_out_rows(data: dict, repeat: int, gap_s: float) -> dict:
    """Token rows of the training parts, the validation part and the test part of one repeat."""
    starts, n = data["part_starts"], len(data["emg"])
    ends = np.r_[starts[1:], n]
    test, val = pick_parts(len(starts), repeat)
    segs = train_segments(starts, n, data["series_bounds"], test, val, gap_tokens=int(round(gap_s * FS_PROTOCOL)))
    return {"train": np.concatenate([np.arange(a, b) for a, b in segs]),
            "val": np.arange(starts[val], ends[val]), "test": np.arange(starts[test], ends[test])}


def strict_rows(sdata: dict) -> dict:
    """Token rows of the training, validation and test series of the strict split."""
    span = {int(s): np.arange(lo, hi) for s, (lo, hi) in zip(sdata["series"], sdata["series_bounds"])}
    return {k: np.concatenate([span[int(s)] for s in sorted(sdata["split"][k])]) for k in ("train", "val", "test")}


def fit_ridge(x: np.ndarray, y: np.ndarray, train, val) -> dict:
    """Ridge on the training rows; alpha per muscle by validation squared error. Reads x and y only at train and val."""
    mu, sd = x[train].mean(axis=0), x[train].std(axis=0)
    sd = np.where(sd > 0, sd, 1.0)
    zt, zv = (x[train] - mu) / sd, (x[val] - mu) / sd
    err = np.stack([((Ridge(alpha=a).fit(zt, y[train]).predict(zv) - y[val]) ** 2).mean(axis=0) for a in ALPHAS])
    alpha = ALPHAS[np.argmin(err, axis=0)]
    return {"mu": mu, "sd": sd, "alpha": alpha, "model": Ridge(alpha=alpha).fit(zt, y[train])}


def _score(x, y, rows: dict) -> pd.DataFrame:
    fit = fit_ridge(x, y, rows["train"], rows["val"])
    test = rows["test"]
    m = their_metrics(y[test], fit["model"].predict((x[test] - fit["mu"]) / fit["sd"]))
    return pd.DataFrame({"muscle": MUSCLES, "cc": m["cc"], "r2": m["r2"], "nrmse": m["nrmse"], "alpha": fit["alpha"]})


def timing_ridge(data: dict, repeat: int, variant: str, gap_s: float, x=None) -> pd.DataFrame:
    """One row per muscle (cc, r2, nrmse, alpha) of one repeat under their protocol. x: timing_features, if computed."""
    x = timing_features(data, variant) if x is None else x
    return _score(x, np.asarray(data["emg"], dtype=float), held_out_rows(data, repeat, gap_s))


def strict_timing_ridge(sdata: dict, variant: str, x=None) -> pd.DataFrame:
    """The same ridge with whole series held out (strict split of strict_data)."""
    x = timing_features(sdata, variant) if x is None else x
    return _score(x, np.asarray(sdata["emg"], dtype=float), strict_rows(sdata))


def fit_ols(x: np.ndarray, y: np.ndarray, train) -> dict:
    """Their eq. 1: y = b0 + b1 x1 + ... + bn xn by least squares on the training rows (no regularisation)."""
    a = np.c_[np.ones(len(train)), np.asarray(x[train], dtype=float)]
    beta = np.linalg.lstsq(a, np.asarray(y[train], dtype=float), rcond=None)[0]
    return {"intercept": beta[0], "coef": beta[1:]}


def _ols_score(eeg, data: dict, rows: dict) -> pd.DataFrame:
    """mLR fitted on rows["train"] of the EEG features (T, 32, n_bands), scored on rows["test"] of data["emg"]."""
    x, y = np.asarray(eeg).reshape(len(eeg), -1), np.asarray(data["emg"], dtype=float)
    fit = fit_ols(x, y, rows["train"])
    test = rows["test"]
    m = their_metrics(y[test], fit["intercept"] + np.asarray(x[test], dtype=float) @ fit["coef"])
    return pd.DataFrame({"muscle": MUSCLES, "cc": m["cc"], "r2": m["r2"], "nrmse": m["nrmse"]})


def mlr(data: dict, repeat: int) -> pd.DataFrame:
    """One row per muscle (cc, r2, nrmse) of their mLR in one repeat: fitted on the 38 training parts (no gap) with that
    repeat's EEG features (features.repeat_view), scored on the test part."""
    return _ols_score(repeat_view(data, repeat)["eeg"], data, held_out_rows(data, repeat, 0.0))


def strict_mlr(sdata: dict) -> pd.DataFrame:
    """Their mLR with whole series held out (strict split of strict_data(p, source="A"))."""
    return _ols_score(sdata["eeg"], sdata, strict_rows(sdata))
