"""When does each muscle switch on and off in each lift, and does a prediction get it right?

One rule for the recorded and the predicted envelope (docs/superpowers/specs/2026-12-25-decoder-run-stage-design.md):
  smooth   2 Hz zero-phase low-pass of the 50 Hz envelope
  height   rest + frac * (active - rest), rest and active = 10th and 85th percentile of the smoothed envelope in the series
  active   above the height; rests shorter than GAP_S are closed, then runs shorter than MIN_RUN_S are dropped
  onset    start of the first active run that starts between 0.5 s before and 3 s after the lift's LED-on
  offset   end of that run
frac is 0.5 (primary); 0.2 and 0.3 are reported as a check. A lift without such a run, or with a run longer than
MAX_RUN_S (it has merged with the next lift), gets NaN, never a guess. Times are seconds after the lift's LED-on.

LED-on is the only event the rule reads. A search window that ended with the lift itself (hand stop, or the next
LED-on) would hand the lift's length to the prediction: with it even an untrained decoder followed the offsets lift by
lift. `null_prediction` keeps that in check: the prediction moved to another part of the series must give r near 0.
The decoder reads EEG on both sides of each moment, so these errors measure timing accuracy, not how early a movement
could be announced.
"""
import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt

FS = 50.0                                   # tokens per second
EVENT_FS = 500.0                            # task events are 500 Hz samples of the series
SMOOTH_HZ, LOW, HIGH = 2.0, 10, 85
FRACS, PRIMARY = (0.5, 0.3, 0.2), 0.5
BEFORE_S, START_S = 0.5, 3.0
GAP_S, MIN_RUN_S, MAX_RUN_S = 0.5, 0.5, 12.0
MIN_LIFTS = 8                               # fewer lifts than this in a cell: no correlation
KEYS = ["subject", "seed", "source", "frac", "muscle"]
SCORES = ["n", "coverage", "abs_error", "bias", "within_200", "within_500", "r", "r_given_led_off"]


def smooth(env) -> np.ndarray:
    return sosfiltfilt(butter(4, SMOOTH_HZ, fs=FS, output="sos"), np.asarray(env, dtype=float), axis=0)


def heights(y, frac: float) -> np.ndarray:
    """(M,) crossing height of a smoothed envelope (T, M)."""
    lo, hi = np.percentile(y, [LOW, HIGH], axis=0)
    return lo + frac * (hi - lo)


def _seconds(lift: dict, event: str) -> float:
    return np.nan if lift.get(event) is None else lift[event] / EVENT_FS


def active_runs(above) -> tuple:
    """(starts, ends) in tokens of the active runs of one muscle, short rests closed and short runs dropped."""
    change = np.diff(np.r_[0, np.asarray(above, int), 0])
    start, end = np.flatnonzero(change == 1), np.flatnonzero(change == -1)
    if len(start):
        split = (start[1:] - end[:-1]) >= GAP_S * FS
        start, end = start[np.r_[True, split]], end[np.r_[split, True]]
    keep = (end - start) >= MIN_RUN_S * FS
    return start[keep], end[keep]


def edge_times(env, lifts, frac: float = PRIMARY) -> tuple:
    """(onset, offset), each (lifts, muscles), in seconds after the lift's LED-on."""
    y = smooth(env)
    above = y > heights(y, frac)
    led = np.array([_seconds(l, "led_on") for l in lifts])
    on = np.full((len(lifts), y.shape[1]), np.nan)
    off = on.copy()
    for m in range(y.shape[1]):
        start, end = (x / FS for x in active_runs(above[:, m]))
        for i in np.flatnonzero(np.isfinite(led)):
            k = np.flatnonzero((start > led[i] - BEFORE_S) & (start <= led[i] + START_S))
            if len(k) and end[k[0]] - start[k[0]] <= MAX_RUN_S and end[k[0]] < len(y) / FS:
                on[i, m], off[i, m] = start[k[0]] - led[i], end[k[0]] - led[i]
    return on, off


def null_prediction(predicted) -> np.ndarray:
    """The prediction moved by half the series: same shape and rhythm, wrong lifts."""
    return np.roll(predicted, len(predicted) // 2, axis=0)


def fixed_delays(series, frac: float = PRIMARY) -> tuple:
    """Median onset after LED-on and median offset after LED-off, (M,) each, over the lifts of the training series."""
    on, off = [], []
    for s in series:
        a, b = edge_times(s["emg"], s["lifts"], frac)
        led_off = np.array([_seconds(l, "led_off") - _seconds(l, "led_on") for l in s["lifts"]])
        on.append(a)
        off.append(b - led_off[:, None])
    return np.nanmedian(np.concatenate(on), axis=0), np.nanmedian(np.concatenate(off), axis=0)


def lift_table(recorded, predicted, lifts, names, frac: float = PRIMARY, delays=None) -> pd.DataFrame:
    """One row per lift and muscle of one series. predicted: (T, M) envelope, or None with delays = fixed_delays(...)."""
    on, off = edge_times(recorded, lifts, frac)
    led_off = np.array([_seconds(l, "led_off") - _seconds(l, "led_on") for l in lifts])
    if predicted is None:
        p_on, p_off = np.broadcast_to(delays[0], on.shape), led_off[:, None] + delays[1][None]
    else:
        p_on, p_off = edge_times(predicted, lifts, frac)
    n, m = on.shape
    return pd.DataFrame({"lift": np.repeat([l["lift"] for l in lifts], m), "weight": np.repeat([l["CurW"] for l in lifts], m),
                         "muscle": list(names) * n, "led_off": np.repeat(led_off, m), "onset": on.ravel(),
                         "onset_pred": np.asarray(p_on).ravel(), "offset": off.ravel(), "offset_pred": p_off.ravel()})


def balanced_accuracy(recorded, predicted, frac: float = PRIMARY) -> np.ndarray:
    """(M,) balanced accuracy of active (above the height) against rest, token by token; chance is 0.5."""
    a, b = smooth(recorded), smooth(predicted)
    a, b = a > heights(a, frac), b > heights(b, frac)
    with np.errstate(invalid="ignore"):
        return ((a & b).sum(0) / a.sum(0) + (~a & ~b).sum(0) / (~a).sum(0)) / 2


def _corr(x, y) -> float:
    return float(np.corrcoef(x, y)[0, 1]) if len(x) >= MIN_LIFTS and np.std(x) > 1e-9 and np.std(y) > 1e-9 else np.nan


def _centred(d: pd.DataFrame, col: str) -> np.ndarray:
    """A column minus its mean in each series: two test series must not make a correlation by their mean alone."""
    return (d[col] - d.groupby("series")[col].transform("mean")).to_numpy()


def _residual(v, z) -> np.ndarray:
    return v - z * (v @ z) / (z @ z) if z @ z > 1e-9 else v


def score(lifts: pd.DataFrame) -> pd.DataFrame:
    """Per KEYS cell and edge (onset, offset), over the lifts where both edges exist:
      n, coverage       lifts scored, and their share of the lifts with a recorded edge
      abs_error, bias   median absolute and median signed error (s); within_200, within_500: share of lifts
      r                 lift-by-lift correlation, series means removed
      r_given_led_off   the same after removing the part of both that LED-off explains (offset only)
    """
    rows = []
    for key, g in lifts.groupby(KEYS, sort=False):
        for edge in ("onset", "offset"):
            has = g[g[edge].notna()]
            d = has[has[f"{edge}_pred"].notna() & has["led_off"].notna()]
            if d.empty:
                continue
            err = d[f"{edge}_pred"] - d[edge]
            x, y = _centred(d, edge), _centred(d, f"{edge}_pred")
            z = _centred(d, "led_off")
            rows.append(dict(zip(KEYS, key), edge=edge, n=len(d), coverage=len(d) / len(has),
                             abs_error=err.abs().median(), bias=err.median(), within_200=(err.abs() <= 0.2).mean(),
                             within_500=(err.abs() <= 0.5).mean(), r=_corr(x, y),
                             r_given_led_off=_corr(_residual(x, z), _residual(y, z)) if edge == "offset" else np.nan))
    return pd.DataFrame(rows, columns=[*KEYS, "edge", *SCORES])
