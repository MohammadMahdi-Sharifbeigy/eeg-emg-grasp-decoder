"""Amiri and Shalchyan (2025) protocol: their EMG envelope, series, 40-part split, training segments and metrics.

Spec docs/superpowers/specs/2026-11-25-pure-eeg-analysis-design.md, 5.3. Paper sections: 2.2 and 2.3 (envelope),
2.6 (40 parts, one test and one validation part, five repeats), 2.7 (CC, R2, nRMSE, eqs. 6 to 8).

Everything here runs at their 10 Hz rate (FS_PROTOCOL): one token = 0.1 s, token k is the time k / 10 s.

Choices where the paper is silent (stated in the results README):
    - 4 kHz -> 500 Hz with an anti-aliasing polyphase filter (scipy resample_poly);
    - the 20-point moving average is centred and the 0.7 Hz Butterworth low-pass is zero-phase (sosfiltfilt);
    - 500 Hz -> 10 Hz by taking every 50th sample (the envelope is already low-passed at 0.7 Hz);
    - the 40 parts hold about the same number of lifts and start at a lift's LED-on (the first at 0).

amiri2025_table2.csv: their Table 2 (CC mean and SD per participant, method and muscle), printed pages 12 and 13
(PDF pages 13 and 14) of the accepted manuscript, doi 10.1016/j.cmpb.2025.108983. Muscle names use this repo's
short labels (their B = BR, their CED = ED). Rows with participant "overall" are their Table 2 "Overall" rows;
the muscle "all" rows (0.58 +- 0.18 CNN-LSTM, 0.56 +- 0.17 mLR, 0.52 +- 0.18 MLP) are from their text on page 12.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import uniform_filter1d
from scipy.signal import butter, resample_poly, sosfiltfilt

from main.dataloader import DEFAULT_RAW_DIR, load_hs, series_conditions
from main.interp import lift_events

FS_PROTOCOL = 10.0                  # their feature and target rate
FS_MID = 500.0                      # EMG is first brought to the EEG rate
MUSCLES = ["AD", "BR", "FD", "ED", "FDI"]
TABLE2_CSV = Path(__file__).with_name("amiri2025_table2.csv")


def their_envelope(emg: np.ndarray, fs: float = 4000.0) -> np.ndarray:
    """Muscle activity as their section 2.3: (T, 5) raw EMG at fs -> (T10, 5) envelope at 10 Hz.

    Mean removal, 500 Hz, full-wave rectification, 20-point moving average, 4th-order Butterworth low-pass at 0.7 Hz
    (zero-phase), times 4, 10 Hz.
    """
    x = np.asarray(emg, dtype=float)
    x = x - x.mean(axis=0)
    x = resample_poly(x, int(FS_MID), int(round(fs)), axis=0)
    x = np.abs(x)
    x = uniform_filter1d(x, size=20, axis=0, mode="nearest")
    x = sosfiltfilt(butter(4, 0.7, btype="low", fs=FS_MID, output="sos"), x, axis=0)
    x = 4.0 * x
    return x[::int(FS_MID / FS_PROTOCOL)].astype(np.float32)


def protocol_series(p: int, data_dir=None) -> list[int]:
    """The surface (S) and mixed (B) series of a participant, in series order (their 124 trials)."""
    cond = series_conditions(p, data_dir)
    return sorted(s for s, c in cond.items() if c in ("S", "B"))


def series_tokens(p: int, s: int, data_dir=None) -> int:
    """Length of one series at 10 Hz: the common length of its EEG and EMG (EMG can be a few samples longer)."""
    root = Path(data_dir) if data_dir is not None else DEFAULT_RAW_DIR
    hs = load_hs(root / f"P{int(p)}" / f"HS_P{int(p)}_S{int(s)}.mat")
    return min(int(len(hs["eeg"]) * FS_PROTOCOL) // hs["fs_eeg"], int(len(hs["emg"]) * FS_PROTOCOL) // hs["fs_emg"])


def concat_lifts(p: int, lengths: dict | None = None, data_dir=None) -> pd.DataFrame:
    """Lifts of the protocol series in concatenated time (series joined in order), in seconds.

    lengths: series -> number of 10 Hz tokens (default: series_tokens from the raw files). Lifts whose LED-on is
    missing or falls outside the (cropped) series are dropped, so they cannot become a part start.
    Columns: series, lift, led_on_s, t0_s (t0 = the lift's own clock origin, as in main.interp.lift_events).
    """
    step = int(FS_MID / FS_PROTOCOL)
    rows, offset = [], 0
    for s in protocol_series(p, data_dir):
        n = lengths[s] if lengths is not None else series_tokens(p, s, data_dir)
        for ev in lift_events(p, s, fs=FS_MID, data_dir=data_dir, n_samples=n * step):
            if ev["led_on"] is None:
                continue
            rows.append(dict(series=s, lift=ev["lift"], led_on_s=offset / FS_PROTOCOL + ev["led_on"] / FS_MID,
                             t0_s=offset / FS_PROTOCOL + ev["t0"]))
        offset += n
    return pd.DataFrame(rows, columns=["series", "lift", "led_on_s", "t0_s"])


def cut_parts(lifts: pd.DataFrame, n_parts: int = 40) -> np.ndarray:
    """Start token of each of n_parts contiguous parts; part k runs to the next start (the last to the end).

    Parts hold about the same number of lifts (124 / 40, about 3) and start at a lift's LED-on; the first starts
    at 0 so the parts cover the whole concatenation.
    """
    led = np.round(lifts["led_on_s"].to_numpy() * FS_PROTOCOL).astype(int)
    if len(led) < n_parts:
        raise ValueError(f"{len(led)} lifts with LED-on, fewer than {n_parts} parts")
    if np.any(np.diff(led) <= 0):
        raise ValueError("LED-on times must increase through the concatenation")
    first_lift = np.round(np.linspace(0, len(led), n_parts + 1)[:-1]).astype(int)
    starts = led[first_lift]
    starts[0] = 0
    return starts


def pick_parts(n_parts: int, repeat: int) -> tuple[int, int]:
    """(test part, validation part) of one repeat: two distinct parts drawn with seed = repeat."""
    test, val = np.random.default_rng(repeat).choice(n_parts, size=2, replace=False)
    return int(test), int(val)


def train_segments(part_starts, n_tokens: int, series_bounds, test: int, val: int,
                   gap_tokens: int = 0) -> list[tuple[int, int]]:
    """Training token ranges [start, end): everything except the test and validation parts.

    Tokens within gap_tokens of a held-out part are dropped too (the guard gap; 0 = their protocol). Ranges are cut
    at series bounds (series_bounds: one (start, end) per series), so no range spans two series.
    """
    if test == val:
        raise ValueError("test and validation part must differ")
    ends = list(part_starts[1:]) + [n_tokens]
    keep = np.ones(n_tokens, dtype=bool)
    for k in (test, val):
        keep[max(0, part_starts[k] - gap_tokens):ends[k] + gap_tokens] = False
    segments = []
    for lo, hi in series_bounds:
        edges = np.diff(np.r_[0, keep[lo:hi].astype(int), 0])
        segments += [(lo + int(a), lo + int(b)) for a, b in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1))]
    return segments


def their_metrics(y, yhat) -> dict:
    """CC, R2 and nRMSE per muscle exactly as their eqs. 6 to 8 (x = measured y, y = estimated yhat).

    CC    = sum((x - mx)(y - my)) / sqrt(sum((x - mx)^2) sum((y - my)^2))
    R2    = 1 - sum((x - y)^2) / sum((x - mx)^2)
    nRMSE = sqrt(mean((y - x)^2)) / (max(x) - min(x))
    Inputs (T, M) or (T,); outputs arrays of length M.
    """
    x = np.asarray(y, dtype=float).reshape(len(y), -1)
    e = np.asarray(yhat, dtype=float).reshape(len(yhat), -1)
    dx, de = x - x.mean(axis=0), e - e.mean(axis=0)
    cc = (dx * de).sum(axis=0) / np.sqrt((dx ** 2).sum(axis=0) * (de ** 2).sum(axis=0))
    r2 = 1.0 - ((x - e) ** 2).sum(axis=0) / (dx ** 2).sum(axis=0)
    nrmse = np.sqrt(((e - x) ** 2).mean(axis=0)) / (x.max(axis=0) - x.min(axis=0))
    return {"cc": cc, "r2": r2, "nrmse": nrmse}
