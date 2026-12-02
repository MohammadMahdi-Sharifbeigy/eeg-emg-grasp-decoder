"""10 Hz data under Amiri and Shalchyan's protocol: our EEG band power (protocol B) or their EEG features (protocol A),
their target, lifts and parts.

Spec docs/superpowers/specs/2026-11-25-pure-eeg-analysis-design.md, 5.3, 5.4 and 5.6.

protocol_data(p, "B"): the surface and mixed series of a participant joined in series order, at 10 Hz:
    eeg            (T10, 32, 4) our log band power (v2: the ICA-cleaned 500 Hz cache, v2 bands and smoothing, 50 Hz
                   tokens as v2.data.build_tokens), reduced 50 -> 10 Hz with v2's anti-aliased decimation
    emg            (T10, 5) their envelope (pure_eeg.protocol.their_envelope) of the raw 4 kHz EMG
    series, series_bounds   the series and their [start, end) tokens in the concatenation
    lifts          concat_lifts: series, lift, led_on_s, t0_s (concatenated seconds; lifts without LED-on dropped)
    events         every lift's task events (500 Hz sample index within its series, NaN when missing), for the
                   timing ridge and for analysis only, never for the EEG model
    part_starts    the 40 parts of cut_parts
Each series is cropped to the common length of its EEG features and its envelope.

protocol_data(p, "A"): the same keys, but
    eeg            (5, T10, 32, 5) their EEG features (their_eeg_features) of the raw 500 Hz EEG, one array per repeat:
                   the z-score and the band mean-centring use that repeat's training parts only (repeat_view picks one)
    Each series is cropped to its 10 Hz target length (series_tokens), the raw EEG to the same span.

strict_data(p): the target and events of all 9 series (no EEG) and the strict stratified split of
main.dataloader.stratified_split (ruling R7), for the strict counterpart of the timing ridge (spec 5.6).
strict_data(p, source="A") adds eeg (T10, 32, 5): their EEG features with the training series' statistics.

Cached under <results>/protocol_{B|A}/cache/ (P{p}.npz and P{p}_strict.npz) and read from there when present.

their_eeg_features follows their sections 2.2 and 2.3 (spec 5.4). Choices where the paper is silent or cannot be
followed (stated in the results README): every filter is zero-phase (sosfiltfilt) and runs within one series;
500 -> 100 Hz with an anti-aliasing polyphase filter, 100 -> 10 Hz by taking every 10th sample (after the 1 Hz
low-pass); the moving average is centred; the z-score and the mean-centring use training samples only (theirs: the
whole recording); gamma (30-50 Hz) is a 4th-order high-pass at 30 Hz, since 50 Hz is the Nyquist frequency at 100 Hz
(ruling R9), so the 0.5-50 Hz band-pass and the resampling filter bound it from above.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import uniform_filter1d
from scipy.signal import butter, resample_poly, sosfiltfilt

from eeg_controls.common import EVENTS, ROOT, cache_dir, data_dir
from main.dataloader import load_hs, stratified_split
from main.eeg_features import eeg_bandpower
from main.interp import lift_events
from v2.data import cache_path
from v2.tokens import to_tokens

from .config import CONFIG_A, CONFIG_PURE
from .protocol import FS_MID, FS_PROTOCOL, concat_lifts, cut_parts, protocol_series, their_envelope

RESULTS = ROOT / CONFIG_PURE["outputs"]["results_dir"]
STEP_50_TO_10 = 5                       # v2 tokens are 50 Hz
SPLITS = ("train", "val", "test")
FS_A_MID = 100.0                        # protocol A: their EEG rate after preprocessing
THEIR_BANDS = CONFIG_A["eeg"]["bands"]  # delta, theta, alpha, beta, gamma (Hz)


def our_bandpower_10hz(p: int, series: int) -> np.ndarray:
    """(T10, 32, 4) log band power of one series as v2 builds it, anti-aliased to 10 Hz (token k = k / 10 s)."""
    split = next((k for k in SPLITS if int(series) in stratified_split(int(p), data_dir())[k]), None)
    if split is None:
        raise ValueError(f"P{p} series {series} is in no split of main.dataloader.stratified_split")
    with np.load(cache_path(cache_dir(), p, split, int(series))) as d:
        eeg = d["eeg"].astype(np.float32)
    cfg = CONFIG_PURE["eeg"]
    bands = cfg["bands"]
    bp = eeg_bandpower(eeg, CONFIG_PURE["data"]["fs"], bands=bands, smooth_hz=cfg["smooth_hz"])  # band-major
    T, C = eeg.shape
    grid = bp.reshape(T, len(bands), C).transpose(0, 2, 1).reshape(T, -1)                      # (T, C * n_bands)
    tok50 = to_tokens(grid)                                                                     # as v2.data.build_tokens
    return to_tokens(tok50, q=STEP_50_TO_10).reshape(-1, C, len(bands))


def _band_sos(lo: float, hi: float, fs: float):
    """4th-order Butterworth band-pass; a high-pass when the upper edge is at or above Nyquist (gamma, ruling R9)."""
    if hi >= fs / 2:
        return butter(4, lo, btype="high", fs=fs, output="sos")
    return butter(4, [lo, hi], btype="band", fs=fs, output="sos")


def _pooled_scale(pieces: list, masks: list) -> tuple:
    """Mean and SD over axis 0 of the masked rows of every piece together (the training samples of all series)."""
    rows = np.concatenate([x[m] for x, m in zip(pieces, masks)])
    sd = rows.std(axis=0)
    return rows.mean(axis=0), np.where(sd > 0, sd, 1.0)


def their_eeg_features(eeg_raw: np.ndarray, train_mask: np.ndarray, fs: float = 500.0,
                       series_bounds=None) -> np.ndarray:
    """Their EEG features (sections 2.2, 2.3): (T, 32) raw EEG at fs -> (T * 10 / fs, 32, 5) band envelopes at 10 Hz.

    Common average reference; 4th-order Butterworth band-pass 0.5-50 Hz; z-score with the statistics of the training
    samples (train_mask: boolean, one value per raw sample); 100 Hz; bands delta 1-4, theta 4-8, alpha 8-12, beta 15-30,
    gamma 30-50 (4th order); mean-centre (training mean), rectify, 20-point moving average, 4th-order low-pass 1 Hz;
    10 Hz. series_bounds: [start, end) raw samples of each series, joined in order and covering eeg_raw; the filters
    run within each series (default: one series). Each series gives (end - start) * 10 // fs tokens.
    """
    mask = np.asarray(train_mask, dtype=bool)
    if mask.shape != (len(eeg_raw),):
        raise ValueError(f"train_mask has shape {mask.shape}, expected ({len(eeg_raw)},)")
    bounds = [(0, len(eeg_raw))] if series_bounds is None else [(int(a), int(b)) for a, b in series_bounds]
    if bounds[0][0] != 0 or bounds[-1][1] != len(eeg_raw) or any(b != a for (_, b), (a, _) in zip(bounds, bounds[1:])):
        raise ValueError("series_bounds must cover eeg_raw in order, without gaps")
    pre = butter(4, [0.5, 50.0], btype="band", fs=fs, output="sos")
    smooth = butter(4, 1.0, btype="low", fs=FS_A_MID, output="sos")
    bands = [_band_sos(lo, hi, FS_A_MID) for lo, hi in THEIR_BANDS]
    down = int(round(fs / FS_A_MID))
    masks = [mask[a:b] for a, b in bounds]
    filtered = []
    for a, b in bounds:
        x = np.asarray(eeg_raw[a:b], dtype=float)
        x = x - x.mean(axis=1, keepdims=True)                                     # common average reference
        filtered.append(sosfiltfilt(pre, x, axis=0).astype(np.float32))
    mu, sd = _pooled_scale(filtered, masks)
    banded = []
    for y in filtered:
        z = resample_poly((y - mu) / sd, int(FS_A_MID), int(fs), axis=0)          # z-score, then 100 Hz
        banded.append(np.stack([sosfiltfilt(sos, z, axis=0) for sos in bands], axis=-1).astype(np.float32))
    del filtered
    centre = _pooled_scale(banded, [m[::down] for m in masks])[0]                 # (32, 5) training mean
    out = []
    for (a, b), x in zip(bounds, banded):
        x = np.abs(x - centre)
        x = uniform_filter1d(x, size=20, axis=0, mode="nearest")
        x = sosfiltfilt(smooth, x, axis=0)[::int(FS_A_MID / FS_PROTOCOL)]
        out.append(x[:int((b - a) * FS_PROTOCOL // fs)])
    return np.concatenate(out).astype(np.float32)


def repeat_view(data: dict, repeat: int) -> dict:
    """data with the EEG of one repeat: protocol A keeps one array per repeat (5, T10, 32, 5); a single (T10, 32, n)
    array (protocol B, or strict data) is the same for every repeat, and data is returned as it is."""
    eeg = data["eeg"]
    return {**data, "eeg": eeg[repeat]} if np.ndim(eeg) == 4 else data


def _series_raw(p: int, s: int) -> tuple:
    """Their envelope (T10, 5) of one series, cropped to the common length of its EEG and EMG (series_tokens), and the
    raw EEG (T10 * fs_eeg / 10, 32) of the same span."""
    hs = load_hs(data_dir() / f"P{int(p)}" / f"HS_P{int(p)}_S{int(s)}.mat")
    n = min(int(len(hs["eeg"]) * FS_PROTOCOL) // hs["fs_eeg"], int(len(hs["emg"]) * FS_PROTOCOL) // hs["fs_emg"])
    return their_envelope(hs["emg"], fs=hs["fs_emg"])[:n], hs["eeg"][:n * int(hs["fs_eeg"] // FS_PROTOCOL)]


def _target_10hz(p: int, s: int) -> np.ndarray:
    """Their envelope of one series, cropped to the common length of the series' EEG and EMG (series_tokens)."""
    return _series_raw(p, s)[0]


def _a_features(raw: np.ndarray, train_rows, bounds) -> np.ndarray:
    """their_eeg_features of the joined raw EEG (500 Hz = FS_MID) with the statistics of the 10 Hz training rows (one
    token covers 50 raw samples); bounds: [start, end) tokens of each series."""
    step = int(FS_MID / FS_PROTOCOL)
    train = np.zeros(int(bounds[-1][1]), dtype=bool)
    train[train_rows] = True
    return their_eeg_features(raw, np.repeat(train, step), fs=FS_MID, series_bounds=np.asarray(bounds) * step)


def _events(p: int, series, lengths: dict) -> pd.DataFrame:
    """Task events of every lift of the series, as 500 Hz sample indices within each series (NaN when missing)."""
    step = int(FS_MID / FS_PROTOCOL)
    rows = []
    for s in series:
        for ev in lift_events(p, s, fs=FS_MID, data_dir=data_dir(), n_samples=lengths[s] * step):
            rows.append({"series": s, "lift": ev["lift"],
                         **{e: np.nan if ev.get(e) is None else float(ev[e]) for e in EVENTS}})
    return pd.DataFrame(rows, columns=["series", "lift", *EVENTS])


def _bounds(series, lengths: dict) -> np.ndarray:
    ends = np.cumsum([lengths[s] for s in series])
    return np.stack([ends - [lengths[s] for s in series], ends], axis=1)


def _save(path: Path, d: dict) -> None:
    """npz with every array of d; DataFrames as values plus column names, the split as one array per part."""
    out = {}
    for k, v in d.items():
        if isinstance(v, pd.DataFrame):
            out[k], out[f"{k}__columns"] = v.to_numpy(dtype=float), np.array(v.columns, dtype=str)
        elif k == "split":
            out.update({f"split__{part}": np.asarray(ids, dtype=int) for part, ids in v.items()})
        else:
            out[k] = np.asarray(v)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **out)


def _load(path: Path) -> dict:
    d = {}
    with np.load(path) as z:
        for k in z.files:
            if k.endswith("__columns"):
                continue
            if f"{k}__columns" in z.files:
                d[k] = pd.DataFrame(z[k], columns=list(z[f"{k}__columns"]))
            elif k.startswith("split__"):
                d.setdefault("split", {})[k[len("split__"):]] = z[k].tolist()
            else:
                d[k] = z[k]
    return d


def cache_file(p: int, source: str, results=None, strict: bool = False) -> Path:
    root = Path(results) if results is not None else RESULTS
    return root / f"protocol_{source}" / "cache" / f"P{int(p)}{'_strict' if strict else ''}.npz"


def protocol_data(p: int, source: str, results=None, rebuild: bool = False) -> dict:
    """10 Hz arrays of the protocol series (module docstring); built once, then read from the cache."""
    if source not in ("A", "B"):
        raise ValueError(f"unknown source {source!r}; 'B' (our band power) or 'A' (their EEG features)")
    path = cache_file(p, source, results)
    if path.exists() and not rebuild:
        return _load(path)
    if source == "A":
        return _protocol_data_a(p, path)
    series = protocol_series(p)
    eeg, emg, lengths = {}, {}, {}
    for s in series:
        eeg[s], emg[s] = our_bandpower_10hz(p, s), _target_10hz(p, s)
        lengths[s] = min(len(eeg[s]), len(emg[s]))
    lifts = concat_lifts(p, lengths=lengths, data_dir=data_dir())
    d = {"eeg": np.concatenate([eeg[s][:lengths[s]] for s in series]).astype(np.float32),
         "emg": np.concatenate([emg[s][:lengths[s]] for s in series]).astype(np.float32),
         "series": np.array(series), "series_bounds": _bounds(series, lengths), "lifts": lifts,
         "events": _events(p, series, lengths), "part_starts": cut_parts(lifts)}
    _save(path, d)
    return d


def _protocol_data_a(p: int, path: Path) -> dict:
    """protocol_data(p, "A"): their target and EEG features of the protocol series, one EEG array per repeat."""
    from .timing import N_REPEATS, held_out_rows
    series = protocol_series(p)
    emg, raw = {}, {}
    for s in series:
        emg[s], raw[s] = _series_raw(p, s)
    lengths = {s: len(emg[s]) for s in series}
    lifts = concat_lifts(p, lengths=lengths, data_dir=data_dir())
    d = {"emg": np.concatenate([emg[s] for s in series]).astype(np.float32), "series": np.array(series),
         "series_bounds": _bounds(series, lengths), "lifts": lifts, "events": _events(p, series, lengths),
         "part_starts": cut_parts(lifts)}
    x = np.concatenate([raw[s] for s in series])
    d["eeg"] = np.stack([_a_features(x, held_out_rows(d, r, 0.0)["train"], d["series_bounds"])
                         for r in range(N_REPEATS)])
    _save(path, d)
    return d


def strict_data(p: int, results=None, rebuild: bool = False, source: str = "B") -> dict:
    """Target and events of all 9 series in series order, with the strict stratified split (ruling R7). Source "A"
    adds their EEG features, z-scored with the training series' statistics (module docstring)."""
    if source not in ("A", "B"):
        raise ValueError(f"unknown source {source!r}; 'B' or 'A'")
    path = cache_file(p, source, results, strict=True)
    if path.exists() and not rebuild:
        return _load(path)
    sp = stratified_split(int(p), data_dir())
    series = sorted(sp["train"] + sp["val"] + sp["test"])
    raw = {s: _series_raw(p, s) for s in series} if source == "A" else {}
    emg = {s: raw[s][0] if raw else _target_10hz(p, s) for s in series}
    lengths = {s: len(emg[s]) for s in series}
    d = {"emg": np.concatenate([emg[s] for s in series]).astype(np.float32), "series": np.array(series),
         "series_bounds": _bounds(series, lengths), "events": _events(p, series, lengths),
         "split": {k: list(sp[k]) for k in SPLITS}}
    if raw:
        from .timing import strict_rows
        d["eeg"] = _a_features(np.concatenate([raw[s][1] for s in series]), strict_rows(d)["train"],
                               d["series_bounds"])
    _save(path, d)
    return d
