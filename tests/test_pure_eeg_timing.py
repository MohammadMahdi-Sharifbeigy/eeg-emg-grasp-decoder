import numpy as np
import pandas as pd
import pytest

import pure_eeg.protocol as P
from eeg_controls.common import EVENTS
from eeg_controls.phase_baseline import FS_TOK, phase_features

# Two lifts with every event at 500 Hz sample indices (the second without first touch)
LIFTS = [dict(zip(EVENTS, [1000, 1600, 2100, 2200, 2600, 4100, 4400, 4900])),
         dict(zip(EVENTS, [6000, 6550, None, 7150, 7600, 9000, 9400, 9800]))]


def test_phase_features_default_unchanged():
    x = phase_features(LIFTS, 1100)
    # values of the function before fs_tok was added (50 Hz tokens)
    assert x.shape == (1100, 171)
    np.testing.assert_allclose(x.sum(), 10923.871585359484, rtol=1e-12)
    np.testing.assert_allclose((x ** 2).sum(), 8073.44588074415, rtol=1e-12)
    np.testing.assert_allclose(x[400].sum(), 12.654961500803658, rtol=1e-12)
    boxes = [(np.flatnonzero(x[:, j]).min(), np.flatnonzero(x[:, j]).max(), int(x[:, j].sum())) for j in (168, 169, 170)]
    assert boxes == [(160, 979, 655), (210, 439, 230), (260, 899, 290)]
    np.testing.assert_array_equal(x, phase_features(LIFTS, 1100, fs_tok=FS_TOK))


def test_phase_features_10hz_shape():
    x = phase_features(LIFTS, 220, fs_tok=10.0)
    assert x.shape == (220, phase_features(LIFTS, 1100).shape[1])
    lags = np.arange(-2.0, 3.0 + 1e-9, 0.25)
    lag0 = EVENTS.index("lift_off") * len(lags) + int(np.flatnonzero(np.isclose(lags, 0.0))[0])
    assert np.argmax(x[:150, lag0]) == 2600 // 50                     # first lift-off at 5.2 s = token 52
    holding = x[:, -1]                                                # lift_off .. replace, 10 Hz indices
    assert np.flatnonzero(holding)[0] == 2600 // 50 and np.flatnonzero(holding[:150])[-1] == 4100 // 50 - 1


def test_bandpower_10hz_matches_tokens():
    from scipy.signal import decimate
    from eeg_controls.common import cache_dir, data_dir
    from v2.config import CONFIG_V2
    from v2.data import build_tokens, cache_path, load_split
    if not cache_path(cache_dir(), 1, "train", 1).exists():
        pytest.skip("v2 cache of P1 series 1 missing")
    from pure_eeg.features import our_bandpower_10hz
    raw = [r for r in load_split(cache_dir(), 1, "train", data_dir()) if r["series"] == 1][0]
    tok50 = build_tokens(raw, CONFIG_V2)["eeg"]                       # (T50, 32, 4) at 50 Hz
    ref = decimate(tok50, 5, ftype="fir", zero_phase=True, axis=0)
    x = our_bandpower_10hz(1, 1)
    assert x.shape == (len(ref), 32, 4)
    a, b = x[20:-20], ref[20:-20]                                     # 2 s from each edge: filter edges differ
    rms = np.sqrt(np.mean((a - b) ** 2))
    assert rms <= 0.05 * np.sqrt(np.mean((b - b.mean(axis=0)) ** 2)), rms


def _synthetic_data(seed=0):
    """Protocol data as protocol_data returns it, 4 series of 31 lifts, with a random design x and a planted target."""
    rng = np.random.default_rng(seed)
    rows, ev_rows, bounds, offset = [], [], [], 0
    per, spacing, first = 31, 15.0, 4.0
    n_ser = int((first + per * spacing + 5.0) * P.FS_PROTOCOL)
    for s in range(4):
        for k in range(per):
            led = first + k * spacing
            rows.append(dict(series=s + 1, lift=k + 1, led_on_s=offset / P.FS_PROTOCOL + led,
                             t0_s=offset / P.FS_PROTOCOL + led - 2.0))
            ev_rows.append(dict(series=s + 1, lift=k + 1, **{e: (led + 0.5 * i) * 500.0 for i, e in enumerate(EVENTS)}))
        bounds.append((offset, offset + n_ser))
        offset += n_ser
    lifts = pd.DataFrame(rows)
    x = rng.standard_normal((offset, 12))
    y = x @ rng.standard_normal((12, 5)) + 0.1 * rng.standard_normal((offset, 5))
    data = dict(emg=y, series=np.arange(1, 5), series_bounds=np.array(bounds), lifts=lifts,
                events=pd.DataFrame(ev_rows), part_starts=P.cut_parts(lifts))
    return data, x


def test_timing_ridge_uses_only_training_parts():
    from pure_eeg.timing import fit_ridge, held_out_rows, timing_ridge
    data, x = _synthetic_data()
    rows = held_out_rows(data, repeat=0, gap_s=0.0)
    test = rows["test"]
    assert not np.isin(test, rows["train"]).any() and not np.isin(rows["val"], rows["train"]).any()
    data2, x2 = dict(data, emg=data["emg"].copy()), x.copy()
    data2["emg"][test] = 100.0 + 10.0 * np.random.default_rng(1).standard_normal((len(test), 5))
    x2[test] = 0.0
    a = fit_ridge(x, data["emg"], rows["train"], rows["val"])
    b = fit_ridge(x2, data2["emg"], rows["train"], rows["val"])
    np.testing.assert_array_equal(a["model"].coef_, b["model"].coef_)
    np.testing.assert_array_equal(a["model"].intercept_, b["model"].intercept_)
    np.testing.assert_array_equal(a["alpha"], b["alpha"])
    m = timing_ridge(data, 0, "phase", 0.0, x=x)
    assert list(m.columns) == ["muscle", "cc", "r2", "nrmse", "alpha"]
    assert list(m["muscle"]) == P.MUSCLES
    assert (m["cc"] > 0.95).all()                                     # the planted linear target is recovered
    np.testing.assert_array_equal(timing_ridge(data2, 0, "phase", 0.0, x=x2)["alpha"], m["alpha"])


def test_gap_drops_samples():
    from pure_eeg.timing import held_out_rows
    data, _ = _synthetic_data()
    starts, n = data["part_starts"], len(data["emg"])
    ends = np.r_[starts[1:], n]
    test, val = P.pick_parts(len(starts), 0)
    no_gap, gap = held_out_rows(data, 0, 0.0), held_out_rows(data, 0, 5.0)
    np.testing.assert_array_equal(gap["test"], np.arange(starts[test], ends[test]))
    np.testing.assert_array_equal(gap["val"], np.arange(starts[val], ends[val]))
    dropped = np.setdiff1d(no_gap["train"], gap["train"])
    expected = np.concatenate([np.r_[starts[k] - 50:starts[k], ends[k]:ends[k] + 50] for k in sorted((test, val))])
    np.testing.assert_array_equal(dropped, np.sort(expected))
    assert np.isin(gap["train"], no_gap["train"]).all()


def test_strict_rows_hold_out_whole_series():
    from pure_eeg.timing import strict_rows
    bounds = np.array([(0, 100), (100, 250), (250, 300), (300, 420)])
    sdata = dict(series=np.array([1, 4, 5, 9]), series_bounds=bounds,
                 split={"train": [1], "val": [9], "test": [4, 5]})
    rows = strict_rows(sdata)
    np.testing.assert_array_equal(rows["train"], np.arange(0, 100))
    np.testing.assert_array_equal(rows["val"], np.arange(300, 420))
    np.testing.assert_array_equal(rows["test"], np.arange(100, 300))


def test_protocol_data_crops_and_caches(tmp_path, monkeypatch):
    import pure_eeg.features as F
    lengths = {2: (600, 601), 5: (402, 400)}                          # series -> (EEG tokens, envelope tokens)

    def fake_events(p, series, fs=500.0, data_dir=None, n_samples=None):
        return [dict(lift=k + 1, t0=10.0 * k, CurW=1, CurS=1, **{e: (k * 10 + 2 + i) * 500 for i, e in enumerate(EVENTS)})
                for k in range(int(n_samples / 500) // 10 - 1)]

    for mod in (P, F):
        monkeypatch.setattr(mod, "protocol_series", lambda p, data_dir=None: [2, 5])
        monkeypatch.setattr(mod, "lift_events", fake_events)
    monkeypatch.setattr(F, "our_bandpower_10hz", lambda p, s: np.full((lengths[s][0], 32, 4), float(s), np.float32))
    monkeypatch.setattr(F, "_target_10hz", lambda p, s: np.full((lengths[s][1], 5), float(s), np.float32))
    monkeypatch.setattr(F, "cut_parts", lambda lifts, n_parts=40: np.array([0, 300, 700]))   # 8 lifts: too few for 40
    d = F.protocol_data(1, "B", results=tmp_path)
    assert d["eeg"].shape == (1000, 32, 4) and d["emg"].shape == (1000, 5)
    np.testing.assert_array_equal(d["series_bounds"], [[0, 600], [600, 1000]])
    assert d["emg"][599, 0] == 2.0 and d["emg"][600, 0] == 5.0 and d["eeg"][600, 0, 0] == 5.0
    assert list(d["events"].columns) == ["series", "lift", *EVENTS]
    assert (tmp_path / "protocol_B" / "cache" / "P1.npz").exists()
    monkeypatch.setattr(F, "our_bandpower_10hz", lambda p, s: pytest.fail("cache not used"))
    again = F.protocol_data(1, "B", results=tmp_path)
    np.testing.assert_array_equal(again["eeg"], d["eeg"])
    pd.testing.assert_frame_equal(again["lifts"], d["lifts"], check_dtype=False)
    pd.testing.assert_frame_equal(again["events"], d["events"], check_dtype=False)
    np.testing.assert_array_equal(again["part_starts"], d["part_starts"])


def test_b_timing_step_writes_table(tmp_path, monkeypatch):
    import pure_eeg.features as F
    import pure_eeg.run as R
    data, _ = _synthetic_data()
    bounds = np.array([(0, 500), (500, 900), (900, 1400)])
    rng = np.random.default_rng(3)
    sdata = dict(emg=rng.random((1400, 5)), series=np.array([4, 5, 9]), series_bounds=bounds,
                 events=data["events"][data["events"].series <= 3].assign(series=lambda d: d.series.map({1: 4, 2: 5, 3: 9})),
                 split={"train": [4], "val": [9], "test": [5]})
    sdata["events"][list(EVENTS)] = sdata["events"][list(EVENTS)] / 10.0      # keep the lifts inside 50 s series
    monkeypatch.setattr(F, "protocol_data", lambda p, source, results=None, rebuild=False: data)
    monkeypatch.setattr(F, "strict_data", lambda p, results=None, rebuild=False: sdata)
    logs = []
    ctx = R.PureContext(root=tmp_path, participants="3", log=logs.append)
    R.run_steps(ctx, ["b_timing"])
    out = pd.read_csv(tmp_path / "pure_eeg" / "results" / "protocol_B" / "timing.csv")
    assert list(out.columns) == ["subject", "repeat", "variant", "gap_s", "muscle", "cc", "r2", "nrmse"]
    assert len(out) == (5 * 2 * 2 + 2) * 5
    assert set(out["repeat"]) == {-1, 0, 1, 2, 3, 4}
    assert set(out[out["repeat"] >= 0]["gap_s"]) == {0.0, 5.0} and set(out[out["repeat"] == -1]["gap_s"]) == {0.0}
    assert set(out["variant"]) == {"phase", "cue"} and set(out["subject"]) == {"P3"}
    assert any("0.58" in line and "0.56" in line for line in logs)


def test_b_steps_dry_run_write_nothing(tmp_path):
    import pure_eeg.run as R
    logs = []
    ctx = R.PureContext(root=tmp_path, participants="1", dry_run=True, log=logs.append)
    R.run_steps(ctx, ["b_data", "b_timing"])
    assert not any(tmp_path.rglob("*"))
    assert any("protocol_B" in line for line in logs)
