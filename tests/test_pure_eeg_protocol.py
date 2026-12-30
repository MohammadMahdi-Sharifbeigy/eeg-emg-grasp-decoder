import numpy as np
import pandas as pd
import pytest

import pure_eeg.protocol as P
from main.dataloader import DEFAULT_RAW_DIR, series_conditions, series_lift_counts


def _has_alllifts(p: int) -> bool:
    return (DEFAULT_RAW_DIR / f"P{p}" / f"P{p}_AllLifts.mat").exists()


def _synthetic_lifts(n_series=4, per_series=31, spacing_s=15.0, first_led_s=4.0):
    """124 lifts over 4 series of equal length, as concat_lifts returns them; also the series bounds in tokens."""
    rows, bounds, offset = [], [], 0
    n_tok = int((first_led_s + per_series * spacing_s + 5.0) * P.FS_PROTOCOL)
    for s in range(n_series):
        for k in range(per_series):
            led = offset / P.FS_PROTOCOL + first_led_s + k * spacing_s
            rows.append(dict(series=s + 1, lift=k + 1, led_on_s=led, t0_s=led - 2.0))
        bounds.append((offset, offset + n_tok))
        offset += n_tok
    return pd.DataFrame(rows), bounds, offset


def test_envelope_step_response():
    fs, seconds = 4000, 10
    rng = np.random.default_rng(0)
    t = np.arange(seconds * fs) / fs
    emg = 0.01 * rng.standard_normal((len(t), 5))
    burst = (t >= 2.0) & (t < 6.0)
    emg[burst] += rng.standard_normal((burst.sum(), 5))
    env = P.their_envelope(emg, fs=fs)
    assert env.shape == (seconds * 10, 5)
    t10 = np.arange(len(env)) / 10.0
    for m in range(5):
        above = t10[env[:, m] >= env[:, m].max() / 2]
        assert abs(above[0] - 2.0) <= 0.3, above[0]
        assert abs(above[-1] - 6.0) <= 0.3, above[-1]


def test_protocol_series_are_s_and_b():
    found = [p for p in range(1, 13) if _has_alllifts(p)]
    if not found:
        pytest.skip("no AllLifts files")
    for p in found:
        cond = series_conditions(p)
        series = P.protocol_series(p)
        assert series == sorted(s for s, c in cond.items() if c in ("S", "B"))
        assert len(series) == 4
        counts = series_lift_counts(p)
        print(f"P{p}: series {series}, {sum(counts[s] for s in series)} lifts")


def test_parts_cover_and_count():
    lifts, bounds, n_tok = _synthetic_lifts()
    starts = P.cut_parts(lifts, n_parts=40)
    assert len(starts) == 40
    assert starts[0] == 0
    assert np.all(np.diff(starts) > 0)
    assert starts[-1] < n_tok
    led_tokens = set(np.round(lifts["led_on_s"].to_numpy() * P.FS_PROTOCOL).astype(int))
    series_starts = {a for a, _ in bounds}
    assert all(int(s) in led_tokens | series_starts for s in starts)
    # about three lifts per part (124 lifts / 40 parts)
    led = np.sort(np.array(list(led_tokens)))
    per_part = np.diff(np.searchsorted(led, np.r_[starts, n_tok]))
    assert per_part.sum() == len(lifts)
    assert per_part.min() >= 2 and per_part.max() <= 4


def test_pick_parts_distinct_and_reproducible():
    pairs = [P.pick_parts(40, r) for r in range(5)]
    assert pairs == [P.pick_parts(40, r) for r in range(5)]
    for test, val in pairs:
        assert test != val
        assert 0 <= test < 40 and 0 <= val < 40
    assert len(set(pairs)) == 5


@pytest.mark.parametrize("gap", [0, 50])
def test_segments_never_touch_heldout_or_cross_series(gap):
    lifts, bounds, n_tok = _synthetic_lifts()
    starts = P.cut_parts(lifts, n_parts=40)
    ends = np.r_[starts[1:], n_tok]
    cases = [P.pick_parts(40, r) for r in range(5)] + [(0, 1), (39, 0), (9, 10)]
    for test, val in cases:
        segs = P.train_segments(starts, n_tok, bounds, test, val, gap_tokens=gap)
        covered = np.zeros(n_tok, bool)
        for a, b in segs:
            assert a < b
            assert any(lo <= a and b <= hi for lo, hi in bounds), (a, b)
            covered[a:b] = True
        held = np.zeros(n_tok, bool)
        for k in (test, val):
            held[max(0, starts[k] - gap):ends[k] + gap] = True
        assert not np.any(covered & held)
        # everything else is training
        assert np.array_equal(covered, ~held)


def test_lift_without_led_is_dropped(monkeypatch):
    def fake_events(p, series, fs=500.0, data_dir=None, n_samples=None):
        evs = [dict(lift=1, t0=1.0, led_on=1000), dict(lift=2, t0=20.0, led_on=None),
               dict(lift=3, t0=40.0, led_on=20500)]
        return [dict(e, led_on=e["led_on"] if e["led_on"] is None or e["led_on"] < n_samples else None)
                for e in evs]

    monkeypatch.setattr(P, "protocol_series", lambda p, data_dir=None: [2, 5])
    monkeypatch.setattr(P, "lift_events", fake_events)
    lifts = P.concat_lifts(1, lengths={2: 600, 5: 400})
    assert list(lifts.columns) == ["series", "lift", "led_on_s", "t0_s"]
    # series 2 is 600 tokens = 60 s: lift 2 has no LED-on; series 5 is 40 s, so its lift 3 (41 s) is out of range
    assert lifts[["series", "lift"]].values.tolist() == [[2, 1], [2, 3], [5, 1]]
    np.testing.assert_allclose(lifts["led_on_s"], [2.0, 41.0, 62.0])
    np.testing.assert_allclose(lifts["t0_s"], [1.0, 40.0, 61.0])


def test_series_tokens_is_common_length():
    path = DEFAULT_RAW_DIR / "P4" / "HS_P4_S1.mat"
    if not path.exists():
        pytest.skip("raw data missing")
    from main.dataloader import load_hs
    hs = load_hs(path)
    expected = min(len(hs["eeg"]) // 50, len(hs["emg"]) // 400)
    assert P.series_tokens(4, 1) == expected


def test_metrics_match_definitions():
    x = np.array([1.0, 2.0, 3.0, 4.0])
    y = np.stack([x, x], axis=1)
    yhat = np.stack([np.array([1.0, 3.0, 2.0, 4.0]), 2.0 * x], axis=1)
    m = P.their_metrics(y, yhat)
    # muscle 0: CC = 4 / 5, R2 = 1 - 2 / 5, nRMSE = sqrt(2 / 4) / (4 - 1)
    # muscle 1: CC = 1, R2 = 1 - 30 / 5, nRMSE = sqrt(30 / 4) / 3
    np.testing.assert_allclose(m["cc"], [0.8, 1.0])
    np.testing.assert_allclose(m["r2"], [0.6, -5.0])
    np.testing.assert_allclose(m["nrmse"], [np.sqrt(0.5) / 3, np.sqrt(7.5) / 3])


def test_table2_complete():
    t = pd.read_csv(P.TABLE2_CSV)
    assert list(t.columns) == ["participant", "method", "muscle", "cc_mean", "cc_sd"]
    per = t[t.participant != "overall"]
    assert len(per) == 12 * 3 * 5
    assert set(per.participant.astype(int)) == set(range(1, 13))
    overall = t[t.participant == "overall"].set_index(["method", "muscle"])
    for method, total in [("CNN-LSTM", 0.58), ("mLR", 0.56), ("MLP", 0.52)]:
        assert overall.loc[(method, "all"), "cc_mean"] == total
        # the per-muscle overall row is the mean of the 12 participants (two decimals in the paper)
        for muscle in P.MUSCLES:
            mean12 = per[(per.method == method) & (per.muscle == muscle)].cc_mean.mean()
            assert abs(overall.loc[(method, muscle), "cc_mean"] - mean12) <= 0.011
