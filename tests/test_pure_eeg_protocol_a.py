import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

import pure_eeg.features as F
import pure_eeg.protocol as P
import pure_eeg.run as R
import v3.train
from eeg_controls.common import EVENTS
from pure_eeg.config import CONFIG_A, CONFIG_B, b_run_dir

FS = 500


def _noise(seconds, seed=0, sd=1.0):
    return sd * np.random.default_rng(seed).standard_normal((int(seconds * FS), 32))


def _sine(seconds, hz, amp=1.0):
    return amp * np.sin(2 * np.pi * hz * np.arange(int(seconds * FS)) / FS)


def test_config_a():
    from v3.model import build_student
    assert CONFIG_A["eeg"]["bands"] == [[1, 4], [4, 8], [8, 12], [15, 30], [30, 50]]
    assert CONFIG_A["outputs"]["checkpoint_dir"] == "outputs/checkpoints_pure_eeg/A"
    for key in ("model", "loss", "guide", "training", "tokens", "data"):
        assert CONFIG_A[key] == CONFIG_B[key]
    assert len(CONFIG_B["eeg"]["bands"]) == 4                              # B keeps our 4 bands
    out = build_student(CONFIG_A)(torch.zeros(1, 80, 32, 5))
    assert out["E"].shape == (1, 80, 5)


def test_car_removes_common_signal():
    x = _noise(40)
    common = _sine(40, 10.0, 50.0) + 20.0 * np.random.default_rng(1).standard_normal(len(x))
    mask = np.ones(len(x), dtype=bool)
    a = F.their_eeg_features(x, mask)
    b = F.their_eeg_features(x + common[:, None], mask)
    np.testing.assert_allclose(b, a, rtol=1e-4, atol=1e-6)


def test_feature_shape_and_rate():
    n = 61 * FS + 37
    x = 0.01 * np.random.default_rng(0).standard_normal((n, 32))
    t = np.arange(n) / FS
    x[:, 0] += np.where((t >= 20) & (t < 40), 1.0, 0.0) * np.sin(2 * np.pi * 10.0 * t)   # alpha burst 20 to 40 s
    f = F.their_eeg_features(x, np.ones(n, dtype=bool))
    assert f.shape == (n // 50, 32, 5) and f.dtype == np.float32 and np.isfinite(f).all()
    alpha = f[:, 0, 2]
    half = np.flatnonzero(alpha >= alpha.max() / 2)                        # 10 Hz tokens: token k is k / 10 s
    assert abs(half[0] - 200) <= 5 and abs(half[-1] - 400) <= 5


@pytest.mark.parametrize("hz, band", [(40.0, 4), (10.0, 2)])
def test_gamma_band_edges(hz, band):
    x = _noise(30, sd=0.01)
    x[:, 0] += _sine(30, hz)
    f = F.their_eeg_features(x, np.ones(len(x), dtype=bool))[50:-50, 0].mean(axis=0)   # 5 s from each edge
    assert np.argmax(f) == band
    others = np.delete(f, band)
    assert (others < 0.05 * f[band]).all(), f                              # gamma: 40 Hz; alpha: 10 Hz


def test_zscore_uses_training_mask_only():
    x = _noise(120)
    x[:, 3] *= 4.0
    mask = np.zeros(len(x), dtype=bool)
    mask[:80 * FS] = True                                                  # training: the first 80 s
    x2 = x.copy()
    x2[100 * FS:] *= 50.0                                                  # held-out samples only
    a, b = F.their_eeg_features(x, mask), F.their_eeg_features(x2, mask)
    np.testing.assert_allclose(b[:600], a[:600], rtol=1e-4, atol=1e-6)      # first 60 s: unchanged
    everything = np.ones(len(x), dtype=bool)
    c, d = F.their_eeg_features(x, everything), F.their_eeg_features(x2, everything)
    assert not np.allclose(d[:600], c[:600], rtol=1e-2)                    # statistics from all samples would differ


def test_filters_stay_within_series():
    x = _noise(60)
    mask = np.zeros(len(x), dtype=bool)
    mask[:30 * FS] = True
    x2 = x.copy()
    x2[30 * FS:] = _noise(30, seed=5, sd=100.0)                            # the second series changes
    bounds = [(0, 30 * FS), (30 * FS, 60 * FS)]
    a = F.their_eeg_features(x, mask, series_bounds=bounds)
    b = F.their_eeg_features(x2, mask, series_bounds=bounds)
    np.testing.assert_allclose(b[:300], a[:300], rtol=1e-5, atol=1e-7)      # the first series does not see it
    c, d = F.their_eeg_features(x, mask), F.their_eeg_features(x2, mask)   # one series: filters cross the junction
    assert not np.allclose(d[290:300], c[290:300], rtol=1e-2)


def _a_data(seed=0, n_repeats=5):
    """Protocol A data as features.protocol_data(p, "A") returns it: 4 series of 31 lifts, 4 s apart, at 10 Hz, one
    EEG array per repeat (here the same features scaled by repeat + 1) and an EMG target linear in the features."""
    rng = np.random.default_rng(seed)
    rows, ev_rows, bounds, offset = [], [], [], 0
    per, spacing, first = 31, 4.0, 4.0
    n_ser = int((first + per * spacing + 5.0) * P.FS_PROTOCOL)
    for s in range(4):
        for k in range(per):
            led = first + k * spacing
            rows.append(dict(series=s + 1, lift=k + 1, led_on_s=offset / P.FS_PROTOCOL + led,
                             t0_s=offset / P.FS_PROTOCOL + led - 2.0))
            ev_rows.append(dict(series=s + 1, lift=k + 1, **{e: (led + 0.4 * i) * 500.0 for i, e in enumerate(EVENTS)}))
        bounds.append((offset, offset + n_ser))
        offset += n_ser
    lifts = pd.DataFrame(rows)
    base = rng.standard_normal((offset, 32, 5)).astype(np.float32)
    w = rng.standard_normal((160, 5))
    emg = 2.0 + base.reshape(offset, -1).astype(np.float64) @ w
    eeg = np.stack([(r + 1) * base for r in range(n_repeats)])
    return dict(eeg=eeg, emg=emg, series=np.arange(1, 5), series_bounds=np.array(bounds), lifts=lifts,
                events=pd.DataFrame(ev_rows), part_starts=P.cut_parts(lifts)), w


def test_mlr_reproduces_planted_linear():
    from pure_eeg.timing import fit_ols, held_out_rows, mlr
    data, w = _a_data()
    rows = held_out_rows(data, 1, 0.0)
    x = data["eeg"][1].reshape(len(data["emg"]), -1)
    fit = fit_ols(x, data["emg"], rows["train"])
    np.testing.assert_allclose(fit["coef"], w / 2.0, rtol=1e-6, atol=1e-8)   # repeat 1: features x 2
    np.testing.assert_allclose(fit["intercept"], 2.0, rtol=1e-8)
    junk = np.random.default_rng(9)
    data["eeg"][1][rows["val"]] = junk.standard_normal((len(rows["val"]), 32, 5))   # the validation part is not used
    data["emg"][rows["val"]] = 1e3 * junk.standard_normal((len(rows["val"]), 5))
    m = mlr(data, 1)
    assert list(m.columns) == ["muscle", "cc", "r2", "nrmse"] and list(m.muscle) == P.MUSCLES
    np.testing.assert_allclose(m["cc"], 1.0, atol=1e-9)
    np.testing.assert_allclose(m["r2"], 1.0, atol=1e-9)
    np.testing.assert_allclose(m["nrmse"], 0.0, atol=1e-7)
    single = dict(data, eeg=data["eeg"][1])                                # one EEG array (as protocol B) works too
    pd.testing.assert_frame_equal(mlr(single, 1), m)


def test_strict_mlr_holds_out_whole_series():
    from pure_eeg.timing import strict_mlr
    data, _ = _a_data(n_repeats=1)
    sdata = dict(data, eeg=data["eeg"][0], emg=data["emg"].copy(), split={"train": [1, 2], "val": [3], "test": [4]})
    lo, hi = data["series_bounds"][2]
    sdata["emg"][lo:hi] = 0.0                                              # the validation series is not used
    m = strict_mlr(sdata)
    assert list(m.columns) == ["muscle", "cc", "r2", "nrmse"]
    np.testing.assert_allclose(m["cc"], 1.0, atol=1e-9)
    np.testing.assert_allclose(m["r2"], 1.0, atol=1e-9)


def _fake_series(lengths, seed=0):
    rng = np.random.default_rng(seed)

    def fake(p, s):
        n = lengths[s]
        return rng.random((n, 5)).astype(np.float32), rng.standard_normal((n * 50, 32)).astype(np.float32)
    return fake


def _fake_events(p, series, fs=500.0, data_dir=None, n_samples=None):
    return [dict(lift=k + 1, t0=10.0 * k, **{e: (k * 10 + 2 + i) * 500 for i, e in enumerate(EVENTS)})
            for k in range(int(n_samples / 500) // 10 - 1)]


def test_protocol_data_a_zscores_with_each_repeats_training_parts(tmp_path, monkeypatch):
    from pure_eeg.timing import held_out_rows, strict_rows
    lengths = {2: 600, 5: 400, 7: 500}
    calls = []

    def fake_features(raw, train_mask, fs=500.0, series_bounds=None):
        calls.append((np.asarray(train_mask).copy(), np.asarray(series_bounds).copy(), len(raw)))
        return np.full((len(raw) // 50, 32, 5), float(len(calls)), np.float32)

    for mod in (P, F):
        monkeypatch.setattr(mod, "protocol_series", lambda p, data_dir=None: [2, 5])
        monkeypatch.setattr(mod, "lift_events", _fake_events)
    monkeypatch.setattr(F, "_series_raw", _fake_series(lengths))
    monkeypatch.setattr(F, "their_eeg_features", fake_features)
    monkeypatch.setattr(F, "cut_parts", lambda lifts, n_parts=40: np.array([0, 300, 700]))
    d = F.protocol_data(1, "A", results=tmp_path)
    assert d["eeg"].shape == (5, 1000, 32, 5) and d["emg"].shape == (1000, 5)
    np.testing.assert_array_equal(d["series_bounds"], [[0, 600], [600, 1000]])
    assert len(calls) == 5
    for r, (mask, bounds, n_raw) in enumerate(calls):
        train = np.zeros(1000, dtype=bool)
        train[held_out_rows(d, r, 0.0)["train"]] = True
        np.testing.assert_array_equal(mask, np.repeat(train, 50))          # 500 Hz mask of the training tokens
        np.testing.assert_array_equal(bounds, [[0, 30000], [30000, 50000]])
        assert n_raw == 50000 and (F.repeat_view(d, r)["eeg"] == r + 1).all()
    assert (tmp_path / "protocol_A" / "cache" / "P1.npz").exists()
    monkeypatch.setattr(F, "their_eeg_features", lambda *a, **k: pytest.fail("cache not used"))
    np.testing.assert_array_equal(F.protocol_data(1, "A", results=tmp_path)["eeg"], d["eeg"])

    calls.clear()
    monkeypatch.setattr(F, "their_eeg_features", fake_features)
    monkeypatch.setattr(F, "stratified_split", lambda p, root=None: {"train": [2], "val": [7], "test": [5]})
    sd = F.strict_data(1, results=tmp_path, source="A")
    assert sd["eeg"].shape == (1500, 32, 5) and sd["emg"].shape == (1500, 5) and len(calls) == 1
    train = np.zeros(1500, dtype=bool)
    train[strict_rows(sd)["train"]] = True
    np.testing.assert_array_equal(calls[0][0], np.repeat(train, 50))      # training series only
    assert train[:600].all() and not train[600:].any()
    assert (tmp_path / "protocol_A" / "cache" / "P1_strict.npz").exists()


def test_a_ridge_steps_write_tables(tmp_path, monkeypatch):
    data, _ = _a_data()
    sdata = dict(data, eeg=data["eeg"][0], split={"train": [1, 2], "val": [3], "test": [4]})
    monkeypatch.setattr(F, "protocol_data", lambda p, source, results=None, rebuild=False: data)
    monkeypatch.setattr(F, "strict_data", lambda p, results=None, rebuild=False, source="B": sdata)
    logs = []
    ctx = R.PureContext(root=tmp_path, participants="3", log=logs.append)
    out = R.run_steps(ctx, ["a_mlr"])
    folder = tmp_path / "pure_eeg" / "results" / "protocol_A"
    mlr = pd.read_csv(folder / "mlr.csv")
    assert list(mlr.columns) == ["subject", "repeat", "muscle", "cc", "r2", "nrmse"]
    assert len(mlr) == 5 * 5 and set(mlr["repeat"]) == set(range(5)) and np.allclose(mlr.cc, 1.0)
    assert out["a_mlr"]["passed"] is False                                 # P3 alone never decides the gate
    assert any("reproduction gate" in line and "0.56" in line and "not decided (55 of 60" in line for line in logs)
    for step in ("a_timing", "a_strict_linear"):                          # the failed gate stops the later A steps
        with pytest.raises(RuntimeError, match="reproduction gate"):
            R.run_steps(ctx, [step])
    assert sorted(f.name for f in folder.iterdir()) == ["mlr.csv"]
    ctx.ignore_gate = True                                                 # --ignore-gate: investigation only
    R.run_steps(ctx, ["a_timing", "a_strict_linear"])
    assert any("WARNING: a_timing runs although the reproduction gate" in line for line in logs)
    timing = pd.read_csv(folder / "timing.csv")
    assert list(timing.columns) == ["subject", "repeat", "variant", "gap_s", "muscle", "cc", "r2", "nrmse"]
    assert len(timing) == 5 * 2 * 2 * 5 and set(timing["repeat"]) == set(range(5))
    strict = pd.read_csv(folder / "strict_linear.csv")
    assert list(strict.columns) == ["subject", "model", "muscle", "cc", "r2", "nrmse"]
    assert set(strict.model) == {"mLR", "timing phase", "timing cue"} and len(strict) == 3 * 5
    assert np.allclose(strict[strict.model == "mLR"].cc, 1.0)


def test_reproduction_gate():
    assert R.reproduction_gate(0.56) and R.reproduction_gate(0.51) and R.reproduction_gate(0.61)   # 0.05 included
    assert not R.reproduction_gate(0.50) and not R.reproduction_gate(0.62)


def _mlr(cc, subjects=range(1, 13)):
    return pd.DataFrame([dict(subject=f"P{p}", repeat=r, muscle=m, cc=cc, r2=0.1, nrmse=0.2)
                         for p in subjects for r in range(5) for m in P.MUSCLES])


def _write_mlr(ctx, cc, table=None):
    proto = ctx.results / "protocol_A"
    proto.mkdir(parents=True, exist_ok=True)
    (_mlr(cc) if table is None else table).to_csv(proto / "mlr.csv", index=False)
    return proto


def test_mlr_gate_needs_all_participants_and_repeats_and_no_nan():
    assert R.mlr_reproduction_gate(_mlr(0.55))[0] is True
    assert R.mlr_reproduction_gate(_mlr(0.45))[0] is False
    passed, cc, why = R.mlr_reproduction_gate(_mlr(0.55, subjects=[1]))  # a_mlr --participants 1
    assert passed is None and cc == pytest.approx(0.55) and why.startswith("55 of 60 (participant, repeat) runs missing")
    t = _mlr(0.55)
    assert R.mlr_reproduction_gate(t[t["repeat"] < 4])[0] is None          # repeat 4 missing
    t.loc[(t.subject == "P7") & (t.repeat == 2) & (t.muscle == P.MUSCLES[0]), "cc"] = np.nan
    passed, _, why = R.mlr_reproduction_gate(t)
    assert passed is None and why == f"1 rows have a NaN CC: P7 repeat 2 {P.MUSCLES[0]}"


@pytest.mark.parametrize("subjects, nan", [(range(1, 12), False), (range(1, 13), True)])   # P12 missing; one NaN
def test_a_steps_refuse_while_the_gate_is_not_decided(tmp_path, monkeypatch, subjects, nan):
    def boom(*a, **k):
        raise AssertionError("A data read before the gate was checked")
    monkeypatch.setattr(F, "protocol_data", boom)
    monkeypatch.setattr(v3.train, "fit_guided", boom)
    logs = []
    ctx = R.PureContext(root=tmp_path, participants="all", device=torch.device("cpu"), log=logs.append)
    t = _mlr(0.55, subjects)                                               # within 0.05 of 0.56 on what it covers
    if nan:
        t.loc[0, "cc"] = np.nan
    _write_mlr(ctx, None, t)
    for step in ("train_a", "a_eval"):
        with pytest.raises(RuntimeError, match="--ignore-gate"):
            R.run_steps(ctx, [step])
    assert any("reproduction gate" in line and "not decided" in line
               and ("P1 repeat 0" if nan else "P12 repeat 4") in line for line in logs)
    assert not (tmp_path / "outputs").exists()


@pytest.mark.parametrize("step", R.A_GATED)
@pytest.mark.parametrize("cc", [None, 0.45])                               # mlr.csv missing, or the gate fails
def test_a_steps_after_mlr_refuse_without_the_gate(tmp_path, monkeypatch, step, cc):
    def boom(*a, **k):
        raise AssertionError("A data read before the gate was checked")
    monkeypatch.setattr(F, "protocol_data", boom)
    monkeypatch.setattr(F, "strict_data", boom)
    monkeypatch.setattr(v3.train, "fit_guided", boom)
    logs = []
    ctx = _ctx(tmp_path)
    ctx.log = logs.append
    if cc is not None:
        _write_mlr(ctx, cc)
    with pytest.raises(RuntimeError, match="--ignore-gate"):
        R.run_steps(ctx, [step])
    assert any(("FAILED" if cc else "not decided") in line for line in logs)
    assert not (tmp_path / "outputs").exists()
    assert sorted(f.name for f in (ctx.results / "protocol_A").glob("*")) == ([] if cc is None else ["mlr.csv"])


def test_step_all_stops_before_protocol_a(tmp_path, monkeypatch):
    seen = []
    monkeypatch.setattr(R, "STEP_FUNCTIONS", {s: (lambda ctx, s=s: seen.append(s)) for s in R.STEP_NAMES})
    R.run_steps(R.PureContext(root=tmp_path, participants="1", log=lambda *_: None), "all")
    assert seen == R.ALL_STEPS and seen[-1] == "b_eval" and not any(s.startswith("a_") or s == "train_a" for s in seen)
    seen.clear()
    R.run_steps(R.PureContext(root=tmp_path, participants="1", log=lambda *_: None), ["a_data", "a_mlr"])
    assert seen == ["a_data", "a_mlr"]                                     # A runs when named


def test_cli_passes_ignore_gate(monkeypatch):
    seen = {}
    monkeypatch.setattr(R, "run_steps", lambda ctx, steps: seen.update(ignore=ctx.ignore_gate, steps=steps))
    R.main(["--step", "a_eval", "--dry-run"])
    assert seen == {"ignore": False, "steps": ["a_eval"]}
    R.main(["--step", "a_eval", "--dry-run", "--ignore-gate"])
    assert seen["ignore"] is True


def _ctx(tmp_path):
    ctx = R.PureContext(root=tmp_path, participants="2,3", device=torch.device("cpu"), log=lambda *_: None)
    ctx.repeats = [0, 1]
    return ctx


def test_train_a_uses_config_a_and_each_repeats_features(tmp_path, monkeypatch):
    data, _ = _a_data()
    calls, seen = [], []

    def fake_fit(student, teacher, heads, train_ds, val_ds, cfg, device, ckpt_dir, resume=True, log=print):
        calls.append({"teacher": teacher, "cfg": copy.deepcopy(cfg), "dir": Path(ckpt_dir), "train": train_ds})
        Path(ckpt_dir).mkdir(parents=True, exist_ok=True)
        hist = {"epochs_run": 1, "best_epoch": 1}
        (Path(ckpt_dir) / "history.json").write_text(json.dumps(hist), encoding="utf-8")
        return hist

    run_data = R.b_run_data
    monkeypatch.setattr(v3.train, "fit_guided", fake_fit)
    monkeypatch.setattr(F, "protocol_data", lambda p, source, results=None, rebuild=False: data)
    monkeypatch.setattr(R, "b_run_data", lambda d, r, gap_s=0.0: seen.append((r, d["eeg"])) or run_data(d, r, gap_s))
    ctx = _ctx(tmp_path)
    _write_mlr(ctx, 0.55)                                                  # gate passed
    assert R.step_train_a(ctx) == {"trained": 4, "skipped": 0}
    root = tmp_path / "outputs/checkpoints_pure_eeg/A"
    assert [(c["cfg"]["training"]["seed"], c["dir"]) for c in calls] == [
        (0, root / "r0/P2"), (1, root / "r1/P2"), (0, root / "r0/P3"), (1, root / "r1/P3")]
    for c in calls:
        assert c["teacher"] is None and c["cfg"]["eeg"]["bands"] == CONFIG_A["eeg"]["bands"]
        assert c["cfg"]["loss"]["w_lift"] == 0.0 and c["train"][0]["eeg"].shape == (80, 32, 5)
    assert [r for r, _ in seen] == [0, 1, 0, 1]
    for r, eeg in seen:
        np.testing.assert_array_equal(eeg, data["eeg"][r])                 # each repeat trains on its own features
    calls.clear()
    assert R.step_train_a(ctx) == {"trained": 0, "skipped": 4} and calls == []


def test_a_eval_writes_model_and_summary(tmp_path, monkeypatch):
    from v3.model import build_student
    data, _ = _a_data()
    monkeypatch.setattr(F, "protocol_data", lambda p, source, results=None, rebuild=False: data)
    logs = []
    ctx = _ctx(tmp_path)
    ctx.log = logs.append
    torch.manual_seed(0)
    state = build_student(ctx.cfg_a).state_dict()
    for r, p in ((0, 2), (1, 2), (0, 3), (1, 3)):
        folder = b_run_dir(r, p, ctx.checkpoints_a)
        folder.mkdir(parents=True)
        v3.train._save(folder / "best.pt", 1, state, {}, ctx.cfg_a, True)          # as fit_guided writes it
        (folder / "history.json").write_text("{}", encoding="utf-8")
    proto = _write_mlr(ctx, 0.55)
    pd.DataFrame([dict(subject=f"P{p}", repeat=r, variant=v, gap_s=0.0, muscle=m, cc=0.7, r2=0.1, nrmse=0.2)
                  for p in (2, 3) for r in range(5) for v in ("phase", "cue") for m in P.MUSCLES]
                 ).to_csv(proto / "timing.csv", index=False)
    out = R.step_a_eval(ctx)
    model = pd.read_csv(proto / "model.csv")
    assert list(model.columns) == ["subject", "repeat", "muscle", "cc", "r2", "nrmse"] and len(model) == 4 * 5
    summary = pd.read_csv(proto / "summary.csv").set_index("model")
    assert list(summary.index) == ["pure model", "timing phase", "timing cue", "mLR"]
    assert summary.loc["mLR", "cc"] == pytest.approx(0.55) and (summary["n_runs"] == 4).all()
    assert "positive" not in out and not any("B positive" in line for line in logs)
    gate = next(i for i, line in enumerate(logs) if "reproduction gate" in line and "passed" in line)
    first_cc = next(i for i, line in enumerate(logs) if "CC" in line and "reproduction gate" not in line)
    assert gate < first_cc                                                 # the gate is logged before any A result


def test_a_steps_dry_run_write_nothing(tmp_path):
    logs = []
    ctx = R.PureContext(root=tmp_path, participants="1", dry_run=True, log=logs.append)
    R.run_steps(ctx, ["a_data", "a_mlr", "a_timing", "train_a", "a_eval", "a_strict_linear"])
    assert not any(tmp_path.rglob("*"))
    assert any("protocol_A" in line for line in logs) and any("checkpoints_pure_eeg" in line for line in logs)
