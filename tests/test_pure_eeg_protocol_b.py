import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

import pure_eeg.features as F
import v3.train
from pure_eeg.config import CONFIG_B, CONFIG_PURE, b_run_dir
from pure_eeg.protocol import FS_PROTOCOL, MUSCLES, cut_parts, pick_parts, their_metrics, train_segments
from pure_eeg.run import (PureContext, b_norm, b_runs, b_positive, b_predict, b_summary, b_token_dicts, b_windows,
                          step_b_eval, step_train_b)
from v2.config import CONFIG_V2
from v2.data import from_model_domain
from v3.config import CONFIG_V3
from v3.infer import normalise_eeg


def _data(seed=0):
    """Protocol B data as features.protocol_data returns it: 4 series of 31 lifts, 15 s apart, at 10 Hz."""
    rng = np.random.default_rng(seed)
    rows, bounds, offset = [], [], 0
    per, spacing, first = 31, 15.0, 4.0
    n_ser = int((first + per * spacing + 5.0) * FS_PROTOCOL)
    for s in range(4):
        for k in range(per):
            led = offset / FS_PROTOCOL + first + k * spacing
            rows.append(dict(series=s + 1, lift=k + 1, led_on_s=led, t0_s=led - 2.0))
        bounds.append((offset, offset + n_ser))
        offset += n_ser
    lifts = pd.DataFrame(rows)
    return dict(eeg=rng.standard_normal((offset, 32, 4)).astype(np.float32),
                emg=rng.random((offset, 5)).astype(np.float32), series=np.arange(1, 5),
                series_bounds=np.array(bounds), lifts=lifts, part_starts=cut_parts(lifts))


def test_config_b():
    assert CONFIG_B["tokens"] == {"window": 80, "stride": 20, "hop": 40}
    assert CONFIG_B["data"]["token_rate"] == 10
    assert CONFIG_B["outputs"]["checkpoint_dir"] == "outputs/checkpoints_pure_eeg/B"
    assert b_run_dir(3, 7) == Path("outputs/checkpoints_pure_eeg/B/r3/P7")
    for key in ("model", "loss", "guide", "eeg", "training"):
        assert CONFIG_B[key] == CONFIG_PURE[key]
    for cfg in (CONFIG_PURE, CONFIG_V3, CONFIG_V2):                       # the 50 Hz defaults stay
        assert cfg["tokens"] == {"window": 400, "stride": 100, "hop": 200} and "token_rate" not in cfg["data"]


def test_token_dicts_have_no_kinematics():
    data = _data()
    tok = b_token_dicts(data, 0)
    dicts = tok["train"] + [tok["val"], tok["test"]]
    for d in dicts:
        assert set(d) == {"eeg", "emg", "hold_id", "n_samples"}           # no kin, no hist
        assert not np.any(d["hold_id"])
        assert d["n_samples"] == len(d["eeg"]) == len(d["emg"]) == len(d["hold_id"])
    assert sum(d["n_samples"] for d in dicts) == len(data["emg"])          # train, val and test cover everything once
    starts, n = data["part_starts"], len(data["emg"])
    ends = np.r_[starts[1:], n]
    test, val = pick_parts(len(starts), 0)
    np.testing.assert_array_equal(tok["test"]["eeg"], data["eeg"][starts[test]:ends[test]])
    np.testing.assert_array_equal(tok["val"]["emg"], data["emg"][starts[val]:ends[val]])
    assert len(tok["train"]) == len(train_segments(starts, n, data["series_bounds"], test, val))
    # TokenWindows stacks kin and hist: here they have no columns at all, so nothing kinematic reaches a batch
    ds = b_windows(tok["train"], b_norm(tok["train"]), CONFIG_B, train=True, seed=0)
    item = ds[0]
    assert item["kin"].shape == (80, 0) and item["hist"].shape == (80, 0)
    assert item["eeg"].shape == (80, 32, 4) and item["target"].shape == (80, 5) and not item["hold_id"].any()


def test_norm_from_training_segments_only():
    data = _data()
    starts, n = data["part_starts"], len(data["emg"])
    ends = np.r_[starts[1:], n]
    test, val = pick_parts(len(starts), 0)
    for k in (test, val):                                                  # held-out parts far from the rest
        data["eeg"][starts[k]:ends[k]] += 10.0
        data["emg"][starts[k]:ends[k]] += 10.0
    norm = b_norm(b_token_dicts(data, 0)["train"])
    rows = np.concatenate([np.arange(a, b) for a, b in train_segments(starts, n, data["series_bounds"], test, val)])
    eeg, emg = data["eeg"][rows].astype(np.float64), data["emg"][rows].astype(np.float64)
    np.testing.assert_allclose(norm["eeg_mean"], eeg.mean(0), rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(norm["eeg_std"], eeg.std(0), rtol=1e-5)
    np.testing.assert_allclose(norm["emg_scale"], np.percentile(emg, 95, axis=0), rtol=1e-5)
    assert np.all(norm["eeg_mean"] < data["eeg"].mean(0))                 # the whole recording would differ
    assert set(norm) == {"eeg_mean", "eeg_std", "emg_scale"}


class _Echo(torch.nn.Module):
    """Stand-in student: E at each token = mean of that token's input, for all 5 muscles. Records window lengths."""

    def __init__(self):
        super().__init__()
        self.lengths = []

    def forward(self, eeg):
        self.lengths.append(eeg.shape[1])
        return {"E": eeg.mean(dim=(2, 3))[..., None].expand(-1, -1, 5)}


def test_window_fits_short_test_part():
    rng = np.random.default_rng(1)
    tok = {"eeg": rng.standard_normal((300, 32, 4)).astype(np.float32), "emg": rng.random((300, 5), np.float32),
           "hold_id": np.zeros(300, np.int64), "n_samples": 300}
    norm = {"eeg_mean": np.zeros((32, 4), np.float32), "eeg_std": np.ones((32, 4), np.float32),
            "emg_scale": np.full(5, 2.0, np.float32)}
    model = _Echo()
    pred = b_predict(model, tok, norm, CONFIG_B, torch.device("cpu"))
    z = normalise_eeg(tok, norm, CONFIG_B["eeg"]["clip"]).mean(axis=(1, 2))
    expected = from_model_domain(np.repeat(z[:, None], 5, axis=1), norm["emg_scale"])
    assert pred.shape == (300, 5)
    np.testing.assert_allclose(pred, expected, rtol=1e-5, atol=1e-6)      # every token filled with its own window's E
    assert max(model.lengths) == 80 and len(model.lengths) == 7           # windows at 0, 40, ..., 200 and 220


def _criteria(meaningful: bool) -> pd.DataFrame:
    passed = [True, True, meaningful, True, False]
    return pd.DataFrame({"criterion": ["C1", "C2", "C3", "C4", "C5"], "passed": passed})


def _summary(cc, n_subjects=12, n_runs=60, n_nan=0):
    return pd.DataFrame({"model": ["pure model", "timing phase"], "cc": [cc, 0.9], "n_subjects": [n_subjects, 12],
                         "n_runs": [n_runs, 60], "n_nan": [n_nan, 0]})


def test_b_positive_rule():
    assert b_positive(_summary(0.59), _criteria(True)) is True
    assert b_positive(_summary(0.59), _criteria(False)) is False
    assert b_positive(_summary(0.57), _criteria(True)) is False
    assert b_positive(_summary(0.58), _criteria(True)) is True             # "at least" their CNN-LSTM 0.58


def test_b_positive_not_decided_on_incomplete_coverage():
    from pure_eeg.run import b_not_decided
    assert b_not_decided(_summary(0.7)) == ""
    for kw in (dict(n_subjects=1, n_runs=5), dict(n_subjects=12, n_runs=30), dict(n_subjects=11, n_runs=55)):
        assert b_positive(_summary(0.7, **kw), _criteria(True)) is None    # a subset never decides (spec 5.3)
        assert b_positive(_summary(0.5, **kw), _criteria(True)) is None
        assert "the rule needs 12 and 60" in b_not_decided(_summary(0.7, **kw))


@pytest.mark.filterwarnings("ignore:invalid value encountered:RuntimeWarning")   # their eq. 6 on a constant
def test_constant_prediction_is_counted_and_blocks_the_verdict():
    rng = np.random.default_rng(0)
    rows = []
    for p in range(1, 13):
        for r in range(5):
            y = rng.random((200, 5))
            yhat = y + 0.1 * rng.standard_normal((200, 5))
            if (p, r) == (3, 1):
                yhat[:, 2] = 0.5                                           # a constant prediction on one muscle
            rows.append(pd.DataFrame({"subject": f"P{p}", "repeat": r, "muscle": MUSCLES, **their_metrics(y, yhat)}))
    model = pd.concat(rows, ignore_index=True)
    assert model.cc.isna().sum() == 1
    s = b_summary(model).set_index("model")
    assert s.loc["pure model", "n_nan"] == 1 and s.loc["pure model", "n_runs"] == 60
    assert s.loc["pure model", "cc"] > 0.58                                # the mean alone would decide positive
    assert b_positive(s.reset_index(), _criteria(True)) is None
    from pure_eeg.run import b_not_decided, nan_rows
    assert "1 pure model rows have a NaN CC" in b_not_decided(s.reset_index())
    assert nan_rows(model) == [f"P3 repeat 1 {MUSCLES[2]}"]


def _ctx(tmp_path):
    ctx = PureContext(root=tmp_path, participants="2,3", device=torch.device("cpu"), log=lambda *_: None)
    ctx.repeats = [0, 1]
    return ctx


def test_train_b_passes_no_teacher_and_skips_finished(tmp_path, monkeypatch):
    data, calls = _data(), []

    def fake_fit(student, teacher, heads, train_ds, val_ds, cfg, device, ckpt_dir, resume=True, log=print):
        calls.append({"teacher": teacher, "cfg": copy.deepcopy(cfg), "dir": Path(ckpt_dir),
                      "train": train_ds, "val": val_ds})
        Path(ckpt_dir).mkdir(parents=True, exist_ok=True)
        hist = {"epochs_run": 1, "best_epoch": 1}
        (Path(ckpt_dir) / "history.json").write_text(json.dumps(hist), encoding="utf-8")
        return hist

    monkeypatch.setattr(v3.train, "fit_guided", fake_fit)
    monkeypatch.setattr(F, "protocol_data", lambda p, source, results=None, rebuild=False: data)
    ctx = _ctx(tmp_path)
    assert step_train_b(ctx) == {"trained": 4, "skipped": 0}
    root = tmp_path / "outputs/checkpoints_pure_eeg/B"
    assert [(c["cfg"]["training"]["seed"], c["dir"]) for c in calls] == [
        (0, root / "r0/P2"), (1, root / "r1/P2"), (0, root / "r0/P3"), (1, root / "r1/P3")]
    for c in calls:
        assert c["teacher"] is None
        assert c["cfg"]["tokens"] == CONFIG_B["tokens"] and c["cfg"]["loss"]["w_lift"] == 0.0
        assert c["train"].window == 80 and c["train"].stride == 20 and c["train"].random_offset
        assert c["train"][0]["kin"].shape[-1] == 0 and len(c["val"]) > 0
    calls.clear()
    assert step_train_b(ctx) == {"trained": 0, "skipped": 4} and calls == []


def test_train_b_refuses_a_config_with_the_lift_term(tmp_path):
    ctx = PureContext(root=tmp_path, participants="1", log=lambda *_: None)
    ctx.cfg_b["loss"]["w_lift"] = 0.5
    with pytest.raises(ValueError, match="w_lift"):
        step_train_b(ctx)


def test_b_eval_writes_model_and_summary(tmp_path, monkeypatch):
    from v3.model import build_student
    data = _data()
    monkeypatch.setattr(F, "protocol_data", lambda p, source, results=None, rebuild=False: data)
    ctx = _ctx(tmp_path)
    torch.manual_seed(0)
    state = build_student(ctx.cfg_b).state_dict()
    for r, p in ((0, 2), (1, 2), (0, 3), (1, 3)):
        folder = b_run_dir(r, p, ctx.checkpoints_b)
        folder.mkdir(parents=True)
        v3.train._save(folder / "best.pt", 1, state, {}, ctx.cfg_b, True)          # as fit_guided writes it
        (folder / "history.json").write_text("{}", encoding="utf-8")
    timing = pd.DataFrame([dict(subject=f"P{p}", repeat=r, variant=v, gap_s=g, muscle=m, cc=cc, r2=0.1, nrmse=0.2)
                           for p in (2, 3, 4) for r in (-1, 0, 1, 2) for v, cc in (("phase", 0.8), ("cue", 0.6))
                           for g in (0.0, 5.0) for m in MUSCLES])
    timing.loc[timing["gap_s"] > 0, "cc"] = 0.1                           # the guard-gap rows are not the main rows
    timing.loc[timing["repeat"] < 0, "cc"] = 0.2                          # nor the strict rows
    (ctx.results / "protocol_B").mkdir(parents=True)
    timing.to_csv(ctx.results / "protocol_B" / "timing.csv", index=False)
    ctx.folder("g1_strict").mkdir(parents=True)
    _criteria(True).to_csv(ctx.folder("g1_strict") / "criteria.csv", index=False)
    logs = []
    ctx.log = logs.append
    out = step_b_eval(ctx)
    model = pd.read_csv(ctx.results / "protocol_B" / "model.csv")
    assert list(model.columns) == ["subject", "repeat", "muscle", "cc", "r2", "nrmse"]
    assert len(model) == 4 * 5 and set(model.subject) == {"P2", "P3"} and list(model.muscle[:5]) == MUSCLES
    summary = pd.read_csv(ctx.results / "protocol_B" / "summary.csv").set_index("model")
    assert list(summary.index) == ["pure model", "timing phase", "timing cue"]
    np.testing.assert_allclose(summary.loc["pure model", "cc"], model.cc.mean())
    assert summary.loc["timing phase", "cc"] == pytest.approx(0.8)
    assert summary.loc["timing cue", "cc"] == pytest.approx(0.6)
    assert (summary["n_runs"] == 4).all()                                  # timing restricted to the model's runs
    assert (summary["cnn_lstm_cc"] == 0.58).all() and (summary["mlr_cc"] == 0.56).all()
    assert (summary["n_nan"] == 0).all()
    assert "summary" in out and "model" in out
    assert out["positive"] is None                                         # 2 participants x 2 repeats never decide
    assert any("B positive" in line and "not decided (the pure model covers 2 participants and 4 runs" in line
               for line in logs)


def test_b_summary_without_timing():
    model = pd.DataFrame(dict(subject="P1", repeat=[0] * 5 + [1] * 5, muscle=MUSCLES * 2, cc=[0.5] * 5 + [0.7] * 5,
                              r2=0.2, nrmse=0.1))
    s = b_summary(model)
    assert list(s["model"]) == ["pure model"]
    assert s.loc[0, "cc"] == pytest.approx(0.6) and s.loc[0, "cc_minus_cnn_lstm"] == pytest.approx(0.02)


def test_b_eval_refuses_a_checkpoint_trained_with_the_guide(tmp_path, monkeypatch):
    """M2: the stored config of every B checkpoint is checked when it is loaded."""
    from v3.model import build_student
    data = _data()
    monkeypatch.setattr(F, "protocol_data", lambda p, source, results=None, rebuild=False: data)
    ctx = _ctx(tmp_path)
    ctx.allow_missing = True
    guided = copy.deepcopy(ctx.cfg_b)
    guided["guide"].update({"scale": 0.1, "schedule": "fade"})
    folder = b_run_dir(0, 2, ctx.checkpoints_b)
    folder.mkdir(parents=True)
    v3.train._save(folder / "best.pt", 1, build_student(ctx.cfg_b).state_dict(), {}, guided, True)
    (folder / "history.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match=r"r0[\\/]+P2[\\/]+best\.pt.*guide\.scale"):
        step_b_eval(ctx)
    assert not (ctx.results / "protocol_B" / "model.csv").exists()


def test_our_bandpower_names_a_series_in_no_split(monkeypatch):
    """M12: a series that is in no split raises ValueError naming it, not a bare StopIteration."""
    monkeypatch.setattr(F, "stratified_split", lambda p, d: {"train": [1, 2], "val": [3], "test": [4]})
    with pytest.raises(ValueError, match=r"P1 series 9"):
        F.our_bandpower_10hz(1, 9)


def test_gap_drops_training_tokens_near_held_out_parts():
    """gap_s > 0: no training token within gap_s seconds (10 tokens per second) of the test or validation part."""
    data = _data()
    starts, n = data["part_starts"], len(data["emg"])
    ends = np.r_[starts[1:], n]
    test, val = pick_parts(len(starts), 0)
    plain, gapped = b_token_dicts(data, 0), b_token_dicts(data, 0, gap_s=5.0)
    assert sum(d["n_samples"] for d in gapped["train"]) < sum(d["n_samples"] for d in plain["train"])
    # the held-out parts themselves are unchanged
    np.testing.assert_array_equal(gapped["test"]["eeg"], plain["test"]["eeg"])
    segs = train_segments(starts, n, data["series_bounds"], test, val, gap_tokens=50)
    for a, b in segs:
        for k in (test, val):
            assert b <= starts[k] - 50 or a >= ends[k] + 50          # no overlap with the held-out part plus 5 s
    assert len(gapped["train"]) == len(segs)


def test_gap_changes_checkpoint_folder_and_result_folder(tmp_path):
    ctx = PureContext(participants=[1], root=str(tmp_path), gap_s=5.0)
    assert b_runs(ctx, "B")[0][2] == ctx.checkpoints_b / "gap5s" / "r0" / "P1"
    assert b_runs(PureContext(participants=[1], root=str(tmp_path)), "B")[0][2] == ctx.checkpoints_b / "r0" / "P1"
