import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

import v3.evaluate
import v3.nulls
import v3.teacher
import v3.train
from v2.losses import build_loss
from v3.config import CONFIG_V3
from v3.guide import build_heads, guided_loss
from v3.model import build_student

import pure_eeg.run as R
from pure_eeg.config import CONFIG_PURE, SEED_PLAN, check_kinematics_free, strict_run_dir
from pure_eeg.run import PureContext, compare_with_e0, step_strict_eval, step_train_strict

MUSCLES = ["AD", "BR", "ED", "FD", "FDI"]


def test_lift_weight_is_zero():
    assert CONFIG_PURE["loss"]["w_lift"] == 0.0
    assert CONFIG_PURE["guide"]["scale"] == 0.0 and CONFIG_PURE["guide"]["schedule"] == "off"
    assert CONFIG_PURE["outputs"] == {"checkpoint_dir": "outputs/checkpoints_pure_eeg/strict",
                                      "results_dir": "pure_eeg/results"}
    assert CONFIG_V3["loss"]["w_lift"] == 0.5 and CONFIG_V3["guide"]["scale"] == 0.1    # v3 is left unchanged
    for key in ("w_main", "w_ccc", "w_diff", "huber_delta"):
        assert CONFIG_PURE["loss"][key] == CONFIG_V3["loss"][key]
    assert CONFIG_PURE["model"] == CONFIG_V3["model"] and CONFIG_PURE["training"] == CONFIG_V3["training"]


def test_check_kinematics_free_rejects_lift_term_and_guide():
    check_kinematics_free(CONFIG_PURE)
    for block, key, value in (("loss", "w_lift", 0.5), ("guide", "scale", 0.1), ("guide", "schedule", "fade")):
        cfg = copy.deepcopy(CONFIG_PURE)
        cfg[block][key] = value
        with pytest.raises(ValueError, match=key):
            check_kinematics_free(cfg)


def test_seed_plan_has_18_runs():
    assert sum(len(v) for v in SEED_PLAN.values()) == 18
    assert SEED_PLAN == {0: list(range(1, 13)), 1: [2, 6, 9], 2: [2, 6, 9]}
    assert strict_run_dir(1, 6) == Path("outputs/checkpoints_pure_eeg/strict/s1/P6")


def _batch():
    g = torch.Generator().manual_seed(1)
    hold = torch.zeros(2, 80, dtype=torch.int64)
    hold[0, 10:30] = 1
    hold[1, 40:70] = 2
    return {"eeg": torch.randn(2, 80, 32, 4, generator=g), "target": torch.rand(2, 80, 5, generator=g),
            "kin": torch.randn(2, 80, 24, generator=g), "hist": torch.rand(2, 80, 8, generator=g), "hold_id": hold}


def _training_loss(student, heads, batch, cfg, epoch):
    """The loss of one training step as fit_guided computes it at guide scale 0 (no teacher output)."""
    student.train()
    torch.manual_seed(0)                                     # the same dropout masks in every call
    return guided_loss(student(batch["eeg"]), None, batch, heads, build_loss(cfg), cfg, epoch)[0].detach()


def test_loss_ignores_kinematics():
    torch.manual_seed(0)
    student, heads = build_student(CONFIG_PURE), build_heads(CONFIG_PURE)
    batch = _batch()
    blind = dict(batch, kin=torch.full_like(batch["kin"], float("nan")), hist=torch.full_like(batch["hist"], float("nan")),
                 hold_id=torch.zeros_like(batch["hold_id"]))
    for epoch in (0, 50):
        a = _training_loss(student, heads, batch, CONFIG_PURE, epoch)
        b = _training_loss(student, heads, blind, CONFIG_PURE, epoch)
        assert torch.isfinite(a) and torch.isfinite(b)
        assert abs(float(a) - float(b)) <= 1e-7
    # the check can fail: with the v3 loss (per-hold term on) the holds change the loss
    v3_loss = copy.deepcopy(CONFIG_PURE)
    v3_loss["loss"] = copy.deepcopy(CONFIG_V3["loss"])
    a = _training_loss(student, heads, batch, v3_loss, 0)
    b = _training_loss(student, heads, blind, v3_loss, 0)
    assert abs(float(a) - float(b)) > 1e-4


def _raise(*a, **k):
    raise AssertionError("the pure model must never load a teacher")


def test_no_teacher_is_loaded(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(v3.teacher, "load_teacher", _raise)
    monkeypatch.chdir(tmp_path)
    R.main(["--step", "train_strict", "--participants", "all", "--dry-run"])
    out = capsys.readouterr().out
    assert "train_strict" in out and "(trains)" in out
    assert out.count("would train") == 18 and "s2" in out and "P9" in out
    assert list(tmp_path.iterdir()) == []


class _Windows:
    """Stand-in for the token windows of one participant (the fake trainer never reads them)."""


def _fake_data(participants):
    return {f"P{p}": dict(p_id=p, muscle_prior=None, train_ds=_Windows(), val_ds=_Windows(), names=MUSCLES)
            for p in participants}


def test_train_strict_passes_no_teacher_and_skips_finished(tmp_path, monkeypatch):
    calls = []

    def fake_fit(student, teacher, heads, train_ds, val_ds, cfg, device, ckpt_dir, resume=True, log=print):
        calls.append({"teacher": teacher, "cfg": copy.deepcopy(cfg), "dir": Path(ckpt_dir)})
        Path(ckpt_dir).mkdir(parents=True, exist_ok=True)
        hist = {"epochs_run": 1, "best_epoch": 1}
        (Path(ckpt_dir) / "history.json").write_text(json.dumps(hist), encoding="utf-8")
        return hist

    monkeypatch.setattr(v3.teacher, "load_teacher", _raise)
    monkeypatch.setattr(v3.train, "fit_guided", fake_fit)
    ctx = PureContext(root=tmp_path, participants="2,3", device=torch.device("cpu"), log=lambda *_: None)
    ctx.data = _fake_data([2, 3])
    out = step_train_strict(ctx)
    assert out == {"trained": 4, "skipped": 0}                       # P2 seeds 0, 1, 2 and P3 seed 0
    assert all(c["teacher"] is None for c in calls)
    assert all(c["cfg"]["loss"]["w_lift"] == 0.0 and c["cfg"]["guide"]["scale"] == 0.0 for c in calls)
    assert [(c["cfg"]["training"]["seed"], c["dir"]) for c in calls] == [
        (0, tmp_path / "outputs/checkpoints_pure_eeg/strict/s0/P2"), (0, tmp_path / "outputs/checkpoints_pure_eeg/strict/s0/P3"),
        (1, tmp_path / "outputs/checkpoints_pure_eeg/strict/s1/P2"), (2, tmp_path / "outputs/checkpoints_pure_eeg/strict/s2/P2")]
    calls.clear()
    assert step_train_strict(ctx) == {"trained": 0, "skipped": 4} and calls == []


def test_train_strict_refuses_a_config_with_the_lift_term(tmp_path):
    ctx = PureContext(root=tmp_path, participants="1", log=lambda *_: None)
    ctx.cfg["loss"]["w_lift"] = 0.5
    with pytest.raises(ValueError, match="w_lift"):
        step_train_strict(ctx)


def _standard(r, subject, seed):
    return pd.DataFrame({"muscle": MUSCLES * 2, "r": [r] * 5 + [0.0] * 5, "vaf": [10.0] * 10,
                         "rate": [500] * 5 + [50] * 5, "subject": subject, "seed": seed})


def test_compare_with_e0(tmp_path):
    pure = pd.concat([_standard(0.5, "P1", 0), _standard(0.7, "P2", 1)], ignore_index=True)
    pure_swap = pd.DataFrame({"muscle": MUSCLES * 2, "delta": [0.1] * 5 + [0.2] * 5,
                              "subject": ["P1"] * 5 + ["P2"] * 5, "seed": [0] * 5 + [1] * 5})
    e0 = pd.concat([_standard(0.6, "P1", 0).assign(condition="E0", scale=0.0),
                    _standard(0.9, "P1", 0).assign(condition="Eguided", scale=0.1)], ignore_index=True)
    e0_swap = pd.DataFrame({"muscle": MUSCLES, "delta": 0.3, "subject": "P1", "seed": 0, "condition": "E0", "scale": 0.0})
    timing = pd.DataFrame({"muscle": MUSCLES * 4, "r": [0.8] * 5 + [0.55] * 5 + [0.9] * 5 + [0.6] * 5,
                           "subject": ["P1"] * 10 + ["P2"] * 10, "variant": (["phase"] * 5 + ["cue"] * 5) * 2})
    paths = {}
    for name, df in (("e0", e0), ("e0_swap", e0_swap), ("timing", timing)):
        paths[name] = tmp_path / f"{name}.csv"
        df.to_csv(paths[name], index=False)
    out = compare_with_e0(pure, pure_swap, paths["e0"], paths["e0_swap"], paths["timing"])
    assert list(out.subject) == ["P1", "P2"] and list(out.seed) == [0, 1]
    p1, p2 = out.iloc[0], out.iloc[1]
    assert p1.pure_r == pytest.approx(0.5) and p1.e0_r == pytest.approx(0.6)        # rate 500, E0 only
    assert p1.pure_minus_e0 == pytest.approx(-0.1)
    assert p1.phase_r == pytest.approx(0.8) and p1.cue_r == pytest.approx(0.55)
    assert p1.pure_swap_delta == pytest.approx(0.1) and p1.e0_swap_delta == pytest.approx(0.3)
    assert np.isnan(p2.e0_r) and p2.phase_r == pytest.approx(0.9) and p2.pure_swap_delta == pytest.approx(0.2)


def test_strict_eval_writes_g1_strict_tables(tmp_path, monkeypatch):
    def fake_eval(model, test, norm, cfg, device, names):
        return {"standard": _standard(0.5, "x", 0).drop(columns=["subject", "seed"]),
                "nulls": pd.DataFrame({"muscle": names, "E_r": 0.5})}

    def fake_swap(model, test, lifts, norm, cfg, device, names):
        return pd.DataFrame({"muscle": names, "delta": 0.1})

    monkeypatch.setattr(v3.evaluate, "evaluate_student", fake_eval)
    monkeypatch.setattr(v3.nulls, "evaluate_phase_matched_swap", fake_swap)
    ctx = PureContext(root=tmp_path, participants="1", device=torch.device("cpu"), log=lambda *_: None)
    ctx.data = {"P1": dict(_fake_data([1])["P1"], tokens={"test": []}, lifts={"test": []}, norm={})}
    ctx.runs[(0, 1)] = dict(student=None, cfg=ctx.cfg, history={})
    out = step_strict_eval(ctx)
    folder = tmp_path / "pure_eeg" / "results" / "g1_strict"
    std = pd.read_csv(folder / "standard.csv")
    assert set(std.subject) == {"P1"} and set(std.seed) == {0} and set(std.condition) == {"pure"}
    assert all((folder / f).exists() for f in ("nulls.csv", "phase_swap.csv", "comparison.csv"))
    assert len(out["comparison"]) == 1 and np.isnan(out["comparison"].e0_r.iloc[0])   # no v3 tables under tmp_path


def test_strict_eval_without_runs_writes_nothing(tmp_path):
    ctx = PureContext(root=tmp_path, participants="1", log=lambda *_: None)
    ctx.data = _fake_data([1])
    assert step_strict_eval(ctx) == {}
    assert not (tmp_path / "pure_eeg").exists()


def _missing_run_ctx(tmp_path, monkeypatch, allow_missing):
    """P2 has three planned runs (seeds 0, 1, 2); only seed 0 is in ctx.runs, seed 1 has a checkpoint folder without
    history.json (unfinished) and seed 2 has no folder at all."""
    monkeypatch.setattr(v3.evaluate, "evaluate_student", lambda model, test, norm, cfg, device, names: {
        "standard": _standard(0.5, "x", 0).drop(columns=["subject", "seed"]),
        "nulls": pd.DataFrame({"muscle": names, "E_r": 0.5})})
    monkeypatch.setattr(v3.nulls, "evaluate_phase_matched_swap",
                        lambda model, test, lifts, norm, cfg, device, names: pd.DataFrame({"muscle": names, "delta": 0.1}))
    logs = []
    ctx = PureContext(root=tmp_path, participants="2", device=torch.device("cpu"), log=logs.append,
                      allow_missing=allow_missing)
    ctx.data = {"P2": dict(_fake_data([2])["P2"], tokens={"test": []}, lifts={"test": []}, norm={})}
    ctx.runs[(0, 2)] = dict(student=None, cfg=ctx.cfg, history={})
    strict_run_dir(1, 2, ctx.checkpoints).mkdir(parents=True)
    return ctx, logs


def test_strict_eval_refuses_missing_planned_runs(tmp_path, monkeypatch):
    ctx, logs = _missing_run_ctx(tmp_path, monkeypatch, allow_missing=False)
    with pytest.raises(RuntimeError, match=r"2 of 3 planned strict runs.*\(1, 2\).*\(2, 2\).*--allow-missing"):
        step_strict_eval(ctx)
    assert any("P2 seed 1: planned but no finished checkpoint" in line for line in logs)
    assert any("P2 seed 2: planned but no finished checkpoint" in line for line in logs)
    assert not (tmp_path / "pure_eeg").exists()                          # nothing written over the subset


def test_strict_eval_with_allow_missing_lists_the_missing_runs(tmp_path, monkeypatch):
    ctx, logs = _missing_run_ctx(tmp_path, monkeypatch, allow_missing=True)
    out = step_strict_eval(ctx)
    folder = tmp_path / "pure_eeg" / "results" / "g1_strict"
    listed = pd.read_csv(folder / "missing_runs.csv")
    assert list(zip(listed.subject, listed.seed)) == [("P2", 1), ("P2", 2)]
    assert out["missing"].equals(listed) and len(out["comparison"]) == 1
    assert any("2 of 3 planned runs missing" in line for line in logs)
    # once complete, a stale list from the earlier evaluation is removed
    ctx.runs.update({(1, 2): ctx.runs[(0, 2)], (2, 2): ctx.runs[(0, 2)]})
    out = step_strict_eval(ctx)
    assert "missing" not in out and not (folder / "missing_runs.csv").exists() and len(out["comparison"]) == 3


def test_cli_passes_allow_missing(tmp_path, monkeypatch):
    seen = {}
    monkeypatch.setattr(R, "run_steps", lambda ctx, steps: seen.update(allow=ctx.allow_missing, steps=steps))
    monkeypatch.chdir(tmp_path)
    R.main(["--step", "strict_eval", "--allow-missing", "--dry-run"])
    assert seen == {"allow": True, "steps": ["strict_eval"]}
    R.main(["--step", "strict_eval", "--dry-run"])
    assert seen["allow"] is False


def test_cli_passes_rebuild_data(tmp_path, monkeypatch):
    """M3: --rebuild-data reaches PureContext, so the protocol caches can be rebuilt from the command line."""
    seen = {}
    monkeypatch.setattr(R, "run_steps", lambda ctx, steps: seen.update(rebuild=ctx.rebuild_data))
    monkeypatch.chdir(tmp_path)
    R.main(["--step", "b_data", "--rebuild-data", "--dry-run"])
    assert seen["rebuild"] is True
    R.main(["--step", "b_data", "--dry-run"])
    assert seen["rebuild"] is False


def _checkpoint(folder, cfg, epoch=1):
    """best.pt as fit_guided writes it (v3.train._save: state, history, stored config) and history.json."""
    folder.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)
    v3.train._save(folder / "best.pt", epoch, build_student(CONFIG_PURE).state_dict(), {}, cfg, True)
    (folder / "history.json").write_text("{}", encoding="utf-8")


def test_loaded_strict_checkpoint_must_be_kinematics_free(tmp_path):
    """M2: a strict checkpoint whose stored config has the per-hold term is refused when loaded, naming the file."""
    ctx = PureContext(root=tmp_path, participants="1", device=torch.device("cpu"), log=lambda *_: None)
    ctx.data = _fake_data([1])
    lift = copy.deepcopy(CONFIG_PURE)
    lift["loss"]["w_lift"] = 0.5
    _checkpoint(strict_run_dir(0, 1, ctx.checkpoints), lift)
    with pytest.raises(ValueError, match=r"s0[\\/]+P1[\\/]+best\.pt.*w_lift"):
        R._load_strict_runs(ctx)
    assert ctx.runs == {}
    _checkpoint(strict_run_dir(0, 1, ctx.checkpoints), CONFIG_PURE)
    assert R._load_strict_runs(ctx) == [] and (0, 1) in ctx.runs
