import copy
import json
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn

import pure_eeg.maps as M
from pure_eeg.adapter import InterpAdapter
from pure_eeg.config import CONFIG_PURE, strict_run_dir
from pure_eeg.run import PureContext, main, step_strict_maps
from v2.electrodes import EEG_NAMES
from v2.interp.explain import trace
from v3.model import build_student

N_TOK, WINDOW = 1000, 400


def _student(seed=0):
    torch.manual_seed(seed)
    return build_student(CONFIG_PURE).eval()


def test_adapter_matches_student():
    student = _student()
    eeg = torch.randn(2, 48, 32, 4, generator=torch.Generator().manual_seed(1))
    adapter = InterpAdapter(student)
    nan = torch.full((2, 48, 3), float("nan"))                         # kin and hist are ignored
    with torch.no_grad():
        out = adapter(nan, nan, eeg)
        ref = student(eeg)
    assert torch.equal(out["E"], ref["E"]) and torch.equal(out["fin"], ref["fin"])
    _, tape = trace(adapter, nan, nan, eeg)
    layers = adapter.attention_layers()["eeg"]
    named = layers["electrode"] + [layers["pool"]] + layers["temporal"] + layers["muscle"]
    assert sorted(named) == sorted(tape.attn)                         # every recorded module is named, nothing else


def _fake_inputs():
    """One test series of 1000 tokens; lift-off events at tokens 100 (window does not fit), 300, 500, 700 and the
    rest windows after lifts 2, 3, 4."""
    rng = np.random.default_rng(0)
    tok = {"series": 5, "n_samples": N_TOK * 10, "eeg": rng.normal(size=(N_TOK, 32, 4)).astype(np.float32)}
    norm = {"eeg_mean": np.zeros((32, 4), np.float32), "eeg_std": np.ones((32, 4), np.float32)}
    lifts = [{"lift": i + 1, "CurW": 1, "CurS": 1, "token": t} for i, t in enumerate((100, 300, 500, 700))]
    rests = [{"lift": i, "CurW": 1, "CurS": 1, "token": t} for i, t in ((2, 400), (3, 600), (4, 790))]
    return tok, norm, lifts, rests


def _small_cfg():
    cfg = copy.deepcopy(CONFIG_PURE)
    cfg["interp"].update({"deletion_fractions": [0.05, 0.2], "n_random": 2, "n_perm": 50})
    return cfg


@pytest.fixture(scope="module")
def maps():
    tok, norm, lifts, rests = _fake_inputs()
    seen = []
    mp = pytest.MonkeyPatch()
    mp.setattr(M, "event_tokens", lambda p, series, n_samples, event: seen.append((p, series, event)) or lifts)
    mp.setattr(M, "rest_tokens", lambda p, series, n_samples: rests)
    try:
        out = M.checkpoint_maps(_student(), [tok], norm, 3, _small_cfg(), torch.device("cpu"), "lift_off")
    finally:
        mp.undo()
    assert seen == [(3, 5, "lift_off")]
    return out


def test_rollout_rows_sum_to_one(maps):
    assert maps["n_events"] == 3                                      # the event at token 100 has no full window
    assert abs(maps["rollout_elec"].sum() - 1.0) < 1e-5
    assert abs(maps["rollout_time"].sum() - 1.0) < 1e-5
    assert np.allclose(maps["rollout_time_elec"].sum(0), maps["rollout_elec"], atol=1e-6)


def test_grad_map_is_muscle_specific_shape(maps):
    assert maps["grad_elec"].shape == (5, 32) and (maps["grad_elec"] >= 0).all()
    assert not np.allclose(maps["grad_elec"][0], maps["grad_elec"][1])  # one map per muscle, not one shared map
    assert maps["grad_elec"].sum(1).max() <= 1.0 + 1e-5
    shapes = {"rollout_elec": (32,), "rollout_time": (400,), "grad_time": (5, 400), "grad_time_elec": (400, 32),
              "rollout_time_elec": (400, 32), "electrode_layers": (2, 32, 32), "grad_electrode_layers": (5, 2, 32, 32),
              "muscle_graph": (5, 5), "grad_muscle_graph": (5, 5), "deletion": (2, 2), "random_deletion": (2,),
              "random_deletion_draws": (2, 2), "rest_t": (32,), "rest_p": (32,)}
    assert {k: maps[k].shape for k in shapes} == shapes
    assert np.allclose(maps["grad_time_elec"], maps["grad_time_elec"].clip(0))
    assert np.allclose(maps["grad_time_elec"].sum(0), maps["grad_elec"].mean(0), atol=1e-6)
    assert np.allclose(maps["random_deletion"], maps["random_deletion_draws"].mean(0))
    assert maps["methods"] == ["rollout", "grad"] and maps["electrodes"] == EEG_NAMES
    assert set(maps["shuffle_rho"]) == {"rollout", "grad"}
    assert np.isfinite(maps["rest_t"]).any() and ((maps["rest_p"] > 0) & (maps["rest_p"] <= 1)).any()


def test_skipped_events_are_counted(maps):
    """M5: events whose window does not fit are left out of the maps and counted."""
    assert maps["n_skipped"] == 1                                    # the lift-off at token 100


def test_save_and_load_maps(maps, tmp_path):
    path = tmp_path / "s0_P3_lift_off.npz"
    M.save_maps(maps, path)
    back = M.load_maps(path)
    assert set(back) == set(maps)
    for k, v in maps.items():
        if isinstance(v, np.ndarray):
            assert np.array_equal(back[k], v, equal_nan=True), k
        else:
            assert back[k] == v and type(back[k]) is type(v), k


class _C3Only(nn.Module):
    """Every muscle's output is a scaled mean of electrode C3 over the whole window (all bands)."""

    def forward(self, kin, hist, eeg):
        v = eeg[:, :, EEG_NAMES.index("C3"), :].sum(-1).mean(1)                       # (B,)
        e = v[:, None, None] * torch.arange(1, 6, dtype=eeg.dtype)                     # (B, 1, 5)
        return {"E": e.expand(-1, eeg.shape[1], -1)}


def test_deletion_top_beats_random_on_planted_model():
    t_len = 100
    eeg = 1.0 + torch.rand(1, t_len, 32, 4, generator=torch.Generator().manual_seed(0))
    c3 = np.zeros((t_len, 32))
    c3[:, EEG_NAMES.index("C3")] = 1.0
    scores = {"planted": np.broadcast_to(c3, (5, t_len, 32)), "inverted": np.broadcast_to(1.0 - c3, (5, t_len, 32))}
    out = M.deletion_check(_C3Only(), eeg, scores, fractions=(0.05, 0.2), n_random=10, seed=0)
    assert out["top"].shape == (2, 2) and out["random"].shape == (10, 2)
    random_5 = out["random"][:, 0].mean()
    assert out["top"][0, 0] > random_5 > 0                               # deleting C3 first moves the output most
    assert out["top"][1, 0] == pytest.approx(0.0, abs=1e-6)               # C3 never reached at 5%: no change


def test_rest_tokens_use_release_and_next_led_on(monkeypatch):
    import main.interp
    lifts = [{"lift": 1, "CurW": 1, "CurS": 2, "release": 1000, "led_on": 100},
             {"lift": 2, "CurW": 2, "CurS": 2, "release": 3000, "led_on": 2000},      # gap 1000 samples = 2 s
             {"lift": 3, "CurW": 4, "CurS": 1, "release": 3700, "led_on": 3200},      # gap 200 samples < 1 s
             {"lift": 4, "CurW": 4, "CurS": 1, "release": None, "led_on": 3900}]
    monkeypatch.setattr(main.interp, "lift_events", lambda p, s, fs, data_dir, n_samples: lifts)
    out = M.rest_tokens(1, 2, 5000)
    assert out == [{"lift": 1, "CurW": 1, "CurS": 2, "token": (1000 + 2000) // 2 // 10}]


def _finish(folder):
    folder.mkdir(parents=True)
    (folder / "best.pt").write_bytes(b"")
    (folder / "history.json").write_text(json.dumps({}), encoding="utf-8")


def test_missing_checkpoint_raises(tmp_path):
    ctx = PureContext(root=tmp_path, participants="6,7", device=torch.device("cpu"), log=lambda *_: None)
    for seed in (0, 1, 2):
        _finish(strict_run_dir(seed, 6, ctx.checkpoints))
    with pytest.raises(ValueError, match=r"seed 0 P7"):
        step_strict_maps(ctx)
    assert not (tmp_path / "pure_eeg").exists()


def test_map_steps_dry_run_paths(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    main(["--step", "g0_maps,strict_maps", "--dry-run", "--device", "cpu"])
    out = capsys.readouterr().out
    g0 = Path("pure_eeg/results/g0_first_look/interp/maps")
    g1 = Path("pure_eeg/results/g1_strict/interp/maps")
    assert out.count(str(g0)) == 36 * 2 and str(g0 / "s2_P12_first_touch.npz") in out
    assert out.count(str(g1)) == 18 * 2 and str(g1 / "s1_P9_lift_off.npz") in out
    assert "outputs/checkpoints_v3" in out.replace("\\", "/") and list(tmp_path.iterdir()) == []


# ---- the map steps: checkpoint checks and map files tied to their checkpoint ------------------------------------------

MUSCLES = ["AD", "BR", "FD", "ED", "FDI"]


def _save_checkpoint(folder, cfg, epoch):
    """best.pt as fit_guided writes it (v3.train._save) and history.json."""
    import v3.train
    folder.mkdir(parents=True, exist_ok=True)
    v3.train._save(folder / "best.pt", epoch, _student().state_dict(), {}, cfg, True)
    (folder / "history.json").write_text("{}", encoding="utf-8")


def _map_ctx(tmp_path, monkeypatch, participants="1", dry_run=False):
    """A context with data for the participants and checkpoint_maps replaced by a stub that records its calls."""
    calls = []

    def fake_maps(model, test_tokens, norm, p, cfg, device, event):
        calls.append((p, event))
        return {"n_events": 1, "deletion": np.zeros((2, 2)), "random_deletion": np.zeros(2)}

    monkeypatch.setattr(M, "checkpoint_maps", fake_maps)
    logs = []
    ctx = PureContext(root=tmp_path, participants=participants, device=torch.device("cpu"), log=logs.append,
                      dry_run=dry_run)
    ctx.data = {f"P{p}": {"muscle_prior": None, "tokens": {"test": []}, "norm": {}, "names": MUSCLES}
                for p in ctx.participants}
    return ctx, calls, logs


def test_strict_maps_refuse_a_checkpoint_with_the_lift_term_g0_does_not(tmp_path, monkeypatch):
    """M2: the stored config of a strict checkpoint is checked when it is loaded; G0's (trained with the per-hold term,
    exploratory) is not."""
    from pure_eeg.run import G0_CHECKPOINTS, G0_SEEDS, step_g0_maps
    from v3.run import student_dir
    ctx, calls, _ = _map_ctx(tmp_path, monkeypatch)
    lift = copy.deepcopy(CONFIG_PURE)
    lift["loss"]["w_lift"] = 0.5
    _save_checkpoint(strict_run_dir(0, 1, ctx.checkpoints), lift, 1)
    with pytest.raises(ValueError, match="w_lift"):
        step_strict_maps(ctx)
    assert calls == []
    for s in G0_SEEDS:
        _save_checkpoint(student_dir(tmp_path / G0_CHECKPOINTS, 0.0, s, "P1"), lift, 1)
    assert step_g0_maps(ctx) == {"written": 6, "skipped": 0}


def test_map_files_follow_their_checkpoint(tmp_path, monkeypatch):
    """M4: a map file records the epoch and hash of the best.pt it came from; a retrained run's maps are recomputed."""
    ctx, calls, _ = _map_ctx(tmp_path, monkeypatch)
    ck = strict_run_dir(0, 1, ctx.checkpoints)
    _save_checkpoint(ck, CONFIG_PURE, 3)
    assert step_strict_maps(ctx) == {"written": 2, "skipped": 0}
    path = M.maps_path(ctx.results, "g1_strict", 0, 1, "lift_off")
    stored = M.load_maps(path)
    assert stored["checkpoint_epoch"] == 3 and stored["checkpoint_sha"] == M.file_sha(ck / "best.pt")
    calls.clear()
    assert step_strict_maps(ctx) == {"written": 0, "skipped": 2} and calls == []
    _save_checkpoint(ck, CONFIG_PURE, 7)                                  # the run was retrained
    dry, _, logs = _map_ctx(tmp_path, monkeypatch, dry_run=True)
    step_strict_maps(dry)
    assert sum("rewrite" in line and "s0_P1_" in line for line in logs) == 2
    assert step_strict_maps(ctx) == {"written": 2, "skipped": 0}
    assert M.load_maps(path)["checkpoint_epoch"] == 7


def test_map_steps_dry_run_names_missing_checkpoints(tmp_path, monkeypatch):
    """M8: the dry run says which checkpoints are missing instead of planning to write maps from them."""
    ctx, _, logs = _map_ctx(tmp_path, monkeypatch, participants="1,3", dry_run=True)
    _save_checkpoint(strict_run_dir(0, 1, ctx.checkpoints), CONFIG_PURE, 1)
    step_strict_maps(ctx)
    p1 = [line for line in logs if "s0_P1_" in line]
    p3 = [line for line in logs if "s0_P3_" in line]
    assert len(p1) == 2 and all("would write" in line and "missing" not in line for line in p1)
    assert len(p3) == 2 and all("checkpoint missing or unfinished" in line for line in p3)
    assert not (tmp_path / "pure_eeg").exists()
