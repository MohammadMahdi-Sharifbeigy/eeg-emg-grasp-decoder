"""The paper stage of the pure EEG decoder: onset/offset scoring, occlusion, the runner and its summary."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from scipy.signal import butter, sosfiltfilt
from scipy.special import expit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pure_eeg import edges as E  # noqa: E402
from pure_eeg import maps as MP  # noqa: E402
from pure_eeg import occlusion as O  # noqa: E402
from pure_eeg import paper as PP  # noqa: E402
from pure_eeg import run  # noqa: E402
from pure_eeg.config import PAPER_SEED_PLAN, SEED_PLAN, strict_run_dir  # noqa: E402
from v2.electrodes import channel_names  # noqa: E402

NAMES = ["AD", "BR"]


def _series(n_lifts=12, seed=0, shift=0.0, jitter=0.3):
    """(envelope (T, 2), lifts, true onsets, true offsets): plateaus with known edges, 10 s per lift."""
    rng = np.random.default_rng(seed)
    t = np.arange(int((n_lifts * 10 + 5) * E.FS)) / E.FS
    env, lifts = np.zeros((len(t), 2)), []
    on, off = 0.8 + rng.uniform(0, jitter, n_lifts), 5.0 + rng.uniform(0, 2 * jitter, n_lifts)
    for i in range(n_lifts):
        led = 2.0 + 10 * i
        for m in range(2):
            a, b = led + on[i] + shift, led + off[i] + shift
            env[:, m] += expit((t - a) * 30) - expit((t - b) * 30)
        ev = dict(led_on=led, lift_off=led + 1.5, replace=led + 4.5, hand_stop=led + 6.5, led_off=led + off[i] - 1.0)
        lifts.append({"lift": i + 1, "CurW": 1, "CurS": 1, **{k: int(v * 500) for k, v in ev.items()}})
    return 0.05 + env, lifts, on, off


# ---- onset and offset ----------------------------------------------------------------------------------------------

def test_edge_times_finds_known_edges_and_ignores_scale():
    env, lifts, on, off = _series()
    a, b = E.edge_times(env, lifts)
    assert np.allclose(a, on[:, None], atol=0.03) and np.allclose(b, off[:, None], atol=0.03)
    c, d = E.edge_times(env * 40 + 3, lifts)
    assert np.allclose(a, c) and np.allclose(b, d)


def test_a_lift_without_an_edge_or_event_is_nan_not_a_guess():
    env, lifts, *_ = _series()
    env[int(32 * E.FS):int(42 * E.FS)] = 0.05                 # lift 4: the muscle never switches on
    lifts[6]["led_on"] = None                                 # lift 7: nothing to measure from
    on, off = E.edge_times(env, lifts)
    assert np.isnan(on[[3, 6]]).all() and np.isnan(off[[3, 6]]).all()
    assert np.isfinite(np.delete(on, [3, 6], axis=0)).all()


def test_the_rule_reads_no_event_but_led_on():
    """The lift's length must not reach the prediction through the search window."""
    env, lifts, *_ = _series()
    want = E.edge_times(env, lifts)
    bare = [{"lift": l["lift"], "led_on": l["led_on"]} for l in lifts]
    assert all(np.array_equal(a, b, equal_nan=True) for a, b in zip(want, E.edge_times(env, bare)))


def test_a_prediction_without_information_does_not_follow_the_lifts():
    """The check that caught the first version of the rule: noise, and the prediction moved in time, give r near 0."""
    env, lifts, *_ = _series(n_lifts=150, jitter=1.0)
    noise = sosfiltfilt(butter(2, 0.2, fs=E.FS, output="sos"), np.random.default_rng(3).standard_normal(env.shape), axis=0)
    tag = dict(series=1, subject="P1", seed=0, frac=0.5)
    for y in (noise, np.roll(env, int(400 * E.FS), axis=0)):                   # 400 s = 40 lifts later
        s = E.score(E.lift_table(env, y, lifts, NAMES).assign(source="x", **tag))
        assert (s.n > 40).all() and (s.r.abs() < 0.25).all()
    assert np.array_equal(E.null_prediction(env)[:10], env[len(env) - len(env) // 2:][:10])
    nothing = E.score(E.lift_table(env, np.zeros_like(env), lifts, NAMES).assign(source="x", **tag))
    assert nothing.empty and {"edge", "r", "abs_error"} <= set(nothing.columns)
    assert (E.score(E.lift_table(env, env, lifts, NAMES).assign(source="x", **tag)).r > 0.99).all()


def test_active_runs_close_short_rests_and_drop_short_runs():
    on = np.zeros(1000, int)
    on[100:200] = on[210:300] = 1                             # a 0.2 s rest: one run
    on[500:510] = 1                                           # 0.2 s: dropped
    on[700:800] = on[840:900] = 1                             # a 0.8 s rest: two runs
    start, end = E.active_runs(on)
    assert start.tolist() == [100, 700, 840] and end.tolist() == [300, 800, 900]
    assert [len(x) for x in E.active_runs(np.zeros(50, int))] == [0, 0]


def test_score_reports_a_known_shift_and_perfect_tracking():
    env, lifts, *_ = _series()
    late, *_ = _series(shift=0.1)
    d = E.lift_table(env, late, lifts, NAMES).assign(series=1, subject="P1", seed=0, source="decoder", frac=0.5)
    s = E.score(d).set_index(["edge", "muscle"])
    assert np.allclose(s.bias, 0.1, atol=0.03) and np.allclose(s.abs_error, 0.1, atol=0.03)
    assert (s.coverage == 1).all() and (s.within_200 == 1).all() and (s.r > 0.99).all()
    assert s.loc["onset"].r_given_led_off.isna().all()


def test_offset_correlation_given_led_off_is_zero_information_when_led_off_explains_it():
    """A prediction that only follows LED-off tracks the offset, and nothing is left once LED-off is removed."""
    rng = np.random.default_rng(1)
    led_off = rng.normal(4, 0.4, 400)
    d = pd.DataFrame({"led_off": led_off, "offset": led_off + 1 + rng.normal(0, 0.1, 400),
                      "offset_pred": led_off + 1.2 + rng.normal(0, 0.1, 400), "onset": 1.0, "onset_pred": 1.0,
                      "series": np.repeat([1, 2], 200), "subject": "P1", "seed": 0, "source": "s", "frac": 0.5, "muscle": "AD"})
    row = E.score(d).set_index("edge").loc["offset"]
    assert row.r > 0.9 and abs(row.r_given_led_off) < 0.15


def test_two_series_with_different_means_do_not_make_a_correlation():
    rng = np.random.default_rng(2)
    series = np.repeat([1, 2], 200)
    d = pd.DataFrame({"offset": 5 * series + rng.normal(size=400), "offset_pred": 5 * series + rng.normal(size=400),
                      "onset": 1.0, "onset_pred": 1.0, "led_off": rng.normal(size=400), "series": series,
                      "subject": "P1", "seed": 0, "source": "s", "frac": 0.5, "muscle": "AD"})
    assert abs(E.score(d).set_index("edge").loc["offset"].r) < 0.15


def test_fixed_delays_come_from_the_given_series_only():
    env, lifts, on, off = _series()
    d_on, d_off = E.fixed_delays([{"emg": env, "lifts": lifts}])
    assert np.allclose(d_on, np.median(on), atol=0.03) and np.allclose(d_off, 1.0, atol=0.03)
    ref = E.lift_table(env, None, lifts, NAMES, delays=(d_on, d_off))
    assert np.allclose(ref.onset_pred, np.median(on), atol=0.03) and np.allclose(ref.offset_pred, ref.offset, atol=0.05)


def test_balanced_accuracy_bounds():
    env, *_ = _series()
    assert np.allclose(E.balanced_accuracy(env, env), 1.0)
    assert np.allclose(E.balanced_accuracy(env, np.random.default_rng(0).random(env.shape)), 0.5, atol=0.12)


# ---- occlusion -----------------------------------------------------------------------------------------------------

BANDS = PP.run.CONFIG_PURE["eeg"]["bands"]
ELECTRODES = channel_names(PP.run.CONFIG_PURE)


def test_conditions_remove_the_named_cells():
    conds = O.conditions(ELECTRODES, BANDS)
    get = {(k, n): m for k, n, d, m in conds if d == 0}
    assert not get["none", "nothing removed"].any()
    beta = get["band", "beta"]
    assert beta[:, 2].all() and beta.sum() == 32 and (beta ^ get["band_only", "beta"]).all()
    sens = get["region", "sensorimotor"]
    assert sens.sum() == 11 * 4 and (sens ^ get["region_only", "sensorimotor"]).all()
    assert (sum(get["region", r].astype(int) for r in ("sensorimotor", "edge", "other")) == 1).all()
    assert (get["band_region", "beta, sensorimotor"] == (beta & sens)).all()
    assert get["side", "left"].sum() == get["side", "right"].sum() == 5 * 4
    for name, size in (("sensorimotor", 11), ("edge", 13), ("other", 8)):
        draws = [m for k, n, d, m in conds if (k, n) == ("random", name)]
        assert len(draws) == O.N_RANDOM and all(m.sum() == size * 4 and m.any(1).sum() == size for m in draws)
    again = O.conditions(ELECTRODES, BANDS)
    assert all((a[3] == b[3]).all() for a, b in zip(conds, again))            # the same random sets for every run


class _Probe(torch.nn.Module):
    """E of every muscle = one (electrode, band) cell, so the drop must sit on exactly that cell."""

    def __init__(self, electrode, band):
        super().__init__()
        self.cell = (electrode, band)

    def forward(self, eeg):
        return {"E": (3 + eeg[:, :, self.cell[0], self.cell[1]])[..., None].expand(-1, -1, 5)}


def _tokens(n=900, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((n, 32, 4)).astype(np.float32)
    c3 = ELECTRODES.index("C3")
    return dict(eeg=x, emg=np.repeat((3 + x[:, c3, 2:3]) ** 2, 5, axis=1)), c3


def test_occlude_puts_the_loss_on_the_cell_the_model_uses():
    tok, c3 = _tokens()
    norm = dict(eeg_mean=np.zeros((32, 4), np.float32), eeg_std=np.ones((32, 4), np.float32), emg_scale=np.ones(5))
    cfg = PP.run.CONFIG_PURE
    out = O.occlude(_Probe(c3, 2), [tok, _tokens(seed=1)[0]], norm, cfg, torch.device("cpu"), ELECTRODES, list("abcde"))
    for fill in ("mean", "shuffled"):
        drop = out[out["fill"] == fill].groupby(["kind", "name"])["drop"].mean()
        assert drop["band", "beta"] > 0.8 and abs(drop["band", "alpha"]) < 1e-6
        assert drop["region", "sensorimotor"] > 0.8 and abs(drop["region", "edge"]) < 1e-6
    drop = out[out["fill"] == "mean"].groupby(["kind", "name"])["drop"].mean()
    assert drop["band_region", "beta, sensorimotor"] > 0.8 and abs(drop["band_region", "beta, other"]) < 1e-6
    assert drop["side", "left"] > 0.8 and abs(drop["side", "right"]) < 1e-6 and abs(drop["band_only", "beta"]) < 1e-6
    assert drop["none", "nothing removed"] == 0


def test_one_electrode_puts_the_loss_on_the_electrode_the_model_uses():
    tok, c3 = _tokens()
    norm = dict(eeg_mean=np.zeros((32, 4), np.float32), eeg_std=np.ones((32, 4), np.float32), emg_scale=np.ones(5))
    before = tok["eeg"].copy()
    out = O.one_electrode(_Probe(c3, 2), [tok], norm, PP.run.CONFIG_PURE, torch.device("cpu"), ELECTRODES, list("abcde"))
    drop = out.groupby("electrode")["drop"].mean()
    assert len(out) == 33 * 5 and drop["C3"] > 0.8 and drop.drop("C3").abs().max() < 1e-6 and (tok["eeg"] == before).all()


def test_random_sets_with_shuffled_filling_are_the_sets_and_copies_of_the_first_run():
    tok, c3 = _tokens()
    norm = dict(eeg_mean=np.zeros((32, 4), np.float32), eeg_std=np.ones((32, 4), np.float32), emg_scale=np.ones(5))
    args = (_Probe(c3, 2), [tok, _tokens(seed=1)[0]], norm, PP.run.CONFIG_PURE, torch.device("cpu"), ELECTRODES, list("abcde"))
    new, old = O.random_sets_shuffled(*args), O.occlude(*args)
    keys = ["kind", "name", "fill", "draw", "muscle"]
    both = new[new.kind == "region"].merge(old, on=keys)
    assert len(both) == 15 and np.allclose(both.r_x, both.r_y, atol=1e-7)                    # same shuffled copy
    hit = {(n, d): m.any(1)[c3] for k, n, d, m in O.conditions(ELECTRODES, BANDS) if k == "random"}
    loss = new[new.kind == "random"].groupby(["name", "draw"])["drop"].mean()
    assert len(loss) == 60 and all((loss[k] > .5) == hit[k] for k in hit)                    # same sets: a loss only where C3 is in the set


def test_the_electrode_step_is_named_only(tmp_path):
    lines = []
    PP.STEP_FUNCTIONS["electrodes"](_context(tmp_path, log=lines.append, dry_run=True))
    assert "electrodes" not in PP.STEP_NAMES and "electrodes.csv" in lines[-1] and not list(tmp_path.rglob("electrodes.csv"))


@pytest.mark.parametrize("n", [300, 400, 1130])
def test_batched_prediction_equals_the_saved_evaluations_path(n):
    from v2.data import from_model_domain
    from v3.infer import predict_eeg_tokens
    from v3.model import build_student
    cfg = PP.run.CONFIG_PURE
    torch.manual_seed(0)
    model = build_student(cfg, np.eye(5, dtype=np.float32)).eval()
    tok = dict(eeg=np.random.default_rng(0).standard_normal((n, 32, 4)).astype(np.float32))
    norm = dict(eeg_mean=np.zeros((32, 4), np.float32), eeg_std=np.ones((32, 4), np.float32), emg_scale=np.arange(1, 6.0))
    want = from_model_domain(predict_eeg_tokens(model, tok, norm, torch.device("cpu"), window=400, hop=200), norm["emg_scale"])
    got = O.predict(model, tok["eeg"].clip(-5, 5), norm, cfg, torch.device("cpu"))
    assert got.shape == (n, 5) and np.allclose(got, want, rtol=1e-3, atol=1e-5)


# ---- the runner ----------------------------------------------------------------------------------------------------

def _context(tmp_path, log=None, **kw):
    return PP.PaperContext(root=tmp_path, device=torch.device("cpu"), log=log or (lambda *_: None), **kw)


def _finish(ctx, seed, p, text="weights"):
    folder = strict_run_dir(seed, p, ctx.checkpoints)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "best.pt").write_text(text)
    (folder / "history.json").write_text("{}")
    return folder


def test_plan_is_three_seeds_for_all_and_the_earlier_plan_is_unchanged(tmp_path):
    ctx = _context(tmp_path)
    assert len(run.strict_runs(ctx)) == 36 and {s: len(p) for s, p in PAPER_SEED_PLAN.items()} == {0: 12, 1: 12, 2: 12}
    assert sum(len(v) for v in SEED_PLAN.values()) == 18
    assert len(run.strict_runs(run.PureContext(root=tmp_path))) == 18


def test_a_dry_run_trains_and_writes_nothing(tmp_path, monkeypatch):
    lines = []
    ctx = _context(tmp_path, log=lines.append, dry_run=True)
    _finish(ctx, 0, 1)
    before = sorted(tmp_path.rglob("*"))
    for name in PP.STEP_NAMES:
        PP.STEP_FUNCTIONS[name](ctx)
    assert sorted(tmp_path.rglob("*")) == before
    text = "\n".join(lines)
    assert text.count("would train seed") == 35 and text.count("would skip (finished)") == 1


def test_per_run_results_resume_and_are_recomputed_after_a_retrain(tmp_path, monkeypatch):
    ctx, calls = _context(tmp_path), []
    monkeypatch.setattr(PP, "_model", lambda ctx, seed, p: (None, None, None))
    compute = lambda m, c, d, seed, p: (calls.append((seed, p)), pd.DataFrame({"muscle": ["AD"], "r": [0.5]}))[1]
    _finish(ctx, 0, 1), _finish(ctx, 1, 2)
    assert len(PP._per_run(ctx, "x", compute)) == 2 and calls == [(0, 1), (1, 2)]
    PP._per_run(ctx, "x", compute)
    assert calls == [(0, 1), (1, 2)]                                          # nothing computed twice
    _finish(ctx, 1, 2, text="retrained")
    out = PP._per_run(ctx, "x", compute)
    assert calls == [(0, 1), (1, 2), (1, 2)] and "checkpoint_sha" not in out


def test_missing_runs_are_named(tmp_path):
    lines = []
    ctx = _context(tmp_path, log=lines.append, participants="1,2")
    _finish(ctx, 0, 1)
    assert [r[:2] for r in PP.finished_runs(ctx)] == [(0, 1)]
    assert "INCOMPLETE: 1 of 6" in lines[0] and "seed 0 P2" in lines[0]


def test_maps_are_copied_only_when_made_from_the_same_checkpoint(tmp_path, monkeypatch):
    ctx = _context(tmp_path, participants="1,2")
    made = []
    monkeypatch.setattr(PP, "_model", lambda ctx, seed, p: (None, None, {"tokens": {"test": []}, "norm": {}, "names": NAMES}))
    monkeypatch.setattr(MP, "checkpoint_maps", lambda m, t, n, p, c, d, event: (made.append((p, event)), {"n_events": 1})[1])
    for p, same in ((1, True), (2, False)):
        folder = _finish(ctx, 0, p, text=f"w{p}")
        sha = MP.file_sha(folder / "best.pt") if same else "older"
        MP.save_maps({"n_events": 9, "checkpoint_sha": sha}, MP.maps_path(ctx.results, "g1_strict", 0, p, "lift_off"))
    assert PP.step_maps(ctx) == {"written": 5, "copied": 1, "skipped": 0}
    assert (1, "lift_off") not in made and (2, "lift_off") in made
    assert MP.load_maps(MP.maps_path(ctx.results, "paper", 0, 1, "lift_off"))["n_events"] == 9
    assert PP.step_maps(ctx) == {"written": 0, "copied": 0, "skipped": 6}


def _tables(drop_beta=0.2, onset=0.34):
    """Synthetic result tables of 12 participants and 3 seeds with known answers."""
    rng = np.random.default_rng(0)
    grid = pd.MultiIndex.from_product([[f"P{p}" for p in range(1, 13)], [0, 1, 2], ["AD", "BR"]],
                                      names=["subject", "seed", "muscle"]).to_frame(index=False)
    noisy = lambda v: v + rng.normal(0, 0.01, len(grid))
    acc = grid.assign(r=noisy(0.65), vaf=noisy(38), r_null=noisy(0.24), r_swap=noisy(0.60))
    timing = pd.concat([grid[grid.seed == 0].assign(source=s, r=v) for s, v in (("cue timing", 0.57), ("event timing", 0.81))])
    activity = pd.concat([grid.assign(source=s, frac=0.5, balanced_accuracy=noisy(v))
                          for s, v in (("decoder", 0.83), ("cue timing", 0.75))])
    e = []
    for source, err, r in (("decoder", onset, 0.3), ("decoder moved in time", 1.0, 0.0), ("fixed delay after LED", 0.14, 0.0),
                           ("cue timing", 0.2, 0.0), ("event timing", 0.1, 0.5)):
        for edge in ("onset", "offset"):
            e.append(grid.assign(source=source, frac=0.5, edge=edge, abs_error=noisy(err), r=noisy(r), r_given_led_off=noisy(r / 2)))
    drops = {("band", "theta"): 0.02, ("band", "alpha"): 0.05, ("band", "beta"): drop_beta, ("band", "low gamma"): 0.03,
             ("region", "sensorimotor"): 0.3, ("random", "sensorimotor"): 0.1, ("region", "edge"): 0.02, ("random", "edge"): 0.12}
    occ = pd.concat([grid.assign(kind=k, name=n, fill="mean", draw=0, drop=noisy(v)) for (k, n), v in drops.items()])
    ami = pd.concat([grid.assign(model=m, split=s, cc=noisy(v)) for m, s, v in
                     (("decoder", "ours", 0.70), ("their mLR", "ours", 0.51), ("CNN-LSTM (published)", "theirs", 0.58))])
    crit = pd.DataFrame({"criterion": ["C1"], "value": [12.0], "threshold": [10.0], "passed": [True], "detail": ["x"]})
    return dict(accuracy=acc, timing=timing, activity=activity, edges=pd.concat(e), occlusion=occ, amiri=ami, criteria=crit)


def test_summary_applies_the_rules_written_before_the_runs():
    s = PP.summarise(_tables()).set_index("measure")
    row = lambda text: s[s.index.str.startswith(text)]
    assert row("T1").rule_holds.all() and row("T2").rule_holds.all() and len(row("T2")) == 2
    assert len(row("O1")) == 3 and row("O1").rule_holds.all() and row("O2").rule_holds.all() and row("O3").rule_holds.all()
    flat = _tables()
    e = flat["edges"]
    flat["edges"] = e.assign(r=np.where(e.source == "decoder", 0.0, e.r) + np.resize([0.01, -0.01, 0.012, -0.012], len(e)))
    assert not PP.summarise(flat).set_index("measure").filter(like="T2 offset lift by lift, r", axis=0).rule_holds.any()
    low = _tables()                                              # a null below 0 must not make a zero correlation pass
    e = low["edges"]
    zero = np.resize([0.01, -0.01, 0.012, -0.012], len(e))
    low["edges"] = e.assign(r=np.where(e.source == "decoder", zero, np.where(e.source == PP.NULL, -0.2 + zero, e.r)))
    assert not PP.summarise(low).set_index("measure").filter(like="T2 offset lift by lift, r", axis=0).rule_holds.any()
    assert row("onset error").rule_holds.isna().all()                          # reported, no claim
    onset = s.loc["onset error (s), against fixed delay after LED"]
    assert onset.value > onset.reference and onset.n_higher == 12
    assert s.loc["CC on their target, against CNN-LSTM (published) (Holm)"].n_higher == 12
    assert s.loc["r, our test series"].value == pytest.approx(0.65, abs=0.01)
    assert not PP.summarise(_tables(drop_beta=0.01)).set_index("measure").filter(like="O1", axis=0).rule_holds.any()


def test_summary_step_marks_an_incomplete_table(tmp_path):
    lines = []
    ctx = _context(tmp_path, log=lines.append)
    tables = _tables()
    tables["occlusion"] = tables["occlusion"][tables["occlusion"].subject != "P7"]
    for name, df in tables.items():
        ctx.out.mkdir(parents=True, exist_ok=True)
        df.to_csv(ctx.out / f"{name}.csv", index=False)
    out = PP.step_summary(ctx)
    assert out["complete"] is False and any("INCOMPLETE" in l for l in lines)
    _tables()["occlusion"].to_csv(ctx.out / "occlusion.csv", index=False)
    assert PP.step_summary(ctx)["complete"] is True


def test_a_participant_counts_once_whatever_its_number_of_seeds():
    d = pd.DataFrame({"subject": ["P1"] * 3 + ["P2"], "seed": [0, 1, 2, 0], "r": [0.2, 0.4, 0.6, 0.8]})
    assert PP.participant_means(d, "r").tolist() == pytest.approx([0.4, 0.8])


def test_onset_offset_and_amiri_steps_from_stored_predictions(tmp_path, monkeypatch):
    """A perfect prediction scores perfectly in both steps, and P2 (untrained) is left out without an error."""
    from pure_eeg import features
    ctx = _context(tmp_path, participants="1,2")
    _finish(ctx, 0, 1)
    env, lifts, *_ = _series()
    env5 = np.repeat(env[:, :1], 5, axis=1)
    series = lambda s: dict(series=s, emg=env5, lifts=lifts)
    ctx.data = {"P1": dict(tokens={"train": [series(1)], "test": [series(4), series(5)]}, names=list(PP.MUSCLES))}
    monkeypatch.setattr(PP, "predictions", lambda ctx, seed, p: {4: env5, 5: env5})
    monkeypatch.setattr(PP, "timing_model", lambda ctx, p, v: {"test": [{"series": s, "y_tok": env5} for s in (4, 5)]})
    out = PP.step_onset_offset(ctx)
    d = out["edges"][out["edges"].source == "decoder"]
    assert (d.abs_error == 0).all() and set(d.subject) == {"P1"} and set(d.frac) == set(E.FRACS)
    assert np.allclose(out["activity"].balanced_accuracy, 1)
    ten = env5[::5]
    monkeypatch.setattr(features, "strict_data", lambda p, results=None: dict(
        emg=np.concatenate([ten, ten]), series=np.array([4, 5]), series_bounds=np.array([[0, len(ten)], [len(ten), 2 * len(ten)]])))
    a = PP.step_amiri(ctx)["amiri"]
    assert (a[a.model == "decoder"].cc > 0.95).all() and set(a[a.model == "decoder"].subject) == {"P1"}
    assert {"CNN-LSTM (published)", "mLR (published)", "MLP (published)"} <= set(a.model)


# ---- the notebook --------------------------------------------------------------------------------------------------

def _notebook():
    import importlib.util
    import json
    spec = importlib.util.spec_from_file_location("build_decoder", ROOT / "tools" / "build_eeg_decoder_notebook.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.build(), json.loads((ROOT / mod.NOTEBOOK).read_text(encoding="utf-8"))


def test_notebook_on_disk_is_the_generators_output_and_runs_every_step_in_order():
    built, disk = _notebook()
    text = lambda nb: [(c["cell_type"], "".join(c["source"])) for c in nb["cells"]]
    assert text(built) == text(disk)
    code = [t for kind, t in text(built) if kind == "code"]
    assert [c.split("\n")[0] for c in code] == ["# DECODER setup"] + [f"# DECODER {n}" for n in PP.STEP_NAMES]
    for name, cell in zip(PP.STEP_NAMES, code[1:]):
        assert cell.count(f"paper.step_{name}(ctx)") == 1
        compile(cell, name, "exec")
    assert "if RUN_TRAINING:\n    paper.step_train(ctx)" in code[1]


def test_notebook_states_every_rule_the_summary_checks():
    built, _ = _notebook()
    title = "".join(built["cells"][0]["source"])
    for rule in ("C1", "C2", "C3", "C4", "C5", "O1", "O2", "O3", "T1", "T2"):
        assert f"| {rule} |" in title
    everything = "".join("".join(c["source"]) for c in built["cells"])
    assert everything.isascii()


def test_criteria_use_three_seeds_for_all_participants(tmp_path, monkeypatch):
    from pure_eeg import criteria as C
    if not (ROOT / C.ERD_CSV).exists():
        pytest.skip("run eeg_controls.reference_maps first")
    rng = np.random.default_rng(0)
    base = {p: rng.random((5, 32)) + 0.1 for p in range(1, 13)}
    for seed in (0, 1, 2):
        for p in range(1, 13):
            MP.save_maps({"electrodes": list(ELECTRODES), "methods": ["rollout", "grad"], "fractions": np.array([0.05]),
                          "grad_elec": base[p] + rng.random((5, 32)) * 0.01, "deletion": np.array([[0.1], [0.5]]),
                          "random_deletion": np.array([0.01])}, MP.maps_path(tmp_path, "paper", seed, p, "lift_off"))
    df = C.evaluate("paper", results=tmp_path, erd_csv=ROOT / C.ERD_CSV).set_index("criterion")
    assert "12 of 12 above the null (need 9)" in df.loc["C2"].detail and "over 12" in df.loc["C5"].detail
    assert df.loc["C5"].passed and (tmp_path / "paper" / "criteria.csv").exists()
