import numpy as np
import pandas as pd
import pytest

import pure_eeg.criteria as C
from pure_eeg.maps import maps_path, save_maps
from pure_eeg.run import PureContext, step_strict_criteria
from v2.electrodes import EEG_NAMES

SUBJECTS = list(range(1, 13))
PLANTED = {"C3": -90.0, "CP1": -80.0, "C4": -70.0}          # strongest beta desynchronisation


def _erd(subjects=SUBJECTS, seed=0) -> pd.DataFrame:
    """Reference rows as eeg_controls writes them: beta lift-off ERD with C3, CP1, C4 strongest, plus rows the
    criteria must ignore (alpha band, first-touch window, CMC)."""
    rng = np.random.default_rng(seed)
    rows = []
    for p in subjects:
        for e in EEG_NAMES:
            v = PLANTED.get(e, -40.0 * rng.random())
            rows.append(dict(band="beta", window="lift_off", electrode=e, value=v, n=50, kind="erd", muscle=np.nan,
                             subject=f"P{p}"))
            rows.append(dict(band="alpha", window="lift_off", electrode=e, value=-v, n=50, kind="erd", muscle=np.nan,
                             subject=f"P{p}"))
            rows.append(dict(band="beta", window="first_touch", electrode=e, value=-v, n=50, kind="erd",
                             muscle=np.nan, subject=f"P{p}"))
            rows.append(dict(band="beta", window="hold", electrode=e, value=rng.random(), n=50, kind="cmc",
                             muscle="AD", subject=f"P{p}"))
    return pd.DataFrame(rows)


def _planted_maps(erd, noise=1.0, seed=1):
    """Per-subject maps equal to the negated beta lift-off ERD plus small noise, and their group mean."""
    rng = np.random.default_rng(seed)
    beta = erd[(erd.kind == "erd") & (erd.band == "beta") & (erd.window == "lift_off")]
    per = {}
    for p in SUBJECTS:
        ref = beta[beta.subject == f"P{p}"].set_index("electrode")["value"].loc[EEG_NAMES]
        per[p] = -ref + noise * rng.random(len(EEG_NAMES))
    return pd.concat(per.values(), axis=1).mean(axis=1), per


def test_c4_uniform_map_is_borderline():
    r = C.c4_artifact(pd.Series(np.ones(32), index=EEG_NAMES))
    assert r["value"] == 13 / 32 and r["threshold"] == 13 / 32 and r["passed"]


def test_c4_frontal_map_fails():
    group = pd.Series(np.ones(32), index=EEG_NAMES)
    group[["Fp1", "Fp2", "F7", "F8"]] = 10.0
    r = C.c4_artifact(group)
    assert r["value"] > 13 / 32 and not r["passed"]


def test_c3_planted_match_passes():
    erd = _erd()
    group, per = _planted_maps(erd)
    r = C.c3_physiological(group, per, erd, np.random.default_rng(0))
    assert r["value"] < 0.05 and r["passed"]
    assert "top 3 C3, CP1, C4" in r["detail"]


def test_c3_reversed_map_fails():
    erd = _erd()
    group, per = _planted_maps(erd)
    r = C.c3_physiological(-group, {p: -m for p, m in per.items()}, erd, np.random.default_rng(0))
    assert r["value"] < 0.05 and not r["passed"]                    # two-sided p is small, but the mean is negative
    assert "mean rho -" in r["detail"]


def test_sign_flip_p_is_two_sided():
    x = [0.5] * 12
    assert C.sign_flip_p(x) == pytest.approx(2 / 4096)
    assert C.sign_flip_p([-v for v in x]) == C.sign_flip_p(x)


def test_sign_flip_p_rejects_nan():
    with pytest.raises(ValueError, match="finite"):
        C.sign_flip_p([-0.5] * 11 + [np.nan])


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_c3_constant_map_raises_naming_participant():
    erd = _erd()
    group, per = _planted_maps(erd)
    per[5] = pd.Series(np.ones(32), index=EEG_NAMES)                # degenerate map: Spearman is NaN
    with pytest.raises(ValueError, match=r"\bP5\b"):
        C.c3_physiological(group, per, erd, np.random.default_rng(0))


def test_c3_order_invariant():
    erd = _erd()
    group, per = _planted_maps(erd)
    a = C.c3_physiological(group, per, erd, np.random.default_rng(0))
    b = C.c3_physiological(group, per, erd.sample(frac=1.0, random_state=3), np.random.default_rng(0))
    assert a["value"] == b["value"] and a["detail"] == b["detail"]


def test_missing_erd_subject_raises():
    erd = _erd()
    group, per = _planted_maps(erd)
    with pytest.raises(ValueError, match=r"\bP7\b"):
        C.c3_physiological(group, per, erd[erd.subject != "P7"], np.random.default_rng(0))


def test_c2_identical_seeds_pass_random_fail():
    rng = np.random.default_rng(0)
    base = rng.random(32)
    group_in = {p: base + 0.1 * rng.random(32) for p in SUBJECTS}
    same = {p: [group_in[p]] * 3 for p in (2, 6, 9)}
    r = C.c2_reproducible(group_in, same, np.random.default_rng(0))
    assert r["value"] > 0.9 and r["threshold"] == 0.6 and r["passed"]

    noise = {p: rng.random(32) for p in SUBJECTS}
    rand = {p: [rng.random(32) for _ in range(3)] for p in (2, 6, 9)}
    r = C.c2_reproducible(noise, rand, np.random.default_rng(0))
    assert r["value"] < 0.6 and not r["passed"]


def test_c2_seed_part_needs_9_of_12_in_g0():
    rng = np.random.default_rng(0)
    base = rng.random(32)
    group_in = {p: base + 0.1 * rng.random(32) for p in SUBJECTS}
    seeds = {p: [group_in[p]] * 3 if p <= 9 else [rng.random(32) for _ in range(3)] for p in SUBJECTS}
    assert C.c2_reproducible(group_in, seeds, np.random.default_rng(0))["passed"]          # 9 of 12
    seeds[9] = [rng.random(32) for _ in range(3)]
    assert not C.c2_reproducible(group_in, seeds, np.random.default_rng(0))["passed"]      # 8 of 12


def _muscle_maps(rng, distinct: bool, n_seeds=3):
    """One (5 muscles, 32 electrodes) map per seed; the same map for every seed."""
    m = rng.random((5, 32)) if distinct else np.tile(rng.random(32), (5, 1))
    return [m.copy() for _ in range(n_seeds)]


def test_c5_identical_muscles_fail():
    rng = np.random.default_rng(0)
    assert not C.c5_muscle_specific({p: _muscle_maps(rng, False) for p in (2, 6, 9)})["passed"]
    assert not C.c5_muscle_specific({p: _muscle_maps(rng, False) for p in SUBJECTS})["passed"]


def test_c5_distinct_muscles_pass():
    rng = np.random.default_rng(0)
    assert C.c5_muscle_specific({p: _muscle_maps(rng, True) for p in (2, 6, 9)})["passed"]
    r = C.c5_muscle_specific({p: _muscle_maps(rng, True) for p in SUBJECTS})
    assert r["value"] == pytest.approx(2 / 4096) and r["passed"]       # exact two-sided sign-flip enumeration


def test_c5_reversed_difference_fails_in_g0():
    rng = np.random.default_rng(0)
    maps = {p: [np.tile(rng.random(32), (5, 1)) for _ in range(3)] for p in SUBJECTS}   # seeds differ, muscles not
    r = C.c5_muscle_specific(maps)
    assert r["value"] < 0.05 and not r["passed"]                       # negative mean difference never passes


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_c5_constant_map_raises_naming_participant():
    rng = np.random.default_rng(0)
    maps = {p: _muscle_maps(rng, True) for p in SUBJECTS}
    maps[7] = [np.ones((5, 32)) for _ in range(3)]                      # constant map: Spearman is NaN
    with pytest.raises(ValueError, match=r"\bP7\b"):
        C.c5_muscle_specific(maps)


def _write_stage(results, stage, plan, elec_map, seed=0):
    """Map files of every (seed, participant) of `plan` with grad_elec = elec_map(seed, p) for all five muscles."""
    rng = np.random.default_rng(seed)
    fractions = np.array([0.05, 0.1, 0.2, 0.4])
    for s, ps in plan.items():
        for p in ps:
            grad = np.tile(elec_map(s, p), (5, 1)) + 0.01 * rng.random((5, 32))
            save_maps({"grad_elec": grad, "electrodes": list(EEG_NAMES), "methods": ["rollout", "grad"],
                       "fractions": fractions, "deletion": np.full((2, 4), 0.5),
                       "random_deletion": np.full(4, 0.1), "random_deletion_draws": np.full((10, 4), 0.1)},
                      maps_path(results, stage, s, p, "lift_off"))


def _artifact_share(m):
    return m[[EEG_NAMES.index(e) for e in C.ARTIFACT]].sum() / m.sum()


def test_g1_uses_seed0_for_group(tmp_path):
    rng = np.random.default_rng(0)
    seed0 = {p: rng.random(32) + 0.1 for p in SUBJECTS}
    frontal = np.where(np.isin(EEG_NAMES, C.ARTIFACT), 100.0, 0.1)

    def elec_map(s, p):
        return seed0[p] if s == 0 else frontal                  # seeds 1 and 2 (P2, P6, P9) look all frontal

    _write_stage(tmp_path / "results", "g1_strict", C.stage_seeds("g1_strict"), elec_map)
    erd = tmp_path / "reference_maps.csv"
    _erd().to_csv(erd, index=False)
    df = C.evaluate("g1_strict", results=tmp_path / "results", erd_csv=erd)
    assert list(df.columns) == ["criterion", "value", "threshold", "passed", "detail"]
    assert list(df.criterion) == ["C1", "C2", "C3", "C4", "C5"]
    assert (tmp_path / "results" / "g1_strict" / "criteria.csv").exists()
    shares = np.mean([m / m.sum() for m in seed0.values()], axis=0)
    c4 = df.set_index("criterion").loc["C4"]
    assert c4["value"] == pytest.approx(_artifact_share(shares), abs=1e-3)
    assert c4["passed"]
    assert df.set_index("criterion").loc["C1", "value"] == 12        # top 0.5 > random 0.1 in every participant


def test_g0_averages_seeds(tmp_path):
    rng = np.random.default_rng(0)
    maps = {(s, p): rng.random(32) + 0.1 for s in (0, 1, 2) for p in SUBJECTS}
    _write_stage(tmp_path / "results", "g0", C.stage_seeds("g0"), lambda s, p: maps[s, p])
    erd = tmp_path / "reference_maps.csv"
    _erd().to_csv(erd, index=False)
    df = C.evaluate("g0", results=tmp_path / "results", erd_csv=erd)
    per = [np.mean([maps[s, p] / maps[s, p].sum() for s in (0, 1, 2)], axis=0) for p in SUBJECTS]
    assert df.set_index("criterion").loc["C4", "value"] == pytest.approx(_artifact_share(np.mean(per, axis=0)),
                                                                         abs=1e-3)


def test_missing_map_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError, match="s0_P1_lift_off"):
        C.evaluate("g1_strict", results=tmp_path, erd_csv=tmp_path / "none.csv")


def test_meaningful_needs_c1_to_c4():
    df = pd.DataFrame({"criterion": ["C1", "C2", "C3", "C4", "C5"], "value": 0.0, "threshold": 0.0,
                       "passed": [True, True, True, True, False], "detail": ""})
    assert C.meaningful(df)
    df.loc[df.criterion == "C3", "passed"] = False
    assert not C.meaningful(df)


def test_strict_criteria_step_dry_run_writes_nothing(tmp_path):
    logs = []
    ctx = PureContext(root=tmp_path, dry_run=True, log=logs.append)
    assert step_strict_criteria(ctx) == {}
    assert any("criteria.csv" in line for line in logs)
    assert not (tmp_path / "pure_eeg").exists()


def test_missing_erd_electrode_raises_naming_participant():
    """M12: an electrode with no ERD value raises ValueError naming the participant and the electrode."""
    erd = _erd()
    group, per = _planted_maps(erd)
    gone = (erd.subject == "P4") & (erd.electrode == "Cz") & (erd.band == "beta") & (erd.window == "lift_off")
    with pytest.raises(ValueError, match=r"\bP4\b.*\bCz\b"):
        C.c3_physiological(group, per, erd[~gone], np.random.default_rng(0))


def test_electrode_order_must_match_across_map_files(tmp_path):
    """M6: map files are stacked by position, so their electrode lists must be equal; the odd file is named."""
    from pure_eeg.maps import load_maps
    rng = np.random.default_rng(0)
    _write_stage(tmp_path / "results", "g1_strict", C.stage_seeds("g1_strict"), lambda s, p: rng.random(32) + 0.1)
    path = maps_path(tmp_path / "results", "g1_strict", 0, 5, "lift_off")
    m = load_maps(path)
    m["electrodes"] = list(reversed(EEG_NAMES))
    save_maps(m, path)
    erd = tmp_path / "reference_maps.csv"
    _erd().to_csv(erd, index=False)
    with pytest.raises(ValueError, match="s0_P5_lift_off"):
        C.evaluate("g1_strict", results=tmp_path / "results", erd_csv=erd)
