"""Interpretability criteria C1 to C5 (spec 5.2), fixed before any result, on the lift-off maps of pure_eeg.maps.

The gradient-weighted rollout decides; plain rollout is never read here. The criterion map of one checkpoint is the
mean of its five per-muscle electrode maps (grad_elec), scaled to sum 1 so every participant counts the same in a
group mean. The map of a participant that enters the group map:
  g0         the mean over seeds 0, 1, 2 (seeds averaged first; G0 is exploratory and never decides)
  g1_strict  seed 0 only (spec 5.2b: every participant counts once with the same training); the same in paper
Seed checks (C2 seed part, C5) use the participants with three seeds: all 12 in g0 and paper, P2, P6, P9 in g1_strict.

  C1 faithful         top 5% deletion changes E more than the mean of 10 random deletions, in at least 10 of 12
  C2 reproducible     split-half reliability of the group map >= 0.6 (500 draws of two groups of 6, Spearman-Brown),
                      and the mean between-seed Spearman above the 95th percentile of its electrode-label shuffle null
                      (500 shuffles) in at least 2 of 3 three-seed participants (g0: at least 9 of 12)
  C3 physiological    sign-flip p < 0.05 and a positive mean for the per-participant Spearman with the negated beta ERD
                      in [-1, 0] s before lift-off, and the group top 3 electrodes all sensorimotor
  C4 not artifact     group share of the 13 frontal, temporal and occipital edge electrodes at most 13/32
  C5 muscle-specific  between-muscle distance (1 - Spearman) above between-seed distance in all 3 three-seed
                      participants (g0: sign-flip p < 0.05 and a positive mean over 12)
Sign-flip tests are two-sided (as eeg_controls.reference_maps.sign_flip_p), and a pass also needs the mean above 0: the
reference is signed so that a match is a positive correlation. A non-finite per-participant value raises ValueError.
"""
import itertools
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from .config import CONFIG_PURE, PAPER_SEED_PLAN, SEED_PLAN
from .maps import STAGE_DIRS, load_maps, maps_path

SUBJECTS = tuple(range(1, 13))
EVENT = "lift_off"                                       # the primary event; first touch does not decide
ERD_CSV = "eeg_controls/results/reference/reference_maps.csv"
SENSORIMOTOR = ("C3", "C4", "Cz", "CP1", "CP2", "CP5", "CP6", "FC1", "FC2", "FC5", "FC6")
ARTIFACT = ("Fp1", "Fp2", "F7", "F8", "T7", "T8", "TP9", "TP10", "O1", "O2", "Oz", "PO9", "PO10")
TOP_FRACTION, MIN_FAITHFUL = 0.05, 10
N_SPLITS, MIN_SPLIT_HALF = 500, 0.6
N_SHUFFLES, SEED_PASSES = 500, {3: 2, 12: 9}             # three-seed participants -> how many must beat the null
N_FLIPS, ALPHA = 10_000, 0.05
CRITERIA = ("C1", "C2", "C3", "C4", "C5")


def _spearman(a, b) -> float:
    return float(np.corrcoef(rankdata(a), rankdata(b))[0, 1])


def _shuffle_null(pairs, rng) -> np.ndarray:
    """(N_SHUFFLES,) mean Spearman over the pairs (a, b) with b's electrode labels shuffled. Shuffling the ranks of b
    gives the ranks of the shuffled b, so each draw is a Pearson correlation of ranks."""
    null = np.zeros(N_SHUFFLES)
    for a, b in pairs:
        ra = rankdata(a) - (len(a) + 1) / 2
        rb = rng.permuted(np.tile(rankdata(b), (N_SHUFFLES, 1)), axis=1)
        rb -= rb.mean(1, keepdims=True)
        null += rb @ ra / (np.linalg.norm(ra) * np.linalg.norm(rb, axis=1))
    return null / len(pairs)


def _check_finite(values, subjects, what: str) -> None:
    bad = [f"P{p}" for p, v in zip(subjects, values) if not np.isfinite(v)]
    if bad:
        raise ValueError(f"non-finite {what} for {', '.join(bad)} (degenerate map?)")


def sign_flip_p(x, rng=None) -> float:
    """Two-sided p of the mean of x against 0: the share of sign flips whose absolute mean is at least the observed
    one. Every sign pattern when there are at most N_FLIPS (4096 for 12 participants), else N_FLIPS random flips.
    Raises ValueError on non-finite input (NaN would otherwise compare False everywhere and give p = 0)."""
    x = np.asarray(x, dtype=float)
    if not np.all(np.isfinite(x)):
        raise ValueError(f"sign_flip_p needs finite values, got {x.tolist()}")
    obs = abs(x.mean()) - 1e-12                           # the unflipped pattern always counts, despite rounding
    if 2 ** len(x) <= N_FLIPS:
        signs = np.array(list(itertools.product((1.0, -1.0), repeat=len(x))))
        return float(np.mean(np.abs((signs * x).mean(1)) >= obs))
    signs = rng.choice((1.0, -1.0), size=(N_FLIPS, len(x)))
    return float((1 + np.sum(np.abs((signs * x).mean(1)) >= obs)) / (N_FLIPS + 1))


def _result(value, threshold, passed, detail) -> dict:
    return {"value": value, "threshold": threshold, "passed": bool(passed), "detail": detail}


def c1_faithful(maps: dict[int, dict]) -> dict:
    """maps: participant -> its maps (methods, fractions, deletion (methods, fractions), random_deletion (fractions,)).
    Value: the number of participants whose top 5% gradient-weighted deletion beats the mean random deletion."""
    passed, parts = 0, []
    for p, m in sorted(maps.items()):
        j = int(np.flatnonzero(np.isclose(np.asarray(m["fractions"], dtype=float), TOP_FRACTION))[0])
        top, rand = float(m["deletion"][list(m["methods"]).index("grad"), j]), float(m["random_deletion"][j])
        passed += top > rand
        parts.append(f"P{p} {top:.4g} vs {rand:.4g}")
    return _result(passed, MIN_FAITHFUL, passed >= MIN_FAITHFUL,
                   f"{passed} of {len(maps)} top 5% > random; " + "; ".join(parts))


def c2_reproducible(seed0: dict[int, np.ndarray], seeds: dict[int, list[np.ndarray]], rng) -> dict:
    """seed0: participant -> the electrode map that enters the group map; seeds: three-seed participant -> its three
    seed maps. Value: the split-half reliability; the seed part is in passed and detail."""
    if len(seeds) not in SEED_PASSES:
        raise ValueError(f"C2 is defined for 3 or 12 three-seed participants, got {len(seeds)}")
    x = np.stack([seed0[p] for p in sorted(seed0)])
    half = len(x) // 2
    sb = []
    for _ in range(N_SPLITS):
        order = rng.permutation(len(x))
        r = _spearman(x[order[:half]].mean(0), x[order[half:2 * half]].mean(0))
        sb.append(2 * r / (1 + r))
    split = float(np.mean(sb))
    beat, parts = 0, []
    for p, maps in sorted(seeds.items()):
        pairs = list(itertools.combinations(maps, 2))
        obs = np.mean([_spearman(a, b) for a, b in pairs])
        q95 = float(np.percentile(_shuffle_null(pairs, rng), 95))
        beat += obs > q95
        parts.append(f"P{p} {obs:.3f} vs {q95:.3f}")
    need = SEED_PASSES[len(seeds)]
    return _result(split, MIN_SPLIT_HALF, split >= MIN_SPLIT_HALF and beat >= need,
                   f"split-half {split:.3f}; seed: {beat} of {len(seeds)} above the null (need {need}); "
                   + "; ".join(parts))


def c3_physiological(group: pd.Series, per_subject: dict[int, pd.Series], erd: pd.DataFrame, rng) -> dict:
    """group and per_subject maps indexed by electrode name; erd: the rows of reference_maps.csv. Value: the two-sided
    sign-flip p of the per-participant Spearman with the negated beta lift-off ERD; a pass also needs a positive mean."""
    beta = erd[(erd["kind"] == "erd") & (erd["band"] == "beta") & (erd["window"] == "lift_off")]
    missing = [f"P{p}" for p in sorted(per_subject) if not (beta["subject"] == f"P{p}").any()]
    if missing:
        raise ValueError(f"no beta lift-off ERD in the reference for {', '.join(missing)}")
    rho = []
    for p, m in sorted(per_subject.items()):
        ref = beta[beta["subject"] == f"P{p}"].set_index("electrode")["value"].reindex(m.index)
        if ref.isna().any():
            raise ValueError(f"P{p}: no beta lift-off ERD for electrode(s) {', '.join(ref.index[ref.isna()])}")
        rho.append(_spearman(m.to_numpy(), -ref.to_numpy()))
    _check_finite(rho, sorted(per_subject), "C3 Spearman with the ERD")
    pval = sign_flip_p(rho, rng)
    top3 = list(group.nlargest(3).index)
    in_set = all(e in SENSORIMOTOR for e in top3)
    return _result(pval, ALPHA, pval < ALPHA and np.mean(rho) > 0 and in_set,
                   f"mean rho {np.mean(rho):.3f} over {len(rho)}; top 3 {', '.join(top3)} "
                   f"({'all' if in_set else 'not all'} sensorimotor)")


def c4_artifact(group: pd.Series) -> dict:
    """Value: the share of the artifact-prone electrodes in the group map; threshold their uniform share 13/32."""
    share = float(group[list(ARTIFACT)].sum() / group.sum())
    uniform = len(ARTIFACT) / len(group)
    return _result(share, uniform, share <= uniform, f"share {share:.3f} vs uniform {uniform:.3f}")


def _mean_distance(pairs) -> float:
    return float(np.mean([1.0 - _spearman(a, b) for a, b in pairs]))


def c5_muscle_specific(per_muscle: dict[int, list[np.ndarray]]) -> dict:
    """per_muscle: three-seed participant -> one (muscles, electrodes) map per seed. Per participant: the mean
    between-muscle distance (within each seed, then over seeds) minus the mean between-seed distance (per muscle).
    With 3 participants the value is how many have a positive difference (all must); with 12 the two-sided sign-flip
    p, and a pass also needs a positive mean difference."""
    diff = []
    for p, maps in sorted(per_muscle.items()):
        muscle = np.mean([_mean_distance(itertools.combinations(m, 2)) for m in maps])
        seed = np.mean([_mean_distance(itertools.combinations([m[k] for m in maps], 2)) for k in range(len(maps[0]))])
        diff.append(muscle - seed)
    _check_finite(diff, sorted(per_muscle), "C5 distance difference")
    parts = "; ".join(f"P{p} {d:+.3f}" for p, d in zip(sorted(per_muscle), diff))
    if len(diff) == 3:
        n = int(np.sum(np.asarray(diff) > 0))
        return _result(n, 3, n == 3, f"{n} of 3 with between-muscle > between-seed distance; {parts}")
    if len(diff) == 12:
        pval = sign_flip_p(diff)
        return _result(pval, ALPHA, pval < ALPHA and np.mean(diff) > 0, f"mean difference {np.mean(diff):+.3f} over 12; {parts}")
    raise ValueError(f"C5 is defined for 3 or 12 three-seed participants, got {len(diff)}")


def stage_seeds(stage: str) -> dict:
    """seed -> participants whose lift-off maps a stage reads."""
    from .run import G0_SEEDS
    if stage == "g0":
        return {s: list(SUBJECTS) for s in G0_SEEDS}
    return {s: list(ps) for s, ps in (PAPER_SEED_PLAN if stage == "paper" else SEED_PLAN).items()}


def _shares(m: dict) -> np.ndarray:
    """The criterion map of one checkpoint: gradient-weighted, mean over muscles, scaled to sum 1."""
    x = np.asarray(m["grad_elec"], dtype=float).mean(0)
    return x / x.sum()


def evaluate(stage: str, results=CONFIG_PURE["outputs"]["results_dir"], erd_csv=ERD_CSV, seed: int = 0) -> pd.DataFrame:
    """C1 to C5 of a stage ("g0" or "g1_strict") from its lift-off map files; written to {stage dir}/criteria.csv.
    Always all 12 participants; raises FileNotFoundError when a map file is missing."""
    plan = stage_seeds(stage)
    paths = {(s, p): maps_path(results, stage, s, p, EVENT) for s, ps in plan.items() for p in ps}
    missing = [str(x) for x in paths.values() if not x.exists()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} map file(s) missing, run the maps step first: " + ", ".join(missing))
    maps = {k: load_maps(v) for k, v in paths.items()}
    by_p = {p: [maps[s, p] for s in sorted(plan) if p in plan[s]] for p in SUBJECTS}
    used = {p: ms if stage == "g0" else [maps[0, p]] for p, ms in by_p.items()}   # maps entering the group map
    three = {p: ms for p, ms in by_p.items() if len(ms) == 3}
    names = list(maps[0, 1]["electrodes"])
    odd = [str(paths[k]) for k, m in maps.items() if list(m["electrodes"]) != names]
    if odd:                                              # the maps are stacked by position below
        raise ValueError(f"electrode list differs from {paths[0, 1]}'s in: " + ", ".join(odd))
    per ={p: pd.Series(np.mean([_shares(m) for m in ms], axis=0), index=names) for p, ms in used.items()}
    group = pd.concat(per.values(), axis=1).mean(axis=1)
    faithful = {p: {"methods": ms[0]["methods"], "fractions": ms[0]["fractions"],
                    "deletion": np.mean([m["deletion"] for m in ms], axis=0),
                    "random_deletion": np.mean([m["random_deletion"] for m in ms], axis=0)} for p, ms in used.items()}
    rng = np.random.default_rng(seed)
    res = [c1_faithful(faithful),
           c2_reproducible({p: s.to_numpy() for p, s in per.items()},
                           {p: [_shares(m) for m in ms] for p, ms in three.items()}, rng),
           c3_physiological(group, per, pd.read_csv(erd_csv), rng),
           c4_artifact(group),
           c5_muscle_specific({p: [np.asarray(m["grad_elec"], dtype=float) for m in ms] for p, ms in three.items()})]
    df = pd.DataFrame([dict(criterion=c, **r) for c, r in zip(CRITERIA, res)])
    out = Path(results) / STAGE_DIRS[stage] / "criteria.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    return df


def meaningful(df: pd.DataFrame) -> bool:
    """"Meaningful interpretability": C1, C2, C3 and C4 all pass (C5 is reported only)."""
    return bool(df.set_index("criterion").loc[["C1", "C2", "C3", "C4"], "passed"].all())
