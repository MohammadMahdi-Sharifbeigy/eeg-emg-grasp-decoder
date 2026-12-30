"""Four post hoc checks for the review, from stored predictions, envelopes, features and events. No decoder is run.

Definitions, fixed before the results: docs/superpowers/specs/2026-12-27-review-checks-stored-data.md
  specific  is anything in an output specific to its muscle, once the other recorded muscles are taken out?
  timing    what does an output still follow when the average lift after LED-on and LED-off is taken out?
  null      onsets and offsets lift by lift against permuted lifts (main) and against 200 random shifts
  signs     does band power fall (brain rhythm) or rise (scalp muscles) with the output?
  hold      beta drop in the hold with a well-separated baseline

Writes paper/eeg_decoder/results/checks/review_{specific,timing,null,shifts,signs,hold}.csv

    env/Scripts/python.exe -m paper.eeg_decoder.scripts.review_checks [data | hold | null]
"""
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd

from paper.eeg_decoder.scripts import figure_data as F
from paper.eeg_decoder.scripts import led_full_lift as L
from pure_eeg import edges as E
from pure_eeg.criteria import SENSORIMOTOR
from v2.electrodes import EEG_NAMES

OUT = F.HERE / "checks"
MUSCLES, LED = F.MUSCLES, "LED timing, whole lift"
BANDS = ("theta", "alpha", "beta", "low gamma")
REGIONS = {"sensorimotor": SENSORIMOTOR, "frontal edge": ("Fp1", "Fp2", "F7", "F8"), "temporal edge": ("T7", "T8", "TP9", "TP10"),
           "occipital edge": ("O1", "O2", "Oz", "PO9", "PO10")}
MIN_LIFTS, N_RANDOM, N_SHIFTS, N_PERMUTE, AWAY_S = 8, 100, 200, 5000, 20


def corr(a, b) -> float:
    a, b = a - a.mean(), b - b.mean()
    size = np.sqrt((a @ a) * (b @ b))
    return float(a @ b / size) if size > 1e-9 else 0.0


# ---- 1 specific ----------------------------------------------------------------------------------------------------

def specific(y: np.ndarray, x: np.ndarray) -> np.ndarray:
    """(M, 4): own, other, share of variance left in envelope m, and in output m. y recorded, x outputs, both (T, M)."""
    out, m = [], y.shape[1]
    for i in range(m):
        z = np.c_[np.ones(len(y)), np.delete(y, i, axis=1)]
        left = lambda v: v - z @ np.linalg.lstsq(z, v, rcond=None)[0]
        e, o = left(y[:, i]), left(x)
        c = np.array([corr(e, o[:, k]) for k in range(m)])
        out.append((c[i], np.delete(c, i).mean(), e.var() / y[:, i].var(), o[:, i].var() / x[:, i].var()))
    return np.array(out)


# ---- 2 timing ------------------------------------------------------------------------------------------------------

def by_lift(v: np.ndarray, lifts: list) -> list:
    """[(lifts, time, M) after LED-on until LED-off, the same after LED-off until the next LED-on]; NaN where a lift has ended."""
    ok = sorted((l for l in lifts if l["led_on"] is not None and l["led_off"] is not None), key=lambda l: l["led_on"])
    on, off = (np.array([int(l[k] / 10) for l in ok]) for k in ("led_on", "led_off"))
    end = np.r_[on[1:], len(v)]
    out = []
    for a, b in ((on, off), (off, end)):
        cut = np.full((len(ok), max(b - a), v.shape[1]), np.nan)
        for i, (s, e) in enumerate(zip(a, np.minimum(b, len(v)))):
            cut[i, :e - s] = v[s:e]
        out.append(cut[:, np.isfinite(cut[:, :, 0]).sum(0) >= MIN_LIFTS])
    return out


def remainder(v, lifts, length: bool = False) -> np.ndarray:
    """(lifts, time, M): the lift minus the average lift, both parts one after the other. length: also without what the time from
    LED-on to LED-off explains at each moment (linear and squared)."""
    parts = by_lift(v, lifts)
    if not length:
        return np.concatenate([c - np.nanmean(c, axis=0) for c in parts], axis=1)
    d = np.array(sorted((l["led_on"], l["led_off"] - l["led_on"]) for l in lifts if l["led_on"] is not None and l["led_off"] is not None), float)[:, 1]
    d = (d - d.mean()) / d.std()
    z = np.c_[np.ones(len(d)), d, d ** 2]
    for c in parts:
        ok = np.isfinite(c[:, :, 0])
        for same in np.unique(ok.T, axis=0):                               # moments that the same lifts reach share one fit
            t = np.flatnonzero((ok.T == same).all(1))
            y = c[same][:, t].reshape(same.sum(), -1)
            c[np.ix_(same, t)] = (y - z[same] @ np.linalg.lstsq(z[same], y, rcond=None)[0]).reshape(same.sum(), len(t), -1)
    return np.concatenate(parts, axis=1)


def follow(a: list, b: list, pairs: list) -> np.ndarray:
    """(M,) correlation of remainder a of each lift with remainder b of the lift it is paired with; lists over the series."""
    x, y = (np.concatenate([q.reshape(-1, q.shape[-1]) for q in v]) for v in (a, [q[p] for q, p in zip(b, pairs)]))
    ok = np.isfinite(x[:, 0]) & np.isfinite(y[:, 0])
    return np.array([corr(x[ok, m], y[ok, m]) for m in range(x.shape[1])])


def neighbours(n: int, step: int) -> np.ndarray:
    i = np.arange(n) + step
    return np.where((i < 0) | (i >= n), np.arange(n) - step, i)


def timing(y: list, x: list, lifts: list, rng) -> dict:
    """y, x: remainders per series. (M,) each: same lift, a random other lift, a neighbouring lift."""
    size = [len(q) for q in y]
    return {"same": follow(y, x, [np.arange(n) for n in size]),
            "random": np.mean([follow(y, x, [_derangement(n, rng) for n in size]) for _ in range(N_RANDOM)], axis=0),
            "neighbour": np.mean([follow(y, x, [neighbours(n, s) for n in size]) for s in (-2, -1, 1, 2)], axis=0)}


def _derangement(n: int, rng) -> np.ndarray:
    while True:
        p = rng.permutation(n)
        if (p != np.arange(n)).all():
            return p


# ---- 3 null --------------------------------------------------------------------------------------------------------

def permuted(d: pd.DataFrame, draws: int, rng) -> tuple:
    """(observed, (draws,) null) of the group mean lift-by-lift r, for one edge. d: edge, edge_pred, led_off, series, lift, muscle, subject,
    seed as columns x, y, z. One permutation of the lifts of a series serves all muscles and seeds of a participant."""
    seen, null = {}, {}
    for person, g in d.groupby("subject"):
        key = {k: rng.random(draws) for k in dict.fromkeys(zip(g.series, g.lift))}
        cells_seen, cells_null = [], []
        for _, c in g.groupby(["seed", "muscle"]):
            if len(c) < E.MIN_LIFTS:
                continue
            x, y = c.x.to_numpy(), c.y.to_numpy()
            total, size = np.zeros(draws), np.sqrt((x @ x) * (y @ y))
            for s in c.series.unique():
                i = np.flatnonzero((c.series == s).to_numpy())
                order = np.argsort(np.stack([key[s, l] for l in c.lift.to_numpy()[i]]), axis=0)          # (lifts, draws)
                total += (x[i][:, None] * y[i][order]).sum(0)
            cells_seen.append((x @ y) / size), cells_null.append(total / size)
        seen[person], null[person] = np.mean(cells_seen), np.mean(cells_null, axis=0)
    return pd.Series(seen), pd.DataFrame(null)


def null_step() -> None:
    d = pd.read_csv(F.PAPER / "edge_lifts.csv")
    d = d[(d.source == F.DECODER) & (d.frac == E.PRIMARY)]
    rng, rows, cell = np.random.default_rng(0), [], ["subject", "seed", "muscle"]
    for name, edge, given in (("onset r", "onset", False), ("offset r", "offset", False), ("offset r given LED-off", "offset", True)):
        c = d[d[edge].notna() & d[f"{edge}_pred"].notna() & d.led_off.notna()].copy()
        for new, old in (("x", edge), ("y", f"{edge}_pred"), ("z", "led_off")):
            c[new] = c[old] - c.groupby(cell + ["series"])[old].transform("mean")
        if given:
            for v in ("x", "y"):
                slope = (c[v] * c.z).groupby([c[k] for k in cell]).transform("sum") / (c.z ** 2).groupby([c[k] for k in cell]).transform("sum")
                c[v] = c[v] - slope * c.z
        seen, null = permuted(c, N_PERMUTE, rng)
        group = null.mean(axis=1)
        rows += [dict(measure=name, subject=p, observed=seen[p], null_mean=null[p].mean(), null_high=null[p].quantile(.95),
                      group_null_high=group.quantile(.95), p_permutation=(1 + (group >= seen.mean()).sum()) / (1 + N_PERMUTE)) for p in seen.index]
    pd.DataFrame(rows).to_csv(OUT / "review_null.csv", index=False)


def edges_of(above: np.ndarray, led: np.ndarray, n: int) -> tuple:
    """As edges.edge_times, from the active moments; led in seconds."""
    on = np.full((len(led), above.shape[1]), np.nan)
    off = on.copy()
    for m in range(above.shape[1]):
        start, end = (v / E.FS for v in E.active_runs(above[:, m]))
        for i, t in enumerate(led):
            k = np.flatnonzero((start > t - E.BEFORE_S) & (start <= t + E.START_S))
            if len(k) and end[k[0]] - start[k[0]] <= E.MAX_RUN_S and end[k[0]] < n / E.FS:
                on[i, m], off[i, m] = start[k[0]] - t, end[k[0]] - t
    return on, off


def shifted(test: list, pred: list, shifts: np.ndarray) -> list:
    """[(shift number, muscle, onset r, offset r, offset r given LED-off, coverage)] of one seed; shifts (draws, series), 0: not moved."""
    centre = lambda v: v - np.nanmean(v)
    known = []
    for s, x in zip(test, pred):
        led, led_off = (np.array([l[k] for l in s["lifts"]]) / E.EVENT_FS for k in ("led_on", "led_off"))
        smooth = E.smooth(x)
        known.append((E.edge_times(s["emg"], s["lifts"]), smooth > E.heights(smooth, E.PRIMARY), led, led_off - led))
    rows = []
    for j, move in enumerate(shifts):
        both = [(rec, edges_of(np.roll(up, k, axis=0), led, len(up)), z) for (rec, up, led, z), k in zip(known, move)]
        for m in range(len(MUSCLES)):
            r = []
            for e in (0, 1):
                a, b, z = [], [], []
                for rec, got, wait in both:
                    ok = np.isfinite(rec[e][:, m]) & np.isfinite(got[e][:, m])
                    if ok.sum():
                        a.append(centre(rec[e][ok, m])), b.append(centre(got[e][ok, m])), z.append(centre(wait[ok]))
                a, b, z = (np.concatenate(v) if v else np.zeros(0) for v in (a, b, z))
                r.append(E._corr(a, b))
            r.append(E._corr(E._residual(a, z), E._residual(b, z)))
            rows.append((j, MUSCLES[m], *r, len(a) / sum(np.isfinite(rec[1][:, m]).sum() for rec, _, _ in both)))
    return rows


# ---- one participant -----------------------------------------------------------------------------------------------

def one(p: int) -> dict:
    data = F.tokens(p)
    test, names, person = data["tokens"]["test"], list(EEG_NAMES), f"P{p}"
    fitted, rng = L.fit_reference(data["tokens"]["train"]), np.random.default_rng(p)
    y, lifts = [s["emg"].astype(float) for s in test], [s["lifts"] for s in test]
    x = {("decoder", s): [F.prediction(p, int(t["series"]), s).astype(float) for t in test] for s in F.SEEDS} | {(LED, 0): [L.reference(t, fitted) for t in test]}
    spec, tim, sign, moved = [], [], [], []
    left, short = ([remainder(v, l, k) for v, l in zip(y, lifts)] for k in (False, True))
    whole = [np.concatenate(by_lift(v, l), axis=1) for v, l in zip(y, lifts)]
    share = np.nansum([np.nansum(q ** 2, axis=(0, 1)) for q in left], axis=0) / np.nansum([np.nansum((q - np.nanmean(q, axis=(0, 1))) ** 2, axis=(0, 1)) for q in whole], axis=0)
    shifts = np.stack([rng.integers(AWAY_S * 50, len(v) - AWAY_S * 50, N_SHIFTS) for v in y], axis=1)
    for (source, seed), pred in x.items():
        v = np.mean([specific(a, b) for a, b in zip(y, pred)], axis=0)
        spec += [(person, seed, source, m, *v[i]) for i, m in enumerate(MUSCLES)]
        for known, a in (("LED on and off", left), ("LED on and off, length", short)):
            t = timing(a, [remainder(b, l, known.endswith("length")) for b, l in zip(pred, lifts)], lifts, rng)
            tim += [(person, seed, source, known, m, *(t[k][i] for k in ("same", "random", "neighbour")), share[i]) for i, m in enumerate(MUSCLES)]
        if source == "decoder":
            moved += [(person, seed, *r) for r in shifted(test, pred, np.r_[np.zeros((1, 2), int), shifts])]
    mean = lambda v: (v / v.std(0)).mean(1)
    for what, seed, v in [("output", s, x["decoder", s]) for s in F.SEEDS] + [("recorded", 0, y)]:
        for region, electrodes in REGIONS.items():
            i = [names.index(e) for e in electrodes]
            for b, band in enumerate(BANDS):
                sign.append((person, seed, what, region, band, np.mean([corr(mean(a), s["eeg"][:, i, b].astype(float).mean(1)) for a, s in zip(v, test)])))
    r = [np.corrcoef(np.concatenate(x["decoder", s])[:, m], np.concatenate(y)[:, m])[0, 1] for s in F.SEEDS for m in range(5)]
    return dict(specific=pd.DataFrame(spec, columns=["subject", "seed", "source", "muscle", "own", "other", "left_envelope", "left_output"]),
                timing=pd.DataFrame(tim, columns=["subject", "seed", "source", "known", "muscle", "same", "random", "neighbour", "left_envelope"]),
                signs=pd.DataFrame(sign, columns=["subject", "seed", "what", "region", "band", "r"]),
                shifts=pd.DataFrame(moved, columns=["subject", "seed", "shift", "muscle", "onset r", "offset r", "offset r given LED-off", "coverage"]),
                accuracy=(person, float(np.mean(r))))


def hold_one(p: int) -> pd.DataFrame:
    from eeg_controls import reference_maps as RM
    from eeg_controls.common import cache_dir, data_dir
    from paper.eeg_decoder.scripts import beta_baseline as B
    from v2.data import load_split
    RM.BANDS, RM.WINDOWS = {"beta": RM.BANDS["beta"]}, {k: RM.WINDOWS[k] for k in ("lift_off", "hold")}
    d = pd.DataFrame([r for s in load_split(cache_dir(), p, "test", data_dir()) for r in RM.erd_rows(p, [s])])
    d = d[d.electrode.isin(SENSORIMOTOR)].astype({"series": int, "lift": int}).merge(B.gaps(p), on=["series", "lift"])
    drop = lambda q: -q.groupby(["window", "electrode"]).erd.median().groupby("window").mean()
    return pd.DataFrame({"all": drop(d), "clean": drop(d[~(d.gap < B.CLEAN)])}).rename_axis("window").reset_index().assign(subject=f"P{p}")


def main(what: str = "data") -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    if what == "null":
        return null_step()
    with Pool(4 if what == "data" else 3) as pool:
        if what == "hold":
            return pd.concat(pool.map(hold_one, F.PARTICIPANTS, chunksize=1)).to_csv(OUT / "review_hold.csv", index=False)
        found = pool.map(one, F.PARTICIPANTS, chunksize=1)
    for name in ("specific", "timing", "signs", "shifts"):
        pd.concat([f[name] for f in found]).to_csv(OUT / f"review_{name}.csv", index=False)
    print("accuracy of the loaded predictions:", round(np.mean([f["accuracy"][1] for f in found]), 4))


if __name__ == "__main__":
    main(*sys.argv[1:])
