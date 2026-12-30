"""Robustness of the beta drop: is the baseline far enough from the previous lift?

The baseline is the second from 2 to 1 s before the hand starts. Beta power rises for about a second after a movement
ends, and the rests between lifts are short, so a baseline can hold the end of the previous lift or its rebound. This check
measures the gap between the end of the previous movement and the start of the baseline for every test lift, and repeats the
beta maps with the lifts whose gap is at least 1.5 s ("clean"; the first lift of a series counts as clean). Post hoc,
decided on 2026-12-27; Figure 4, Figure S2 and rule C3 keep the baseline as it was fixed. Nothing is trained.

Writes to paper/eeg_decoder/results/checks/:
  lift_gaps.csv      subject, series, lift, gap (s; empty for the first lift of a series)
  beta_baseline.csv  subject, name, test (all 62 test lifts), clean (drop in %), n_clean
  beta_baseline_match.csv  subject, map (test, clean, and the odd and even test lifts: about as many lifts as clean, any
                           baseline, to show what fewer lifts do by themselves), rho (Spearman with the attention of seed 0, as in rule C3),
                           match (hot-spot match with the mean map of the seeds, as in Figure S2), shift, chance

    env/Scripts/python.exe -m paper.eeg_decoder.scripts.beta_baseline
"""
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from eeg_controls import reference_maps as RM
from eeg_controls.common import cache_dir, data_dir
from v2.data import load_split

from paper.eeg_decoder.scripts import figure_data as F

CHECKS, CLEAN = F.HERE / "checks", 1.5


def gaps(p: int) -> pd.DataFrame:
    rows = []
    for t in F.tokens(p)["tokens"]["test"]:
        before = None
        for x in sorted(t["lifts"], key=lambda x: x["led_on"]):
            rows.append((f"P{p}", int(t["series"]), int(x["lift"]), np.nan if before is None else (x["hand_start"] - before) / 500 + RM.BASELINE[1]))
            before = x["hand_stop"]
    return pd.DataFrame(rows, columns=["subject", "series", "lift", "gap"])


def one(p: int) -> tuple:
    RM.BANDS, RM.WINDOWS = {"beta": RM.BANDS["beta"]}, {"lift_off": RM.WINDOWS["lift_off"]}         # only what is needed
    d = pd.DataFrame([r for s in load_split(cache_dir(), p, "test", data_dir()) for r in RM.erd_rows(p, [s])])
    g = gaps(p)
    d = d.astype({"series": int, "lift": int}).merge(g, on=["series", "lift"])
    clean = d[~(d.gap < CLEAN)]
    drop = lambda x: -x.groupby("electrode").erd.median()
    return g, pd.DataFrame({"test": drop(d), "clean": drop(clean)}).assign(subject=f"P{p}", n_clean=clean.groupby("electrode").size()).rename_axis("name").reset_index()


def main() -> None:
    people = [f"P{p}" for p in F.PARTICIPANTS]
    att = pd.read_csv(F.OUT / "fs_maps.csv").pivot_table(index="subject", columns=["seed", "name"], values="att").loc[people]
    names = list(att[0].columns)
    xy = F.positions().set_index("name").loc[names, ["x", "y"]].to_numpy()
    with Pool(3) as pool:
        found = pool.map(one, F.PARTICIPANTS, chunksize=1)
        d = pd.concat([b for _, b in found], ignore_index=True)
        stored = d.merge(pd.read_csv(CHECKS / "beta_drop.csv")[["subject", "name", "test", "test_odd", "test_even"]], on=["subject", "name"], suffixes=("", "_stored"))
        if len(stored) != 384 or not np.allclose(stored.test, stored.test_stored, atol=1e-6):
            raise ValueError("the test-lift maps differ from the stored ones")
        mean, rows = att.T.groupby("name").mean().T[names], []
        for kind in ("test", "clean", "test_odd", "test_even"):
            b = stored.pivot(index="subject", columns="name", values=kind).loc[people, names]
            moved = pd.DataFrame(pool.map(F.shift_and_chance, [(mean.loc[s].to_numpy(), b.loc[s].to_numpy(), xy) for s in people], 1), columns=["shift", "chance"])
            rows.append(moved.assign(subject=people, map=kind, rho=[spearmanr(att[0].loc[s], b.loc[s])[0] for s in people], match=1 - moved["shift"] / moved.chance))
    CHECKS.mkdir(parents=True, exist_ok=True)
    pd.concat([g for g, _ in found]).to_csv(CHECKS / "lift_gaps.csv", index=False)
    d[["subject", "name", "test", "clean", "n_clean"]].to_csv(CHECKS / "beta_baseline.csv", index=False)
    m = pd.concat(rows)[["subject", "map", "rho", "match", "shift", "chance"]]
    m.to_csv(CHECKS / "beta_baseline_match.csv", index=False)
    print(m.groupby("map")[["rho", "match"]].mean().round(3))


if __name__ == "__main__":
    main()
