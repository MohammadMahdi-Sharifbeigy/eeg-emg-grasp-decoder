"""The drop of beta power before lift-off, per participant and electrode, from the test lifts only and from all lifts.

The attention maps average the test lifts of a participant; the reference maps used so far
(eeg_controls/results/reference/reference_maps.csv, rule C3) take the median over the lifts of all nine series. This script
computes both with the same code (eeg_controls.reference_maps.erd_rows: beta 13 to 30 Hz, second before lift-off against
2 to 1 s before the hand starts, median over lifts), checks that the all-lift maps equal the stored ones, and splits the
test lifts in two halves to show how stable 62 lifts are. Nothing is trained.

Writes paper/eeg_decoder/results/checks/beta_drop.csv: subject, name, all, test, test_odd, test_even (drop in %, positive =
less beta power), n_all, n_test.

    env/Scripts/python.exe -m paper.eeg_decoder.scripts.beta_drop
"""
from multiprocessing import Pool

import numpy as np
import pandas as pd

from eeg_controls import reference_maps as RM
from eeg_controls.common import cache_dir, data_dir
from v2.data import load_split

from paper.eeg_decoder.scripts import figure_data as F

OUT = F.HERE / "checks" / "beta_drop.csv"


def one(p: int) -> pd.DataFrame:
    RM.BANDS, RM.WINDOWS = {"beta": RM.BANDS["beta"]}, {"lift_off": RM.WINDOWS["lift_off"]}         # only what is needed
    rows = []
    for split in ("train", "val", "test"):
        for series in load_split(cache_dir(), p, split, data_dir()):
            rows += [dict(r, split=split) for r in RM.erd_rows(p, [series])]
    d = pd.DataFrame(rows)
    drop = lambda x: -x.groupby("electrode").erd.median()
    test = d[d.split == "test"]
    order = {k: i for i, k in enumerate(sorted(set(zip(test.series, test.lift))))}
    odd = np.array([order[k] % 2 == 1 for k in zip(test.series, test.lift)])
    out = pd.DataFrame({"all": drop(d), "test": drop(test), "test_odd": drop(test[odd]), "test_even": drop(test[~odd])})
    return out.assign(subject=f"P{p}", n_all=d.groupby("electrode").size(), n_test=test.groupby("electrode").size()).rename_axis("name").reset_index()


def main() -> None:
    with Pool(2) as pool:
        d = pd.concat(pool.map(one, F.PARTICIPANTS, chunksize=1), ignore_index=True)
    stored = pd.read_csv(F.ROOT / "eeg_controls/results/reference/reference_maps.csv").query("kind == 'erd' and band == 'beta' and window == 'lift_off'")
    both = d.merge(stored.rename(columns={"electrode": "name"})[["subject", "name", "value", "n"]], on=["subject", "name"])
    if len(both) != 384 or not np.allclose(both["all"], -both["value"], atol=1e-6) or not (both.n == both.n_all).all():
        raise ValueError("the all-lift maps differ from the stored reference maps")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    d[["subject", "name", "all", "test", "test_odd", "test_even", "n_all", "n_test"]].to_csv(OUT, index=False)
    print(f"all-lift maps equal the stored ones; lifts per participant: all {sorted(d.n_all.unique())}, test {sorted(d.n_test.unique())}")


if __name__ == "__main__":
    main()
