"""The two small analyses of the Discussion. Saved predictions and tables only, nothing is trained.

matrix   Section 4.2, descriptive: how well does the output for one muscle fit the envelope of every muscle? Pearson r
         over the two test series joined together, for each decoder; and the same between the recorded envelopes, because
         the muscles work together. -> muscle_matrix.csv: subject, seed (-1 for recorded), output, envelope, r
beta     Section 4.5, exploratory: accuracy of a participant (r, muscles then seeds averaged) against the drop of beta
         power in the second before lift-off over the 11 sensorimotor electrodes, both from the 62 test lifts.
         -> beta_and_accuracy.csv: subject, r, beta_drop, and for comparison beta_drop_all_lifts (all 294 lifts) and
         beta_drop_other (the other 21 electrodes, test lifts). The correlations are computed in numbers.py.

    env/Scripts/python.exe -m paper.eeg_decoder.scripts.small_analyses --step matrix,beta
"""
import argparse
from multiprocessing import Pool

import numpy as np
import pandas as pd

from paper.eeg_decoder.scripts import figure_data as F
from pure_eeg.criteria import SENSORIMOTOR

CHECKS = F.HERE / "checks"


def cross(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """(5, 5) Pearson r: row = column of a, column = column of b."""
    z = lambda x: (x - x.mean(0)) / x.std(0)
    return z(a).T @ z(b) / len(a)


def matrices(p: int) -> list:
    test = F.tokens(p)["tokens"]["test"]
    y = np.concatenate([t["emg"] for t in test]).astype(float)
    rows = []
    for seed in (-1, *F.SEEDS):
        x = y if seed == -1 else np.concatenate([F.prediction(p, int(t["series"]), seed) for t in test]).astype(float)
        m = cross(x, y)
        rows += [(f"P{p}", seed, a, b, m[i, j]) for i, a in enumerate(F.MUSCLES) for j, b in enumerate(F.MUSCLES)]
    return rows


def step_matrix() -> None:
    with Pool(3) as pool:
        d = pd.DataFrame([r for rows in pool.map(matrices, F.PARTICIPANTS) for r in rows], columns=["subject", "seed", "output", "envelope", "r"])
    d.to_csv(CHECKS / "muscle_matrix.csv", index=False)
    print(f"muscle_matrix.csv: {len(d)} rows")


def step_beta() -> None:
    acc = pd.read_csv(F.PAPER / "accuracy.csv").groupby(["subject", "seed"]).r.mean().groupby("subject").mean()
    beta = pd.read_csv(CHECKS / "beta_drop.csv")
    near = beta[beta.name.isin(SENSORIMOTOR)].groupby("subject")
    if (near.size() != len(SENSORIMOTOR)).any():
        raise ValueError("a sensorimotor electrode is missing")
    d = pd.DataFrame({"r": acc, "beta_drop": near.test.mean(), "beta_drop_all_lifts": near["all"].mean(),
                      "beta_drop_other": beta[~beta.name.isin(SENSORIMOTOR)].groupby("subject").test.mean()}).loc[[f"P{p}" for p in F.PARTICIPANTS]]
    d.rename_axis("subject").reset_index().to_csv(CHECKS / "beta_and_accuracy.csv", index=False)
    print(f"beta_and_accuracy.csv: {len(d)} participants")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--step", default="matrix,beta")
    for name in ap.parse_args(argv).step.split(","):
        {"matrix": step_matrix, "beta": step_beta}[name]()


if __name__ == "__main__":
    main()
