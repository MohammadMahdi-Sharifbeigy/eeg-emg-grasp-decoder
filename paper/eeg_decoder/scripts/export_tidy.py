"""Tidy CSVs for the R figures, from the saved result tables of the EEG-only decoder (no model is run).

Writes paper/eeg_decoder/results/tidy/*.csv. Whole-series results use seed 0 and rate 500 only; the published-protocol
results are the five repeats of the full raw reproduction; the CNN-LSTM, MLP and mLR values are the published Table 2.

    env/Scripts/python.exe -m paper.eeg_decoder.scripts.export_tidy
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from pure_eeg.criteria import ARTIFACT, SENSORIMOTOR
from pure_eeg.maps import load_maps

ROOT = Path(__file__).resolve().parents[3]
RES = ROOT / "pure_eeg" / "results"
OUT = ROOT / "paper" / "eeg_decoder" / "results" / "tidy"
SUBJECTS = [f"P{p}" for p in range(1, 13)]


def _twelve(df: pd.DataFrame, what: str) -> pd.DataFrame:
    got = sorted(df["subject"].unique(), key=lambda s: int(s[1:]))
    if got != SUBJECTS:
        raise ValueError(f"{what}: expected P1..P12, got {got}")
    return df


def strict_r() -> pd.DataFrame:
    s = pd.read_csv(RES / "g1_strict" / "standard.csv")
    s = s[(s.seed == 0) & (s.rate == 500)][["subject", "muscle", "r", "vaf"]]
    n = pd.read_csv(RES / "g1_strict" / "nulls.csv")
    n = n[n.seed == 0][["subject", "muscle", "E_r_shuffle_mean", "E_r_shuffle_sd"]]
    return _twelve(s.merge(n, on=["subject", "muscle"]), "strict r")


def tracks() -> pd.DataFrame:
    """Per participant: decoder, cue ridge and event ridge, whole series and published protocol (mean over muscles)."""
    c = pd.read_csv(RES / "g1_strict" / "comparison.csv")
    c = c[c.seed == 0]
    whole = pd.DataFrame({"subject": c.subject, "protocol": "whole", "decoder": c.pure_r, "cue": c.cue_r,
                          "event": c.phase_r})
    t = pd.read_csv(RES / "protocol_A" / "timing.csv")
    t = t[t.gap_s == 0.0].groupby(["subject", "variant"])["cc"].mean().unstack().reset_index()
    m = pd.read_csv(RES / "protocol_A" / "model.csv").groupby("subject")["cc"].mean().rename("decoder").reset_index()
    pub = m.merge(t.rename(columns={"phase": "event"}), on="subject").assign(protocol="published")
    both = pd.concat([whole, pub[["subject", "protocol", "decoder", "cue", "event"]]], ignore_index=True)
    return _twelve(both, "tracks")


def published() -> pd.DataFrame:
    """CC per participant and muscle: decoder (mean over repeats), our mLR, and their three models (Table 2)."""
    m = pd.read_csv(RES / "protocol_A" / "model.csv").groupby(["subject", "muscle"])["cc"].mean().reset_index()
    ours = m.assign(model="Decoder")
    lr = pd.read_csv(RES / "protocol_A" / "mlr.csv").groupby(["subject", "muscle"])["cc"].mean().reset_index()
    ours = pd.concat([ours, lr.assign(model="mLR (ours)")])
    t2 = pd.read_csv(ROOT / "pure_eeg" / "amiri2025_table2.csv")
    t2 = t2[t2.participant.astype(str).str.fullmatch(r"\d+")]
    t2 = t2.assign(subject="P" + t2.participant.astype(str), cc=t2.cc_mean,
                   model=t2.method.replace({"mLR": "mLR (published)"}))[["subject", "muscle", "cc", "model"]]
    t2["muscle"] = t2.muscle.replace({"B": "BR", "CED": "ED"})
    out = pd.concat([ours, t2], ignore_index=True)
    return _twelve(out, "published")


def swap() -> pd.DataFrame:
    s = pd.read_csv(RES / "g1_strict" / "phase_swap.csv")
    s = s[s.seed == 0][["subject", "muscle", "r_true", "r_swap"]]
    return _twelve(s, "swap")


def maps() -> dict[str, pd.DataFrame]:
    import mne
    names = None
    shares, rho, dele, shuf = {}, [], [], []
    erd = pd.read_csv(ROOT / "eeg_controls" / "results" / "reference" / "reference_maps.csv")
    erd = erd[(erd.kind == "erd") & (erd.band == "beta") & (erd.window == "lift_off")]
    for p in range(1, 13):
        m = load_maps(RES / "g1_strict" / "interp" / "maps" / f"s0_P{p}_lift_off.npz")
        names = names or list(m["electrodes"])
        g = np.asarray(m["grad_elec"], float).mean(0)
        r = np.asarray(m["rollout_elec"], float)
        shares[p] = (g / g.sum(), r / r.sum())
        e = erd[erd.subject == f"P{p}"].set_index("electrode")["value"].reindex(names).to_numpy()
        rho.append(spearmanr(shares[p][0], -e)[0])
        for k, meth in enumerate(m["methods"]):
            for f, v in zip(m["fractions"], m["deletion"][k]):
                dele.append((p, meth, f, v, m["random_deletion"][list(m["fractions"]).index(f)]))
        shuf += [(p, k, v) for k, v in m["shuffle_rho"].items()]
    grp = np.mean([shares[p][0] for p in shares], axis=0)
    grr = np.mean([shares[p][1] for p in shares], axis=0)
    erd_g = -erd.groupby("electrode")["value"].mean().reindex(names).to_numpy()
    mont = mne.channels.make_standard_montage("standard_1005").get_positions()["ch_pos"]
    xyz = np.array([mont[n] for n in names])
    theta = np.arccos(xyz[:, 2] / np.linalg.norm(xyz, axis=1))
    phi = np.arctan2(xyz[:, 1], xyz[:, 0])                         # nose along +y in MNE head coordinates
    rad = theta / theta.max() * 0.92
    xy = pd.DataFrame({"name": names, "x": rad * np.cos(phi), "y": rad * np.sin(phi),
                       "sensorimotor": [n in SENSORIMOTOR for n in names], "artifact": [n in ARTIFACT for n in names]})
    return {
        "electrode_xy": xy,
        "group_maps": pd.DataFrame({"name": names, "grad": grp, "rollout": grr, "erd": erd_g}),
        "c3_rho": pd.DataFrame({"subject": SUBJECTS, "rho": rho}),
        "deletion": pd.DataFrame(dele, columns=["p", "method", "fraction", "top", "random"]),
        "shuffle": pd.DataFrame(shuf, columns=["p", "method", "rho"]),
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    tables = {"strict_r": strict_r(), "tracks": tracks(), "published": published(), "swap": swap(), **maps()}
    for k, df in tables.items():
        df.to_csv(OUT / f"{k}.csv", index=False)
        print(f"{k}: {len(df)} rows")


if __name__ == "__main__":
    main()
