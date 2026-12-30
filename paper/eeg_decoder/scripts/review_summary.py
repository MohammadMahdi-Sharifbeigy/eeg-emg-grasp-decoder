"""Group values of the review checks (scripts/review_checks.py): mean, 95% bootstrap interval over participants, participants above, Wilcoxon p.

Writes paper/eeg_decoder/results/checks/review_summary.csv

    env/Scripts/python.exe -m paper.eeg_decoder.scripts.review_summary
"""
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from paper.eeg_decoder.scripts.review_checks import BANDS, LED, OUT, REGIONS

PEOPLE = [f"P{i}" for i in range(1, 13)]


def person(d: pd.DataFrame, col: str) -> pd.Series:
    """Muscles averaged, then seeds."""
    return d.groupby(["subject", "seed"])[col].mean().groupby("subject").mean().loc[PEOPLE]


def main() -> None:
    rng, rows = np.random.default_rng(0), []
    draws = rng.integers(0, 12, (10_000, 12))

    def add(check, what, a, b=0.):
        """a against b (a number or another series of the same people)."""
        a = a.to_numpy(); d = a - (b if np.isscalar(b) else b.to_numpy())
        low, high = np.percentile(d[draws].mean(1), [2.5, 97.5])
        rows.append(dict(check=check, what=what, mean=a.mean(), against=np.mean(b if np.isscalar(b) else b.to_numpy()), difference=d.mean(), low=low, high=high, above=int((d > 0).sum()), p=wilcoxon(d).pvalue))

    s, t, sh, g = (pd.read_csv(OUT / f"review_{n}.csv") for n in ("specific", "timing", "shifts", "signs"))
    dec, led = (s[s.source == k] for k in ("decoder", LED))
    gain = lambda d: person(d.assign(v=d.own - d.other), "v")
    add("specific", "decoder: own against other", person(dec, "own"), person(dec, "other"))
    add("specific", "LED timing: own against other", person(led, "own"), person(led, "other"))
    add("specific", "own minus other: decoder against LED timing", gain(dec), gain(led))
    add("specific", "share of variance left in the envelope", person(dec, "left_envelope")), add("specific", "share of variance left in the output", person(dec, "left_output"))
    for m in ("AD", "BR", "FD", "ED", "FDI"):
        add("specific", f"decoder, {m}: own against other", person(dec[dec.muscle == m], "own"), person(dec[dec.muscle == m], "other"))
    for known, k in t.groupby("known"):
        for name, d in (("decoder", k[k.source == "decoder"]), ("LED timing", k[k.source == LED])):
            for null in ("random", "neighbour"):
                add("timing", f"{known} known; {name}: same lift against {null} lift", person(d, "same"), person(d, null))
    d = t[(t.source == "decoder") & (t.known == "LED on and off, length")]
    add("timing", "decoder: neighbouring against random lift", person(d, "neighbour"), person(d, "random")), add("timing", "share of variance left in the envelope", person(d, "left_envelope"))
    for m in ("onset r", "offset r", "offset r given LED-off"):
        add("shifts", f"{m}: observed against the mean of 200 shifts", person(sh[sh["shift"] == 0], m), person(sh[sh["shift"] > 0], m))
        by = sh.groupby(["shift", "subject", "seed"])[m].mean().groupby(["shift", "subject"]).mean().groupby("shift").mean()
        rows.append(dict(check="shifts", what=f"{m}: share of shifts at or above the observed value", mean=(1 + (by[1:] >= by[0]).sum()) / len(by)))
    add("shifts", "coverage: observed against shifts", person(sh[sh["shift"] == 0], "coverage"), person(sh[sh["shift"] > 0], "coverage"))
    rows.append(dict(check="shifts", what="share of shifted cells without a value", mean=sh[sh["shift"] > 0]["offset r"].isna().mean()))
    for what in ("output", "recorded"):
        for region in REGIONS:
            for band in BANDS[1:]:
                add("signs", f"{what}, {region}, {band}", person(g[(g.what == what) & (g.region == region) & (g.band == band)], "r"))
    pd.DataFrame(rows).to_csv(OUT / "review_summary.csv", index=False)


if __name__ == "__main__":
    main()
