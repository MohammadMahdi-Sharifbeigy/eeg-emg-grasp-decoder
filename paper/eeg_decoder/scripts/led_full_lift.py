"""Two checks behind the wording of the paper. Nothing is trained; saved predictions and recorded envelopes only.

1. A reference that knows only the LED time but covers the whole lift: the average training envelope at each moment from 0
   to 8 s after the latest LED-on; before the first LED and later than 8 s, the average of those remaining moments.
2. Does the decoder follow how strongly a muscle works? Mean envelope of the hold (lift-off to put-down) lift by lift,
   decoded against recorded, series means removed; null: the prediction moved by half the series.

Writes paper/eeg_decoder/results/checks/led_full_lift.csv, one row per participant, muscle, seed, source and measure:
  r            correlation over the two test series joined together (as in accuracy.csv)
  r_apart      correlation inside each test series, then averaged (no difference between the series can help)
  r_apart_mix  the same for a weighted sum of the LED reference and the decoder; its three weights come from one test
               series and are scored on the other, both ways
  balanced_accuracy  active or at rest at half height (as in activity.csv)
  cc           correlation on the published EMG target (as in amiri.csv)
  hold_level   lift-by-lift correlation of the hold level

    env/Scripts/python.exe -m paper.eeg_decoder.scripts.led_full_lift
"""
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt
from scipy.stats import wilcoxon

from paper.eeg_decoder.scripts import figure_data as F
from pure_eeg import edges as E
from pure_eeg.features import strict_data
from pure_eeg.protocol import their_metrics

OUT = F.HERE / "checks" / "led_full_lift.csv"
LENGTH_S = 8.0
LED, DECODER, NULL, MIX = "LED time, whole lift", "decoder", "decoder moved in time", "LED time and decoder"


def since_led(series: dict) -> np.ndarray:
    """Moments (50 per second) since the latest LED-on, -1 before the first."""
    out = np.full(len(series["emg"]), -1)
    led = sorted(int(lift["led_on"] / 10) for lift in series["lifts"] if lift.get("led_on") is not None)
    for a, b in zip(led, led[1:] + [len(out)]):
        out[a:b] = np.arange(b - a)
    return out


def fit_reference(train: list) -> tuple:
    n = int(LENGTH_S * E.FS)
    total, count, rest = np.zeros((n, 5)), np.zeros(n), []
    for s in train:
        k = since_led(s)
        inside = (k >= 0) & (k < n)
        np.add.at(total, k[inside], s["emg"][inside])
        np.add.at(count, k[inside], 1)
        rest.append(s["emg"][~inside])
    return total / np.maximum(count, 1)[:, None], np.concatenate(rest).mean(0)


def reference(series: dict, fitted: tuple) -> np.ndarray:
    curve, rest = fitted
    k = since_led(series)
    return np.where(((k >= 0) & (k < len(curve)))[:, None], curve[np.clip(k, 0, len(curve) - 1)], rest)


def r(a, b) -> np.ndarray:
    return np.array([np.corrcoef(a[:, m], b[:, m])[0, 1] for m in range(a.shape[1])])


def hold_level(pred: list, test: list) -> np.ndarray:
    a, b = [], []
    for x, s in zip(pred, test):
        hold = [(l["lift_off"] // 10, l["replace"] // 10) for l in s["lifts"] if l["lift_off"] is not None and l["replace"] is not None]
        level = [np.array([v[i:j].mean(0) for i, j in hold]) for v in (x, s["emg"])]
        a.append(level[0] - level[0].mean(0)), b.append(level[1] - level[1].mean(0))
    return r(np.concatenate(a), np.concatenate(b))


def one(p: int) -> pd.DataFrame:
    tokens = F.tokens(p)["tokens"]
    test, fitted = tokens["test"], fit_reference(tokens["train"])
    y, led = [s["emg"] for s in test], [reference(s, fitted) for s in test]
    target = strict_data(p, results=F.RES)
    target = {int(s): target["emg"][a:b] for s, (a, b) in zip(target["series"], target["series_bounds"])}
    sos, rows = butter(4, 0.7, btype="low", fs=E.FS, output="sos"), []

    def cc(pred):                                                   # as pure_eeg.paper scores the decoder on the published target
        x = [sosfiltfilt(sos, a, axis=0)[::5] for a in pred]
        t = [target[int(s["series"])] for s in test]
        n = [min(len(a), len(b)) for a, b in zip(x, t)]
        return their_metrics(np.concatenate([b[:k] for b, k in zip(t, n)]), np.concatenate([a[:k] for a, k in zip(x, n)]))["cc"]

    def add(source, seed, measure, values):
        rows.extend((f"P{p}", m, seed, source, measure, float(v)) for m, v in zip(F.MUSCLES, values))

    for source, seed, pred in [(LED, 0, led)] + [(DECODER, s, [F.prediction(p, int(t["series"]), s) for t in test]) for s in F.SEEDS]:
        add(source, seed, "r", r(np.concatenate(pred), np.concatenate(y)))
        add(source, seed, "r_apart", np.mean([r(a, b) for a, b in zip(pred, y)], axis=0))
        add(source, seed, "balanced_accuracy", np.mean([E.balanced_accuracy(b, a) for a, b in zip(pred, y)], axis=0))
        add(source, seed, "cc", cc(pred))
        if source == LED:
            continue
        add(source, seed, "hold_level", hold_level(pred, test))
        add(NULL, seed, "hold_level", hold_level([np.roll(a, len(a) // 2, axis=0) for a in pred], test))
        mixed = []
        for i, j in ((0, 1), (1, 0)):
            out = np.empty_like(y[j])
            for m in range(5):
                x = lambda k: np.c_[led[k][:, m], pred[k][:, m], np.ones(len(y[k]))]
                out[:, m] = x(j) @ np.linalg.lstsq(x(i), y[i][:, m], rcond=None)[0]
            mixed.append(r(out, y[j]))
        add(MIX, seed, "r_apart_mix", np.mean(mixed, axis=0))
    return pd.DataFrame(rows, columns=["subject", "muscle", "seed", "source", "measure", "value"])


def main() -> None:
    with Pool(4) as pool:
        d = pd.concat(pool.map(one, F.PARTICIPANTS), ignore_index=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    d.to_csv(OUT, index=False)
    mean = d.groupby(["measure", "source", "subject", "seed"]).value.mean().groupby(["measure", "source", "subject"]).mean()

    def show(measure, a, b, measure_b=None):
        x, y = mean[measure, a], mean[measure_b or measure, b]
        print(f"{measure:18s} {a}: {x.mean():.3f}   {b}: {y.mean():.3f}   first higher in {(x > y).sum()} of 12, p {wilcoxon(x, y.loc[x.index]).pvalue:.4f}")

    for m in ("r", "r_apart", "balanced_accuracy", "cc"):
        show(m, LED, DECODER)
    show("r_apart_mix", MIX, LED, "r_apart")
    show("hold_level", DECODER, NULL)


if __name__ == "__main__":
    main()
