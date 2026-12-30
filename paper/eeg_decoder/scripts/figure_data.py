"""Every number the R figures draw, small CSVs in paper/eeg_decoder/results/figures/.

Tables with a `view` column hold the same panel for "all seeds" (each participant is first averaged over its seeds) and
for one seed ("seed 0", and "seed 1", "seed 2" once they exist for all 12 participants). Tables named fs_* keep every
participant and seed apart, for the supplement.

Reads the final tables in pure_eeg/results/paper/ when all 36 runs are in (summary.csv says complete). Until then it uses
the stored results of the runs that exist; status.csv says how many, and the figures carry a preview stamp. Nothing is
trained and no model is run. To bring in newly trained runs while others still train, run these in order (each skips what
it has already made for a checkpoint; the first needs the participants of the new runs):

    env/Scripts/python.exe -m pure_eeg.paper --step "accuracy,onset_offset,maps" --participants "1,3"
    env/Scripts/python.exe -m paper.eeg_decoder.scripts.export_layers
    env/Scripts/python.exe -m paper.eeg_decoder.scripts.figure_data
    Rscript paper/eeg_decoder/figures/run_all.R
"""
import pickle
from itertools import combinations
from multiprocessing import Pool
from pathlib import Path

import mne
import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt
from scipy.optimize import linprog
from scipy.stats import rankdata

from pure_eeg import edges as E
from pure_eeg.retrain import losses
from pure_eeg.criteria import ARTIFACT, SENSORIMOTOR
from pure_eeg.maps import load_maps
from v2.electrodes import EEG_NAMES

ROOT = Path(__file__).resolve().parents[3]
RES = ROOT / "pure_eeg" / "results"
PAPER = RES / "paper"                                # written by main_eeg_decoder.ipynb
HERE = ROOT / "paper" / "eeg_decoder" / "results"
OUT = HERE / "figures"
MUSCLES = ["AD", "BR", "FD", "ED", "FDI"]
PARTICIPANTS, SEEDS = range(1, 13), (0, 1, 2)
PERSON = 4                                          # every one-person example (Figures 1, 2a, 3a): the user's choice, not a typical participant
DECODER, DELAY, NULL = "decoder", "fixed delay after LED", "decoder moved in time"          # as in pure_eeg.paper


def share(x):
    return x / x.sum()


def tokens(p: int) -> dict:
    with open(RES / "data" / "cache" / f"P{p}.pkl", "rb") as f:
        return pickle.load(f)["data"]


def is_complete() -> bool:
    f = PAPER / "summary.csv"
    return f.exists() and bool(pd.read_csv(f)["complete"].all())


def map_file(seed: int, p: int):
    """The lift-off map file of one run (the paper stage first, then the earlier stage), or None."""
    files = [RES / stage / "interp" / "maps" / f"s{seed}_P{p}_lift_off.npz" for stage in ("paper", "g1_strict")]
    return next((f for f in files if f.exists()), None)


def prediction_file(seed: int, p: int):
    files = [folder / "predictions" / f"s{seed}_P{p}.npz" for folder in (PAPER, HERE)]
    return next((f for f in files if f.exists()), None)


def prediction(p: int, series: int, seed: int) -> np.ndarray:
    """(T, 5) decoded envelope at 50 Hz of one run; seed 0 falls back to its exported trace."""
    f = prediction_file(seed, p)
    if f is not None:
        with np.load(f) as z:
            return z[str(series)]
    t = pd.read_csv(HERE / "traces" / f"P{p}_S{series:02d}_traces.csv")
    return np.stack([t[t.muscle == m].pred.to_numpy() for m in MUSCLES], axis=1)


def stored_accuracy() -> pd.DataFrame:
    """r, VAF, shuffle null and trial swap of every scored run while others still train: the earlier stage, then the
    per-run files that `pure_eeg.paper --step accuracy` keeps in results/paper/runs/."""
    g, keys = RES / "g1_strict", ["subject", "seed", "muscle"]
    acc = pd.read_csv(g / "standard.csv").query("rate == 500")[keys + ["r", "vaf"]]
    acc = acc.merge(pd.read_csv(g / "nulls.csv")[keys + ["E_r_shuffle_mean"]].rename(columns={"E_r_shuffle_mean": "r_null"}), on=keys)
    acc = acc.merge(pd.read_csv(g / "phase_swap.csv")[keys + ["r_swap"]], on=keys)
    have, new = set(zip(acc.seed, acc.subject)), [pd.read_csv(f)[list(acc.columns)] for f in sorted((PAPER / "runs").glob("accuracy_s*_P*.csv"))]
    return pd.concat([acc, *(d for d in new if (d.seed[0], d.subject[0]) not in have)], ignore_index=True)


def not_used_yet(runs: list, scored: set) -> list:
    """Trained runs (they have a layer file) that the figures leave out, with what is missing."""
    out = []
    for f in sorted((HERE / "layers").glob("s*_P*.npz")):
        s, p = (int(x[1:]) for x in f.stem.split("_"))
        if (s, p) not in runs:
            lost = [n for n, ok in (("accuracy", (s, f"P{p}") in scored), ("predictions", prediction_file(s, p)), ("map", map_file(s, p))) if not ok]
            out.append((s, p, " and ".join([", ".join(lost[:-1]), lost[-1]]) if len(lost) > 1 else lost[0]))
    return out


def available_runs(complete: bool) -> list:
    """(seed, participant) of the runs whose accuracy, maps, layers and predictions all exist."""
    acc = pd.read_csv(PAPER / "accuracy.csv") if complete else stored_accuracy()
    scored = set(zip(acc.seed, acc.subject))
    runs = [(s, p) for s in SEEDS for p in PARTICIPANTS if (s, f"P{p}") in scored and map_file(s, p) is not None]
    missing = [(s, p) for s, p in runs if not (HERE / "layers" / f"s{s}_P{p}.npz").exists()]
    if missing:
        raise SystemExit("attention per layer is missing for " + ", ".join(f"seed {s} P{p}" for s, p in missing)
                         + "; run: env/Scripts/python.exe -m paper.eeg_decoder.scripts.export_layers")
    runs = [(s, p) for s, p in runs if s == 0 or prediction_file(s, p) is not None]
    waiting = not_used_yet(runs, scored)
    for s, p, lost in waiting:
        print(f"not used yet: seed {s} P{p} has no {lost}")
    if waiting:
        print("to add them: env/Scripts/python.exe -m pure_eeg.paper --step \"accuracy,onset_offset,maps\" --participants \"" + ",".join(str(p) for p in sorted({p for _, p, _ in waiting})) + "\"")
    return runs


class Runs:
    """Which seeds each participant has, and the views the figures can show."""

    def __init__(self, runs):
        self.runs = list(runs)
        self.seeds = {p: [s for s, q in self.runs if q == p] for p in PARTICIPANTS}
        self.full = [p for p in PARTICIPANTS if len(self.seeds[p]) == len(SEEDS)]           # participants with every seed
        one = [s for s in SEEDS if all(s in self.seeds[p] for p in PARTICIPANTS)]
        self.views = {"all seeds": SEEDS, **{f"seed {s}": (s,) for s in one}}

    def of(self, p: int, seeds) -> list:
        return [s for s in self.seeds[p] if s in seeds]

    def per_view(self, build) -> pd.DataFrame:
        return pd.concat([build(seeds).assign(view=name) for name, seeds in self.views.items()], ignore_index=True)


# ---- tables with the columns of pure_eeg.paper, from the runs that exist --------------------------------------------

def _one_participant(job: tuple) -> tuple:
    """Onset, offset, activity and CC on the published target of one participant, as pure_eeg.paper computes them."""
    from pure_eeg.features import strict_data
    from pure_eeg.protocol import their_metrics
    p, seeds = job
    d, lifts, activity, cc = tokens(p), [], [], []
    delays = E.fixed_delays(d["tokens"]["train"])
    timing = {name: np.load(ROOT / "results/v3/step2_timing_baselines/cache" / f"P{p}_{v}_h0ms.npz")
              for v, name in (("cue", "cue timing"), ("phase", "event timing"))}
    pred = {(s, int(t["series"])): prediction(p, int(t["series"]), s) for s in seeds for t in d["tokens"]["test"]}
    for i, t in enumerate(d["tokens"]["test"]):
        k = int(t["series"])
        sources = [(DELAY, 0, None)] + [(name, 0, z[f"y_tok_{i}"]) for name, z in timing.items()]
        sources += [(n, s, f(pred[s, k])) for s in seeds for n, f in ((DECODER, lambda y: y), (NULL, E.null_prediction))]
        for source, seed, y in sources:
            tag = dict(subject=f"P{p}", seed=seed, source=source, frac=E.PRIMARY, series=k)
            lifts.append(E.lift_table(t["emg"], y, t["lifts"], MUSCLES, delays=delays).assign(**tag))
            if y is not None and source != NULL:
                activity.append(pd.DataFrame({"muscle": MUSCLES, "balanced_accuracy": E.balanced_accuracy(t["emg"], y)}).assign(**tag))
    target = strict_data(p, results=RES)
    target = {int(s): target["emg"][a:b] for s, (a, b) in zip(target["series"], target["series_bounds"])}
    sos = butter(4, 0.7, btype="low", fs=E.FS, output="sos")
    for s in seeds:
        pairs = [(sosfiltfilt(sos, y, axis=0)[::5], target[k]) for (q, k), y in sorted(pred.items()) if q == s]
        x, y = (np.concatenate(z) for z in zip(*[(a[:min(len(a), len(b))], b[:min(len(a), len(b))]) for a, b in pairs]))
        cc.append(pd.DataFrame({"subject": f"P{p}", "seed": s, "muscle": MUSCLES, "model": DECODER, "cc": their_metrics(y, x)["cc"]}))
    return pd.concat(lifts), pd.concat(activity), pd.concat(cc)


def preview_tables(runs: Runs) -> dict:
    acc = stored_accuracy()
    acc = acc[[(s, int(p[1:])) in runs.runs for s, p in zip(acc.seed, acc.subject)]]          # the same runs in every figure
    t = pd.read_csv(ROOT / "eeg_controls/results/phase/phase_metrics.csv")
    t = t[t.variant.isin(["cue", "phase"])]
    timing = t.assign(source=t.variant.map({"cue": "cue timing", "phase": "event timing"}), seed=0)[["subject", "seed", "source", "muscle", "r"]]
    with Pool(4) as pool:
        lifts, activity, ours = (pd.concat(x, ignore_index=True) for x in zip(*pool.map(_one_participant, [(p, runs.seeds[p]) for p in PARTICIPANTS])))
    linear = pd.read_csv(RES / "protocol_A" / "strict_linear.csv")
    linear["model"] = linear.model.map({"mLR": "their mLR", "timing cue": "cue timing", "timing phase": "event timing"})
    pub = pd.read_csv(ROOT / "pure_eeg" / "amiri2025_table2.csv").query("participant != 'overall'")
    pub = pub.assign(subject="P" + pub.participant.astype(str), model=pub.method + " (published)", cc=pub.cc_mean)
    amiri = pd.concat([ours, *(d.assign(seed=0)[["subject", "seed", "muscle", "model", "cc"]] for d in (linear, pub))])
    return dict(accuracy=acc, timing=timing, edge_lifts=lifts, edges=E.score(lifts), activity=activity, amiri=amiri)


def final_tables() -> dict:
    return {k: pd.read_csv(PAPER / f"{k}.csv") for k in ("accuracy", "timing", "edge_lifts", "edges", "activity", "amiri")}


def whole_lift(measure: str) -> pd.DataFrame:
    """LED timing that covers the whole lift (scripts/led_full_lift.py); a reference, so it has no seeds."""
    d = pd.read_csv(HERE / "checks" / "led_full_lift.csv")
    return per_participant(d[(d.source == "LED time, whole lift") & (d.measure == measure)], [], "value").assign(source="cue timing, whole lift")


def comparison(amiri: pd.DataFrame) -> pd.DataFrame:
    """Figure 7. Held-out series: the decoder, their linear model fitted by us, both LED references, all event times. Published
    protocol: the decoder (five repeats, each with its own test part and training seed) and their Table 2."""
    led = pd.read_csv(HERE / "checks" / "led_full_lift.csv").query("source == 'LED time, whole lift' and measure == 'cc'")
    led = led.rename(columns={"value": "cc"}).assign(model="cue timing, whole lift")
    theirs = pd.read_csv(RES / "protocol_A" / "model.csv").rename(columns={"repeat": "seed"}).assign(model="decoder, their split")
    return pd.concat([amiri, led, theirs])[["subject", "seed", "muscle", "model", "cc"]]


# ---- panels --------------------------------------------------------------------------------------------------------

def keep(d: pd.DataFrame, seeds, key: str = "source") -> pd.DataFrame:
    """The decoder's rows of these seeds, and every row of the models that have no seed."""
    ours = d[key].isin([DECODER, NULL]) if key in d else pd.Series(True, index=d.index)
    return d[~ours | d.seed.isin(seeds)]


def per_participant(d: pd.DataFrame, by: list, col: str) -> pd.DataFrame:
    """Muscles averaged, then seeds; exactly 12 participants in every group."""
    keys = by + ["subject"]
    out = d.groupby(keys + ["seed"], sort=False)[col].mean().groupby(keys, sort=False).mean().rename("value").reset_index()
    counts = out.groupby(by).subject.nunique() if by else pd.Series([out.subject.nunique()])
    if (counts != 12).any():
        raise ValueError(f"{col}: not 12 participants in every group\n{counts}")
    return out


# ---- one participant as an example: Figures 1a, 2a, 3a (the clearest of P4) and S7 (ordinary ones of a typical and a weak
# participant). Always one decoder, seed 0.

def stretches(p: int, whole: int, length_s: float = 20.0) -> pd.DataFrame:
    """r per muscle of every 20 s that start 0.3 s before an LED-on and hold at least `whole` complete lifts."""
    rows, n = [], int(length_s * E.FS)
    for t in tokens(p)["tokens"]["test"]:
        y, d = t["emg"], prediction(p, int(t["series"]), 0)
        lifts = [(l["led_on"] / 500, l["hand_stop"] / 500) for l in t["lifts"] if l.get("led_on") is not None and l.get("hand_stop") is not None]
        for on, _ in lifts:
            a = int(round((on - 0.3) * E.FS))
            if a >= 0 and a + n <= len(y) and sum(x >= a / E.FS and end <= a / E.FS + length_s for x, end in lifts) >= whole:
                rows.append([int(t["series"]), a / E.FS, *(np.corrcoef(y[a:a + n, m], d[a:a + n, m])[0, 1] for m in range(5))])
    return pd.DataFrame(rows, columns=["series", "start", *MUSCLES])


def clearest_stretch(p: int) -> tuple:
    """(series, start in s) of the stretch with three whole lifts whose weakest muscle has the highest r."""
    d = stretches(p, whole=3)
    best = d.loc[d[MUSCLES].min(axis=1).idxmax()]
    return int(best.series), float(best.start)


def ordinary_stretch(p: int) -> tuple:
    """(series, start in s) of the middle one when all stretches with two whole lifts are ranked by their mean r."""
    d = stretches(p, whole=2)
    middle = d.loc[d[MUSCLES].mean(axis=1).sort_values(kind="stable").index[len(d) // 2]]
    return int(middle.series), float(middle.start)


def stretch(p: int, series: int, start: float) -> tuple:
    """(both envelopes, task events) of 20 s from `start`."""
    t = next(x for x in tokens(p)["tokens"]["test"] if int(x["series"]) == series)
    d, time = prediction(p, series, 0), np.arange(len(t["emg"])) / E.FS
    w = (time >= start) & (time < start + 20)
    ev = pd.read_csv(HERE / "traces" / f"P{p}_S{series:02d}_events.csv")
    return pd.concat([pd.DataFrame({"t": time[w] - start, "muscle": m, "a": t["emg"][w, i], "d": d[w, i]}) for i, m in enumerate(MUSCLES)]), ev.assign(t=ev.t - start)


def neighbours(lifts: pd.DataFrame, p: int) -> pd.DataFrame:
    """Errors of every two neighbouring lifts in which each onset and offset of all five muscles was found."""
    d = lifts[(lifts.source == DECODER) & (lifts.seed == 0) & (lifts.subject == f"P{p}")].dropna(subset=["onset", "onset_pred", "offset", "offset_pred"])
    d = d.assign(on=(d.onset_pred - d.onset).abs(), off=(d.offset_pred - d.offset).abs())
    whole = {k: g for k, g in d.groupby(["series", "lift"]) if len(g) == len(MUSCLES)}
    pairs = {(k, i): pd.concat([g, whole[k, i + 1]]) for (k, i), g in whole.items() if (k, i + 1) in whole}
    out = pd.DataFrame([(k, i, g.on.median(), g.off.median(), max(g.on.max(), g.off.max())) for (k, i), g in pairs.items()], columns=["series", "lift", "on", "off", "worst"])
    return out.assign(far=(out.on - d.on.median()).abs() + (out.off - d.off.median()).abs())          # from the medians of this participant


def two_lifts(lifts: pd.DataFrame, p: int, by: str) -> tuple:
    """(curves, marks) of the neighbouring lifts with the smallest `by`: "worst" = clearest, "far" = most ordinary."""
    pairs = neighbours(lifts, p)
    pick = pairs.loc[pairs[by].idxmin()]
    series, chosen = int(pick.series), [int(pick.lift), int(pick.lift) + 1]
    t = next(x for x in tokens(p)["tokens"]["test"] if int(x["series"]) == series)
    curves = []
    for name, y in (("recorded", t["emg"]), (DECODER, prediction(p, series, 0))):
        s = E.smooth(y)
        lo, hi = np.percentile(s, [E.LOW, E.HIGH], axis=0)
        for lift in chosen:
            time = np.arange(len(s)) / E.FS - next(x for x in t["lifts"] if x["lift"] == lift)["led_on"] / 500
            k = (time >= -1) & (time <= 13)
            curves += [pd.DataFrame({"t": time[k], "v": (s[k, i] - lo[i]) / (hi[i] - lo[i]), "source": name, "muscle": m, "lift": lift}) for i, m in enumerate(MUSCLES)]
    marks = lifts[(lifts.source == DECODER) & (lifts.seed == 0) & (lifts.subject == f"P{p}") & (lifts.series == series) & lifts.lift.isin(chosen)]
    return pd.concat(curves), marks[["subject", "series", "lift", "muscle", "onset", "onset_pred", "offset", "offset_pred", "led_off"]]


def typical_and_weak(acc: pd.DataFrame) -> dict:
    """typical: the five muscle correlations closest to the group means; weak: the lowest mean r (both seed 0)."""
    r = acc[acc.seed == 0].pivot(index="subject", columns="muscle", values="r")
    return {"typical": int(((r - r.mean()) ** 2).sum(axis=1).idxmin()[1:]), "weak": int(r.mean(axis=1).idxmin()[1:])}


def missed_lifts(p: int) -> pd.DataFrame:
    """Every test lift (seed 0): share of the hold phase in which AD, BR and ED are above half height, recorded and decoded.
    Missed: active in the recording (more than half of the hold), at rest in the decoder (less than a tenth)."""
    rows = []
    for t in tokens(p)["tokens"]["test"]:
        above = [(lambda s: s > E.heights(s, E.PRIMARY))(E.smooth(y))[:, [0, 1, 3]] for y in (t["emg"], prediction(p, int(t["series"]), 0))]
        for l in t["lifts"]:
            if l["lift_off"] is not None and l["replace"] is not None:
                a, b = l["lift_off"] // 10, l["replace"] // 10                    # 500 Hz samples to 50 Hz tokens
                rows.append((f"P{p}", int(t["series"]), l["lift"], *(x[a:b].mean() for x in above)))
    d = pd.DataFrame(rows, columns=["subject", "series", "lift", "recorded", "decoded"])
    return d.assign(missed=(d.recorded > 0.5) & (d.decoded < 0.1))


def example_panels(tab: dict) -> dict:
    """Figure S7: an ordinary stretch and two ordinary lifts of a typical and of the weakest participant."""
    acc, lifts = tab["accuracy"], tab["edge_lifts"]
    lifts, parts = lifts[lifts.frac == E.PRIMARY], {k: [] for k in ("fs_example", "fs_example_events", "fs_example_curves", "fs_example_marks", "fs_example_r")}
    for kind, p in typical_and_weak(acc).items():
        r = acc[(acc.seed == 0) & (acc.subject == f"P{p}")][["subject", "muscle", "r"]]
        for name, d in zip(parts, (*stretch(p, *ordinary_stretch(p)), *two_lifts(lifts, p, "far"), r)):
            parts[name].append(d.assign(kind=kind))
    return {"fs_missed": pd.concat([missed_lifts(p) for p in PARTICIPANTS]), **{k: pd.concat(v) for k, v in parts.items()}}


def phase_lengths() -> pd.DataFrame:
    """Task phases of an average test lift, in s from lift-off: the median of each participant, then over participants."""
    events, rows = ["hand_start", "first_touch", "replace", "hand_stop"], []
    for p in PARTICIPANTS:
        x = [[(l[e] - l["lift_off"]) / 500 for e in events] for t in tokens(p)["tokens"]["test"] for l in t["lifts"] if l["lift_off"] is not None and all(l.get(e) is not None for e in events)]
        rows.append(np.median(x, axis=0))
    return pd.DataFrame([np.median(rows, axis=0)], columns=events)


def prediction_panels(tab: dict, runs: Runs, example: tuple) -> dict:
    example, events = stretch(PERSON, *example)
    grid, rows = np.arange(-2.5, 5.01, 0.04), []
    for q in PARTICIPANTS:
        data = tokens(q)["tokens"]["test"]
        scale = np.percentile(np.concatenate([t["emg"] for t in data]), 95, axis=0)
        cut = {}
        for t in data:
            k, time = int(t["series"]), np.arange(len(t["emg"])) / E.FS
            curves = {"a": t["emg"], **{s: prediction(q, k, s) for s in runs.seeds[q]}}
            for lift in t["lifts"]:
                lo = None if lift["lift_off"] is None else lift["lift_off"] / 500
                if lo is not None and lo >= 2.5 and lo + 5 <= time[-1]:
                    for key, y in curves.items():
                        cut.setdefault(key, []).append(np.stack([np.interp(lo + grid, time, y[:, i]) for i in range(5)], 1) / scale)
        mean = {k: np.mean(v, axis=0) for k, v in cut.items()}
        for name, seeds in runs.views.items():
            d = np.mean([mean[s] for s in runs.of(q, seeds)], axis=0)
            rows += [pd.DataFrame({"view": name, "subject": f"P{q}", "muscle": m, "t": grid, "a": mean["a"][:, i], "d": d[:, i]}) for i, m in enumerate(MUSCLES)]
    rows = pd.concat(rows, ignore_index=True)
    acc, tim = tab["accuracy"], tab["timing"]

    def refs(seeds):
        a = keep(acc, seeds)
        out = [per_participant(a, [], c).assign(source=n) for c, n in (("r_null", "shuffled EEG"), ("r_swap", "another trial's EEG"), ("r", DECODER))]
        return pd.concat(out + [per_participant(tim[tim.source == n], [], "r").assign(source=n) for n in ("cue timing", "event timing")] + [whole_lift("r")])

    def by_muscle(seeds):
        a = keep(acc, seeds)
        return per_participant(a, ["muscle"], "r").merge(per_participant(a, ["muscle"], "r_null").rename(columns={"value": "null"}), on=["muscle", "subject"])

    return {"f2_example": example, "f2_events": events, "f2_people": rows, "f2_phases": phase_lengths(),
            "f2_muscle": runs.per_view(by_muscle), "f2_refs": runs.per_view(refs), "fs_accuracy": acc[["subject", "seed", "muscle", "r"]]}


def timing_panels(tab: dict, runs: Runs) -> dict:
    """Figure 3. a: five muscles in the clearest two neighbouring lifts of the example participant."""
    lifts = tab["edge_lifts"]
    lifts = lifts[lifts.frac == E.PRIMARY]
    curves, marks = two_lifts(lifts, PERSON, "worst")
    keys = ["subject", "seed", "series", "muscle"]
    d = lifts[lifts.source == DECODER].dropna(subset=["offset", "offset_pred"])
    centred = pd.DataFrame({"subject": d.subject, "seed": d.seed, "x": d.offset - d.groupby(keys).offset.transform("mean"), "y": d.offset_pred - d.groupby(keys).offset_pred.transform("mean")})

    def one_vote(seeds):                                            # a lift read by three seeds counts as one lift, not three
        c = centred[centred.seed.isin(seeds)]
        return c.assign(w=1 / c.subject.map({f"P{p}": len(runs.of(p, seeds)) for p in PARTICIPANTS}))

    ed, act = tab["edges"], tab["activity"]
    ed, act = ed[ed.frac == E.PRIMARY], act[act.frac == E.PRIMARY]
    cases = [(s, e, c) for s in (DECODER, NULL) for e, c in (("onset", "r"), ("offset", "r"), ("offset", "r_given_led_off"))]
    follow = lambda seeds: pd.concat([per_participant(keep(ed, seeds)[lambda x: (x.source == s) & (x.edge == e)], [], c).assign(source=s, edge=e, what=c) for s, e, c in cases])
    mean = lambda x, col: x.groupby(["subject", "seed"])[col].mean().rename("value").reset_index()
    ours = ed[ed.source == DECODER]
    runs_apart = pd.concat([mean(act[act.source == DECODER], "balanced_accuracy").assign(what="Active or at rest (balanced accuracy)"),
                            mean(ours[ours.edge == "onset"], "abs_error").assign(what="Onset error (s)"), mean(ours[ours.edge == "offset"], "abs_error").assign(what="Offset error (s)")])
    return {"f3_curves": curves, "f3_marks": marks,
            "f3_activity": runs.per_view(lambda seeds: pd.concat([per_participant(keep(act, seeds), ["source"], "balanced_accuracy"), whole_lift("balanced_accuracy")])),
            "f3_error": runs.per_view(lambda seeds: per_participant(keep(ed[ed.source != NULL], seeds), ["edge", "source"], "abs_error")),
            "f3_offsets": runs.per_view(one_vote), "f3_r": runs.per_view(follow), "fs_timing": runs_apart}


def share_of(m: dict) -> np.ndarray:
    """Attention per electrode of one map file in %, muscles averaged, as in Figure 4a."""
    return share(np.asarray(m["grad_elec"], float).mean(0)) * 100


def spearman(a, b) -> float:
    return float(np.corrcoef(rankdata(a), rankdata(b))[0, 1])


def shift(a, b, at, to) -> float:
    """Earth mover's distance between the hot spots of two scalp maps: how far, on average, the share above the map's own
    mean has to travel over the head to turn one map into the other. at, to: (E, 2) electrode positions of a and b."""
    a, b = (np.clip(v - np.mean(v), 0, None) for v in (a, b))
    i, j = a > 0, b > 0
    n, m = i.sum(), j.sum()
    cost = np.linalg.norm(at[i][:, None] - to[j][None], axis=2)
    leaves, arrives = np.kron(np.eye(n), np.ones((1, m))), np.kron(np.ones((1, n)), np.eye(m))
    return linprog(cost.ravel(), A_eq=np.vstack([leaves, arrives]), b_eq=np.r_[a[i] / a.sum(), b[j] / b.sum()], method="highs").fun


def shift_and_chance(job) -> tuple:
    """(shift, mean shift when the second map is turned by 30, 60, ... 330 degrees: same shape, other place)."""
    a, b, xy = job
    turned = [xy @ np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]]) for t in np.arange(1, 12) * np.pi / 6]
    return shift(a, b, xy, xy), float(np.mean([shift(a, b, xy, to) for to in turned]))


def map_panels(runs: Runs) -> dict:
    """Figure 4 per view, and every run's own map: gradient-weighted attention at lift-off next to the beta power drop."""
    maps = {(s, p): load_maps(map_file(s, p)) for s, p in runs.runs}
    names = list(maps[0, 1]["electrodes"])
    order = lambda g: [list(g["muscles"]).index(m) for m in MUSCLES]
    electrodes = {k: share(np.asarray(g["grad_elec"], float).mean(0)) * 100 for k, g in maps.items()}
    muscles = {k: np.stack([share(row) for row in np.asarray(g["grad_elec"], float)[order(g)]]) * 100 for k, g in maps.items()}
    times = {k: share(np.asarray(g["grad_time_elec"], float)).reshape(80, 5, 32).sum(1) for k, g in maps.items()}
    graphs = {k: np.asarray(g["grad_muscle_graph"], float)[np.ix_(order(g), order(g))] for k, g in maps.items()}
    drop = pd.read_csv(HERE / "checks" / "beta_drop.csv").pivot(index="subject", columns="name", values="test")        # the 62 test lifts, as the attention
    beta = drop.loc[[f"P{p}" for p in PARTICIPANTS], names].to_numpy()
    group = ["sensorimotor" if n in SENSORIMOTOR else "edge" if n in ARTIFACT else "other" for n in names]
    people = lambda x, seeds: np.stack([np.mean([x[s, p] for s in runs.of(p, seeds)], axis=0) for p in PARTICIPANTS])       # seeds first

    def electrode_table(seeds):
        a = people(electrodes, seeds)
        return pd.DataFrame({"name": names, "att": a.mean(0), "att_se": a.std(0, ddof=1) / 12 ** 0.5, "beta": beta.mean(0), "group": group})

    def time_table(seeds):
        m = people(times, seeds).mean(0)
        d = pd.DataFrame(m / m.sum(1, keepdims=True) * 100, columns=names).assign(t=(np.arange(80) - 39.5) / 10)
        return d[d.t.abs() > 0.1].melt("t", var_name="name", value_name="v")

    def graph_table(seeds):
        m = people(graphs, seeds).mean(0) * (1 - np.eye(5))         # a muscle's own share is added by the method, not learned
        m = m / m.sum(1, keepdims=True) * 100
        return pd.DataFrame([(a, b, m[i, j]) for i, a in enumerate(MUSCLES) for j, b in enumerate(MUSCLES) if i != j], columns=["to", "from", "v"])

    keys = [(s, p) for p in PARTICIPANTS for s in runs.seeds[p]]
    alike = pd.DataFrame([(f"P{a[1]}", a[0], f"P{b[1]}", b[0], spearman(electrodes[a], electrodes[b])) for a in keys for b in keys], columns=["p1", "s1", "p2", "s2", "rho"])
    xy = positions().set_index("name").loc[names][["x", "y"]].to_numpy()
    step = np.sort(np.linalg.norm(xy[:, None] - xy[None], axis=2), axis=1)[:, 1].mean()              # mean distance to the nearest electrode
    pairs = [(a, b) for i, a in enumerate(keys) for b in keys[:i]]
    with Pool(4) as pool:
        found = pool.map(shift_and_chance, [(electrodes[a], electrodes[b], xy) for a, b in pairs] + [(m, beta[i], xy) for i, m in enumerate(people(electrodes, SEEDS))], 20)
    found = np.array(found) / step
    shifts = {pair: v for (a, b), v in zip(pairs, found) for pair in ((a, b), (b, a))}
    alike[["shift", "chance"]] = [shifts.get(((r.s1, int(r.p1[1:])), (r.s2, int(r.p2[1:]))), (0, np.nan)) for r in alike.itertuples()]
    to_beta = pd.DataFrame([(f"P{p}", *v) for p, v in zip(PARTICIPANTS, found[len(pairs):])], columns=["subject", "shift", "chance"])     # mean map of the seeds
    for d in (alike, to_beta):                                      # 1: hot spots in the same place, 0: as far apart as turned maps, below 0: farther
        d["score"] = (1 - d["shift"] / d.chance).fillna(1)          # each pair against its own turned maps; a map with itself: 1
    same = {s: np.mean([electrodes[s, p] for p in runs.full], axis=0) for s in SEEDS} if runs.full else {}                   # the same people in every seed
    seeds_group = pd.concat([pd.DataFrame({"name": names, "seed": s, "att": v}) for s, v in same.items()]) if same else pd.DataFrame(columns=["name", "seed", "att"])
    return {"f4_electrodes": runs.per_view(electrode_table), "f4_time": runs.per_view(time_table), "f4_graph": runs.per_view(graph_table),
            "f4_muscles": runs.per_view(lambda seeds: pd.DataFrame(people(muscles, seeds).mean(0).T, columns=MUSCLES).assign(name=names)),
            "fs_maps": pd.concat([pd.DataFrame({"subject": f"P{p}", "seed": s, "name": names, "att": v}) for (s, p), v in electrodes.items()]),
            "fs_beta": pd.concat([pd.DataFrame({"subject": f"P{p}", "name": names, "beta": beta[i]}) for i, p in enumerate(PARTICIPANTS)]),
            "fs_alike": alike, "fs_beta_shift": to_beta, "fs_seed_maps": seeds_group}


def layer_panels(runs: Runs) -> dict:
    """Figure 5 per view, and the layers of every participant and seed, as multiples of an even share (export_layers.py)."""
    raw = {}
    for s, p in runs.runs:
        with np.load(HERE / "layers" / f"s{s}_P{p}.npz") as g:
            raw[s, p] = {"electrode": g["electrode"].mean(1) * 32, "pool": g["pool"].mean(0) * 32, "time": g["time"].mean(1) * 80, "muscle": g["muscle"].mean(1) * 5}
            names = [str(n) for n in g["electrodes"]]
    t, off32, off5 = (np.arange(80) - 39.5) / 10, 1 - np.eye(32), 1 - np.eye(5)
    lags = np.arange(-30, 31)
    for r in raw.values():                                          # what a node gives to the others; reading distance
        r["give"] = np.stack([*((r["electrode"] * off32).sum(1) / 31), r["pool"]])
        r["mgive"] = (r["muscle"] * off5).sum(1) / 4
        r["lag"] = np.array([[np.mean([m[i, i + k] for i in range(30, 50)]) for k in lags] for m in r["time"]])
    people = lambda key, seeds: np.stack([np.mean([raw[s, p][key] for s in runs.of(p, seeds)], axis=0) for p in PARTICIPANTS])
    steps, se = ["graph 1", "graph 2", "pooling"], lambda x: x.std(0, ddof=1) / 12 ** 0.5
    long = lambda rows, cols: pd.DataFrame(rows, columns=cols)

    def links(seeds):
        m = people("electrode", seeds).mean(0)
        return long([(l + 1, names[i], names[j], m[l, i, j]) for l in (0, 1) for i in range(32) for j in range(32) if i != j], ["layer", "to", "from", "v"])

    def give(seeds):
        x = people("give", seeds)
        return long([(st, n, x[:, k, j].mean(), se(x[:, k, j])) for k, st in enumerate(steps) for j, n in enumerate(names)], ["step", "name", "v", "se"])

    def time(seeds):
        m = people("time", seeds).mean(0)
        return long([(l + 1, t[i], t[j], m[l, i, j]) for l in (0, 1) for i in range(80) for j in range(80)], ["layer", "reads", "read", "v"])

    def lag(seeds):
        x = people("lag", seeds)
        return long([(l + 1, k / 10, x[:, l, i].mean(), se(x[:, l, i])) for l in (0, 1) for i, k in enumerate(lags)], ["layer", "lag", "v", "se"])

    def muscle(seeds):
        m = people("muscle", seeds).mean(0)
        return long([(l + 1, a, b, m[l, i, j]) for l in (0, 1) for i, a in enumerate(MUSCLES) for j, b in enumerate(MUSCLES)], ["layer", "to", "from", "v"])

    def muscle_give(seeds):
        x = people("mgive", seeds)
        return long([(l + 1, f"P{p}", b, x[k, l, j]) for l in (0, 1) for k, p in enumerate(PARTICIPANTS) for j, b in enumerate(MUSCLES)], ["layer", "subject", "muscle", "v"])

    def apart_time(seeds):                                          # one matrix per participant, 0.2 s steps
        m = people("time", seeds).reshape(12, 2, 40, 2, 40, 2).mean((3, 5))
        c = t.reshape(40, 2).mean(1)
        return long([(f"P{p}", l + 1, c[i], c[j], m[k, l, i, j]) for k, p in enumerate(PARTICIPANTS) for l in (0, 1) for i in range(40) for j in range(40)], ["subject", "layer", "reads", "read", "v"])

    def apart_links(seeds, top=14):
        m, out = people("electrode", seeds) * off32, []
        for k, p in enumerate(PARTICIPANTS):
            for l in (0, 1):
                out += [(f"P{p}", l + 1, names[i // 32], names[i % 32], m[k, l].ravel()[i]) for i in np.argsort(-m[k, l].ravel())[:top]]
        return long(out, ["subject", "layer", "to", "from", "v"])

    def apart_muscle(seeds):
        m = people("muscle", seeds)
        return long([(f"P{p}", l + 1, a, b, m[k, l, i, j]) for k, p in enumerate(PARTICIPANTS) for l in (0, 1) for i, a in enumerate(MUSCLES) for j, b in enumerate(MUSCLES)], ["subject", "layer", "to", "from", "v"])

    return {"f5_links": runs.per_view(links), "f5_give": runs.per_view(give), "f5_time": runs.per_view(time), "f5_lag": runs.per_view(lag), "f5_muscle": runs.per_view(muscle),
            "f5_muscle_give": runs.per_view(muscle_give), "fs_layer_time": runs.per_view(apart_time), "fs_layer_links": runs.per_view(apart_links), "fs_layer_muscle": runs.per_view(apart_muscle),
            "fs_layer_give": long([(f"P{p}", s, st, n, r["give"][k, j]) for (s, p), r in raw.items() for k, st in enumerate(steps) for j, n in enumerate(names)], ["subject", "seed", "step", "name", "v"]),
            "fs_layer_lag": long([(f"P{p}", s, l + 1, k / 10, r["lag"][l, i]) for (s, p), r in raw.items() for l in (0, 1) for i, k in enumerate(lags)], ["subject", "seed", "layer", "lag", "v"]),
            "fs_layer_mgive": long([(f"P{p}", s, l + 1, b, r["mgive"][l, j]) for (s, p), r in raw.items() for l in (0, 1) for j, b in enumerate(MUSCLES)], ["subject", "seed", "layer", "muscle", "v"])}


def need_panels(runs: Runs) -> dict:
    """Figure 6: r lost when a part of the EEG is set to its training mean, and the deletion check of the maps."""
    lost, one = pd.read_csv(PAPER / "occlusion.csv"), pd.read_csv(PAPER / "electrodes.csv")
    lost, one = lost[lost["fill"] == "mean"], one[one.electrode != "nothing removed"].rename(columns={"electrode": "name"})
    share = pd.concat([pd.DataFrame({"subject": f"P{p}", "seed": s, "name": list(m["electrodes"]), "att": share_of(m)}) for s, p in runs.runs for m in [load_maps(map_file(s, p))]])
    curves = []
    for s, p in runs.runs:
        m = load_maps(map_file(s, p))
        rows = {**{str(n): d for n, d in zip(m["methods"], m["deletion"])}, "random": m["random_deletion"]}
        curves += [pd.DataFrame({"subject": f"P{p}", "seed": s, "method": k, "fraction": m["fractions"], "value": v}) for k, v in rows.items()]
    curves = pd.concat(curves)
    pick = lambda d, seeds: d[d.seed.isin(seeds)]

    def electrodes(seeds):
        a = pick(one, seeds).groupby(["name", "subject", "seed"])["drop"].mean().groupby(["name", "subject"]).mean()
        b = pick(share, seeds).groupby(["name", "subject"]).att.mean()
        g = a.groupby("name")
        return pd.DataFrame({"drop": g.mean(), "se": g.std() / 12 ** 0.5, "helps": g.apply(lambda x: (x > 0).sum()), "att": b.groupby("name").mean()}).reset_index()

    def follows(seeds):
        a = pick(one, seeds).groupby(["subject", "name"])["drop"].mean().unstack()
        b = pick(share, seeds).groupby(["subject", "name"]).att.mean().unstack()[a.columns]
        return pd.DataFrame({"subject": a.index, "rho": [spearman(a.loc[p], b.loc[p]) for p in a.index]})

    kinds = ["region", "random", "band", "band_region"]
    return {"f6_electrodes": runs.per_view(electrodes), "f6_follows": runs.per_view(follows),
            "f6_lost": runs.per_view(lambda seeds: per_participant(pick(lost[lost.kind.isin(kinds)], seeds), ["kind", "name"], "drop")),
            "f6_deletion": runs.per_view(lambda seeds: per_participant(pick(curves, seeds), ["method", "fraction"], "value"))}


def check_panels(runs: Runs) -> dict:
    """Figures S8 to S11: the map without gradients and with shuffled weights, other heights, the second filling, decoders trained without an input."""
    plain, shuffled = [], []
    for s, p in runs.runs:
        m = load_maps(map_file(s, p))
        plain.append(pd.DataFrame({"subject": f"P{p}", "seed": s, "name": list(m["electrodes"]), "plain": share(np.asarray(m["rollout_elec"], float)) * 100, "grad": share_of(m)}))
        shuffled += [(f"P{p}", s, k, float(m["shuffle_rho"][k])) for k in ("grad", "rollout")]
    plain = pd.concat(plain).groupby(["subject", "name"])[["plain", "grad"]].mean().groupby("name").agg(["mean", "sem"])
    plain.columns = ["plain", "plain_se", "grad", "grad_se"]
    edges, active = (pd.read_csv(PAPER / f"{n}.csv") for n in ("edges", "activity"))
    long = lambda d, col, what: d.groupby(["frac", "source", "subject", "seed"])[col].mean().groupby(["frac", "source", "subject"]).mean().rename("value").reset_index().assign(what=what)
    heights = pd.concat([long(active, "balanced_accuracy", "active"), *(long(edges[edges.edge == e], "abs_error", f"{e} error") for e in ("onset", "offset")), long(edges[edges.edge == "offset"], "r", "offset r")])
    lost = pd.concat([pd.read_csv(PAPER / "occlusion.csv"), pd.read_csv(PAPER / "occlusion_random_shuffled.csv").query("kind == 'random'")])
    lost = lost[lost.kind.isin(["region", "band", "random"])].groupby(["kind", "name", "fill", "subject", "seed"])["drop"].mean().groupby(["kind", "name", "fill", "subject"]).mean().rename("value").reset_index()
    return {"fs_plain": plain.reset_index(), "fs_shuffled": pd.DataFrame(shuffled, columns=["subject", "seed", "method", "rho"]), "fs_heights": heights.dropna(), "fs_fill": lost,
            "fs_retrain": losses(pd.read_csv(PAPER / "retrain.csv"), pd.read_csv(PAPER / "occlusion.csv")).melt(["condition", "subject"], ["loss_not_retrained", "loss"], "kind")}


def positions() -> pd.DataFrame:
    """Electrode places on a flat head, nose up, from the standard 10-05 montage."""
    mont = mne.channels.make_standard_montage("standard_1005").get_positions()["ch_pos"]
    xyz = np.array([mont[n] for n in EEG_NAMES])
    theta = np.arccos(xyz[:, 2] / np.linalg.norm(xyz, axis=1))
    phi = np.arctan2(xyz[:, 1], xyz[:, 0])                         # nose along +y in MNE head coordinates
    rad = theta / theta.max() * 0.92
    return pd.DataFrame({"name": EEG_NAMES, "x": rad * np.cos(phi), "y": rad * np.sin(phi)})


def main() -> None:
    complete = is_complete()
    runs = Runs(available_runs(complete))
    if complete and len(runs.runs) != 36:
        raise SystemExit(f"the summary says complete, but only {len(runs.runs)} runs have all their files")
    tab = final_tables() if complete else preview_tables(runs)
    am, example = comparison(tab["amiri"]), clearest_stretch(PERSON)
    status = pd.DataFrame({"complete": [complete], "runs": [len(runs.runs)], "views": ["|".join(runs.views)], "participants_with_every_seed": [len(runs.full)]})
    panels = {"status": status, "electrodes": positions(), **prediction_panels(tab, runs, example), **example_panels(tab), **timing_panels(tab, runs), **map_panels(runs), **layer_panels(runs), **need_panels(runs), **check_panels(runs),
              "f7_models": runs.per_view(lambda seeds: per_participant(keep(am, seeds, "model"), ["model"], "cc")),
              "f7_muscles": runs.per_view(lambda seeds: per_participant(keep(am, seeds, "model"), ["model", "muscle"], "cc"))}
    OUT.mkdir(parents=True, exist_ok=True)
    for name, d in panels.items():
        d.to_csv(OUT / f"{name}.csv", index=False)
    print(f"{len(panels)} tables; {len(runs.runs)} of 36 runs; views: {', '.join(runs.views)}; every seed for {len(runs.full)} participants{'' if complete else ' (PREVIEW)'}\nexample: P{PERSON}, series {example[0]} from {example[1]:g} s")


if __name__ == "__main__":
    main()
