"""Every number of the manuscript as a macro, read from the saved result files. Nothing is trained and no number is typed.

    \\val{r.decoder}      the number with its usual decimals
    \\val{r.decoder:3}    the same with 3 decimals (0 to 4)

Writes (paper/eeg_decoder/)
  results/checks/numbers.csv  key, value, text, what, source, column, aggregation: the table behind the macros
  manuscript/numbers.tex      the macros
  figures/captions.md         the captions of manuscript/captions.tex with their numbers, for reading; do not edit it

Aggregation "A": muscles averaged, then seeds, then the 12 participants. "M": one muscle, seeds, participants.
p values are two-sided Wilcoxon signed-rank tests over 12 participants, uncorrected unless the key belongs to a rule that
asks for Holm. The hold level in results/checks/led_full_lift.csv gets no macro on purpose.

    env/Scripts/python.exe -m paper.eeg_decoder.scripts.numbers
"""
import glob
import json
import re

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon

from eeg_controls import phase_baseline
from pure_eeg import edges as E, occlusion
from pure_eeg.config import CONFIG_PURE
from pure_eeg.criteria import ARTIFACT, SENSORIMOTOR, sign_flip_p
from v3.evaluate import holm

from paper.eeg_decoder.scripts.figure_data import HERE, MUSCLES, PAPER, ROOT

FIG, CHECKS, TEX = HERE / "figures", HERE / "checks", HERE.parent / "manuscript"
PEOPLE = [f"P{i}" for i in range(1, 13)]
RANKS = ("highest", "second highest", "third highest", "fourth highest")


def text_of(value, decimals: int) -> str:
    return value if isinstance(value, str) else re.sub(r"^-(0(\.0*)?)$", r"\1", f"{value:.{decimals}f}")


class Numbers:
    def __init__(self):
        self.rows = []

    def add(self, key, value, decimals, what, source, column="", aggregation=""):
        if not isinstance(value, str):
            value = float(value)
            if not np.isfinite(value):
                raise ValueError(f"{key}: no number in {source}")
        if any(r["key"] == key for r in self.rows):
            raise ValueError(f"{key} twice")
        self.rows.append(dict(key=key, value=value, decimals=decimals, text=text_of(value, decimals), what=what, source=source, column=column, aggregation=aggregation))

    def pair(self, key, a, b, what, source, column=""):
        """key.n: participants with a above b. key.p: two-sided Wilcoxon."""
        a, b = a.loc[PEOPLE], b.loc[PEOPLE]
        self.add(f"{key}.n", (a > b).sum(), 0, f"{what}: participants (of 12)", source, column, "count")
        self.add(f"{key}.p", wilcoxon(a, b).pvalue, 4, f"{what}: p", source, column, "Wilcoxon over 12")

    def table(self) -> pd.DataFrame:
        return pd.DataFrame(self.rows)


def each(d, col) -> pd.Series:
    """One value per participant: muscles averaged within each seed, then seeds."""
    return d.groupby(["subject", "seed"])[col].mean().groupby("subject").mean().loc[PEOPLE]


def one_muscle(d, col, m) -> float:
    return d[d.muscle == m].groupby("subject")[col].mean().loc[PEOPLE].mean()


def read(name, folder=PAPER) -> pd.DataFrame:
    return pd.read_csv(folder / f"{name}.csv")


# ---- one function per part of the paper ----------------------------------------------------------------------------

def settings(n: Numbers) -> None:
    c, src = CONFIG_PURE, "pure_eeg/config.py"
    rate = 50
    n.add("set.window_s", c["tokens"]["window"] / rate, 0, "window (s)", src)
    n.add("set.train_step_s", c["tokens"]["stride"] / rate, 0, "step between training windows (s)", src)
    n.add("set.test_step_s", c["tokens"]["hop"] / rate, 0, "step between test windows (s)", src)
    n.add("set.rate", rate, 0, "values per second", "v2/tokens.py")
    n.add("set.smooth_hz", c["eeg"]["smooth_hz"], 0, "smoothing of band power (Hz)", src)
    n.add("set.heads", c["model"]["n_heads"], 0, "attention heads", src)
    n.add("set.loss.ccc", c["loss"]["w_ccc"], 1, "weight of the agreement term", src)
    n.add("set.loss.diff", c["loss"]["w_diff"], 1, "weight of the step-to-step term", src)
    n.add("set.patience", c["training"]["patience"], 0, "epochs without improvement before stopping", src)
    t, m, w = c["training"], c["model"], c["loss"]
    for key, v, d, what in (("lr", t["lr"], 3, "learning rate"), ("weight_decay", t["weight_decay"], 2, "weight decay"), ("batch", t["batch_size"], 0, "batch size"), ("warmup", t["warmup_epochs"], 0, "warm-up epochs"),
                            ("epochs", t["max_epochs"], 0, "largest number of epochs"), ("clip_norm", t["grad_clip_norm"], 0, "gradient clipping"), ("huber", w["huber_delta"], 1, "Huber threshold"), ("dropout", m["dropout"], 1, "dropout"),
                            ("electrode_dropout", m["electrode_dropout"], 1, "share of electrodes dropped in training"), ("muscle_dropout", m["muscle_dropout"], 1, "dropout in the muscle graphs"), ("dim.electrode", m["electrode_dim"], 0, "features per electrode"), ("dim.time", m["d_model"], 0, "features per moment"),
                            ("dim.ff", m["ffn_dim"], 0, "width of the feed-forward step"), ("dim.muscle", m["node_dim"], 0, "features per muscle"), ("residual", c["interp"]["residual"], 1, "weight of the skip connection in the maps"), ("n_null", c["evaluation"]["n_null"], 0, "time-shuffled copies"),
                            ("n_swap", c["evaluation"]["n_swap"], 0, "draws of the trial swap"), ("clip_z", c["eeg"]["clip"], 0, "limit of the normalised EEG (SD)"), ("n_deletions", c["interp"]["n_random"], 0, "random deletions")):
        n.add(f"set.{key}", v, d, what, src)
    for key, v, d, what in (("edge.smooth", E.SMOOTH_HZ, 0, "low-pass before the onset rule (Hz)"), ("edge.low", E.LOW, 0, "percentile of rest"), ("edge.high", E.HIGH, 0, "percentile of activity"), ("edge.height", 100 * E.PRIMARY, 0, "height (%)"),
                            ("edge.gap", E.GAP_S, 1, "shortest rest (s)"), ("edge.run", E.MIN_RUN_S, 1, "shortest active period (s)"), ("edge.before", E.BEFORE_S, 1, "search from (s before the LED)"), ("edge.after", E.START_S, 0, "search to (s after the LED)")):
        n.add(f"set.{key}", v, d, what, "pure_eeg/edges.py")
    n.add("set.n_random", occlusion.N_RANDOM, 0, "random sets per region", "pure_eeg/occlusion.py"), n.add("set.n_shuffled", occlusion.N_SHUFFLED, 0, "time-shuffled copies in the removal tests", "pure_eeg/occlusion.py")
    lags = phase_baseline.LAGS
    n.add("set.led.from", -lags.min(), 0, "LED timing: seconds before the LED", "eeg_controls/phase_baseline.py", "LAGS")
    n.add("set.led.to", lags.max(), 0, "LED timing: seconds after the LED", "eeg_controls/phase_baseline.py", "LAGS")
    n.add("n.electrodes.sensorimotor", len(SENSORIMOTOR), 0, "electrodes over sensorimotor areas", "pure_eeg/criteria.py")
    n.add("n.electrodes.edge", len(ARTIFACT), 0, "edge electrodes", "pure_eeg/criteria.py")
    n.add("n.electrodes.other", 32 - len(SENSORIMOTOR) - len(ARTIFACT), 0, "other electrodes", "pure_eeg/criteria.py")
    from v3.model import build_student
    n.add("n.weights", f"{sum(p.numel() for p in build_student(c, np.eye(5, dtype=np.float32)).parameters()):,}", 0, "weights of the decoder", "the model built from its config")
    runs = [json.load(open(f)) for f in glob.glob(str(ROOT / "outputs/checkpoints_pure_eeg/strict/s*/P*/history.json"))]
    n.add("n.runs", len(runs), 0, "trained decoders", "outputs/checkpoints_pure_eeg/strict", "history.json")
    n.add("train.epochs", np.median([r["epochs_run"] for r in runs]), 0, "epochs of a decoder, median", "history.json", "epochs_run", "median of runs")
    n.add("train.minutes", np.median([r["total_time_s"] for r in runs]) / 60, 0, "training time of a decoder, median (min)", "history.json", "total_time_s", "median of runs")
    beta, ica = read("beta_drop", CHECKS), read("ica_components", CHECKS)
    n.add("n.lifts.test", beta.n_test.iloc[0] if beta.n_test.nunique() == 1 else np.nan, 0, "test lifts per participant", "checks/beta_drop.csv", "n_test")
    n.add("n.lifts.all", beta.n_all.iloc[0] if beta.n_all.nunique() == 1 else np.nan, 0, "lifts per participant, nine series", "checks/beta_drop.csv", "n_all")
    if len(ica) != 108:
        raise ValueError(f"ICA components are known for {len(ica)} of 108 series")
    for k, v in (("series", len(ica)), ("components", ica.components.max()), ("removed", ica.removed.median()), ("removed.min", ica.removed.min()), ("removed.max", ica.removed.max())):
        n.add(f"ica.{k}", v, 0 if float(v).is_integer() else 1, f"ICA: {k}", "checks/ica_components.csv", "removed", "over series")


def prediction(n: Numbers) -> None:
    acc, tim, src = read("accuracy"), read("timing"), "accuracy.csv"
    r, timing = each(acc, "r"), lambda s: each(tim[tim.source == s], "r")
    n.add("r.decoder", r.mean(), 2, "correlation, decoder", src, "r", "A")
    n.add("vaf.decoder", each(acc, "vaf").mean(), 1, "variance explained (%)", src, "vaf", "A")
    for m in MUSCLES:
        n.add(f"r.decoder.{m}", one_muscle(acc, "r", m), 2, f"correlation, {m}", src, "r", "M")
    for p in PEOPLE:
        n.add(f"r.decoder.{p}", r[p], 2, f"correlation, {p}", src, "r", "muscles, seeds")
        n.add(f"r.decoder.{p}.rank", (lambda k: RANKS[k] if k < len(RANKS) else f"rank {k + 1}")(int((r > r[p]).sum())), 0, f"rank of {p}", src, "r")
    for s, v in acc.groupby(["seed", "subject"]).r.mean().groupby("seed").mean().items():
        n.add(f"r.decoder.seed{s}", v, 2, f"group mean, seed {s}", src, "r", "muscles, participants")
    n.add("r.decoder.min", r.min(), 2, "lowest participant", src, "r"), n.add("r.decoder.max", r.max(), 2, "highest participant", src, "r")
    for key, x, what, s in (("r.shuffled", each(acc, "r_null"), "within-window time-shuffled EEG", src), ("r.led", timing("cue timing"), "LED timing", "timing.csv"),
                            ("r.swap", each(acc, "r_swap"), "another trial's EEG, events aligned", src), ("r.events", timing("event timing"), "all event times", "timing.csv")):
        n.add(key, x.mean(), 2, f"correlation, {what}", s, "r_null / r_swap / r", "A")
        n.pair(key, r, x, f"decoder above {what}", s)
    n.add("r.swap.kept", 100 * each(acc, "r_swap").mean() / r.mean(), 0, "share of r kept with another trial's EEG (%)", src, "r_swap, r", "ratio of the means")
    lift = read("f2_people", FIG).query("view == 'all seeds'").groupby(["muscle", "subject"])[["a", "d"]].apply(lambda g: np.corrcoef(g.a, g.d)[0, 1]).groupby("muscle").median()
    for m in MUSCLES:
        n.add(f"r.average.{m}", lift[m], 2, f"recorded against decoded average lift, {m}", "figures/f2_people.csv", "a, d", "median of 12")
    miss, kind = read("fs_missed", FIG), read("fs_example_r", FIG).drop_duplicates("kind").set_index("kind").subject
    n.add("missed.share", 100 * miss.missed.mean(), 1, "test lifts decoded as rest (%), seed 0", "figures/fs_missed.csv", "missed")
    n.add("missed.nobody", (miss.groupby("subject").missed.sum() == 0).sum(), 0, "participants without a missed lift", "figures/fs_missed.csv", "missed")
    n.add("missed.typical", 100 * miss[miss.subject == kind["typical"]].missed.mean(), 1, "missed lifts of the typical participant (%)", "figures/fs_missed.csv", "missed")


def timing(n: Numbers) -> None:
    act, edge = (read(f) for f in ("activity", "edges"))
    act, edge = act[act.frac == 0.5], edge[edge.frac == 0.5]
    b = lambda s: each(act[act.source == s], "balanced_accuracy")
    n.add("ba.decoder", b("decoder").mean(), 2, "active or at rest, decoder", "activity.csv", "balanced_accuracy", "A")
    for m in MUSCLES:
        n.add(f"ba.decoder.{m}", one_muscle(act[act.source == "decoder"], "balanced_accuracy", m), 2, f"active or at rest, {m}", "activity.csv", "balanced_accuracy", "M")
    for key, s in (("ba.led", "cue timing"), ("ba.events", "event timing")):
        n.add(key, b(s).mean(), 2, f"active or at rest, {s}", "activity.csv", "balanced_accuracy", "A")
        n.pair(key, b("decoder"), b(s), f"decoder above {s}", "activity.csv")
    e = lambda s, which, col: each(edge[(edge.source == s) & (edge.edge == which)], col)
    for which in ("onset", "offset"):
        a, d = e("decoder", which, "abs_error"), e("fixed delay after LED", which, "abs_error")
        n.add(f"{which}.error", a.mean(), 2, f"median {which} error (s), decoder", "edges.csv", "abs_error", "A")
        n.add(f"{which}.error.delay", d.mean(), 2, f"median {which} error (s), fixed delay", "edges.csv", "abs_error", "A")
        n.pair(f"{which}.error", a, d, f"{which} error larger than with the fixed delay", "edges.csv")
        for col, key in (("r", f"{which}.r"), ("r_given_led_off", f"{which}.r.given_led_off"))[:1 if which == "onset" else 2]:
            a, z = e("decoder", which, col), e("decoder moved in time", which, col)
            n.add(key, a.mean(), 2, f"{which} lift by lift ({col}), decoder", "edges.csv", col, "A")
            n.add(f"{key}.null", z.mean(), 2, f"{which} lift by lift ({col}), prediction moved in time", "edges.csv", col, "A")
            n.pair(key, a, z, f"{which} {col} above its null", "edges.csv")
            n.add(f"{key}.p0", wilcoxon(a).pvalue, 4, f"{which} {col} against 0: p", "edges.csv", col, "Wilcoxon over 12")


def whole_lift(n: Numbers) -> None:
    """LED timing over the whole lift, 0 to 8 s after the LED (scripts/led_full_lift.py), against the decoder."""
    d, src = read("led_full_lift", CHECKS), "checks/led_full_lift.csv"
    of = lambda source, measure: each(d[(d.source == source) & (d.measure == measure)], "value")
    for key, measure, what in (("r", "r", "correlation"), ("ba", "balanced_accuracy", "active or at rest"), ("cc", "cc", "CC on the published EMG target")):
        led = of("LED time, whole lift", measure)
        n.add(f"{key}.led_whole", led.mean(), 2, f"{what}, LED timing over the whole lift", src, "value", "A"), n.pair(f"{key}.led_whole", led, of("decoder", measure), f"{what}: LED timing over the whole lift above the decoder", src)
    both, led = of("LED time and decoder", "r_apart_mix"), of("LED time, whole lift", "r_apart")
    n.add("r.led_and_decoder", both.mean(), 2, "correlation within a series, weighted sum of LED timing and decoder", src, "value", "A"), n.add("r.led_within", led.mean(), 2, "correlation within a series, LED timing over the whole lift", src, "value", "A")
    n.pair("r.led_and_decoder", both, led, "LED timing and decoder above LED timing alone", src)


def coverage(n: Numbers) -> None:
    edge = read("edges")
    for key, source in (("decoder", "decoder"), ("led", "cue timing"), ("null", "decoder moved in time")):
        d = edge[(edge.frac == 0.5) & (edge.source == source) & (edge.edge == "onset")]
        n.add(f"coverage.{key}", 100 * each(d, "coverage").mean(), 0, f"lifts in which the rule finds onset and offset, {source} (%)", "edges.csv", "coverage", "A")


def baseline(n: Numbers) -> None:
    """Post hoc check of the beta baseline (scripts/beta_baseline.py)."""
    gap, b, m = (read(f, CHECKS) for f in ("lift_gaps", "beta_baseline", "beta_baseline_match"))
    x, src = gap.gap.dropna(), "checks/lift_gaps.csv"
    n.add("base.overlap", 100 * (x < 0).mean(), 0, "lifts whose baseline starts before the previous movement ended (%)", src, "gap"), n.add("base.close", 100 * ((x >= 0) & (x < 1.5)).mean(), 0, "lifts whose baseline starts within 1.5 s after it (%)", src, "gap")
    n.add("base.n_clean.min", b.n_clean.min(), 0, "lifts with a clean baseline per participant, smallest", "checks/beta_baseline.csv", "n_clean"), n.add("base.n_clean.max", b.n_clean.max(), 0, "the same, largest", "checks/beta_baseline.csv", "n_clean")
    acc = read("beta_and_accuracy", CHECKS).set_index("subject").r
    for kind, key in (("test", "all"), ("clean", "clean")):
        d = b.pivot(index="subject", columns="name", values=kind)
        n.add(f"base.{key}.drop", d[list(SENSORIMOTOR)].mean().mean(), 1, f"beta drop over the sensorimotor electrodes, {key} (%)", "checks/beta_baseline.csv", kind, "participants, electrodes")
        n.add(f"base.{key}.top4", ", ".join(d.mean().nlargest(4).index), 0, f"electrodes with the largest drop, {key}", "checks/beta_baseline.csv", kind)
        rho, p = spearmanr(d.loc[acc.index, list(SENSORIMOTOR)].mean(axis=1), acc)
        n.add(f"base.{key}.accuracy.rho", rho, 2, f"beta drop against accuracy, {key}: Spearman", "checks/beta_baseline.csv", kind), n.add(f"base.{key}.accuracy.p", p, 3, f"the same, {key}: p", "checks/beta_baseline.csv", kind)
    for kind, key in (("test", "all"), ("clean", "clean"), ("test_odd", "odd"), ("test_even", "even")):
        d, src = m[m["map"] == kind], "checks/beta_baseline_match.csv"
        n.add(f"base.{key}.rho", d.rho.mean(), 3, f"attention against beta drop, Spearman, {key}", src, "rho"), n.add(f"base.{key}.rho.p", sign_flip_p(d.rho.to_numpy()), 4, f"the same, {key}: p", src, "rho", "sign flips over 12")
        n.add(f"base.{key}.match", d.match.mean(), 2, f"hot-spot match, {key}", src, "match"), n.add(f"base.{key}.match.n", (d["shift"] < d.chance).sum(), 0, f"nearer than turned maps, {key}: participants", src, "shift, chance", "count"), n.add(f"base.{key}.match.p", wilcoxon(d.chance, d["shift"]).pvalue, 4, f"nearer than turned maps, {key}: p", src, "shift, chance", "Wilcoxon over 12")


def hold(n: Numbers) -> None:
    """Descriptive: does the beta drop last into the hold? Stored maps over all lifts, the baseline of rule C3."""
    d, src = pd.read_csv(ROOT / "eeg_controls/results/reference/reference_maps.csv"), "eeg_controls/results/reference/reference_maps.csv"
    d = -d[(d.kind == "erd") & (d.band == "beta") & d.electrode.isin(SENSORIMOTOR)].groupby(["window", "subject"]).value.mean().unstack("window").loc[PEOPLE]
    n.add("hold.beta", d.hold.mean(), 0, "beta drop from 0.5 to 1.5 s after lift-off, sensorimotor electrodes (%)", src, "value", "electrodes, participants"), n.add("hold.beta.before", d.lift_off.mean(), 0, "beta drop in the second before lift-off, the same lifts (%)", src, "value", "electrodes, participants")
    n.pair("hold.beta", d.lift_off, d.hold, "beta drop larger before lift-off than in the hold", src)


def published_split(n: Numbers) -> None:
    """Supplementary note 1: earlier runs with the target and split of Amiri and Shalchyan."""
    for key, folder, model, meaning in (("own_features", "protocol_B", "pure model", "our features"), ("their_features", "protocol_A", "pure model", "their features"), ("events", "protocol_A", "timing phase", "event times, no EEG")):
        src = f"pure_eeg/results/{folder}/summary.csv"
        n.add(f"theirs.{key}", pd.read_csv(ROOT / src).set_index("model").cc[model], 2, f"CC under the published split, {meaning}", src, "cc", "60 runs")
    runs = lambda name: pd.read_csv(ROOT / f"pure_eeg/results/{name}.csv")
    linear, plain, gap = runs("protocol_A/mlr"), runs("protocol_A/model"), runs("protocol_A_gap5s/model")
    n.add("theirs.linear", linear.cc.mean(), 2, "CC under the published split, their linear model fitted by us", "pure_eeg/results/protocol_A/mlr.csv", "cc", "60 runs")
    n.add("theirs.gap", gap.cc.mean(), 2, "CC under the published split, 5 s around the test part left out of training", "pure_eeg/results/protocol_A_gap5s/model.csv", "cc", "12 runs, repeat 0"), n.add("theirs.no_gap", plain[plain["repeat"].isin(gap["repeat"])].cc.mean(), 2, "the same repeat without the gap", "pure_eeg/results/protocol_A/model.csv", "cc", "12 runs, repeat 0")


def maps(n: Numbers) -> None:
    f4 = read("f4_electrodes", FIG).query("view == 'all seeds'")
    for g, k in (("sensorimotor", len(SENSORIMOTOR)), ("edge", len(ARTIFACT)), ("other", 32 - len(SENSORIMOTOR) - len(ARTIFACT))):
        n.add(f"att.{g}", f4[f4.group == g].att.sum(), 0, f"attention on the {g} electrodes (%)", "figures/f4_electrodes.csv", "att", "A, summed")
        n.add(f"att.{g}.even", 100 * k / 32, 0, f"even share of the {g} electrodes (%)", "number of electrodes / 32")
    m = read("fs_maps", FIG)
    s = m[m.name.isin(SENSORIMOTOR)].groupby(["subject", "seed"]).att.sum().groupby("subject").mean()
    n.add("att.sensorimotor.n", (s > 100 * len(SENSORIMOTOR) / 32).sum(), 0, "participants above the even share", "figures/fs_maps.csv", "att", "count")
    n.add("att.top3", ", ".join(f4.nlargest(3, "att").name), 0, "electrodes with the largest shares", "figures/f4_electrodes.csv", "att")
    used = [int(np.load(x)["n_events"]) for x in glob.glob(str(PAPER / "interp/maps/*_lift_off.npz"))]
    n.add("n.lifts.maps.min", min(used), 0, "test lifts behind a map, smallest", "interp/maps", "n_events"), n.add("n.lifts.maps.max", max(used), 0, "test lifts behind a map, largest", "interp/maps", "n_events")
    al, beta = read("fs_alike", FIG), read("fs_beta_shift", FIG).set_index("subject")
    al = al[(al.p1 != al.p2) | (al.s1 != al.s2)]
    own, other = al[al.p1 == al.p2].groupby("p1"), al[al.p1 != al.p2].groupby("p1")
    src = "figures/fs_alike.csv"
    n.add("match.seeds", own.score.mean().mean(), 2, "hot-spot match between seeds", src, "score", "pairs, participants"), n.pair("match.seeds", own.score.mean(), other.score.mean(), "seeds match better than participants", src)
    n.add("match.people", other.score.mean().mean(), 2, "hot-spot match between participants", src, "score", "pairs, participants"), n.pair("match.people", other.score.mean(), other.score.mean() * 0, "participants match better than turned maps", src)
    n.add("match.beta", beta.score.mean(), 2, "hot-spot match with the beta drop, test lifts", "figures/fs_beta_shift.csv", "score", "mean map of the seeds"), n.pair("match.beta", beta.chance, beta["shift"], "nearer than turned maps", "figures/fs_beta_shift.csv")
    n.add("map.rho.seeds", own.rho.mean().mean(), 2, "Spearman between seeds", src, "rho"), n.add("map.rho.people", other.rho.mean().mean(), 2, "Spearman between participants", src, "rho")
    lag = read("fs_layer_lag", FIG)
    near = lag[lag.lag.abs() <= 0.5].groupby(["subject", "seed", "layer"]).v.mean().unstack()
    n.add("layers.near", (near[1] > near[2]).sum(), 0, "decoders whose first transformer layer looks nearer in time", "figures/fs_layer_lag.csv", "v, within 0.5 s", "count of 36")
    shuffled = read("fs_shuffled", FIG).groupby("method").rho.mean()
    n.add("map.shuffled_weights", shuffled["grad"], 2, "Spearman with the map of shuffled weights", "figures/fs_shuffled.csv", "rho", "mean of 36"), n.add("map.shuffled_weights.plain", shuffled["rollout"], 2, "the same without gradients", "figures/fs_shuffled.csv", "rho", "mean of 36")


def removal(n: Numbers) -> None:
    occ, extra, one = read("occlusion"), read("occlusion_random_shuffled"), read("electrodes")
    all_ = pd.concat([occ, extra[extra.kind == "random"]])
    d = lambda kind, name, fill="mean": each(all_[(all_.kind == kind) & (all_.name == name) & (all_["fill"] == fill)], "drop")
    for region in ("sensorimotor", "edge", "other"):
        for fill, tail, src in (("mean", "", "occlusion.csv"), ("shuffled", ".shuffled", "occlusion.csv, occlusion_random_shuffled.csv")):
            a, b = d("region", region, fill), d("random", region, fill)
            n.add(f"drop.{region}{tail}", a.mean(), 2, f"r lost without the {region} electrodes, {fill} filling", src, "drop", "A")
            n.add(f"drop.{region}{tail}.random", b.mean(), 2, f"r lost without random sets of that size, {fill} filling", src, "drop", "A, 20 sets")
            n.pair(f"drop.{region}{tail}", a, b, f"{region} above random sets, {fill} filling", src)
    for fill, tail in (("mean", ""), ("shuffled", ".shuffled")):
        band = {b: d("band", b, fill) for b in ("beta", "alpha", "low gamma", "theta")}
        for b, x in band.items():
            n.add(f"drop.{b.replace(' ', '_')}{tail}", x.mean(), 2, f"r lost without {b}, {fill} filling", "occlusion.csv", "drop", "A")
        rest = [b for b in band if b != "beta"]
        for b, p in zip(rest, holm([wilcoxon(band["beta"], band[b]).pvalue for b in rest])):
            n.add(f"beta_above.{b.replace(' ', '_')}{tail}.p", p, 4, f"beta above {b}, {fill} filling: p (Holm)", "occlusion.csv", "drop", "Wilcoxon, Holm over 3")
            n.add(f"beta_above.{b.replace(' ', '_')}{tail}.n", (band["beta"] > band[b]).sum(), 0, f"beta above {b}, {fill} filling: participants", "occlusion.csv", "drop", "count")
        n.pair(f"sensorimotor_above_edge{tail}", d("region", "sensorimotor", fill), d("region", "edge", fill), f"sensorimotor above edge, {fill} filling", "occlusion.csv")
        for p in PEOPLE:
            for name, x in (("sensorimotor", d("region", "sensorimotor", fill)), ("edge", d("region", "edge", fill)), ("beta", band["beta"]), ("low_gamma", band["low gamma"])):
                n.add(f"drop.{name}{tail}.{p}", x[p], 2, f"r lost without {name}, {p}, {fill} filling", "occlusion.csv", "drop", "muscles, seeds")
    for region in ("sensorimotor", "edge", "other"):
        n.add(f"drop.beta_{region}", d("band_region", f"beta, {region}").mean(), 2, f"r lost without beta at the {region} electrodes", "occlusion.csv", "drop", "A")
    for e in ("C3", "C4"):
        x = each(one[one.electrode == e], "drop")
        n.add(f"drop.{e}", x.mean(), 3, f"r lost without {e}", "electrodes.csv", "drop", "A"), n.add(f"drop.{e}.n", (x > 0).sum(), 0, f"participants with a loss without {e}", "electrodes.csv", "drop", "count")
    rho = read("f6_follows", FIG).query("view == 'all seeds'").rho
    n.add("follow.rho", rho.mean(), 2, "attention against loss, Spearman within participants", "figures/f6_follows.csv", "rho"), n.add("follow.n", (rho > 0).sum(), 0, "participants above 0", "figures/f6_follows.csv", "rho", "count"), n.add("follow.p", wilcoxon(rho).pvalue, 4, "against 0: p", "figures/f6_follows.csv", "rho", "Wilcoxon over 12")
    top = read("f6_deletion", FIG).query("view == 'all seeds' and fraction == 0.05").groupby("method").value.mean()
    n.add("deletion.map", top["grad"], 2, "output change, top 5% of the map removed", "figures/f6_deletion.csv", "value"), n.add("deletion.random", top["random"], 3, "output change, random 5% removed", "figures/f6_deletion.csv", "value")


def published(n: Numbers) -> None:
    am, lit = read("amiri"), pd.read_csv(ROOT / "paper/literature/published_values.csv").set_index("key")
    c = {m: each(d, "cc") for m, d in am.groupby("model")}
    names = {"decoder": "decoder", "their mLR": "linear_refit", "cue timing": "led", "event timing": "events", "CNN-LSTM (published)": "cnnlstm", "mLR (published)": "linear_published", "MLP (published)": "mlp_published"}
    others = [m for m in names if m != "decoder"]
    p = dict(zip(others, holm([wilcoxon(c["decoder"], c[m]).pvalue for m in others])))
    for m, k in names.items():
        n.add(f"cc.{k}", c[m].mean(), 2, f"CC on the published EMG target, {m}", "amiri.csv", "cc", "A")
        if m != "decoder":
            n.add(f"cc.{k}.n", (c["decoder"] > c[m]).sum(), 0, f"decoder above {m}: participants", "amiri.csv", "cc", "count"), n.add(f"cc.{k}.p", p[m], 4, f"decoder above {m}: p (Holm over 6)", "amiri.csv", "cc", "Wilcoxon, Holm")
    for m in MUSCLES:
        n.add(f"cc.decoder.{m}", one_muscle(am[am.model == "decoder"], "cc", m), 2, f"CC, decoder, {m}", "amiri.csv", "cc", "M"), n.add(f"cc.cnnlstm.{m}", one_muscle(am[am.model == "CNN-LSTM (published)"], "cc", m), 2, f"CC, published CNN-LSTM, {m}", "amiri.csv", "cc", "M")
    if round(c["CNN-LSTM (published)"].mean(), 2) != lit.value["cc.cnnlstm.all"]:
        raise ValueError("the published mean differs from their Table 2")
    n.add("cc.cnnlstm.subset", lit.value["cc.cnnlstm.subset"], 2, "published CNN-LSTM, two muscles in five participants", "paper/literature/published_values.csv", "value")


    for key in lit.index[lit.index.str.startswith("lit.")]:
        n.add(key, lit.value[key], 2, lit.wording[key], "paper/literature/published_values.csv", "value")


def small(n: Numbers) -> None:
    m, src = read("muscle_matrix", CHECKS), "checks/muscle_matrix.csv"
    same, rec = m.output == m.envelope, m.seed == -1
    n.add("transfer.own", m[same & ~rec].groupby("subject").r.mean().mean(), 2, "output against its own muscle", src, "r", "A"), n.add("transfer.other", m[~same & ~rec].groupby("subject").r.mean().mean(), 2, "output against the other muscles", src, "r", "A")
    n.add("transfer.recorded", m[~same & rec].groupby("subject").r.mean().mean(), 2, "recorded muscles against each other", src, "r")
    for (a, b), v in m[~rec].groupby(["output", "envelope", "subject"]).r.mean().groupby(["output", "envelope"]).mean().items():
        n.add(f"transfer.{a}.{b}", v, 2, f"output for {a} against envelope of {b}", src, "r", "seeds, participants")
    b = read("beta_and_accuracy", CHECKS)
    for key, column, what in (("explore.beta", "beta_drop", "sensorimotor electrodes, test lifts"), ("explore.beta_all_lifts", "beta_drop_all_lifts", "sensorimotor electrodes, all lifts"),
                              ("explore.beta_other", "beta_drop_other", "the other 21 electrodes, test lifts")):
        rho, p = spearmanr(b[column], b.r)
        half = 1.96 * np.sqrt((1 + rho ** 2 / 2) / (len(b) - 3))                  # Bonett and Wright (2000)
        for k, v, d, name in (("rho", rho, 2, "Spearman"), ("p", p, 3, "p"), ("low", np.tanh(np.arctanh(rho) - half), 2, "95% interval, lower end"), ("high", np.tanh(np.arctanh(rho) + half), 2, "95% interval, upper end")):
            n.add(f"{key}.{k}", v, d, f"exploratory, beta drop ({what}) against accuracy: {name}", "checks/beta_and_accuracy.csv", f"{column}, r")
    n.add("explore.n", len(b), 0, "exploratory: participants", "checks/beta_and_accuracy.csv", "subject", "count")


def review(n: Numbers) -> None:
    """Post hoc checks from stored data (scripts/review_checks.py, scripts/review_summary.py); Table S5."""
    src = "checks/review_summary.csv"
    d = read("review_summary", CHECKS).set_index("what")

    def pair(key, what, decimals=2):
        r = d.loc[what]
        for k, v, places in (("value", r["mean"], decimals), ("against", r.against, decimals), ("gain", r.difference, decimals), ("low", r.low, decimals), ("high", r.high, decimals), ("n", r.above, 0), ("below", 12 - r.above, 0), ("p", r.p, 4)):
            n.add(f"rv.{key}.{k}", v, places, f"{what}: {k}", src, k)

    pair("own", "decoder: own against other"), pair("own_led", "LED timing: own against other"), pair("own_both", "own minus other: decoder against LED timing")
    for key, known in (("led", "LED on and off known"), ("length", "LED on and off, length known")):
        for who, name in (("decoder", "decoder"), ("timing", "LED timing")):
            for null in ("random", "neighbour"):
                pair(f"{key}.{who}.{null}", f"{known}; {name}: same lift against {null} lift", 3)
    n.add("rv.left", 100 * d.loc["share of variance left in the envelope", "mean"].iloc[-1], 0, "variance of the envelope left without the average lift (%)", src, "mean")
    null = read("review_null", CHECKS)
    for key, name in (("onset", "onset r"), ("offset", "offset r"), ("offset_led", "offset r given LED-off")):
        x = null[null.measure == name]
        n.add(f"rv.{key}.value", x.observed.mean(), 2, f"{name}, lift by lift", "checks/review_null.csv", "observed"), n.add(f"rv.{key}.against", x.null_mean.mean(), 2, f"{name}, lifts permuted", "checks/review_null.csv", "null_mean")
        n.add(f"rv.{key}.n", (x.observed > x.null_mean).sum(), 0, f"{name} above permuted lifts: participants", "checks/review_null.csv", "observed, null_mean", "count"), n.add(f"rv.{key}.p", x.p_permutation.iloc[0], 4, f"{name}: share of permutations at or above", "checks/review_null.csv", "p_permutation")
        n.add(f"rv.{key}.p_shift", d.loc[f"{name}: share of shifts at or above the observed value", "mean"], 3, f"{name}: share of 200 shifts at or above", src, "mean")
    for region in ("sensorimotor", "frontal edge", "temporal edge", "occipital edge"):
        for band in ("beta", "low gamma"):
            pair(f"sign.{region.split()[0]}.{band.replace(' ', '_')}", f"output, {region}, {band}")
    g = read("review_signs", CHECKS)
    n.add("rv.sign.P1", g[(g.what == "output") & (g.region == "occipital edge") & (g.band == "low gamma") & (g.subject == "P1")].r.mean(), 2, "output and low gamma at occipital electrodes, P1", "checks/review_signs.csv", "r", "seeds")
    h = read("review_hold", CHECKS).groupby("window")[["all", "clean"]].mean().loc["hold"]
    n.add("rv.hold.all", h["all"], 1, "beta drop in the hold, all test lifts (%)", "checks/review_hold.csv", "all"), n.add("rv.hold.clean", h.clean, 1, "beta drop in the hold, clean baselines (%)", "checks/review_hold.csv", "clean")


def retrained(n: Numbers) -> None:
    """Decoders trained from the start without a band or region, seed 0 (pure_eeg/retrain.py); rules R1 and R2."""
    from pure_eeg.retrain import CONDITIONS, losses, rules as outcomes
    t, src = losses(read("retrain"), read("occlusion")), "retrain.csv, occlusion.csv"
    w = t.pivot(index="subject", columns="condition", values="loss").loc[PEOPLE]
    n.add("rt.full", t.r_full.groupby(t.subject).first().mean(), 2, "correlation of the full decoder, seed 0", "occlusion.csv", "r", "A")
    pick = np.random.default_rng(0).integers(0, 12, (10_000, 12))
    for c in CONDITIONS:
        k, d = c.replace(" ", "_"), t[t.condition == c]
        n.add(f"rt.{k}", w[c].mean(), 2, f"r lost when trained without {c}", src, "loss", "A"), n.add(f"rt.{k}.old", d.loss_not_retrained.mean(), 2, f"r lost without {c}, not retrained, seed 0", "occlusion.csv", "drop", "A")
        low, high = np.percentile(w[c].to_numpy()[pick].mean(1), [2.5, 97.5])
        n.add(f"rt.{k}.low", low, 2, f"the same, interval, {c}", src), n.add(f"rt.{k}.high", high, 2, f"the same, interval, {c}", src)
        n.pair(f"rt.{k}", w[c], w[c] * 0, f"trained without {c}: loss above 0", src)
    n.add("rt.beta.kept", 100 * (t[t.condition == "beta"].r / t[t.condition == "beta"].r_full).mean(), 0, "share of r kept without beta (%)", src, "", "mean of the participants")
    n.add("rt.beta.largest", (w[["beta", "alpha", "low gamma"]].idxmax(axis=1) == "beta").sum(), 0, "participants with the largest band loss for beta", src, "loss", "count")
    o = outcomes(t)
    for i, k in zip(o.index, ("beta_alpha", "beta_low_gamma", "sensorimotor_edge")):
        n.add(f"rt.{k}.p", o.p_rule[i], 3, f"{o.comparison[i]}: p", src, "loss", "Wilcoxon, Holm in R1"), n.add(f"rt.{k}.n", o.higher[i], 0, f"{o.comparison[i]}: participants", src, "loss", "count"), n.add(f"rt.{k}.outcome", o.outcome[i], 0, f"{o.comparison[i]}: outcome", src)


def rules(n: Numbers) -> None:
    """The fixed rules as Table 2 shows them; outcomes are read from the stored verdicts (tests/test_paper_numbers.py checks them)."""
    crit, summ = read("criteria").set_index("criterion"), read("summary").set_index("measure")
    for c in crit.index:
        n.add(f"rule.{c}", "passed" if crit.passed[c] else "failed", 0, f"outcome of {c}", "criteria.csv", "passed")
        n.add(f"rule.{c}.value", crit.value[c], {"C1": 0, "C3": 4, "C5": 4}.get(c, 3), f"value of {c}", "criteria.csv", "value")
    number = lambda c, pattern: float(re.search(pattern, crit.detail[c])[1])
    n.add("rule.C2.n", number("C2", r"seed: (\d+) of 12"), 0, "participants whose seeds agree above the null", "criteria.csv", "detail")
    n.add("rule.C3.rho", number("C3", r"mean rho ([-\d.]+)"), 3, "mean Spearman with the beta drop, all lifts", "criteria.csv", "detail")
    n.add("rule.C5.difference", number("C5", r"mean difference ([-\d.]+)"), 3, "distance between muscles minus between seeds", "criteria.csv", "detail")
    holds = lambda text: bool(summ.loc[[i for i in summ.index if i.startswith(text)], "rule_holds"].map(lambda x: str(x) == "True").all())
    for key, start in (("O1", "O1 "), ("O2", "O2 "), ("O3", "O3 "), ("T1", "T1 "), ("T2", "T2 ")):
        n.add(f"rule.{key}", "passed" if holds(start) else "failed", 0, f"outcome of {key}", "summary.csv", "rule_holds")
    maps_, beta = read("fs_maps", FIG), read("beta_drop", CHECKS).pivot(index="subject", columns="name", values="test")
    s0 = maps_[maps_.seed == 0].pivot(index="subject", columns="name", values="att").loc[PEOPLE]
    rho = [spearmanr(s0.loc[p], beta.loc[p, s0.columns])[0] for p in PEOPLE]
    n.add("rule.C3.test_lifts.rho", np.mean(rho), 3, "C3 repeated with the beta drop of the test lifts (robustness)", "figures/fs_maps.csv, checks/beta_drop.csv"), n.add("rule.C3.test_lifts.p", sign_flip_p(rho), 4, "the same: p", "figures/fs_maps.csv, checks/beta_drop.csv", "", "sign flips over 12")


PARTS = (settings, prediction, timing, whole_lift, coverage, maps, hold, published_split, baseline, removal, published, small, review, retrained, rules)


def build() -> pd.DataFrame:
    n = Numbers()
    for part in PARTS:
        part(n)
    return n.table()


# ---- outputs -------------------------------------------------------------------------------------------------------

def tex(text: str) -> str:
    return re.sub(r"^-", r"\\ensuremath{-}", text)


def macros(d: pd.DataFrame) -> str:
    lines = ["% Written by paper/eeg_decoder/scripts/numbers.py from the saved results. Do not edit.",
             r"\makeatletter", r"\newcommand{\val}[1]{\@ifundefined{val@#1}{\PackageError{numbers}{no number for #1}{}}{\@nameuse{val@#1}}}"]
    for r in d.itertuples():
        lines.append(rf"\@namedef{{val@{r.key}}}{{{tex(r.text)}}}")
        if not isinstance(r.value, str):
            lines += [rf"\@namedef{{val@{r.key}:{k}}}{{{tex(text_of(r.value, k))}}}" for k in range(5)]
    return "\n".join([*lines, r"\makeatother", ""])


def lookup(d: pd.DataFrame, key: str) -> str:
    name, _, decimals = key.partition(":")
    row = d[d.key == name]
    if row.empty:
        raise KeyError(f"no number for {key}")
    return text_of(row.value.iloc[0], int(decimals)) if decimals else row.text.iloc[0]


def readable(source: str, d: pd.DataFrame) -> str:
    """captions.tex as Markdown, each number in square brackets."""
    body = source.split("%% begin", 1)[1].split("\n", 1)[1]
    body = re.sub(r"\\val\{([^}]+)\}", lambda m: f"[{lookup(d, m[1])}]", body)
    body = re.sub(r"\\setcaption\{([^}]+)\}\{%\n(.*?)\n\}\n", lambda m: m[2] + "\n", body, flags=re.S)
    body = re.sub(r"\\textbf\{([^}]*)\}", r"**\1**", body)
    body = re.sub(r"^%% ?(.*)$", r"\1", body, flags=re.M)
    return body.replace(r"\%", "%").replace("--", "to").replace("``", '"').replace("''", '"').strip() + "\n"


def main() -> None:
    d = build()
    d.to_csv(CHECKS / "numbers.csv", index=False)
    TEX.mkdir(exist_ok=True)
    (TEX / "numbers.tex").write_text(macros(d), encoding="utf-8", newline="")
    source = TEX / "captions.tex"
    if source.exists():
        (HERE.parent / "figures" / "captions.md").write_text(readable(source.read_text(encoding="utf-8"), d), encoding="utf-8", newline="")
    print(f"{len(d)} numbers from {d.source.nunique()} sources")


if __name__ == "__main__":
    main()
