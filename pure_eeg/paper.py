"""Everything paper 1 needs from the pure EEG decoder, on our EEG features and our whole-series split, as named steps
shared by main_eeg_decoder.ipynb and the command line (design: docs/superpowers/specs/2026-12-25-decoder-run-stage-design.md).

  train         seeds 0, 1, 2 for all 12 participants (36 runs; finished runs are skipped). Trains: the user runs it
  accuracy      r, VAF and CCC on the test series, block-shuffle null, phase-matched trial swap -> accuracy.csv;
                the cue and event timing models on the same split -> timing.csv
  onset_offset  when each muscle switches on and off, lift by lift (pure_eeg.edges) -> edge_lifts.csv, edges.csv,
                activity.csv
  maps          attention maps at lift-off (every run) and at hand start and release (seed 0) -> interp/maps/
  criteria      criteria C1 to C5 with three seeds for all 12 participants -> criteria.csv
  occlusion     bands and regions removed from the EEG (pure_eeg.occlusion) -> occlusion.csv
  amiri         the same predictions scored on Amiri and Shalchyan's EMG target, next to their published Table 2 and
                their linear model fitted on our split -> amiri.csv
  summary       one table with every headline number, its test and its rule -> summary.csv
  electrodes    each electrode removed alone -> electrodes.csv; only when named with --step, not part of "all"
  random_shuffled  post hoc: the random sets of `occlusion` with time-shuffled filling -> occlusion_random_shuffled.csv;
                only when named with --step

Results go to pure_eeg/results/paper/; the earlier result folders are only read. Slow per-run results are kept in runs/
and predictions/ with the hash of the best.pt they came from, so an interrupted step continues where it stopped and a
retrained run is recomputed. Steps after train use the finished runs and say how many are missing; summary marks its
table as incomplete until all 36 are there. Run from the repository root:
    env/Scripts/python.exe -m pure_eeg.paper --step train
    env/Scripts/python.exe -m pure_eeg.paper --step accuracy,onset_offset,maps,criteria,occlusion,amiri,summary
    env/Scripts/python.exe -m pure_eeg.paper --step all --dry-run
"""
import argparse
import shutil
import time

import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt
from scipy.stats import wilcoxon

from . import edges, maps as MP, occlusion, run
from .config import PAPER_SEED_PLAN, strict_run_dir
from .protocol import MUSCLES, TABLE2_CSV, their_metrics

STAGE = "paper"
STEPS = [
    ("train", "the pure EEG decoder, three seeds for every participant, whole series held out", True),
    ("accuracy", "accuracy, block-shuffle null, trial swap, and the timing models", False),
    ("onset_offset", "muscle onset and offset, lift by lift", False),
    ("maps", "attention maps at lift-off, hand start and release", False),
    ("criteria", "interpretability criteria C1 to C5", False),
    ("occlusion", "bands and regions removed from the EEG", False),
    ("amiri", "our decoder on Amiri and Shalchyan's EMG target", False),
    ("summary", "every headline number in one table", False),
]
STEP_NAMES = [s[0] for s in STEPS]
EXTRA = [("electrodes", "each electrode removed alone (Figure 6a)", False),
         ("random_shuffled", "the random electrode sets with time-shuffled filling (post hoc robustness check)", False)]    # command line only, not in the notebook or "all"
MAP_EVENTS = {"lift_off": (0, 1, 2), "hand_start": (0,), "release": (0,)}     # event -> seeds
TIMING = {"cue": "cue timing", "phase": "event timing"}                       # v3.timing variant -> name in the tables
DECODER, DELAY, NULL = "decoder", "fixed delay after LED", "decoder moved in time"   # NULL: edges.null_prediction


class PaperContext(run.PureContext):
    """run.PureContext with three seeds for every participant and the outputs in results/paper/."""

    def __init__(self, **kw):
        super().__init__(**kw)
        self.seed_plan, self.seeds = PAPER_SEED_PLAN, sorted(PAPER_SEED_PLAN)
        self.models = {}                                           # (seed, participant) -> decoder loaded from best.pt

    @property
    def out(self):
        return self.folder(STAGE)


# ---- helpers -------------------------------------------------------------------------------------------------------

def _begin(ctx, name: str, files) -> bool:
    """Print the step's header; in a dry run also its outputs, and return False so the step stops there."""
    _, text, trains = next(s for s in STEPS + EXTRA if s[0] == name)
    ctx.log(f"Step {name}: {text} ({'trains' if trains else 'no training'})")
    if ctx.dry_run:
        for f in files:
            ctx.log(f"    would write {ctx.out / f}")
        return False
    ctx.written = []
    return True


def _save(ctx, df: pd.DataFrame, name: str) -> pd.DataFrame:
    path = ctx.out / name
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    ctx.written.append(path)
    return df


def read(ctx, name: str):
    """A table of results/paper/, or None until its step has written it."""
    path = ctx.out / name
    return pd.read_csv(path) if path.exists() else None


def finished_runs(ctx) -> list:
    """[(seed, participant, checkpoint folder)] of the finished runs of the plan; logs how many are missing."""
    plan = [(s, p, strict_run_dir(s, p, ctx.checkpoints)) for s, p in run.strict_runs(ctx)]
    done = [r for r in plan if run._finished(r[2]) and (r[2] / "best.pt").exists()]
    if len(done) < len(plan):
        ctx.log(f"    INCOMPLETE: {len(done)} of {len(plan)} runs finished; missing "
                + ", ".join(f"seed {s} P{p}" for s, p, _ in plan if (s, p) not in {r[:2] for r in done}))
    return done


def _model(ctx, seed: int, p: int) -> tuple:
    """(decoder, config, data) of one finished run; the checkpoint's stored config must be kinematics-free."""
    run._need_data(ctx)
    if (seed, p) not in ctx.models:
        from v3.model import build_student
        model = build_student(ctx.cfg, ctx.data[f"P{p}"]["muscle_prior"]).to(ctx.device)
        run._load_checkpoint(model, strict_run_dir(seed, p, ctx.checkpoints), ctx.device)
        ctx.models[seed, p] = model.eval()
    return ctx.models[seed, p], ctx.cfg, ctx.data[f"P{p}"]


def _per_run(ctx, kind: str, compute) -> pd.DataFrame:
    """compute(model, cfg, data, seed, p) -> DataFrame for every finished run, kept in runs/{kind}_s{seed}_P{p}.csv."""
    frames = []
    for seed, p, folder in finished_runs(ctx):
        path, sha = ctx.out / "runs" / f"{kind}_s{seed}_P{p}.csv", MP.file_sha(folder / "best.pt")
        df = pd.read_csv(path) if path.exists() else None
        if df is None or df["checkpoint_sha"].iloc[0] != sha:
            t0 = time.time()
            df = compute(*_model(ctx, seed, p), seed, p).assign(subject=f"P{p}", seed=seed, checkpoint_sha=sha)
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".tmp")
            df.to_csv(tmp, index=False)
            tmp.replace(path)
            ctx.log(f"    P{p} seed {seed}: done in {time.time() - t0:.0f} s")
        frames.append(df)
    return pd.concat(frames, ignore_index=True).drop(columns="checkpoint_sha") if frames else pd.DataFrame()


def predictions(ctx, seed: int, p: int) -> dict:
    """{test series: (T, 5) predicted envelope at 50 Hz} of one finished run, kept in predictions/s{seed}_P{p}.npz."""
    from v3.infer import normalise_eeg
    path = ctx.out / "predictions" / f"s{seed}_P{p}.npz"
    sha = MP.file_sha(strict_run_dir(seed, p, ctx.checkpoints) / "best.pt")
    if path.exists():
        with np.load(path) as z:
            if str(z["checkpoint_sha"]) == sha:
                return {int(k): z[k] for k in z.files if k != "checkpoint_sha"}
    model, cfg, sd = _model(ctx, seed, p)
    out = {int(t["series"]): occlusion.predict(model, normalise_eeg(t, sd["norm"], cfg["eeg"]["clip"]), sd["norm"], cfg,
                                               ctx.device) for t in sd["tokens"]["test"]}
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, checkpoint_sha=sha, **{str(k): v for k, v in out.items()})
    return out


def timing_model(ctx, p: int, variant: str) -> dict:
    """The cue or event timing model of one participant on our split (v3.timing), fitted once and kept in timing/."""
    from v3.timing import cached_timing
    return cached_timing(ctx.out / "timing", p, ctx.data[f"P{p}"]["tokens"], variant)


def participant_means(df: pd.DataFrame, col: str) -> pd.Series:
    """One value per participant: muscles averaged within each seed, then seeds. P1 to P12 in order."""
    per = df.groupby(["subject", "seed"])[col].mean().groupby("subject").mean()
    return per.loc[sorted(per.index, key=lambda s: int(s[1:]))]


def compare(a, b=0.0) -> dict:
    """Two-sided Wilcoxon signed-rank of a against b over participants, with the number of participants where a > b."""
    d = (a - b).dropna()
    return {"n": len(d), "n_higher": int((d > 0).sum()), "p": float(wilcoxon(d).pvalue) if (d != 0).any() else np.nan}


# ---- steps ---------------------------------------------------------------------------------------------------------

def step_train(ctx) -> dict:
    """run.step_train_strict over the three-seed plan (checkpoints next to the existing whole-series runs)."""
    _begin(ctx, "train", [])
    return run.step_train_strict(ctx)                              # a dry run lists what would train and what is skipped


def run_accuracy(model, cfg, sd, seed, p, device) -> pd.DataFrame:
    """One run: r, VAF, CCC at 500 Hz and r at 50 Hz, the block-shuffle null and the phase-matched swap, per muscle.
    The null draws are those of v3.evaluate.evaluate_student (same generator and order), predicted in batches."""
    from v2.evaluate import _r, block_shuffle, block_swap, standard_metrics
    from v2.tokens import to_samples
    from v3.infer import normalise_eeg
    from v3.nulls import evaluate_phase_matched_swap
    test, norm, names = sd["tokens"]["test"], sd["norm"], sd["names"]
    z = [normalise_eeg(t, norm, cfg["eeg"]["clip"]) for t in test]
    ends = np.cumsum([len(x) for x in z])[:-1]
    target, joined = np.concatenate([t["emg_full"] for t in test]), np.concatenate(z)
    tokens = lambda parts: [occlusion.predict(model, x, norm, cfg, device) for x in parts]
    at_500 = lambda pred: np.concatenate([np.maximum(to_samples(y, t["n_samples"]), 0.0) for y, t in zip(pred, test)])
    pred = tokens(z)
    out = standard_metrics(at_500(pred), target, names)[["muscle", "r", "vaf", "ccc"]]
    out["r_50"] = _r(np.concatenate(pred), np.concatenate([t["emg"] for t in test]))
    rng, null = np.random.default_rng(cfg["evaluation"]["seed"]), []
    for _ in range(int(cfg["evaluation"]["n_null"])):
        null.append(_r(at_500(tokens(np.split(block_shuffle(joined, cfg["tokens"]["window"], rng), ends))), target))
        block_swap(joined, cfg["tokens"]["window"], rng)           # keeps the generator in step with evaluate_student
    out["r_null"], out["r_null_95"] = np.mean(null, axis=0), np.percentile(null, 95, axis=0)
    swap = evaluate_phase_matched_swap(model, test, sd["lifts"]["test"], norm, cfg, device, names)
    return out.merge(swap[["muscle", "r_swap", "n_draws"]], on="muscle")


def check_against_earlier(ctx, table: pd.DataFrame) -> float:
    """Largest difference in r and in the shuffle null from the earlier evaluation of the same checkpoints
    (g1_strict/standard.csv, nulls.csv); logged, NaN when those tables do not exist."""
    old = ctx.folder("g1_strict")
    if not (old / "standard.csv").exists() or table.empty:
        return np.nan
    std, null = pd.read_csv(old / "standard.csv"), pd.read_csv(old / "nulls.csv")
    keys = ["subject", "seed", "muscle"]
    both = table.merge(std[std.rate == 500][keys + ["r"]], on=keys, suffixes=("", "_old"))
    both = both.merge(null[keys + ["E_r_shuffle_mean"]], on=keys)
    if both.empty:
        return np.nan
    worst = max((both.r - both.r_old).abs().max(), (both.r_null - both.E_r_shuffle_mean).abs().max())
    ctx.log(f"    check: {len(both)} earlier values reproduced, largest difference {worst:.5f}"
            + ("" if worst < 0.002 else "  WARNING: more than 0.002, find out why before using this table"))
    return worst


def step_accuracy(ctx) -> dict:
    if not _begin(ctx, "accuracy", ["accuracy.csv", "timing.csv"]):
        return {}
    from v3.timing import score_timing
    t0 = time.time()
    table = _per_run(ctx, "accuracy", lambda m, cfg, sd, s, p: run_accuracy(m, cfg, sd, s, p, ctx.device))
    if table.empty:
        return {}
    _save(ctx, table, "accuracy.csv")
    worst = check_against_earlier(ctx, table)
    run._need_data(ctx)
    timing = pd.concat([score_timing(timing_model(ctx, p, v), ctx.data[f"P{p}"]["tokens"]["test"], ctx.data[f"P{p}"]["names"])
                        .assign(subject=f"P{p}", seed=0, source=name) for p in ctx.participants for v, name in TIMING.items()])
    _save(ctx, timing[timing.rate == 500][["subject", "seed", "source", "muscle", "r", "vaf", "ccc"]], "timing.csv")
    ctx.log(f"    decoder r {participant_means(table, 'r').mean():.3f}, null {participant_means(table, 'r_null').mean():.3f}, "
            f"trial swap {participant_means(table, 'r_swap').mean():.3f}")
    run._footer(ctx, t0)
    return {"accuracy": table, "timing": timing, "max_difference": worst}


def step_onset_offset(ctx) -> dict:
    if not _begin(ctx, "onset_offset", ["edge_lifts.csv", "edges.csv", "activity.csv"]):
        return {}
    t0 = time.time()
    runs = finished_runs(ctx)
    if not runs:
        return {}
    run._need_data(ctx)
    lifts, activity = [], []
    for p in sorted({p for _, p, _ in runs}):
        sd = ctx.data[f"P{p}"]
        sources = {(DECODER, s): predictions(ctx, s, p) for s, q, _ in runs if q == p}
        for v, name in TIMING.items():
            sources[name, 0] = {int(t["series"]): t["y_tok"] for t in timing_model(ctx, p, v)["test"]}
        sources[DELAY, 0] = None
        for frac in edges.FRACS:
            delays = edges.fixed_delays(sd["tokens"]["train"], frac)
            for (source, seed), pred in sources.items():
                tag = dict(subject=f"P{p}", seed=seed, source=source, frac=frac)
                for t in sd["tokens"]["test"]:
                    y = None if pred is None else pred[int(t["series"])]
                    if source == DECODER:
                        lifts.append(edges.lift_table(t["emg"], edges.null_prediction(y), t["lifts"], sd["names"], frac)
                                     .assign(series=int(t["series"]), **{**tag, "source": NULL}))
                    lifts.append(edges.lift_table(t["emg"], y, t["lifts"], sd["names"], frac, delays)
                                 .assign(series=int(t["series"]), **tag))
                    if y is not None:
                        activity.append(pd.DataFrame({"muscle": sd["names"], "series": int(t["series"]),
                                                      "balanced_accuracy": edges.balanced_accuracy(t["emg"], y, frac)})
                                        .assign(**tag))
    lifts, activity = pd.concat(lifts, ignore_index=True), pd.concat(activity, ignore_index=True)
    table = edges.score(lifts)
    for df, name in ((lifts, "edge_lifts.csv"), (table, "edges.csv"), (activity, "activity.csv")):
        _save(ctx, df, name)
    main = table[table.frac == edges.PRIMARY]
    ctx.log("    median error (s), mean over muscles and participants:\n"
            + main.groupby(["edge", "source"]).abs_error.mean().unstack("edge").round(3).to_string())
    run._footer(ctx, t0)
    return {"lifts": lifts, "edges": table, "activity": activity}


def step_maps(ctx) -> dict:
    """Map files as run.step_strict_maps writes them. A lift-off map the earlier stage made from the same best.pt is
    copied instead of computed again."""
    if not _begin(ctx, "maps", [f"interp/maps/s{{seed}}_P{{p}}_{e}.npz (seeds {s})" for e, s in MAP_EVENTS.items()]):
        return {}
    t0, count = time.time(), {"written": 0, "copied": 0, "skipped": 0}
    for seed, p, folder in finished_runs(ctx):
        sha = MP.file_sha(folder / "best.pt")
        for event in [e for e, seeds in MAP_EVENTS.items() if seed in seeds]:
            out, old = (MP.maps_path(ctx.results, st, seed, p, event) for st in (STAGE, "g1_strict"))
            if out.exists() and MP.stored_checkpoint_sha(out) == sha:
                count["skipped"] += 1
                continue
            if old.exists() and MP.stored_checkpoint_sha(old) == sha:
                out.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(old, out)
                count["copied"] += 1
                continue
            model, cfg, sd = _model(ctx, seed, p)
            m = MP.checkpoint_maps(model, sd["tokens"]["test"], sd["norm"], p, cfg, ctx.device, event)
            m.update(muscles=list(sd["names"]), checkpoint_sha=sha)
            MP.save_maps(m, out)
            count["written"] += 1
            ctx.log(f"    P{p} seed {seed} {event}: {m['n_events']} events ({(time.time() - t0) / 60:.1f} min so far)")
    ctx.log(f"    maps: {count}")
    run._footer(ctx, t0)
    return count


def step_criteria(ctx) -> dict:
    if not _begin(ctx, "criteria", ["criteria.csv"]):
        return {}
    from .criteria import ERD_CSV, evaluate, meaningful
    try:
        df = evaluate(STAGE, results=ctx.results, erd_csv=ctx.root / ERD_CSV)
    except FileNotFoundError as err:                               # C2 and C5 need the lift-off maps of all 36 runs
        ctx.log(f"    not decided: {str(err)[:160]} ...")
        return {}
    for row in df.itertuples():
        ctx.log(f"    {row.criterion} {'pass' if row.passed else 'FAIL'}: {row.detail}")
    return {"criteria": df, "meaningful": meaningful(df)}


def step_occlusion(ctx) -> dict:
    if not _begin(ctx, "occlusion", ["occlusion.csv"]):
        return {}
    from v2.electrodes import channel_names
    t0 = time.time()
    table = _per_run(ctx, "occlusion", lambda m, cfg, sd, s, p: occlusion.occlude(
        m, sd["tokens"]["test"], sd["norm"], cfg, ctx.device, channel_names(cfg), sd["names"]))
    if table.empty:
        return {}
    _save(ctx, table, "occlusion.csv")
    main = table[(table["fill"] == "mean") & table.kind.isin(["band", "region", "random"])]
    ctx.log("    mean drop of r:\n" + main.groupby(["kind", "name"], sort=False)["drop"].mean().round(4).to_string())
    run._footer(ctx, t0)
    return {"occlusion": table}


def step_electrodes(ctx) -> dict:
    if not _begin(ctx, "electrodes", ["electrodes.csv"]):
        return {}
    from v2.electrodes import channel_names
    t0 = time.time()
    table = _per_run(ctx, "electrodes", lambda m, cfg, sd, s, p: occlusion.one_electrode(
        m, sd["tokens"]["test"], sd["norm"], cfg, ctx.device, channel_names(cfg), sd["names"]))
    if table.empty:
        return {}
    _save(ctx, table, "electrodes.csv")
    ctx.log("    largest mean drops of r:\n" + table.groupby("electrode")["drop"].mean().nlargest(6).round(4).to_string())
    run._footer(ctx, t0)
    return {"electrodes": table}


def step_random_shuffled(ctx) -> dict:
    """The rules O2 and O3 use mean filling and are not touched by this table."""
    if not _begin(ctx, "random_shuffled", ["occlusion_random_shuffled.csv"]):
        return {}
    from v2.electrodes import channel_names
    t0 = time.time()
    table = _per_run(ctx, "random_shuffled", lambda m, cfg, sd, s, p: occlusion.random_sets_shuffled(
        m, sd["tokens"]["test"], sd["norm"], cfg, ctx.device, channel_names(cfg), sd["names"]))
    if table.empty:
        return {}
    _save(ctx, table, "occlusion_random_shuffled.csv")
    old = read(ctx, "occlusion.csv")
    if old is not None:
        keys = ["kind", "name", "fill", "draw", "muscle", "subject", "seed"]
        both = table[table.kind == "region"].merge(old, on=keys, suffixes=("", "_old"))
        ctx.log(f"    check: {len(both)} stored region values reproduced, largest difference {(both.r - both.r_old).abs().max():.5f}")
    ctx.log("    mean drop of r:\n" + table[table.kind == "random"].groupby("name", sort=False)["drop"].mean().round(4).to_string())
    run._footer(ctx, t0)
    return {"random_shuffled": table}


def step_amiri(ctx) -> dict:
    """CC on their target (0.7 Hz envelope, 10 Hz) of the predictions on our two test series. The prediction gets the
    same 0.7 Hz low-pass. Only CC is compared: their target has other units, so R2 and nRMSE would need a refit."""
    if not _begin(ctx, "amiri", ["amiri.csv"]):
        return {}
    from .features import strict_data
    t0, rows = time.time(), []
    sos = butter(4, 0.7, btype="low", fs=edges.FS, output="sos")
    target = {}
    for seed, p, _ in finished_runs(ctx):
        if p not in target:
            d = strict_data(p, results=ctx.results)                # their target of all 9 series, cached by b_data
            target[p] = {int(s): d["emg"][a:b] for s, (a, b) in zip(d["series"], d["series_bounds"])}
        x, y = [], []
        for s, pred in sorted(predictions(ctx, seed, p).items()):
            low = sosfiltfilt(sos, pred, axis=0)[::5]
            n = min(len(low), len(target[p][s]))
            x.append(low[:n]), y.append(target[p][s][:n])
        rows.append(pd.DataFrame({"subject": f"P{p}", "seed": seed, "muscle": MUSCLES, "model": DECODER, "split": "ours",
                                  "cc": their_metrics(np.concatenate(y), np.concatenate(x))["cc"]}))
    if not rows:
        return {}
    linear = ctx.folder("protocol_A") / "strict_linear.csv"
    if linear.exists():                                            # their target, our split; written by a_strict_linear
        t = pd.read_csv(linear)
        name = {"mLR": "their mLR", "timing cue": "cue timing", "timing phase": "event timing"}
        rows.append(t.assign(model=t.model.map(name), seed=0, split="ours")[["subject", "seed", "muscle", "model", "split", "cc"]])
    else:
        ctx.log(f"    no {linear}: their linear model on our split is left out")
    t = pd.read_csv(TABLE2_CSV)
    t = t[t.participant != "overall"]
    rows.append(pd.DataFrame({"subject": "P" + t.participant.astype(str), "seed": 0, "muscle": t.muscle,
                              "model": t.method + " (published)", "split": "theirs", "cc": t.cc_mean}))
    table = _save(ctx, pd.concat(rows, ignore_index=True), "amiri.csv")
    ctx.log("    CC on their target:\n" + table.groupby(["model", "split"], sort=False).cc.mean().round(3).to_string())
    run._footer(ctx, t0)
    return {"amiri": table}


def summarise(tables: dict) -> pd.DataFrame:
    """Headline numbers from the saved tables: part, measure, value, reference, n_higher (participants above the
    reference), n, p (two-sided Wilcoxon over participants) and, where a rule was fixed, whether it holds."""
    from v3.evaluate import holm
    rows = []

    def add(part, measure, value, reference=np.nan, test=None, holds=None):
        rows.append({"part": part, "measure": measure, "value": value, "reference": reference,
                     **{k: (test or {}).get(k, np.nan) for k in ("n_higher", "n", "p")}, "rule_holds": holds})

    acc, timing = tables.get("accuracy"), tables.get("timing")
    if acc is not None:
        r = participant_means(acc, "r")
        add("prediction", "r, our test series", r.mean())
        add("prediction", "VAF (%)", participant_means(acc, "vaf").mean())
        for name, ref in [("block-shuffle null", participant_means(acc, "r_null"))] + (
                [] if timing is None else [(n, participant_means(timing[timing.source == n], "r")) for n in TIMING.values()]):
            add("prediction", f"r against {name}", r.mean(), ref.mean(), compare(r, ref))
        swap = participant_means(acc, "r_swap")
        add("prediction", "r with another trial's EEG, events aligned", swap.mean(), r.mean(), compare(swap, r))
    activity, edge = tables.get("activity"), tables.get("edges")
    if activity is not None:
        a = activity[activity.frac == edges.PRIMARY]
        dec, cue = (participant_means(a[a.source == s], "balanced_accuracy") for s in (DECODER, TIMING["cue"]))
        t = compare(dec, cue)
        add("onset and offset", "T1 active or rest, balanced accuracy, against cue timing", dec.mean(), cue.mean(), t,
            t["p"] < 0.05 and dec.mean() > cue.mean())
    if edge is not None:
        e = edge[edge.frac == edges.PRIMARY]
        get = lambda source, which, col: participant_means(e[(e.source == source) & (e.edge == which)], col)
        for which in ("onset", "offset"):
            dec = get(DECODER, which, "abs_error")
            for ref in (DELAY, TIMING["cue"], TIMING["phase"]):
                x = get(ref, which, "abs_error")
                add("onset and offset", f"{which} error (s), against {ref}", dec.mean(), x.mean(), compare(dec, x))
        for which, c, text, rule in (("onset", "r", "onset lift by lift, r", False), ("offset", "r", "T2 offset lift by lift, r", True),
                                     ("offset", "r_given_led_off", "T2 offset lift by lift after removing LED-off, r", True)):
            dec, null = get(DECODER, which, c), get(NULL, which, c)
            t = max(compare(dec, null), compare(dec), key=lambda x: x["p"])          # above the null and above 0
            add("onset and offset", f"{text}, against the decoder moved in time", dec.mean(), null.mean(), t,
                (t["p"] < 0.05 and dec.mean() > max(null.mean(), 0)) if rule else None)
    crit = tables.get("criteria")
    if crit is not None:
        for c in crit.itertuples():
            add("interpretability", c.criterion, c.value, c.threshold, holds=bool(c.passed))
    occ = tables.get("occlusion")
    if occ is not None:
        main = occ[occ["fill"] == "mean"]
        drop = lambda kind, name: participant_means(main[(main.kind == kind) & (main.name == name)], "drop")
        beta = drop("band", "beta")
        others = [b for b in main[main.kind == "band"].name.unique() if b != "beta"]
        tests = [compare(beta, drop("band", b)) for b in others]
        for b, t, p in zip(others, tests, holm([t["p"] for t in tests])):
            ref = drop("band", b).mean()
            add("interpretability", f"O1 r lost without beta, against without {b} (Holm)", beta.mean(), ref, {**t, "p": p},
                p < 0.05 and beta.mean() > ref)
        for rule, region, sign in (("O2", "sensorimotor", 1), ("O3", "edge", -1)):
            x, ref = drop("region", region), drop("random", region)
            t = compare(x, ref)
            holds = t["p"] < 0.05 and sign * (x.mean() - ref.mean()) > 0 and (rule == "O3" or t["n_higher"] >= 10)
            add("interpretability", f"{rule} r lost without {region} electrodes, against random sets", x.mean(), ref.mean(), t, holds)
    ami = tables.get("amiri")
    if ami is not None:
        cc = {m: participant_means(d, "cc") for m, d in ami.groupby("model", sort=False)}
        others = [m for m in cc if m != DECODER]
        tests = [compare(cc[DECODER], cc[m]) for m in others]
        for m, t, p in zip(others, tests, holm([t["p"] for t in tests])):
            add("Amiri and Shalchyan", f"CC on their target, against {m} (Holm)", cc[DECODER].mean(), cc[m].mean(), {**t, "p": p})
    return pd.DataFrame(rows)


def step_summary(ctx) -> dict:
    if not _begin(ctx, "summary", ["summary.csv"]):
        return {}
    names = ("accuracy", "timing", "edges", "activity", "criteria", "occlusion", "amiri")
    tables = {n: read(ctx, f"{n}.csv") for n in names}
    planned = sum(len(ps) for ps in PAPER_SEED_PLAN.values())
    runs = lambda d: d[["subject", "seed"]].drop_duplicates().shape[0]
    count = {n: 0 if tables[n] is None else runs(tables[n]) for n in ("accuracy", "occlusion")}
    if tables["amiri"] is not None:
        count["amiri"] = runs(tables["amiri"][tables["amiri"].model == DECODER])
    absent = [n for n, d in tables.items() if d is None]
    complete = not absent and all(c == planned for c in count.values())
    table = summarise(tables).assign(complete=complete)
    if table.empty:
        ctx.log("    no result table yet")
        return {}
    _save(ctx, table, "summary.csv")
    if not complete:
        ctx.log(f"    INCOMPLETE, do not quote these numbers: missing tables {absent or 'none'}; runs per table {count} "
                f"of {planned}")
    ctx.log(table.drop(columns="complete").round(4).to_string(index=False))
    return {"summary": table, "complete": complete}


STEP_FUNCTIONS = {name: globals()[f"step_{name}"] for name in [*STEP_NAMES, *(s[0] for s in EXTRA)]}


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(description="paper 1 steps of the pure EEG decoder (see the module docstring)")
    ap.add_argument("--step", default="all", help=f"one or more of {', '.join(STEP_FUNCTIONS)}, comma separated, or all")
    ap.add_argument("--participants", default="all")
    ap.add_argument("--dry-run", action="store_true", help="print the steps and their outputs, run and write nothing")
    ap.add_argument("--device", choices=["cpu", "cuda"], default=None, help="default: cuda when available, else cpu")
    a = ap.parse_args(argv)
    device = None
    if a.device:
        import torch
        device = torch.device(a.device)
    steps = STEP_NAMES if a.step == "all" else a.step.split(",")
    unknown = [s for s in steps if s not in STEP_FUNCTIONS]
    if unknown:
        raise ValueError(f"unknown step(s) {unknown}; the steps are {', '.join(STEP_FUNCTIONS)} or all")
    ctx = PaperContext(participants=a.participants, dry_run=a.dry_run, device=device)
    return {s: STEP_FUNCTIONS[s](ctx) for s in steps}


if __name__ == "__main__":
    main()
