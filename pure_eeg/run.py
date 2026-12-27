"""The pure EEG analysis as named steps, shared by the notebook and the command line (as v3/run.py).

  setup         config, participants, the seed plan and folders
  train_strict  the pure EEG model under the strict protocol (whole series held out) for every (seed, participant)
                of SEED_PLAN; finished runs are skipped. Trains: the user runs this step
  strict_eval   standard metrics, nulls and the phase-matched swap of every finished strict run, and a comparison with
                the EEG-only model trained with the per-hold term (v3 E0) and the timing models phase and cue;
                refuses while a planned run has no finished checkpoint, unless --allow-missing (then the missing
                runs are logged and listed in g1_strict/missing_runs.csv)
  g0_maps       plain and gradient-weighted rollout maps (pure_eeg.maps) of the v3 E0 checkpoints, seeds 0, 1, 2 for
                every participant, at lift-off and first touch -> g0_first_look/interp/maps/; inference only
  strict_maps   the same maps of every strict run of SEED_PLAN -> g1_strict/interp/maps/; inference only
                Both map steps refuse when a checkpoint they read is missing or unfinished (a dry run names it), and
                skip a map file only when it was made from the current best.pt (its epoch and hash are stored in it).
  g0_criteria   criteria C1 to C5 (pure_eeg.criteria) of the G0 lift-off maps -> g0_first_look/criteria.csv;
                exploratory, never decides
  strict_criteria  the same of the strict runs' maps -> g1_strict/criteria.csv
                Both criteria steps read all 12 participants' map files (whatever --participants says) and refuse when
                one is missing.
  b_data        protocol B data (pure_eeg.features): our band power and their envelope of the surface and mixed series
                at 10 Hz, lifts and the 40 parts; and the target and events of all 9 series for the strict counterpart
                -> protocol_B/cache/
  b_timing      timing-only ridge (pure_eeg.timing), variants phase and cue, under their protocol (repeats 0..4, guard
                gap 0 and 5 s) and with whole series held out (repeat -1) -> protocol_B/timing.csv; ridge fits only
  train_b       the pure EEG model under their protocol at 10 Hz (CONFIG_B: window 80, stride 20), one run per
                participant and repeat 0..4 (seed = repeat), trained on the 38 training parts; finished runs are
                skipped. Trains: the user runs this step
  b_eval        CC, R2 and nRMSE of every finished B run on its test part (stitched inference, hop 40) ->
                protocol_B/model.csv, and protocol_B/summary.csv: overall CC of the pure model and the timing ridge
                (phase, cue; gap 0) next to their Table 2; refuses while a run is missing, unless --allow-missing.
                Logs whether B is positive (spec 5.3) once g1_strict/criteria.csv exists
  Protocol A (spec 5.4; built now, run only if B is positive): their EEG features from the raw 500 Hz EEG, 5 bands.
  --step all stops after b_eval: the A steps run only when named. a_timing, train_a, a_eval and a_strict_linear
  refuse until protocol_A/mlr.csv exists and passes the reproduction gate, unless --ignore-gate (investigation only)
  a_data        their target and EEG features (pure_eeg.features.their_eeg_features, z-scored with each repeat's
                training parts) of the surface and mixed series, lifts and the 40 parts; and all 9 series with the
                strict split's training statistics -> protocol_A/cache/
  a_mlr         their mLR (least squares on the 160 features) per participant and repeat -> protocol_A/mlr.csv; logs
                the reproduction gate (overall CC within 0.05 of their 0.56; if not, stop and investigate before
                reading any other A result); fits only
  a_timing      the timing-only ridge under protocol A (repeats 0..4, gap 0 and 5 s) -> protocol_A/timing.csv
  train_a       the pure EEG model on their features (CONFIG_A), one run per participant and repeat; finished runs
                are skipped. Trains: the user runs this step
  a_eval        as b_eval -> protocol_A/model.csv and summary.csv (with the mLR row); no B verdict
  a_strict_linear  mLR and the timing ridge with whole series held out (strict split, ruling R7)
                -> protocol_A/strict_linear.csv; fits only
The pure model never sees kinematic data: no teacher, guide off, per-hold loss term at weight 0
(pure_eeg.config.check_kinematics_free runs before any training). Tokens, splits, normalisation and the muscle prior
come from the v3 data loading (training series only). Run from the repository root:
    env/Scripts/python.exe -m pure_eeg.run --step train_strict --participants all
    env/Scripts/python.exe -m pure_eeg.run --step train_b --participants all
    env/Scripts/python.exe -m pure_eeg.run --step train_a --participants all     # only if B is positive, after a_mlr
    env/Scripts/python.exe -m pure_eeg.run --step all --dry-run          # what would run (setup to b_eval) and where
    env/Scripts/python.exe -m pure_eeg.run --step g0_maps --device cuda
"""
import argparse
import copy
import itertools
import time
from pathlib import Path

import numpy as np
import pandas as pd

from v3.run import PHASE_METRICS, Context, _footer, _need_data

from .config import CONFIG_A, CONFIG_B, CONFIG_PURE, SEED_PLAN, b_run_dir, check_kinematics_free, strict_run_dir
from .timing import N_REPEATS

STEPS = [
    ("setup", "config, participants, the seed plan and folders", False),
    ("train_strict", "pure EEG model under the strict protocol, every (seed, participant) of the seed plan", True),
    ("strict_eval", "metrics, nulls and phase-matched swap of the strict runs, compared with v3 E0 and timing", False),
    ("g0_maps", "rollout and gradient-weighted rollout maps of the v3 E0 checkpoints (G0)", False),
    ("strict_maps", "rollout and gradient-weighted rollout maps of the strict runs (G1)", False),
    ("g0_criteria", "criteria C1 to C5 of the G0 maps (exploratory, never decides)", False),
    ("strict_criteria", "criteria C1 to C5 of the strict runs' maps (G1)", False),
    ("b_data", "protocol B data at 10 Hz: our band power, their envelope, lifts and parts", False),
    ("b_timing", "timing-only ridge under protocol B and with whole series held out", False),
    ("train_b", "pure EEG model under protocol B at 10 Hz, every (repeat, participant)", True),
    ("b_eval", "metrics of the protocol B runs on their test parts, summary next to their Table 2", False),
    ("a_data", "protocol A data at 10 Hz: their EEG features and envelope, lifts and parts", False),
    ("a_mlr", "their mLR under protocol A, with the reproduction gate", False),
    ("a_timing", "timing-only ridge under protocol A", False),
    ("train_a", "pure EEG model under protocol A on their features, every (repeat, participant)", True),
    ("a_eval", "metrics of the protocol A runs on their test parts, summary next to their Table 2", False),
    ("a_strict_linear", "mLR and timing-only ridge on protocol A's data with whole series held out", False),
]
STEP_NAMES = [s[0] for s in STEPS]
ALL_STEPS = STEP_NAMES[:STEP_NAMES.index("b_eval") + 1]     # --step all: protocol A runs only when named (spec 5.4)
A_GATED = ("a_timing", "train_a", "a_eval", "a_strict_linear")  # refused until the mLR reproduction gate passed
STRICT_TABLES = ["standard.csv", "nulls.csv", "phase_swap.csv", "comparison.csv"]
E0_EVAL = "results/v3/step7_evaluate_students"          # v3 E0: the EEG-only model trained with the per-hold term
G0_CHECKPOINTS, G0_SEEDS = "outputs/checkpoints_v3", (0, 1, 2)   # v3 E0 runs, E0/s{seed}/P{p}; read only


class PureContext(Context):
    """v3's Context with the pure config, the seed plan and the pure folders. Step outputs go to results/{name}/;
    the tokens of every participant are cached in results/data/cache/ (v3's data loading, rebuilt when stale)."""

    def __init__(self, participants="all", dry_run=False, device=None, root=".", log=print, rebuild_data=False,
                 allow_missing=False, ignore_gate=False, gap_s=0.0):
        super().__init__(participants=participants, dry_run=dry_run, device=device, root=root, log=log,
                         rebuild_data=rebuild_data)
        self.gap_s = float(gap_s)               # guard gap (s) around held-out parts in training: protocols A and B only
        self.allow_missing = allow_missing        # strict_eval over a subset of the seed plan (missing runs listed)
        self.ignore_gate = ignore_gate            # run the A steps after a_mlr although the gate did not pass
        self.cfg = copy.deepcopy(CONFIG_PURE)
        self.seed_plan = SEED_PLAN                # seed -> participants of the whole-series runs
        self.seeds, self.guided_scales = sorted(SEED_PLAN), []
        self.results = self.root / self.cfg["outputs"]["results_dir"]
        self.checkpoints = self.root / self.cfg["outputs"]["checkpoint_dir"]
        self.e0_eval, self.phase_metrics = self.root / E0_EVAL, self.root / PHASE_METRICS
        self.cfg_b, self.repeats = copy.deepcopy(CONFIG_B), list(range(N_REPEATS))     # protocol B
        self.checkpoints_b = self.root / self.cfg_b["outputs"]["checkpoint_dir"]
        self.cfg_a = copy.deepcopy(CONFIG_A)                                            # protocol A
        self.checkpoints_a = self.root / self.cfg_a["outputs"]["checkpoint_dir"]

    def folder(self, name: str):
        return self.results / name


def _header(ctx: PureContext, name: str, would=()) -> bool:
    """Print the step's header; in a dry run also what it would do, and return False so the step stops there."""
    _, text, trains = STEPS[STEP_NAMES.index(name)]
    ctx.log(f"Step {name}: {text} ({'trains' if trains else 'no training'})")
    if ctx.dry_run:
        for line in would:
            ctx.log(f"    would {line}")
        return False
    ctx.written = []
    return True


def strict_runs(ctx: PureContext) -> list:
    """(seed, participant) of every strict run of the seed plan among the context's participants."""
    return [(seed, p) for seed, ps in sorted(ctx.seed_plan.items()) for p in ps if p in ctx.participants]


def _finished(folder) -> bool:
    return (folder / "history.json").exists()                 # fit_guided writes it only when a run has ended


def _load_checkpoint(model, folder, device, pure: bool = True) -> dict:
    """Load folder/best.pt into model and return the checkpoint (epoch, state, history, config). pure: refuse it unless
    its stored config is kinematics-free (check_kinematics_free), so a run trained with the per-hold term or the guide
    is never reported as pure; False only for G0 (the v3 E0 runs, trained with the per-hold term, exploratory)."""
    import torch
    path = Path(folder) / "best.pt"
    ck = torch.load(path, map_location=device, weights_only=False)
    if pure:
        if "config" not in ck:
            raise ValueError(f"{path}: no stored config, so the run cannot be shown to be kinematics-free")
        try:
            check_kinematics_free(ck["config"])
        except ValueError as err:
            raise ValueError(f"{path}: {err}") from None
    model.load_state_dict(ck["state"])
    return ck


# ---- steps ---------------------------------------------------------------------------------------------------------

def step_setup(ctx: PureContext) -> dict:
    check_kinematics_free(ctx.cfg)
    if not _header(ctx, "setup"):
        return {}
    loss, g = ctx.cfg["loss"], ctx.cfg["guide"]
    ctx.log(f"    participants {ctx.participants}, strict runs {len(strict_runs(ctx))} "
            f"(seed plan {ctx.seed_plan}), results {ctx.results}, checkpoints {ctx.checkpoints}")
    ctx.log(f"    loss weights main {loss['w_main']}, ccc {loss['w_ccc']}, diff {loss['w_diff']}, per-hold {loss['w_lift']}; "
            f"guide scale {g['scale']}, schedule {g['schedule']!r}, no teacher")
    return {}


def step_train_strict(ctx: PureContext) -> dict:
    check_kinematics_free(ctx.cfg)
    runs = [(seed, p, strict_run_dir(seed, p, ctx.checkpoints)) for seed, p in strict_runs(ctx)]
    todo = [r for r in runs if not _finished(r[2])]
    would = [f"{'train' if r in todo else 'skip (finished)'} seed {r[0]} P{r[1]} -> {r[2]}" for r in runs]
    if not _header(ctx, "train_strict", would):
        return {}
    import torch
    from v3.guide import build_heads
    from v3.model import build_student
    from v3.train import fit_guided
    t0 = time.time()
    for seed, p, folder in runs:
        if (seed, p, folder) not in todo:
            ctx.log(f"    P{p} seed {seed}: finished earlier, skipped ({folder})")
    if todo:
        _need_data(ctx)
    for seed, p, folder in todo:
        sd = ctx.data[f"P{p}"]
        cfg = copy.deepcopy(ctx.cfg)
        cfg["training"]["seed"] = seed
        torch.manual_seed(seed)
        student, heads = build_student(cfg, sd["muscle_prior"]).to(ctx.device), build_heads(cfg)
        hist = fit_guided(student, None, heads, sd["train_ds"], sd["val_ds"], cfg, ctx.device, folder,
                          log=lambda *_: None)
        ctx.runs[(seed, p)] = dict(student=student, history=hist, cfg=cfg)
        ctx.log(f"    P{p} seed {seed}: {hist['epochs_run']} epochs, best epoch {hist['best_epoch']} -> {folder}")
    _footer(ctx, t0)
    return {"trained": len(todo), "skipped": len(runs) - len(todo)}


def _load_strict_runs(ctx: PureContext) -> list:
    """Strict runs that finished in an earlier session: load their best.pt. Returns the (seed, participant) of the seed
    plan that have no finished checkpoint (no history.json) and are not in ctx.runs, each logged. Each loaded
    checkpoint's stored config must be kinematics-free."""
    from v3.model import build_student
    missing = [(s, p) for s, p in strict_runs(ctx)
               if (s, p) not in ctx.runs and not _finished(strict_run_dir(s, p, ctx.checkpoints))]
    for s, p in missing:
        ctx.log(f"    P{p} seed {s}: planned but no finished checkpoint ({strict_run_dir(s, p, ctx.checkpoints)})")
    pending = [(s, p) for s, p in strict_runs(ctx) if (s, p) not in ctx.runs and (s, p) not in missing]
    if pending:
        _need_data(ctx)
    for seed, p in pending:
        cfg = copy.deepcopy(ctx.cfg)
        cfg["training"]["seed"] = seed
        student = build_student(cfg, ctx.data[f"P{p}"]["muscle_prior"]).to(ctx.device)
        history = _load_checkpoint(student, strict_run_dir(seed, p, ctx.checkpoints), ctx.device)["history"]
        ctx.runs[(seed, p)] = dict(student=student, history=history, cfg=cfg)
    return missing


def _add_mean(out: pd.DataFrame, df, keys, col: str, name: str) -> pd.DataFrame:
    """out with a column `name`: the mean of df[col] per keys (NaN where df has no row or no table)."""
    if df is None or df.empty:
        return out.assign(**{name: np.nan})
    return out.merge(df.groupby(keys)[col].mean().rename(name).reset_index(), on=keys, how="left")


def _read(path):
    return pd.read_csv(path) if path.exists() else None


def compare_with_e0(pure_standard, pure_phase_swap, e0_standard_csv, e0_phase_swap_csv, timing_csv) -> pd.DataFrame:
    """One row per (subject, seed) of the pure runs: mean over muscles of r at 500 Hz of the pure model (pure_r) and of
    v3 E0 with the same seed (e0_r), pure_minus_e0, the timing models phase_r and cue_r (per subject), and the drop of r
    under the phase-matched swap of both models (pure_swap_delta, e0_swap_delta). A missing reference is NaN."""
    def at_500(df):
        return df[df["rate"] == 500] if df is not None and "rate" in df else df

    def e0_only(df):
        return df[df["condition"] == "E0"] if df is not None else None

    keys = ["subject", "seed"]
    out = at_500(pure_standard).groupby(keys)["r"].mean().rename("pure_r").reset_index()
    out = _add_mean(out, at_500(e0_only(_read(e0_standard_csv))), keys, "r", "e0_r")
    out["pure_minus_e0"] = out["pure_r"] - out["e0_r"]
    timing = _read(timing_csv)
    for variant in ("phase", "cue"):
        rows = None if timing is None else timing[timing["variant"] == variant]
        out = _add_mean(out, rows, ["subject"], "r", f"{variant}_r")
    out = _add_mean(out, pure_phase_swap, keys, "delta", "pure_swap_delta")
    out = _add_mean(out, e0_only(_read(e0_phase_swap_csv)), keys, "delta", "e0_swap_delta")
    return out.sort_values(keys).reset_index(drop=True)


def step_strict_eval(ctx: PureContext) -> dict:
    folder = ctx.folder("g1_strict")
    if not _header(ctx, "strict_eval", [f"write {folder / f}" for f in STRICT_TABLES]):
        return {}
    from v3.evaluate import evaluate_student
    from v3.nulls import evaluate_phase_matched_swap
    t0 = time.time()
    missing = _load_strict_runs(ctx)
    if not ctx.runs:
        ctx.log("    no finished strict run found: run train_strict first")
        return {}
    planned = len(strict_runs(ctx))
    if missing and not ctx.allow_missing:
        raise RuntimeError(f"{len(missing)} of {planned} planned strict runs have no finished checkpoint "
                           f"(seed, participant): {missing}; train them, or pass --allow-missing to evaluate the rest")
    tables = {"standard": [], "nulls": [], "phase_swap": []}
    for (seed, p), run in sorted(ctx.runs.items(), key=lambda kv: (kv[0][1], kv[0][0])):
        sd, model, cfg = ctx.data[f"P{p}"], run["student"], run["cfg"]
        test, names, tag = sd["tokens"]["test"], sd["names"], dict(subject=f"P{p}", condition="pure", seed=seed)
        res = evaluate_student(model, test, sd["norm"], cfg, ctx.device, names)
        tables["standard"].append(res["standard"].assign(**tag))
        tables["nulls"].append(res["nulls"].assign(**tag))
        try:
            tables["phase_swap"].append(evaluate_phase_matched_swap(
                model, test, sd["lifts"]["test"], sd["norm"], cfg, ctx.device, names).assign(**tag))
        except ValueError as err:                               # fewer than 2 test trials: no swap possible
            ctx.log(f"    P{p} seed {seed}: no phase_swap ({err})")
        std = res["standard"]
        ctx.log(f"    P{p} seed {seed}: mean r {std[std.rate == 500].r.mean():.3f}")
    out = {k: pd.concat(v, ignore_index=True) for k, v in tables.items() if v}
    for k, v in out.items():
        path = folder / f"{k}.csv"
        path.parent.mkdir(parents=True, exist_ok=True)
        v.to_csv(path, index=False)
        ctx.written.append(path)
    out["comparison"] = compare_with_e0(out["standard"], out.get("phase_swap"), ctx.e0_eval / "standard.csv",
                                        ctx.e0_eval / "phase_swap.csv", ctx.phase_metrics)
    out["comparison"].to_csv(folder / "comparison.csv", index=False)
    ctx.written.append(folder / "comparison.csv")
    if missing:
        out["missing"] = pd.DataFrame({"subject": [f"P{p}" for _, p in missing], "seed": [s for s, _ in missing]})
        out["missing"].to_csv(folder / "missing_runs.csv", index=False)
        ctx.written.append(folder / "missing_runs.csv")
        ctx.log(f"    WARNING: {len(missing)} of {planned} planned runs missing (listed in missing_runs.csv)")
    else:
        (folder / "missing_runs.csv").unlink(missing_ok=True)       # a list from an earlier, incomplete evaluation
    ctx.log(f"    means over {len(ctx.runs)} runs:\n" + out["comparison"].drop(columns=["subject", "seed"]).mean().round(3).to_string())
    _footer(ctx, t0)
    return out


def _map_runs(ctx: PureContext, stage: str) -> list:
    """(seed, participant, checkpoint folder) of every checkpoint a map step reads."""
    if stage == "g0":
        from v3.run import student_dir
        return [(s, p, student_dir(ctx.root / G0_CHECKPOINTS, 0.0, s, f"P{p}")) for s in G0_SEEDS for p in ctx.participants]
    return [(s, p, strict_run_dir(s, p, ctx.checkpoints)) for s, p in strict_runs(ctx)]


def _maps_step(ctx: PureContext, name: str, stage: str) -> dict:
    """Maps of every checkpoint of a stage at both events. A map file stores the epoch and hash of the best.pt it came
    from; it is skipped when that is the current best.pt and recomputed otherwise (the run was retrained). Strict
    checkpoints must be kinematics-free (stored config checked); G0's are not (trained with the per-hold term)."""
    from . import maps as MP
    runs = _map_runs(ctx, stage)
    ready = {ck: (ck / "best.pt").exists() and _finished(ck) for _, _, ck in runs}
    sha = {ck: MP.file_sha(ck / "best.pt") for ck, ok in ready.items() if ok}
    jobs = [(s, p, ck, ev, MP.maps_path(ctx.results, stage, s, p, ev)) for s, p, ck in runs for ev in MP.EVENTS]

    def plan(ck, out) -> str:
        if not ready[ck]:
            return "missing"
        if not out.exists():
            return "write"
        return "skip" if MP.stored_checkpoint_sha(out) == sha[ck] else "rewrite"

    todo = [j for j in jobs if plan(j[2], j[4]) in ("write", "rewrite")]
    would = [{"missing": f"stop: {out} needs {ck}, checkpoint missing or unfinished",
              "write": f"write {out} from {ck}", "skip": f"skip (made from the current best.pt) {out}",
              "rewrite": f"rewrite {out} from {ck} (the file was made from another best.pt)"}[plan(ck, out)]
             for s, p, ck, ev, out in jobs]
    if not _header(ctx, name, would):
        return {}
    missing = [(s, p, ck) for s, p, ck in runs if not ready[ck]]
    if missing:
        raise ValueError(f"{len(missing)} checkpoint(s) missing or unfinished: "
                         + ", ".join(f"seed {s} P{p} ({ck})" for s, p, ck in missing))
    from v3.model import build_student
    t0 = time.time()
    if todo:
        _need_data(ctx)
    for (s, p, ck), group in itertools.groupby(todo, key=lambda j: j[:3]):
        sd = ctx.data[f"P{p}"]
        model = build_student(ctx.cfg, sd["muscle_prior"]).to(ctx.device)
        epoch = int(_load_checkpoint(model, ck, ctx.device, pure=stage != "g0")["epoch"])
        for *_, ev, out in group:
            maps = MP.checkpoint_maps(model, sd["tokens"]["test"], sd["norm"], p, ctx.cfg, ctx.device, ev)
            maps["muscles"] = list(sd["names"])                 # this participant's EMG channel order
            maps["checkpoint_epoch"], maps["checkpoint_sha"] = epoch, sha[ck]
            ctx.written.append(MP.save_maps(maps, out))
            ctx.log(f"    P{p} seed {s} {ev}: {maps['n_events']} events, top 5% deletion "
                    f"{maps['deletion'][1, 0]:.4f} (grad) vs random {maps['random_deletion'][0]:.4f}")
    _footer(ctx, t0)
    return {"written": len(todo), "skipped": len(jobs) - len(todo)}


def step_g0_maps(ctx: PureContext) -> dict:
    return _maps_step(ctx, "g0_maps", "g0")


def step_strict_maps(ctx: PureContext) -> dict:
    return _maps_step(ctx, "strict_maps", "g1_strict")


def _criteria_step(ctx: PureContext, name: str, stage: str) -> dict:
    """C1 to C5 of a stage from its lift-off map files; logs the table and whether C1 to C4 all pass."""
    from .criteria import ERD_CSV, evaluate, meaningful
    from .maps import STAGE_DIRS
    out = ctx.results / STAGE_DIRS[stage] / "criteria.csv"
    if not _header(ctx, name, [f"write {out} from the lift-off maps in {out.parent / 'interp' / 'maps'}"]):
        return {}
    t0 = time.time()
    df = evaluate(stage, results=ctx.results, erd_csv=ctx.root / ERD_CSV)
    ctx.written.append(out)
    ctx.log(df.drop(columns="detail").to_string(index=False))
    for row in df.itertuples():
        ctx.log(f"    {row.criterion}: {row.detail}")
    ctx.log(f"    meaningful (C1 to C4 all pass): {meaningful(df)}")
    _footer(ctx, t0)
    return {"criteria": df, "meaningful": meaningful(df)}


def step_g0_criteria(ctx: PureContext) -> dict:
    return _criteria_step(ctx, "g0_criteria", "g0")


def step_strict_criteria(ctx: PureContext) -> dict:
    return _criteria_step(ctx, "strict_criteria", "g1_strict")


def _data_step(ctx: PureContext, source: str) -> dict:
    """Protocol data (features.protocol_data) and strict data of every participant, built once and cached."""
    from .features import cache_file
    paths = [(p, cache_file(p, source, ctx.results), cache_file(p, source, ctx.results, strict=True))
             for p in ctx.participants]
    would = [f"{'read (cached)' if f.exists() and not ctx.rebuild_data else 'write'} {f}" for _, *fs in paths for f in fs]
    if not _header(ctx, f"{source.lower()}_data", would):
        return {}
    from . import features as F
    t0 = time.time()
    out = {}
    for p, *files in paths:
        built = [f for f in files if ctx.rebuild_data or not f.exists()]
        d = F.protocol_data(p, source, results=ctx.results, rebuild=ctx.rebuild_data)
        sd = F.strict_data(p, results=ctx.results, rebuild=ctx.rebuild_data, source=source)
        ctx.written += built
        out[f"P{p}"] = dict(protocol=d, strict=sd)
        ctx.log(f"    P{p}: series {d['series'].tolist()}, {len(d['emg'])} tokens ({len(d['emg']) / 600:.1f} min), "
                f"{len(d['lifts'])} lifts with LED-on, {len(d['part_starts'])} parts; strict split {sd['split']}")
    _footer(ctx, t0)
    return out


def step_b_data(ctx: PureContext) -> dict:
    return _data_step(ctx, "B")


def _timing_step(ctx: PureContext, source: str) -> dict:
    """Timing-only ridge under the protocol (repeats 0..4, gap 0 and 5 s) -> protocol_{source}/timing.csv. Protocol B
    also gets the strict rows (repeat -1); protocol A's strict rows are in a_strict_linear."""
    folder = ctx.folder(f"protocol_{source}")
    out_csv = folder / "timing.csv"
    if not _header(ctx, f"{source.lower()}_timing", [f"write {out_csv} (data from {folder / 'cache'})"]):
        return {}
    if source == "A":
        _require_gate(ctx, "a_timing")
    from . import features as F
    from .protocol import TABLE2_CSV
    from .timing import GAPS_S, N_REPEATS, VARIANTS, strict_timing_ridge, timing_features, timing_ridge
    t0 = time.time()
    rows = []
    for p in ctx.participants:
        d = F.protocol_data(p, source, results=ctx.results, rebuild=ctx.rebuild_data)
        sd = F.strict_data(p, results=ctx.results, rebuild=ctx.rebuild_data) if source == "B" else None
        for variant in VARIANTS:
            x = timing_features(d, variant)
            for repeat, gap in itertools.product(range(N_REPEATS), GAPS_S):
                rows.append(timing_ridge(d, repeat, variant, gap, x=x).assign(
                    subject=f"P{p}", repeat=repeat, variant=variant, gap_s=gap))
            if sd is not None:
                rows.append(strict_timing_ridge(sd, variant).assign(subject=f"P{p}", repeat=-1, variant=variant,
                                                                     gap_s=0.0))
        ctx.log(f"    P{p}: done")
    table = pd.concat(rows, ignore_index=True)[["subject", "repeat", "variant", "gap_s", "muscle", "cc", "r2", "nrmse"]]
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out_csv, index=False)
    ctx.written.append(out_csv)
    theirs = pd.read_csv(TABLE2_CSV)
    theirs = theirs[(theirs.participant == "overall") & (theirs.muscle == "all")].set_index("method")["cc_mean"]
    split = np.where(table["repeat"] < 0, "strict", "parts")       # whole series held out, or their 40 parts
    overall = table.assign(split=split).groupby(["split", "variant", "gap_s"])["cc"].mean()
    ctx.log(f"    overall CC (mean over muscles, participants and repeats); theirs: CNN-LSTM {theirs['CNN-LSTM']:.2f}, "
            f"mLR {theirs['mLR']:.2f}")
    for (part_split, variant, gap), cc in overall.items():
        ctx.log(f"    {part_split:>6} {variant:>5} gap {gap:g} s: CC {cc:.3f}")
    _footer(ctx, t0)
    return {"timing": table, "overall": overall}


def step_b_timing(ctx: PureContext) -> dict:
    return _timing_step(ctx, "B")


# ---- protocol B: the pure model under their protocol (spec 5.3) ---------------------------------------------------

def b_token_dicts(data: dict, repeat: int, gap_s: float = 0.0) -> dict:
    """Token dicts of one repeat of protocol B (data: features.protocol_data). `train`: one per training segment (the
    38 training parts, cut at series bounds; gap_s > 0 also drops the training tokens within gap_s seconds of the test and
    validation parts, the guard-gap check of the decoder); `val`, `test`: the validation and the test part. Each holds our
    EEG band power and their envelope only: no kinematic keys, and hold_id all zero (no holds: the per-hold term has
    weight 0). n_samples is the number of 10 Hz tokens (nothing is upsampled under this protocol)."""
    from .protocol import pick_parts, train_segments
    starts, n = data["part_starts"], len(data["emg"])
    ends = np.r_[starts[1:], n]
    test, val = pick_parts(len(starts), repeat)

    def tok(a, b):
        return {"eeg": np.asarray(data["eeg"][a:b], dtype=np.float32), "emg": np.asarray(data["emg"][a:b], dtype=np.float32),
                "hold_id": np.zeros(b - a, dtype=np.int64), "n_samples": int(b - a)}

    segments = train_segments(starts, n, data["series_bounds"], test, val, gap_tokens=int(round(gap_s * 10)))
    return {"train": [tok(a, b) for a, b in segments], "val": tok(starts[val], ends[val]),
            "test": tok(starts[test], ends[test])}


def b_norm(train_tokens: list) -> dict:
    """EEG mean and SD and the EMG scale (95th percentile) of the training segments only, as v2.data.fit_norm."""
    eeg = np.concatenate([t["eeg"] for t in train_tokens]).astype(np.float64)
    emg = np.concatenate([t["emg"] for t in train_tokens]).astype(np.float64)
    return {"eeg_mean": eeg.mean(0).astype(np.float32), "eeg_std": np.maximum(eeg.std(0), 1e-6).astype(np.float32),
            "emg_scale": np.maximum(np.percentile(emg, 95, axis=0), 1e-8).astype(np.float32)}


def b_windows(tokens: list, norm: dict, cfg: dict, train: bool, seed: int = 0):
    """v2.data.TokenWindows over B token dicts. TokenWindows also stacks kin and hist, so they are given here with no
    columns at all (shape (T, 0)); the student never reads them (no teacher, guide off)."""
    from v2.data import TokenWindows
    empty = lambda t: np.zeros((len(t["eeg"]), 0), dtype=np.float32)
    tokens = [{**t, "kin": empty(t), "hist": empty(t)} for t in tokens]
    norm = {**norm, "kin_mean": np.zeros(0, np.float32), "kin_std": np.ones(0, np.float32)}
    tc = cfg["tokens"]
    return TokenWindows(tokens, norm, tc["window"], tc["stride"], random_offset=train, seed=seed,
                        clip=cfg["eeg"]["clip"])


def b_run_data(data: dict, repeat: int, gap_s: float = 0.0) -> dict:
    """Tokens, normalisation and muscle prior (co-activation of the training EMG) of one repeat."""
    from main.preprocessing_emg_kin import compute_muscle_edge_prior
    tok = b_token_dicts(data, repeat, gap_s)
    return {"tokens": tok, "norm": b_norm(tok["train"]),
            "muscle_prior": compute_muscle_edge_prior([t["emg"] for t in tok["train"]])}


def b_predict(model, tok: dict, norm: dict, cfg: dict, device) -> np.ndarray:
    """(T, 5) prediction in their units of one token dict: stitched inference (window 80, hop 40, centres kept)."""
    from v2.data import from_model_domain
    from v3.infer import predict_eeg_outputs
    tc = cfg["tokens"]
    e = predict_eeg_outputs(model, tok, norm, device, window=tc["window"], hop=tc["hop"],
                            use_amp=bool(cfg["training"]["use_amp"]), clip=cfg["eeg"]["clip"])["E"]
    return from_model_domain(e, norm["emg_scale"])


def _table2_overall() -> pd.Series:
    """Their Table 2 overall CC (muscle "all") per method: CNN-LSTM 0.58, mLR 0.56, MLP 0.52."""
    from .protocol import TABLE2_CSV
    t = pd.read_csv(TABLE2_CSV)
    return t[(t.participant == "overall") & (t.muscle == "all")].set_index("method")["cc_mean"]


def b_summary(model: pd.DataFrame, timing: pd.DataFrame = None, mlr: pd.DataFrame = None) -> pd.DataFrame:
    """Overall CC, R2 and nRMSE of the pure model, of the timing ridge (phase, cue; their protocol, no gap) and of their
    mLR (protocol A) next to their Table 2 overall CC. Overall = mean over participants and muscles of the mean over
    repeats; cc_sd is the SD of those participant x muscle means. Timing and mLR rows use only the (subject, repeat)
    pairs the model has. n_nan counts the (subject, repeat, muscle) rows whose CC is NaN (a constant prediction); the
    means skip them, so b_positive refuses to decide while the pure model has any."""
    runs = model[["subject", "repeat"]].drop_duplicates()
    tables = {"pure model": model}
    if timing is not None:
        t = timing[(timing["repeat"] >= 0) & (timing["gap_s"] == 0)]
        t = t.merge(runs, on=["subject", "repeat"])
        tables.update({f"timing {v}": t[t["variant"] == v] for v in ("phase", "cue")})
    if mlr is not None:
        tables["mLR"] = mlr.merge(runs, on=["subject", "repeat"])
    rows = []
    for name, df in tables.items():
        if df.empty:
            continue
        per = df.groupby(["subject", "muscle"])[["cc", "r2", "nrmse"]].mean()
        rows.append({"model": name, "cc": per.cc.mean(), "cc_sd": per.cc.std(ddof=1), "r2": per.r2.mean(),
                     "nrmse": per.nrmse.mean(), "n_subjects": df.subject.nunique(),
                     "n_runs": len(df[["subject", "repeat"]].drop_duplicates()), "n_nan": int(df.cc.isna().sum())})
    theirs = _table2_overall()
    out = pd.DataFrame(rows).assign(cnn_lstm_cc=theirs["CNN-LSTM"], mlr_cc=theirs["mLR"], mlp_cc=theirs["MLP"])
    out["cc_minus_cnn_lstm"] = out["cc"] - out["cnn_lstm_cc"]
    return out


FULL_SUBJECTS = [f"P{p}" for p in SEED_PLAN[0]]   # spec 5.3, 5.4: both rules are over P1 to P12 x repeats 0..4


def nan_rows(table: pd.DataFrame) -> list:
    """'P3 repeat 1 BR' for every row of a metrics table whose CC is NaN (their_metrics on a constant prediction)."""
    bad = table[table["cc"].isna()]
    return [f"{s} repeat {r} {m}" for s, r, m in zip(bad["subject"], bad["repeat"], bad["muscle"])]


def b_not_decided(summary: pd.DataFrame) -> str:
    """Why b_positive cannot decide from this summary ('' when it can): spec 5.3 is over all 12 participants and 5
    repeats, and a NaN CC would leave the overall CC silently."""
    row = summary.set_index("model").loc["pure model"]
    why = []
    if int(row["n_subjects"]) != len(FULL_SUBJECTS) or int(row["n_runs"]) != len(FULL_SUBJECTS) * N_REPEATS:
        why.append(f"the pure model covers {int(row['n_subjects'])} participants and {int(row['n_runs'])} runs, the "
                   f"rule needs {len(FULL_SUBJECTS)} and {len(FULL_SUBJECTS) * N_REPEATS}")
    if int(row["n_nan"]) > 0:
        why.append(f"{int(row['n_nan'])} pure model rows have a NaN CC")
    return "; ".join(why)


def b_positive(summary: pd.DataFrame, strict_criteria: pd.DataFrame):
    """Spec 5.3: B is positive if the pure model's overall CC is at least their CNN-LSTM overall CC (Table 2, 0.58)
    and G1 met the "meaningful" definition (C1 to C4 pass in the strict runs' criteria). G0 never counts. None (not
    decided) while the summary does not cover P1 to P12 x repeats 0..4 or has a NaN CC (b_not_decided says why)."""
    from .criteria import meaningful
    if b_not_decided(summary):
        return None
    cc = float(summary.set_index("model").loc["pure model", "cc"])
    return bool(cc >= _table2_overall()["CNN-LSTM"] and meaningful(strict_criteria))


MLR_GATE = 0.05                                    # spec 5.4: largest accepted gap to their mLR overall CC


def reproduction_gate(cc: float) -> bool:
    """Spec 5.4: their mLR is reproduced when its overall CC under protocol A is within 0.05 of their 0.56."""
    return bool(round(abs(float(cc) - _table2_overall()["mLR"]), 10) <= MLR_GATE)


def mlr_reproduction_gate(mlr: pd.DataFrame) -> tuple:
    """The reproduction gate of an mLR table: (True, False or None, overall CC as in b_summary, why not decided).
    None (not decided) unless the table covers P1 to P12 x repeats 0..4 and has no NaN CC (spec 5.4)."""
    cc = float(mlr.groupby(["subject", "muscle"])["cc"].mean().mean())
    have = set(zip(mlr["subject"], mlr["repeat"]))
    missing = [f"{s} repeat {r}" for s in FULL_SUBJECTS for r in range(N_REPEATS) if (s, r) not in have]
    why = []
    if missing:
        why.append(f"{len(missing)} of {len(FULL_SUBJECTS) * N_REPEATS} (participant, repeat) runs missing: "
                   + ", ".join(missing))
    nan = nan_rows(mlr)
    if nan:
        why.append(f"{len(nan)} rows have a NaN CC: " + ", ".join(nan))
    return (None if why else reproduction_gate(cc)), cc, "; ".join(why)


def _log_gate(ctx: PureContext, mlr: pd.DataFrame) -> bool:
    """Log the reproduction gate of an mLR table and return whether it passed (not decided counts as not passed)."""
    passed, cc, why = mlr_reproduction_gate(mlr)
    ctx.log(f"    mLR reproduction gate: overall CC {cc:.3f} over {mlr.subject.nunique()} participants, theirs "
            f"{_table2_overall()['mLR']:.2f} (accepted gap {MLR_GATE}): "
            + {True: "passed", False: "FAILED; stop and investigate before reading any other protocol A result",
               None: f"not decided ({why}); run a_mlr for all participants"}[passed])
    return passed is True


def _require_gate(ctx: PureContext, step: str) -> bool:
    """Spec 5.4: no protocol A result after a_mlr is computed or read before the reproduction gate passed, i.e.
    protocol_A/mlr.csv exists, covers P1 to P12 x repeats 0..4 with no NaN CC, and its overall CC is within 0.05 of
    their 0.56. Logs the gate and returns whether it
    passed; refuses otherwise, unless ctx.ignore_gate (--ignore-gate: the step runs, for investigation only)."""
    mlr_csv = ctx.folder("protocol_A") / "mlr.csv"
    mlr = _read(mlr_csv)
    if mlr is None:
        ctx.log(f"    mLR reproduction gate: not decided ({mlr_csv} missing: run a_mlr)")
    if mlr is not None and _log_gate(ctx, mlr):
        return True
    if not ctx.ignore_gate:
        raise RuntimeError(f"{step}: the mLR reproduction gate has not passed ({mlr_csv} "
                           f"{'is missing' if mlr is None else 'does not pass it'}); run a_mlr and investigate, or pass "
                           "--ignore-gate to run this step for investigation only")
    ctx.log(f"    WARNING: {step} runs although the reproduction gate has not passed (--ignore-gate): "
            "for investigation only")
    return False


def _protocol(ctx: PureContext, source: str) -> tuple:
    """Config and checkpoint root of protocol B or A."""
    cfg, root = {"B": (ctx.cfg_b, ctx.checkpoints_b), "A": (ctx.cfg_a, ctx.checkpoints_a)}[source]
    return cfg, (root / f"gap{ctx.gap_s:g}s" if ctx.gap_s else root)


def b_runs(ctx: PureContext, source: str = "B") -> list:
    """(repeat, participant, checkpoint folder) of every protocol B (or A) run, participant by participant."""
    root = _protocol(ctx, source)[1]
    return [(r, p, b_run_dir(r, p, root)) for p in ctx.participants for r in ctx.repeats]


def _b_cfg(ctx: PureContext, repeat: int, source: str = "B") -> dict:
    cfg = copy.deepcopy(_protocol(ctx, source)[0])
    cfg["training"]["seed"] = repeat
    return cfg


def _train_protocol(ctx: PureContext, source: str) -> dict:
    """The pure model under protocol B or A: one run per participant and repeat (seed = repeat), on the repeat's
    training parts and, under A, the repeat's EEG features (features.repeat_view); finished runs are skipped."""
    check_kinematics_free(_protocol(ctx, source)[0])
    runs = b_runs(ctx, source)
    todo = [r for r in runs if not _finished(r[2])]
    would = [f"{'train' if r in todo else 'skip (finished)'} repeat {r[0]} P{r[1]} -> {r[2]}" for r in runs]
    if not _header(ctx, f"train_{source.lower()}", would):
        return {}
    if source == "A":
        _require_gate(ctx, "train_a")
    import torch
    from v3.guide import build_heads
    from v3.model import build_student
    from v3.train import fit_guided
    from . import features as F
    t0 = time.time()
    for repeat, p, folder in runs:
        if (repeat, p, folder) not in todo:
            ctx.log(f"    P{p} repeat {repeat}: finished earlier, skipped ({folder})")
    for p, group in itertools.groupby(todo, key=lambda r: r[1]):
        data = F.protocol_data(p, source, results=ctx.results)
        for repeat, _, folder in group:
            cfg, d = _b_cfg(ctx, repeat, source), b_run_data(F.repeat_view(data, repeat), repeat, ctx.gap_s)
            train_ds = b_windows(d["tokens"]["train"], d["norm"], cfg, train=True, seed=repeat)
            val_ds = b_windows([d["tokens"]["val"]], d["norm"], cfg, train=False)
            if len(val_ds) == 0:
                raise ValueError(f"P{p} repeat {repeat}: the validation part is shorter than one window")
            torch.manual_seed(repeat)
            student, heads = build_student(cfg, d["muscle_prior"]).to(ctx.device), build_heads(cfg)
            hist = fit_guided(student, None, heads, train_ds, val_ds, cfg, ctx.device, folder, log=lambda *_: None)
            ctx.log(f"    P{p} repeat {repeat}: {hist['epochs_run']} epochs, best epoch {hist['best_epoch']} "
                    f"-> {folder}")
    _footer(ctx, t0)
    return {"trained": len(todo), "skipped": len(runs) - len(todo)}


def step_train_b(ctx: PureContext) -> dict:
    return _train_protocol(ctx, "B")


def _eval_protocol(ctx: PureContext, source: str) -> dict:
    """CC, R2 and nRMSE of every finished run of protocol B or A on its test part -> protocol_{source}/model.csv, and
    summary.csv next to their Table 2 (timing rows from timing.csv; under A also the mLR rows from mlr.csv)."""
    folder = ctx.folder(f"protocol_{source}" + (f"_gap{ctx.gap_s:g}s" if ctx.gap_s else ""))
    if not _header(ctx, f"{source.lower()}_eval", [f"write {folder / 'model.csv'}", f"write {folder / 'summary.csv'}"]):
        return {}
    if source == "A":
        _require_gate(ctx, "a_eval")                  # logged before any A result is computed or printed
    from v3.model import build_student
    from . import features as F
    from .protocol import MUSCLES, their_metrics
    t0 = time.time()
    runs = b_runs(ctx, source)
    done = [r for r in runs if _finished(r[2])]
    missing = [(r, p) for r, p, ck in runs if not _finished(ck)]
    for r, p, ck in runs:
        if (r, p) in missing:
            ctx.log(f"    P{p} repeat {r}: planned but no finished checkpoint ({ck})")
    if not done:
        ctx.log(f"    no finished protocol {source} run found: run train_{source.lower()} first")
        return {}
    if missing and not ctx.allow_missing:
        raise RuntimeError(f"{len(missing)} of {len(runs)} protocol {source} runs have no finished checkpoint (repeat, "
                           f"participant): {missing}; train them, or pass --allow-missing to evaluate the rest")
    rows = []
    for p, group in itertools.groupby(done, key=lambda r: r[1]):
        data = F.protocol_data(p, source, results=ctx.results)
        for repeat, _, ck in group:
            cfg, d = _b_cfg(ctx, repeat, source), b_run_data(F.repeat_view(data, repeat), repeat, ctx.gap_s)
            model = build_student(cfg, d["muscle_prior"]).to(ctx.device)
            _load_checkpoint(model, ck, ctx.device)              # its stored config must be kinematics-free
            test = d["tokens"]["test"]
            m = their_metrics(test["emg"], b_predict(model, test, d["norm"], cfg, ctx.device))
            rows.append(pd.DataFrame({"subject": f"P{p}", "repeat": repeat, "muscle": MUSCLES, **m}))
            ctx.log(f"    P{p} repeat {repeat}: CC {np.mean(m['cc']):.3f} on {test['n_samples']} test tokens")
    model = pd.concat(rows, ignore_index=True)
    nan = nan_rows(model)
    if nan:
        ctx.log(f"    WARNING: {len(nan)} rows have a NaN CC (constant prediction), left out of the means: "
                + ", ".join(nan))
    folder.mkdir(parents=True, exist_ok=True)
    model.to_csv(folder / "model.csv", index=False)
    timing = _read(folder / "timing.csv")
    if timing is None:
        ctx.log(f"    no protocol_{source}/timing.csv: run {source.lower()}_timing for the timing rows of the summary")
    mlr = _read(folder / "mlr.csv") if source == "A" else None
    if source == "A" and mlr is None:
        ctx.log("    no protocol_A/mlr.csv: run a_mlr for the mLR row of the summary")
    summary = b_summary(model, timing, mlr)
    summary.to_csv(folder / "summary.csv", index=False)
    ctx.written += [folder / "model.csv", folder / "summary.csv"]
    if missing:
        ctx.log(f"    WARNING: {len(missing)} of {len(runs)} planned runs missing")
    ctx.log("    overall, their protocol:\n" + summary.round(3).to_string(index=False))
    out = {"model": model, "summary": summary}
    if source == "B":
        criteria_csv = ctx.folder("g1_strict") / "criteria.csv"
        if criteria_csv.exists():
            out["positive"] = b_positive(summary, pd.read_csv(criteria_csv))
            why = b_not_decided(summary)
            ctx.log("    B positive (pure model CC >= their CNN-LSTM, and G1 meaningful): "
                    + (f"not decided ({why})" if why else str(out["positive"])))
        else:
            ctx.log(f"    B positive: not decided yet ({criteria_csv} missing: run strict_criteria)")
    _footer(ctx, t0)
    return out


def step_b_eval(ctx: PureContext) -> dict:
    return _eval_protocol(ctx, "B")


# ---- protocol A: their EEG features from raw (spec 5.4; run only if B is positive) --------------------------------

def step_a_data(ctx: PureContext) -> dict:
    return _data_step(ctx, "A")


def step_a_mlr(ctx: PureContext) -> dict:
    folder = ctx.folder("protocol_A")
    out_csv = folder / "mlr.csv"
    if not _header(ctx, "a_mlr", [f"write {out_csv} (data from {folder / 'cache'})"]):
        return {}
    from . import features as F
    from .timing import mlr
    t0 = time.time()
    rows = []
    for p in ctx.participants:
        d = F.protocol_data(p, "A", results=ctx.results, rebuild=ctx.rebuild_data)
        for repeat in ctx.repeats:
            rows.append(mlr(d, repeat).assign(subject=f"P{p}", repeat=repeat))
        ctx.log(f"    P{p}: done")
    table = pd.concat(rows, ignore_index=True)[["subject", "repeat", "muscle", "cc", "r2", "nrmse"]]
    folder.mkdir(parents=True, exist_ok=True)
    table.to_csv(out_csv, index=False)
    ctx.written.append(out_csv)
    passed = _log_gate(ctx, table)
    _footer(ctx, t0)
    return {"mlr": table, "passed": passed}


def step_a_timing(ctx: PureContext) -> dict:
    return _timing_step(ctx, "A")


def step_train_a(ctx: PureContext) -> dict:
    return _train_protocol(ctx, "A")


def step_a_eval(ctx: PureContext) -> dict:
    return _eval_protocol(ctx, "A")


def step_a_strict_linear(ctx: PureContext) -> dict:
    """Spec 5.6: mLR and the timing ridge on protocol A's target (and, for mLR, A's features) with whole series held
    out, as the strict stratified split (ruling R7)."""
    folder = ctx.folder("protocol_A")
    out_csv = folder / "strict_linear.csv"
    if not _header(ctx, "a_strict_linear", [f"write {out_csv} (data from {folder / 'cache'})"]):
        return {}
    _require_gate(ctx, "a_strict_linear")
    from . import features as F
    from .timing import VARIANTS, strict_mlr, strict_timing_ridge
    t0 = time.time()
    rows = []
    for p in ctx.participants:
        sd = F.strict_data(p, results=ctx.results, rebuild=ctx.rebuild_data, source="A")
        rows.append(strict_mlr(sd).assign(subject=f"P{p}", model="mLR"))
        for variant in VARIANTS:
            rows.append(strict_timing_ridge(sd, variant).assign(subject=f"P{p}", model=f"timing {variant}"))
        ctx.log(f"    P{p}: strict split {sd['split']}")
    table = pd.concat(rows, ignore_index=True)[["subject", "model", "muscle", "cc", "r2", "nrmse"]]
    folder.mkdir(parents=True, exist_ok=True)
    table.to_csv(out_csv, index=False)
    ctx.written.append(out_csv)
    for name, cc in table.groupby("model", sort=False)["cc"].mean().items():
        ctx.log(f"    whole series held out, {name}: CC {cc:.3f} (mean over muscles and participants)")
    _footer(ctx, t0)
    return {"strict_linear": table}


STEP_FUNCTIONS = {"setup": step_setup, "train_strict": step_train_strict, "strict_eval": step_strict_eval,
                  "g0_maps": step_g0_maps, "strict_maps": step_strict_maps, "g0_criteria": step_g0_criteria,
                  "strict_criteria": step_strict_criteria, "b_data": step_b_data, "b_timing": step_b_timing,
                  "train_b": step_train_b, "b_eval": step_b_eval, "a_data": step_a_data, "a_mlr": step_a_mlr,
                  "a_timing": step_a_timing, "train_a": step_train_a, "a_eval": step_a_eval,
                  "a_strict_linear": step_a_strict_linear}


def run_steps(ctx: PureContext, steps) -> dict:
    steps = ALL_STEPS if steps in ("all", ["all"]) else list(steps)
    unknown = [s for s in steps if s not in STEP_FUNCTIONS]
    if unknown:
        raise ValueError(f"unknown step(s) {unknown}; the steps are {', '.join(STEP_NAMES)} or all "
                         f"({ALL_STEPS[0]} to {ALL_STEPS[-1]})")
    return {s: STEP_FUNCTIONS[s](ctx) for s in steps}


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(description="pure EEG analysis steps (see the module docstring)")
    ap.add_argument("--step", default="all", help=f"one or more of {', '.join(STEP_NAMES)}, comma separated, or all "
                                                  f"({ALL_STEPS[0]} to {ALL_STEPS[-1]}; protocol A only when named)")
    ap.add_argument("--participants", default="all")
    ap.add_argument("--dry-run", action="store_true", help="print the steps and their outputs, run and write nothing")
    ap.add_argument("--allow-missing", action="store_true",
                    help="strict_eval, b_eval, a_eval: evaluate the finished runs when planned runs are missing "
                         "(not refused)")
    ap.add_argument("--ignore-gate", action="store_true",
                    help=f"{', '.join(A_GATED)}: run although protocol_A/mlr.csv is missing or fails the mLR "
                         "reproduction gate (investigation only)")
    ap.add_argument("--rebuild-data", action="store_true",
                    help="rebuild the data caches (protocol_B/cache, protocol_A/cache and the strict token cache) "
                         "even when they exist")
    ap.add_argument("--gap-s", type=float, default=0.0,
                    help="train_b, train_a, b_eval, a_eval: drop the training tokens within this many seconds of the test "
                         "and validation parts (checkpoints in <protocol>/gap<N>s/, results in protocol_<X>_gap<N>s/)")
    ap.add_argument("--repeats", default="all", help="train_b, train_a, b_eval, a_eval: repeats to run, e.g. 0 or 0,1 "
                                                     "(default: all five)")
    ap.add_argument("--device", choices=["cpu", "cuda"], default=None, help="default: cuda when available, else cpu")
    a = ap.parse_args(argv)
    device = None
    if a.device:
        import torch
        device = torch.device(a.device)
    ctx = PureContext(participants=a.participants, dry_run=a.dry_run, allow_missing=a.allow_missing,
                      ignore_gate=a.ignore_gate, device=device, rebuild_data=a.rebuild_data, gap_s=a.gap_s)
    if a.repeats != "all":
        ctx.repeats = [int(r) for r in a.repeats.split(",")]
    return run_steps(ctx, "all" if a.step == "all" else a.step.split(","))


if __name__ == "__main__":
    main()
