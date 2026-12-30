"""The decoder trained again without one band or one group of electrodes (docs/superpowers/specs/2026-12-27-retrain-without-design.md).

The removed cells are 0 after normalisation, their training mean, in training, validation and testing. Everything else is that of
the finished decoder with the same seed. Finished runs are skipped and an interrupted run continues at its last epoch.
Trains: the user runs it, with main_retrain_without.ipynb or
    env/Scripts/python.exe -m pure_eeg.retrain beta alpha
"""
import copy
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import wilcoxon

from v2.electrodes import channel_names
from v2.evaluate import _r
from v3.infer import normalise_eeg

from . import occlusion, run
from .config import check_kinematics_free
from .paper import PaperContext

SEED = 0
CONDITIONS = {"beta": ("band", "beta"), "alpha": ("band", "alpha"), "low gamma": ("band", "low gamma"),
              "sensorimotor": ("region", "sensorimotor"), "edge": ("region", "edge")}


def removed(condition: str, cfg) -> np.ndarray:
    """(electrodes, bands) mask of the removed cells, the same as in the removal tests of the finished decoders."""
    kind_name = CONDITIONS[condition]
    return next(m for kind, name, _, m in occlusion.conditions(channel_names(cfg), cfg["eeg"]["bands"]) if (kind, name) == kind_name)


def build(cfg, muscle_prior, condition: str):
    """The decoder with the removed cells set to 0 before its first layer, whoever calls it. Same weights as without the block."""
    from v3.model import build_student
    model = build_student(cfg, muscle_prior)
    keep = torch.from_numpy(~removed(condition, cfg))
    model.register_forward_pre_hook(lambda _, args: (args[0] * keep.to(args[0]), *args[1:]))
    return model


def folder(ctx, condition: str, p: int) -> Path:
    return ctx.checkpoints.parent / "without" / condition.replace(" ", "_") / f"s{SEED}" / f"P{p}"


def config(ctx, condition: str) -> dict:
    cfg = copy.deepcopy(ctx.cfg)
    cfg["training"]["seed"], cfg["eeg"]["removed"] = SEED, condition      # the eeg block is stored in every checkpoint and checked on resume
    check_kinematics_free(cfg)
    return cfg


def train(ctx, conditions=tuple(CONDITIONS)) -> None:
    from v3.guide import build_heads
    from v3.train import fit_guided
    todo = [(c, p) for c in conditions for p in ctx.participants if not run._finished(folder(ctx, c, p))]
    ctx.log(f"{len(todo)} runs to train, {len(conditions) * len(ctx.participants) - len(todo)} finished")
    if todo:
        run._need_data(ctx)
    for i, (c, p) in enumerate(todo, 1):
        t0, sd, cfg = time.time(), ctx.data[f"P{p}"], config(ctx, c)
        torch.manual_seed(SEED)                                                   # as run.step_train_strict
        model, heads = build(cfg, sd["muscle_prior"], c).to(ctx.device), build_heads(cfg)
        h = fit_guided(model, None, heads, sd["train_ds"], sd["val_ds"], cfg, ctx.device, folder(ctx, c, p), log=lambda *_: None)
        ctx.log(f"  {i}/{len(todo)}  without {c}, P{p}: {h['epochs_run']} epochs, best {h['best_epoch']}, {(time.time() - t0) / 60:.0f} min")


def score(ctx) -> pd.DataFrame:
    """r of every finished run on the test series, one row per muscle -> results/paper/retrain.csv; predictions are kept."""
    out, rows = ctx.out / "retrain_predictions", []
    for c in CONDITIONS:
        for p in ctx.participants:
            f = folder(ctx, c, p)
            if not run._finished(f):
                continue
            run._need_data(ctx)
            sd, cfg = ctx.data[f"P{p}"], config(ctx, c)
            model = build(cfg, sd["muscle_prior"], c).to(ctx.device)
            stored = run._load_checkpoint(model, f, ctx.device)
            if stored["config"]["eeg"].get("removed") != c:
                raise ValueError(f"{f}: trained without {stored['config']['eeg'].get('removed')!r}, not {c!r}")
            test = sd["tokens"]["test"]
            pred = [occlusion.predict(model, normalise_eeg(t, sd["norm"], cfg["eeg"]["clip"]), sd["norm"], cfg, ctx.device) for t in test]
            out.mkdir(parents=True, exist_ok=True)
            np.savez(out / f"{c.replace(' ', '_')}_P{p}.npz", **{str(t["series"]): x for t, x in zip(test, pred)})
            r = _r(np.concatenate(pred), np.concatenate([t["emg"] for t in test]))
            rows += [dict(condition=c, subject=f"P{p}", seed=SEED, muscle=m, r=float(v)) for m, v in zip(sd["names"], r)]
    d = pd.DataFrame(rows, columns=["condition", "subject", "seed", "muscle", "r"])
    if len(d):
        d.to_csv(ctx.out / "retrain.csv", index=False)
    return d


def losses(retrained: pd.DataFrame, occluded: pd.DataFrame) -> pd.DataFrame:
    """One row per condition and participant: r of the full decoder (seed 0), r after retraining, both losses."""
    o = occluded[(occluded.seed == SEED) & (occluded["fill"] == "mean")]
    full = o[o.kind == "none"].groupby("subject").r.mean()
    parts = []
    for c, d in retrained.groupby("condition", sort=False):
        kind, name = CONDITIONS[c]
        r = d.groupby("subject").r.mean()
        old = o[(o.kind == kind) & (o["name"] == name)].groupby("subject")["drop"].mean()
        parts.append(pd.DataFrame({"condition": c, "r_full": full[r.index], "r": r, "loss": full[r.index] - r, "loss_not_retrained": old[r.index]}))
    return pd.concat(parts).reset_index()


def rules(table: pd.DataFrame) -> pd.DataFrame:
    """R1 and R2 of the design, and each loss against 0. A comparison without all 12 participants is marked and gets no outcome."""
    wide, rows = table.pivot(index="subject", columns="condition", values="loss"), []

    def test(rule, a, b=None):
        if a not in wide or (b is not None and b not in wide):
            return
        d = (wide[a] - (0 if b is None else wide[b])).dropna()
        rows.append(dict(rule=rule, comparison=f"loss without {a}" + (" above 0" if b is None else f" above loss without {b}"), n=len(d),
                         difference=d.mean(), higher=int((d > 0).sum()), p=float(wilcoxon(d).pvalue) if len(d) == 12 else np.nan))
    test("R1", "beta", "alpha"), test("R1", "beta", "low gamma"), test("R2", "sensorimotor", "edge")
    for c in CONDITIONS:
        test("", c)
    out = pd.DataFrame(rows)
    if len(out):
        out["p_rule"] = out.p
        r1 = out.index[out.rule == "R1"]
        if len(r1) == 2 and out.p[r1].notna().all():
            low, high = out.p[r1].sort_values().index
            out.loc[low, "p_rule"] = min(1, 2 * out.p[low])                     # Holm over the two tests of R1
            out.loc[high, "p_rule"] = max(out.p_rule[low], out.p[high])
        done = out.p.notna() & (out.rule != "") & ((out.rule != "R1") | (len(r1) == 2 and out.p[r1].notna().all()))
        ok = (out.p_rule < .05) & (out.difference > 0)
        out["outcome"] = [("" if not k else "holds" if v else "does not hold") for k, v in zip(done, ok)]
    return out


if __name__ == "__main__":
    context = PaperContext()
    train(context, sys.argv[1:] or tuple(CONDITIONS))
    score(context)
