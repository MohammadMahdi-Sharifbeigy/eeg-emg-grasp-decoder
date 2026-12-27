"""Two inference-only checks on the pure EEG decoder (no training, checkpoints read-only).

target   The strict (whole-series) checkpoints of seed 0, scored against THEIR smooth 0.7 Hz / 10 Hz envelope: the
         prediction is low-passed at 0.7 Hz and decimated to 10 Hz, then correlated with their_envelope of the same test
         series. This separates the effect of their smoother target from the effect of their split.
swap     The protocol-A checkpoints (5 repeats x 12 participants): the test part is scored with its own EEG and with the
         EEG of other training parts (each cut at LED-on, cropped to the test part's length). A large drop means the
         model uses the trial's own EEG; no drop means it reads the task clock (or leaks nothing from the test part).

    env/Scripts/python.exe -m paper.eeg_decoder.scripts.leakage_checks --check target,swap

Writes only to paper/eeg_decoder/results/leakage/.
"""
import argparse
import copy
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.signal import butter, sosfiltfilt

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "paper" / "eeg_decoder" / "results" / "leakage"
N_DONORS = 5


def _cc(x, y) -> np.ndarray:
    """Correlation per column of (T, M) arrays."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    dx, dy = x - x.mean(0), y - y.mean(0)
    return (dx * dy).sum(0) / np.sqrt((dx ** 2).sum(0) * (dy ** 2).sum(0))


def check_target(ctx) -> pd.DataFrame:
    """Strict seed-0 models against their 0.7 Hz envelope (and against our own token target, as a reference)."""
    from v2.data import from_model_domain
    from v3.infer import predict_eeg_outputs

    from pure_eeg.features import _target_10hz
    from pure_eeg.protocol import MUSCLES
    from pure_eeg.run import _load_strict_runs, _need_data

    ctx.seeds = [0]
    _need_data(ctx)
    _load_strict_runs(ctx)
    sos = butter(4, 0.7, btype="low", fs=50.0, output="sos")
    rows = []
    for (seed, p), run in sorted(ctx.runs.items(), key=lambda kv: kv[0][1]):
        if seed != 0:
            continue
        sd, model, cfg = ctx.data[f"P{p}"], run["student"], run["cfg"]
        pred, theirs, ours = [], [], []
        for tok in sd["tokens"]["test"]:
            e = predict_eeg_outputs(model, tok, sd["norm"], ctx.device, window=cfg["tokens"]["window"],
                                    hop=cfg["tokens"]["hop"], use_amp=bool(cfg["training"]["use_amp"]),
                                    clip=cfg["eeg"]["clip"])["E"]
            tokens = np.maximum(from_model_domain(e, sd["norm"]["emg_scale"]), 0.0)
            low = sosfiltfilt(sos, tokens, axis=0)[::5]                    # 0.7 Hz low-pass, 50 Hz -> 10 Hz
            y = _target_10hz(p, int(tok["series"]))
            n = min(len(low), len(y))
            pred.append(low[:n]), theirs.append(y[:n])
            ours.append((np.maximum(from_model_domain(e, sd["norm"]["emg_scale"]), 0.0)[::5][:n], tok["emg"][::5][:n]))
        cc_their = _cc(np.concatenate(pred), np.concatenate(theirs))
        cc_ours = _cc(np.concatenate([a for a, _ in ours]), np.concatenate([b for _, b in ours]))
        for m, a, b in zip(MUSCLES, cc_their, cc_ours):
            rows.append({"subject": f"P{p}", "muscle": m, "cc_their_target": a, "cc_our_target_10hz": b})
        ctx.log(f"    P{p}: CC on their 0.7 Hz target {np.mean(cc_their):.3f} (our own target at 10 Hz: {np.mean(cc_ours):.3f})")
    df = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "target_effect.csv", index=False)
    return df


def check_swap(ctx) -> pd.DataFrame:
    """Protocol-A models with the test part's own EEG and with the EEG of other parts."""
    from pure_eeg import features as F
    from pure_eeg.protocol import MUSCLES, pick_parts, their_metrics
    from pure_eeg.run import _b_cfg, _load_checkpoint, b_predict, b_run_data, b_runs
    from v3.model import build_student

    rows = []
    for p in ctx.participants:
        data = F.protocol_data(p, "A", results=ctx.results)
        starts = np.asarray(data["part_starts"])
        n_tok = len(data["emg"])
        ends = np.r_[starts[1:], n_tok]
        for repeat, _, ck in [r for r in b_runs(ctx, "A") if r[1] == p]:
            cfg, d = _b_cfg(ctx, repeat, "A"), b_run_data(F.repeat_view(data, repeat), repeat)
            model = build_student(cfg, d["muscle_prior"]).to(ctx.device)
            _load_checkpoint(model, ck, ctx.device)
            test_part, val_part = pick_parts(len(starts), repeat)
            test = d["tokens"]["test"]
            eeg_all = np.asarray(F.repeat_view(data, repeat)["eeg"], dtype=np.float32)
            own = their_metrics(test["emg"], b_predict(model, test, d["norm"], cfg, ctx.device))["cc"]
            donors = [k for k in range(len(starts)) if k not in (test_part, val_part)
                      and ends[k] - starts[k] >= len(test["eeg"])]
            rng = np.random.default_rng(repeat)
            picked = rng.choice(donors, size=min(N_DONORS, len(donors)), replace=False)
            swapped = []
            for k in picked:
                tok = {**test, "eeg": eeg_all[starts[k]:starts[k] + len(test["eeg"])]}
                swapped.append(their_metrics(test["emg"], b_predict(model, tok, d["norm"], cfg, ctx.device))["cc"])
            swapped = np.mean(swapped, axis=0)
            for m, a, b in zip(MUSCLES, own, swapped):
                rows.append({"subject": f"P{p}", "repeat": repeat, "muscle": m, "cc_own": a, "cc_swap": b,
                             "n_donors": len(picked)})
            ctx.log(f"    P{p} repeat {repeat}: own {np.mean(own):.3f}, other part's EEG {np.mean(swapped):.3f}")
    df = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "swap_protocol_a.csv", index=False)
    return df


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", default="target,swap")
    ap.add_argument("--device", choices=["cpu", "cuda"], default=None)
    args = ap.parse_args(argv)
    from pure_eeg.run import PureContext
    device = torch.device(args.device) if args.device else None
    ctx = PureContext(participants="all", device=device, root=str(ROOT))
    for name in args.check.split(","):
        {"target": check_target, "swap": check_swap}[name](ctx)


if __name__ == "__main__":
    main()
