"""Export prediction traces of the EEG-only decoder (seed-0 whole-series checkpoints) for the paper figures.

Inference only: loads the saved best.pt files read-only, predicts every test series and writes, per participant, the
recorded and predicted envelope at the token rate (50 Hz) plus the task events, and the per-muscle r at 500 Hz computed
exactly as the saved evaluation (compare with pure_eeg/results/g1_strict/standard.csv, seed 0, rate 500).
Writes only to paper/eeg_decoder/results/traces/.

    env/Scripts/python.exe -m paper.eeg_decoder.scripts.export_traces --participants all --device cuda
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "paper" / "eeg_decoder" / "results" / "traces"
EVENTS = ("led_on", "hand_start", "first_touch", "both_touch", "lift_off", "replace", "release", "hand_stop")


def export(ctx, p: int, out: Path = OUT) -> pd.DataFrame:
    from main.interp import lift_events
    from v2.data import from_model_domain
    from v2.evaluate import standard_metrics
    from v2.tokens import FS_TOK, to_samples
    from v3.infer import predict_eeg_outputs

    from pure_eeg.protocol import MUSCLES

    out.mkdir(parents=True, exist_ok=True)
    sd, run = ctx.data[f"P{p}"], ctx.runs[(0, p)]
    model, cfg = run["student"], run["cfg"]
    model.eval()
    kw = dict(window=cfg["tokens"]["window"], hop=cfg["tokens"]["hop"], use_amp=bool(cfg["training"]["use_amp"]),
              clip=cfg["eeg"]["clip"])
    preds50, preds500, targets500 = [], [], []
    with torch.no_grad():
        for tok in sd["tokens"]["test"]:
            e = predict_eeg_outputs(model, tok, sd["norm"], ctx.device, **kw)["E"]
            tokens = np.maximum(from_model_domain(e, sd["norm"]["emg_scale"]), 0.0)
            preds50.append(tokens)
            preds500.append(np.maximum(to_samples(from_model_domain(e, sd["norm"]["emg_scale"]), tok["n_samples"]), 0.0))
            targets500.append(tok["emg_full"])
            n = len(tokens)
            frames = [pd.DataFrame({"t": np.arange(n) / FS_TOK, "muscle": m, "actual": tok["emg"][:, c],
                                    "pred": tokens[:, c]}) for c, m in enumerate(MUSCLES)]
            stem = f"P{p}_S{int(tok['series']):02d}"
            pd.concat(frames).to_csv(out / f"{stem}_traces.csv", index=False, float_format="%.6g")
            ev = lift_events(p, int(tok["series"]), fs=cfg["data"]["fs"], n_samples=tok["n_samples"])
            rows = [{"lift": e_["lift"], "weight": e_["CurW"], "event": k, "t": e_[k] / cfg["data"]["fs"]}
                    for e_ in ev for k in EVENTS if e_.get(k) is not None]
            pd.DataFrame(rows).to_csv(out / f"{stem}_events.csv", index=False)
    scores = standard_metrics(np.concatenate(preds500), np.concatenate(targets500), MUSCLES)
    scores = scores[["muscle", "r"]].rename(columns={"r": "r_500"})
    scores.to_csv(out / f"P{p}_scores.csv", index=False)
    return scores


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--participants", default="all")
    ap.add_argument("--device", choices=["cpu", "cuda"], default=None)
    args = ap.parse_args(argv)
    from pure_eeg.run import PureContext, _load_strict_runs, _need_data
    ctx = PureContext(participants="all", device=torch.device(args.device) if args.device else None, root=str(ROOT))
    ctx.seeds = [0]
    _need_data(ctx)
    _load_strict_runs(ctx)
    chosen = range(1, 13) if args.participants == "all" else [int(x) for x in args.participants.split(",")]
    saved = pd.read_csv(ROOT / "pure_eeg" / "results" / "g1_strict" / "standard.csv")
    saved = saved[(saved.seed == 0) & (saved.rate == 500)]
    worst = 0.0
    for p in chosen:
        sc = export(ctx, p)
        ref = saved[saved.subject == f"P{p}"].set_index("muscle")["r"]
        diff = (sc.set_index("muscle")["r_500"] - ref).abs().max()
        worst = max(worst, diff)
        print(f"P{p}: mean r {sc['r_500'].mean():.3f}, max |diff| to saved {diff:.5f}")
    print(f"worst difference to the saved scores: {worst:.5f}")


if __name__ == "__main__":
    main()
