"""Export prediction traces of the offline dual-stream network for the paper figures (inference only).

Loads the saved best.pt of one participant read-only, runs the stitched inference on its test series and writes
token-rate (50 Hz) traces in envelope units to paper/results/traces/. Trains nothing and writes nothing under
outputs/ or results/.

    env/Scripts/python.exe -m paper.scripts.export_traces --participants 1
"""
import argparse
import copy
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from main.dataloader import emg_channel_names
from main.interp import lift_events
from main.preprocessing_emg_kin import compute_muscle_edge_prior
from v2 import data as D
from v2.config import CONFIG_V2
from v2.data import from_model_domain
from v2.interp.triptych import series_internals
from v2.model import build_model
from v2.tokens import FS_TOK

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "paper" / "results" / "traces"
EVENTS = ("led_on", "hand_start", "first_touch", "both_touch", "lift_off", "replace", "release", "hand_stop")


def export(p: int, device: torch.device) -> None:
    ck = torch.load(ROOT / "outputs" / "checkpoints_v2" / f"P{p}" / "best.pt", map_location="cpu", weights_only=False)
    cfg = copy.deepcopy(CONFIG_V2)
    cfg.update(ck["config"])          # the checkpoint stores model, tokens, eeg, history, loss; the rest is default
    cache = ROOT / cfg["data"]["cache_dir"]
    train = [D.build_tokens(r, cfg) for r in D.load_split(cache, p, "train")]
    test = [D.build_tokens(r, cfg) for r in D.load_split(cache, p, "test")]
    norm = D.fit_norm(train)
    prior = compute_muscle_edge_prior([t["emg_full"] for t in train])
    model = build_model(cfg, prior).to(device)
    model.load_state_dict(ck.get("best_state") or ck["state"])
    model.eval()
    names = emg_channel_names(p)
    tc = cfg["tokens"]
    for tok in test:
        it = series_internals(model, tok, norm, device, tc["window"], tc["hop"], clip=cfg["eeg"]["clip"],
                              residual=cfg.get("interp", {}).get("residual", 0.5))
        n = len(tok["hold_id"])
        actual = tok["emg"]                                                    # envelope at the token rate
        frames = []
        for c, m in enumerate(names):
            frames.append(pd.DataFrame({
                "t": np.arange(n) / FS_TOK, "muscle": m, "actual": actual[:, c],
                **{k: from_model_domain(it[k][:, c], norm["emg_scale"][c]) for k in ("K", "E", "F", "K_base")},
                "F_eeg": it["F_eeg"][:, c], "gain": it["gain"][:, c], "hold": tok["hold_id"] > 0,
            }))
        stem = f"P{p}_S{tok['series']:02d}"
        pd.concat(frames).to_csv(OUT / f"{stem}_traces.csv", index=False, float_format="%.6g")
        ev = lift_events(p, tok["series"], fs=cfg["data"]["fs"], n_samples=tok["n_samples"])
        rows = [{"lift": e["lift"], "weight": e["CurW"], "event": k, "t": e[k] / cfg["data"]["fs"]}
                for e in ev for k in EVENTS if e.get(k) is not None]
        pd.DataFrame(rows).to_csv(OUT / f"{stem}_events.csv", index=False)
        print(f"P{p} series {tok['series']}: {n} tokens, {len(ev)} lifts -> {stem}_*.csv")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--participants", default="1")
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    for p in [int(x) for x in a.participants.split(",")]:
        export(p, torch.device(a.device))


if __name__ == "__main__":
    main()
