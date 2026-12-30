"""Attention weights of every layer and head of the EEG decoder around lift-off, for the per-layer figure.

Inference only, on the CPU: reads finished whole-series checkpoints (best.pt, read-only), records one forward pass per
test lift on the 8 s window centred on its lift-off (the windows of pure_eeg.maps) and stores the mean over lifts. These
are the weights the layers used (after the softmax), nothing composed across layers and nothing added. Runs that are not
finished are skipped, and so are files made from the current checkpoint. Writes only
paper/eeg_decoder/results/layers/s{seed}_P{p}.npz:
  electrode  (2 layers, 4 heads, 32, 32)  electrode graph, mean over the window: row = receiving, column = source
  electrode_t (2, 80, 32)                 share each electrode gives per 0.1 s, mean over receivers and heads
  pool       (80, 32)                     pooling weight of each electrode per 0.1 s
  time       (2, 4, 80, 80)               transformer: row = moment that reads, column = moment read (sums to 1)
  muscle     (2, 4, 5, 5)                 muscle graph, mean over the window, muscles in the order of `muscles`
The electrode graph at the centre moment must equal the stored map file's electrode_layers (difference below 1e-3), when
a map file made from the same checkpoint exists. With --predictions the decoded test series go to
results/predictions/s{seed}_P{p}.npz (only needed for a preview: main_eeg_decoder.ipynb writes them for all 36 runs).

    env/Scripts/python.exe -m paper.eeg_decoder.scripts.export_layers --seeds 0,1,2
"""
import argparse
import copy
import pickle
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "paper" / "eeg_decoder" / "results" / "layers"
RES = ROOT / "pure_eeg" / "results"
BIN = 5                                              # tokens per 0.1 s
MUSCLES = ["AD", "BR", "FD", "ED", "FDI"]


def stored_map(seed: int, p: int, sha: str):
    """The lift-off map file made from this checkpoint, or None."""
    from pure_eeg.maps import load_maps, stored_checkpoint_sha
    for stage in ("paper", "g1_strict"):
        f = RES / stage / "interp" / "maps" / f"s{seed}_P{p}_lift_off.npz"
        if f.exists() and stored_checkpoint_sha(f) == sha:
            return load_maps(f)
    return None


def export(p: int, seed: int = 0, predictions: bool = False, device=torch.device("cpu")) -> str:
    from pure_eeg.adapter import InterpAdapter
    from pure_eeg.config import CONFIG_PURE, strict_run_dir
    from pure_eeg.maps import _windows, file_sha
    from pure_eeg.occlusion import predict
    from pure_eeg.run import _load_checkpoint
    from v2.electrodes import channel_names
    from v2.interp.events import event_tokens
    from v2.interp.explain import trace
    from v3.infer import normalise_eeg
    from v3.model import build_student

    cfg = copy.deepcopy(CONFIG_PURE)
    folder = strict_run_dir(seed, p, ROOT / cfg["outputs"]["checkpoint_dir"])
    if not (folder / "history.json").exists():
        return "not trained yet"
    sha, out, pred_out = file_sha(folder / "best.pt"), OUT / f"s{seed}_P{p}.npz", OUT.parent / "predictions" / f"s{seed}_P{p}.npz"
    current = lambda f: f.exists() and "checkpoint_sha" in np.load(f).files and str(np.load(f)["checkpoint_sha"]) == sha
    if current(out) and (current(pred_out) or not predictions):
        return "already there"
    with open(RES / "data" / "cache" / f"P{p}.pkl", "rb") as f:
        data = pickle.load(f)["data"]
    model = build_student(cfg, data["muscle_prior"])
    _load_checkpoint(model, folder, device)
    adapter = InterpAdapter(model).to(device).eval()
    L = adapter.attention_layers()["eeg"]
    order = [list(data["names"]).index(m) for m in MUSCLES]
    window, total, n, centre = cfg["tokens"]["window"], None, 0, 0
    bins = lambda x: x.reshape(window // BIN, BIN, *x.shape[1:]).mean(1)
    for tok in data["tokens"]["test"]:
        events = event_tokens(p, tok["series"], tok["n_samples"], "lift_off")
        for _, eeg in _windows(tok, data["norm"], events, device, window, cfg["eeg"]["clip"]):
            empty = eeg.new_zeros(1, window, 0)
            a = {k: v[0].numpy() for k, v in trace(adapter, empty, empty, eeg)[1].attn.items()}
            el = np.stack([a[k] for k in L["electrode"]])                            # (2, T, H, E, E)
            t = np.stack([a[k] for k in L["temporal"]])                              # (2, H, T, T)
            t = t.reshape(*t.shape[:2], window // BIN, BIN, window // BIN, BIN).sum(-1).mean(3)
            mu = np.stack([a[k] for k in L["muscle"]]).mean(1)[:, :, order][..., order]
            now = {"electrode": el.mean(1), "electrode_t": np.stack([bins(x.mean((1, 2))) for x in el]),
                   "pool": bins(a[L["pool"]][:, 0, 0]), "time": t, "muscle": mu}
            total = now if total is None else {k: total[k] + v for k, v in now.items()}
            centre, n = centre + el[:, window // 2].mean(1), n + 1
    stored, note = stored_map(seed, p, sha), "no stored map to compare with"
    if stored is not None:
        diff = float(np.abs(centre / n - stored["electrode_layers"]).max())
        if n != stored["n_events"] or diff > 1e-3:
            raise ValueError(f"P{p} seed {seed}: {n} lifts (stored {stored['n_events']}), electrode layers differ by {diff:.2e}")
        note = f"largest difference from the stored electrode layers {diff:.1e}"
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(out, n_lifts=n, muscles=MUSCLES, electrodes=channel_names(cfg), checkpoint_sha=sha,
             **{k: (v / n).astype(np.float32) for k, v in total.items()})
    if predictions:
        pred_out.parent.mkdir(parents=True, exist_ok=True)
        np.savez(pred_out, checkpoint_sha=sha, **{str(t["series"]): predict(model, normalise_eeg(t, data["norm"], cfg["eeg"]["clip"]), data["norm"], cfg, device)[:, order]
                                                  for t in data["tokens"]["test"]})
    return note


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--participants", default=",".join(str(p) for p in range(1, 13)))
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--predictions", action="store_true")
    a = ap.parse_args(argv)
    for seed in (int(x) for x in a.seeds.split(",")):
        for p in (int(x) for x in a.participants.split(",")):
            print(f"seed {seed} P{p}: {export(p, seed, a.predictions)}", flush=True)


if __name__ == "__main__":
    main()
