"""What does the decoder lose when part of its EEG is taken away? No training: the saved decoder predicts the test
series with some (electrode, band) cells removed, and the drop of r shows how much it relied on them.

Conditions (rules O1 to O3 in docs/superpowers/specs/2026-12-25-decoder-run-stage-design.md):
  band / band_only          one band removed at every electrode / every other band removed
  region / region_only      sensorimotor (11), edge (the 13 artefact-prone electrodes of criterion C4) or other (8)
  side                      left or right sensorimotor electrodes (the task is done with the right hand)
  band_region               one band removed in one region
  random                    20 random electrode sets of each region's size, the reference for the regions
Removed cells are set to their training mean (0 after normalisation, fill "mean"). The band and region conditions are
repeated with fill "shuffled": the same cells keep their own values in shuffled time order (5 draws), so a drop cannot
come from an input the decoder has never seen.
"""
import numpy as np
import pandas as pd
import torch

from v2.data import from_model_domain
from v2.evaluate import _r, block_shuffle
from v2.infer import window_plan
from v3.infer import normalise_eeg

from .criteria import ARTIFACT, SENSORIMOTOR

BAND_NAMES = {(4, 8): "theta", (8, 13): "alpha", (13, 30): "beta", (30, 40): "low gamma"}
LEFT, RIGHT = ("C3", "CP1", "CP5", "FC1", "FC5"), ("C4", "CP2", "CP6", "FC2", "FC6")
N_RANDOM, N_SHUFFLED = 20, 5
BATCH = 32


@torch.no_grad()
def predict(model, eeg_z, norm, cfg, device) -> np.ndarray:
    """(T, 5) envelope at the token rate: v3.infer.predict_eeg_tokens with the windows in batches, clipped at 0."""
    win, hop = int(cfg["tokens"]["window"]), int(cfg["tokens"]["hop"])
    plan = window_plan(len(eeg_z), win, hop)
    x = torch.from_numpy(np.ascontiguousarray(eeg_z)).to(device)
    out = np.zeros((len(eeg_z), len(norm["emg_scale"])), dtype=np.float32)
    amp = bool(cfg["training"]["use_amp"]) and device.type == "cuda"
    model.eval()
    for i in range(0, len(plan), BATCH):
        part = plan[i:i + BATCH]
        with torch.autocast(device.type, enabled=amp):
            e = model(torch.stack([x[s:s + win] for s, _, _ in part]))["E"]
        for (s, lo, hi), row in zip(part, e.float().cpu().numpy()):
            out[lo:hi] = row[lo - s:hi - s]
    return np.maximum(from_model_domain(out, norm["emg_scale"]), 0.0)


def band_names(bands) -> list:
    return [BAND_NAMES.get(tuple(b), f"{b[0]}-{b[1]} Hz") for b in bands]


def regions(electrodes) -> dict:
    """region -> (E,) mask; every electrode belongs to exactly one."""
    sens, edge = np.isin(electrodes, SENSORIMOTOR), np.isin(electrodes, ARTIFACT)
    return {"sensorimotor": sens, "edge": edge, "other": ~(sens | edge)}


def conditions(electrodes, bands, seed: int = 0) -> list:
    """[(kind, name, draw, mask)], mask (electrodes, bands) = removed cells. The random sets are the same for every run."""
    e, names, reg = list(electrodes), band_names(bands), regions(electrodes)
    grid = lambda el, ba: np.outer(np.asarray(el, bool), np.asarray(ba, bool))
    every_e, every_b, one = np.ones(len(e), bool), np.ones(len(names), bool), np.eye(len(names), dtype=bool)
    out = [("none", "nothing removed", 0, np.zeros((len(e), len(names)), bool))]
    for i, b in enumerate(names):
        out += [("band", b, 0, grid(every_e, one[i])), ("band_only", b, 0, grid(every_e, ~one[i]))]
    for name, m in reg.items():
        out += [("region", name, 0, grid(m, every_b)), ("region_only", name, 0, grid(~m, every_b))]
        out += [("band_region", f"{b}, {name}", 0, grid(m, one[i])) for i, b in enumerate(names)]
    out += [("side", side, 0, grid(np.isin(e, chans), every_b)) for side, chans in (("left", LEFT), ("right", RIGHT))]
    rng = np.random.default_rng(seed)
    for name, m in reg.items():
        for k in range(N_RANDOM):
            pick = np.zeros(len(e), bool)
            pick[rng.choice(len(e), int(m.sum()), replace=False)] = True
            out.append(("random", name, k, grid(pick, every_b)))
    return out


def random_sets_shuffled(model, tokens, norm, cfg, device, electrodes, names, seed: int = 0) -> pd.DataFrame:
    """Post hoc robustness check: the random electrode sets of `conditions` with time-shuffled filling. The same 60 sets
    and the same N_SHUFFLED shuffled copies of the test EEG as in `occlude`; set number `draw` is filled from copy
    draw % N_SHUFFLED. The three regions with copy 0 come along to be compared with the stored run."""
    z = [normalise_eeg(t, norm, cfg["eeg"]["clip"]) for t in tokens]
    target, ends = np.concatenate([t["emg"] for t in tokens]), np.cumsum([len(x) for x in z])[:-1]
    rng = np.random.default_rng(seed)
    copies = [np.split(block_shuffle(np.concatenate(z), int(cfg["tokens"]["window"]), rng), ends) for _ in range(N_SHUFFLED)]

    def r_with(mask, copy):
        parts = []
        for x, other in zip(z, copy):
            x = x.copy()
            x[:, mask] = other[:, mask]
            parts.append(predict(model, x, norm, cfg, device))
        return _r(np.concatenate(parts), target)

    conds = [c for c in conditions(electrodes, cfg["eeg"]["bands"], seed) if c[0] in ("none", "region", "random")]
    full = r_with(conds[0][3], copies[0])                           # nothing removed
    return pd.concat([pd.DataFrame({"kind": kind, "name": name, "fill": "shuffled", "draw": draw, "muscle": list(names), "r": r, "drop": full - r})
                      for kind, name, draw, mask in conds for r in [r_with(mask, copies[draw % N_SHUFFLED])]], ignore_index=True)


def one_electrode(model, tokens, norm, cfg, device, electrodes, names) -> pd.DataFrame:
    """The same loss for each electrode alone, all its bands set to their training mean. One row per electrode and
    muscle, plus "nothing removed"."""
    z = [normalise_eeg(t, norm, cfg["eeg"]["clip"]) for t in tokens]
    target, rows = np.concatenate([t["emg"] for t in tokens]), []
    for i, name in [(None, "nothing removed"), *enumerate(electrodes)]:
        parts = []
        for x in z:
            x = x.copy()
            if i is not None:
                x[:, i] = 0.0
            parts.append(predict(model, x, norm, cfg, device))
        rows.append((name, _r(np.concatenate(parts), target)))
    return pd.concat([pd.DataFrame({"electrode": name, "muscle": list(names), "r": r, "drop": rows[0][1] - r})
                      for name, r in rows], ignore_index=True)


def occlude(model, tokens, norm, cfg, device, electrodes, names, seed: int = 0) -> pd.DataFrame:
    """One row per condition, fill, draw and muscle: r at the token rate over the test series, and drop = r with nothing
    removed minus r."""
    z = [normalise_eeg(t, norm, cfg["eeg"]["clip"]) for t in tokens]
    target = np.concatenate([t["emg"] for t in tokens])
    ends = np.cumsum([len(x) for x in z])[:-1]

    def r_without(mask, fill=None):
        parts = []
        for i, x in enumerate(z):
            x = x.copy()
            x[:, mask] = 0.0 if fill is None else fill[i][:, mask]
            parts.append(predict(model, x, norm, cfg, device))
        return _r(np.concatenate(parts), target)

    conds = conditions(electrodes, cfg["eeg"]["bands"], seed)
    rows = [(kind, name, "mean", draw, r_without(mask)) for kind, name, draw, mask in conds]
    rng = np.random.default_rng(seed)
    for k in range(N_SHUFFLED):
        fill = np.split(block_shuffle(np.concatenate(z), int(cfg["tokens"]["window"]), rng), ends)
        rows += [(kind, name, "shuffled", k, r_without(mask, fill)) for kind, name, _, mask in conds
                 if kind in ("band", "region")]
    full = rows[0][-1]
    return pd.concat([pd.DataFrame({"kind": kind, "name": name, "fill": fill, "draw": draw, "muscle": list(names),
                                    "r": r, "drop": full - r}) for kind, name, fill, draw, r in rows], ignore_index=True)
