"""Event-locked maps of one EEG-only checkpoint (spec 5.2 and 5.2b): what the prediction E at an event drew on.

Two methods, both from v2.interp through pure_eeg.adapter.InterpAdapter, on a window centred on every test event:
  rollout  plain attention rollout (heads averaged, residual 0.5) over the electrode graph, the pooling and the
           temporal layers; the same for every muscle. Reported only.
  grad     gradient-weighted rollout of E[t, muscle] for each of the five muscles (positive part of attention x
           gradient). This one decides the criteria; its criterion map is the mean over the five muscles.
Every map is the mean over the events of one checkpoint. Inference with gradients only: nothing is trained.
The rest window of a lift is centred on the mid-point between the lift's release and the next lift's LED-on.
"""
import hashlib
from pathlib import Path

import numpy as np
import torch

from v2.electrodes import channel_names
from v2.interp.events import event_tokens, paired_contrast
from v2.interp.explain import attention_maps, layer_views, trace
from v2.interp.faithfulness import deletion_curve, map_similarity, shuffled_weights
from v2.interp.rollout import relevance_matrix
from v2.tokens import FS_IN, Q
from v3.infer import normalise_eeg

from .adapter import InterpAdapter

EVENTS = ("lift_off", "first_touch")                     # lift-off is primary, first touch secondary
METHODS = ("rollout", "grad")
STAGE_DIRS = {"g0": "g0_first_look", "g1_strict": "g1_strict", "paper": "paper"}


def maps_path(results, stage: str, seed: int, p: int, event: str) -> Path:
    """results/{stage dir}/interp/maps/s{seed}_P{p}_{event}.npz."""
    return Path(results) / STAGE_DIRS[stage] / "interp" / "maps" / f"s{int(seed)}_P{int(p)}_{event}.npz"


def file_sha(path) -> str:
    """The first 16 hex digits of the SHA-256 of a file: which best.pt a map file was made from."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()[:16]


def stored_checkpoint_sha(path):
    """The checkpoint_sha a map file records (file_sha of its best.pt), or None for a file that records none."""
    with np.load(path, allow_pickle=False) as z:
        return str(z["checkpoint_sha"]) if "checkpoint_sha" in z.files else None


def rest_tokens(p, series, n_samples, min_rest_s: float = 1.0, data_dir=None) -> list[dict]:
    """Token of the rest window after every lift: the mid-point between its release and the next lift's LED-on, when
    that gap lasts at least min_rest_s. A row carries the lift number of the lift BEFORE the gap (as in
    v2.interp.events), which pairs each rest with its lift."""
    from main.interp import lift_events
    lifts = lift_events(int(p), int(series), fs=FS_IN, data_dir=data_dir, n_samples=int(n_samples))
    out = []
    for a, b in zip(lifts[:-1], lifts[1:]):
        release, led_on = a.get("release"), b.get("led_on")
        if release is not None and led_on is not None and led_on - release >= min_rest_s * FS_IN:
            out.append({"lift": a["lift"], "CurW": a["CurW"], "CurS": a["CurS"], "token": (release + led_on) // 2 // Q})
    return out


def _windows(tok, norm, events, device, window: int, clip: float):
    """(event, normalised EEG (1, window, electrodes, bands)) centred on each event whose window fits in the series."""
    eeg_z = normalise_eeg(tok, norm, clip)
    for ev in events:
        start = int(ev["token"]) - window // 2
        if 0 <= start and start + window <= len(eeg_z):
            yield ev, torch.from_numpy(np.ascontiguousarray(eeg_z[start:start + window]))[None].to(device)


def _empty(eeg):
    """Placeholder for kin and hist: (B, T, 0). v2.interp reads only its time axis; the student never sees it."""
    return eeg.new_zeros(eeg.shape[0], eeg.shape[1], 0)


def window_maps(adapter, eeg, residual: float = 0.5) -> dict:
    """Both methods for one window (batch of 1), explained token = the window centre, as NumPy arrays:
      rollout_time (T,), rollout_time_elec (T, E), muscle_graph (M, M), electrode_layers (L, E, E)  [plain]
      grad_time (M, T), grad_time_elec (M, T, E), grad_muscle_graph (M, M), grad_electrode_layers (M, L, E, E)
    electrode_layers is the attention of each electrode-graph layer at the centre token, heads averaged; its
    gradient-weighted form is relevance_matrix of that layer. Row m of grad_muscle_graph explains muscle m."""
    empty, t = _empty(eeg), eeg.shape[1] // 2
    out, tape = trace(adapter, empty, empty, eeg, grad=True)
    names, electrode = list(tape.attn), adapter.attention_layers()["eeg"]["electrode"]
    plain = attention_maps(adapter, tape, "E", t, residual)
    res = {"rollout_time": plain["time"], "rollout_time_elec": plain["input"], "muscle_graph": plain["muscle"],
           "electrode_layers": layer_views(adapter, tape, "E", t)["electrode_layers"].mean(2)}
    per = {k: [] for k in ("grad_time", "grad_time_elec", "grad_muscle_graph", "grad_electrode_layers")}
    for m in range(out["E"].shape[-1]):
        g = torch.autograd.grad(out["E"][:, t, m].sum(), [tape.attn[n] for n in names], retain_graph=True,
                                allow_unused=True)
        grads = {n: torch.zeros_like(tape.attn[n]) if gx is None else gx for n, gx in zip(names, g)}
        rel = attention_maps(adapter, tape, "E", t, residual, grads, muscle=m)
        per["grad_time"].append(rel["time"])
        per["grad_time_elec"].append(rel["input"])
        per["grad_muscle_graph"].append(rel["muscle"])
        per["grad_electrode_layers"].append(
            torch.stack([relevance_matrix(tape.attn[n], grads[n])[:, t] for n in electrode], dim=1))
    res.update({k: torch.stack(v, dim=1) for k, v in per.items()})
    return {k: v[0].detach().float().cpu().numpy() for k, v in res.items()}


def deletion_check(model, eeg, scores: dict, fractions, n_random: int, seed: int) -> dict:
    """Deletion of the top-scored (time, electrode) cells against random cells, for E at the window centre.

    scores: {method: (M, T, E)}, the map of muscle m is used for muscle m's output. A random draw deletes the top cells
    of a uniform random score, so draw i deletes the same cells for every method and muscle.
      top     (methods, fractions)   |change of E| after deleting the top cells, mean over muscles
      random  (n_random, fractions)  the same for each random draw
    """
    empty, t = _empty(eeg), eeg.shape[1] // 2
    rng = np.random.default_rng(seed)
    draws = [rng.random(tuple(eeg.shape[1:3])) for _ in range(int(n_random))]

    def change(score, m):
        return deletion_curve(model, empty, empty, eeg, score, output="E", muscle=m, t=t, which="eeg",
                              fractions=fractions, n_random=0)["top"]

    n_muscles = len(next(iter(scores.values())))
    top = [np.mean([change(s[m], m) for m in range(n_muscles)], axis=0) for s in scores.values()]
    rand = [np.mean([change(d, m) for m in range(n_muscles)], axis=0) for d in draws]
    return {"top": np.array(top), "random": np.array(rand).reshape(len(draws), len(fractions))}


def _criterion_elec(w: dict) -> np.ndarray:
    """The criterion electrode map of one window: gradient-weighted, mean over the five muscles, (E,)."""
    return w["grad_time_elec"].sum(1).mean(0)


def checkpoint_maps(model, test_tokens, norm, p: int, cfg, device, event: str) -> dict:
    """Maps of one EEGOnlyModel checkpoint at `event`, averaged over all its test events whose 8 s window fits.

    Keys (E = 32 electrodes in v2 cache order, M = 5 muscles, T = window tokens, L = electrode-graph layers):
      rollout_elec (E,), rollout_time (T,), rollout_time_elec (T, E), electrode_layers (L, E, E), muscle_graph (M, M)
      grad_elec (M, E), grad_time (M, T), grad_time_elec (T, E) (mean over muscles), grad_electrode_layers
      (M, L, E, E), grad_muscle_graph (M, M)
      deletion (methods, fractions), random_deletion (fractions,) = mean of random_deletion_draws (n_random, fractions)
      shuffle_rho {method: Spearman between this model's electrode map and a weight-shuffled copy's}
      rest_t, rest_p (E,): paired lift - rest contrast of the gradient-weighted criterion map, max-T corrected
      n_events, n_skipped (test events whose window does not fit in the series: left out), n_rest_pairs, event,
      participant, electrodes, methods, fractions
    """
    ic = cfg["interp"]
    window, clip, residual = int(cfg["tokens"]["window"]), float(cfg["eeg"]["clip"]), float(ic["residual"])
    fractions = tuple(float(f) for f in ic["deletion_fractions"])
    adapter = InterpAdapter(model).to(device).eval()
    shuffled = shuffled_weights(adapter, int(ic["seed"]))
    lift, shuf, dele, rest, skipped = [], [], [], {}, 0
    for tok in test_tokens:
        events, before = event_tokens(p, tok["series"], tok["n_samples"], event), len(lift)
        for ev, eeg in _windows(tok, norm, events, device, window, clip):
            w = window_maps(adapter, eeg, residual)
            lift.append(dict(w, key=(tok["series"], ev["lift"])))
            shuf.append(window_maps(shuffled, eeg, residual))
            scores = {"rollout": np.broadcast_to(w["rollout_time_elec"], w["grad_time_elec"].shape),
                      "grad": w["grad_time_elec"]}
            dele.append(deletion_check(adapter, eeg, scores, fractions, int(ic["n_random"]), int(ic["seed"]) + len(dele)))
        skipped += len(events) - (len(lift) - before)
        for ev, eeg in _windows(tok, norm, rest_tokens(p, tok["series"], tok["n_samples"]), device, window, clip):
            rest[(tok["series"], ev["lift"])] = _criterion_elec(window_maps(adapter, eeg, residual))
    if not lift:
        raise ValueError(f"P{p} {event}: no event window fits inside the test series")

    def mean(rows, key):
        return np.mean([r[key] for r in rows], axis=0)

    grad_te, plain_te = mean(lift, "grad_time_elec"), mean(lift, "rollout_time_elec")
    shuf_grad_elec = np.mean([_criterion_elec(r) for r in shuf], axis=0)
    draws = mean(dele, "random")
    pairs = [(_criterion_elec(w), rest[w["key"]]) for w in lift if w["key"] in rest]
    if len(pairs) >= 3:
        pc = paired_contrast(np.stack([a for a, _ in pairs]), np.stack([b for _, b in pairs]),
                             n_perm=int(ic["n_perm"]), seed=int(ic["seed"]))
        rest_t, rest_p = pc["t"], pc["p"]
    else:                                                           # paired_contrast needs at least 3 pairs
        rest_t = rest_p = np.full(len(channel_names(cfg)), np.nan)
    return {
        "event": str(event), "participant": int(p), "n_events": len(lift), "n_skipped": int(skipped),
        "n_rest_pairs": len(pairs),
        "electrodes": list(channel_names(cfg)), "methods": list(METHODS), "fractions": np.asarray(fractions),
        "rollout_elec": plain_te.sum(0), "rollout_time": mean(lift, "rollout_time"), "rollout_time_elec": plain_te,
        "electrode_layers": mean(lift, "electrode_layers"), "muscle_graph": mean(lift, "muscle_graph"),
        "grad_elec": grad_te.sum(1), "grad_time": mean(lift, "grad_time"), "grad_time_elec": grad_te.mean(0),
        "grad_electrode_layers": mean(lift, "grad_electrode_layers"), "grad_muscle_graph": mean(lift, "grad_muscle_graph"),
        "deletion": mean(dele, "top"), "random_deletion": draws.mean(0), "random_deletion_draws": draws,
        "shuffle_rho": {"rollout": map_similarity(plain_te.sum(0), mean(shuf, "rollout_time_elec").sum(0)),
                        "grad": map_similarity(grad_te.sum(1).mean(0), shuf_grad_elec)},
        "rest_t": np.asarray(rest_t, dtype=np.float64), "rest_p": np.asarray(rest_p, dtype=np.float64),
    }


def save_maps(maps: dict, path) -> Path:
    """One .npz per checkpoint and event. A dict value {k: v} is stored as "name/k"; lists of names as string arrays.
    Written to a temporary file first, so an interrupted run never leaves a partial file under the final name."""
    path = Path(path)
    flat = {}
    for k, v in maps.items():
        for kk, vv in (v.items() if isinstance(v, dict) else [(None, v)]):
            flat[k if kk is None else f"{k}/{kk}"] = np.asarray(vv)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez(tmp, **flat)
    tmp.replace(path)
    return path


def load_maps(path) -> dict:
    """The dict save_maps wrote: arrays stay arrays, single values become Python scalars, string arrays lists."""
    out = {}
    with np.load(path, allow_pickle=False) as z:
        for key in z.files:
            v = z[key]
            v = v.item() if v.ndim == 0 else v.tolist() if v.dtype.kind == "U" else v
            if "/" in key:
                k, kk = key.split("/", 1)
                out.setdefault(k, {})[kk] = v
            else:
                out[key] = v
    return out
