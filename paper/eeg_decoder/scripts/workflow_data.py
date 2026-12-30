"""Everything Figure 1 shows, measured on one real 8 s input window: raw signals, every preparation step, every layer.

The window is the decoder's own test window (they start every 4 s) that holds the first lift of Figure 3a, participant P4.
The steps are repeated with the project's functions and settings and must give the stored EMG envelope, the stored band
power and the stored prediction; otherwise the script stops. One forward pass of one finished decoder (seed 0) on the CPU,
nothing is trained. Run figure_data.py first (it picks the lift). Writes paper/eeg_decoder/results/figures/f1_*.csv.

    env/Scripts/python.exe -m paper.eeg_decoder.scripts.workflow_data
"""
import copy

import numpy as np
import pandas as pd

from main.dataloader import DEFAULT_RAW_DIR, load_hs
from main.eeg_features import eeg_bandpower
from main.preprocessing_eeg import _batch_mne_filters
from main.preprocessing_emg_kin import bandpass_emg, downsample_emg, lowpass_envelope, tkeo
from paper.eeg_decoder.scripts.figure_data import HERE, MUSCLES, OUT, PERSON, ROOT, prediction, tokens
from pure_eeg.config import CONFIG_PURE, strict_run_dir
from v2.data import from_model_domain, to_model_domain
from v2.tokens import to_tokens
from v3.infer import normalise_eeg

FS, FE, FT, SPAN = 500, 4000, 50, 8                  # EEG, raw EMG, tokens (per s), window (s)
BANDS = ["theta", "alpha", "beta", "low gamma"]
ELECTRODE, EYE, MUSCLE = "C3", "Fp1", "AD"          # shown step by step; EYE only for the cleaning step


def pick_window() -> tuple:
    """(series, start in s, lift number): the test window that holds the whole first lift of Figure 3a, from LED to rest."""
    mark = pd.read_csv(OUT / "f3_marks.csv").sort_values("lift").iloc[0]
    test = next(t for t in tokens(PERSON)["tokens"]["test"] if int(t["series"]) == int(mark.series))
    lift = next(x for x in test["lifts"] if x["lift"] == mark.lift)
    step = CONFIG_PURE["tokens"]["hop"] / FT
    start = np.floor(lift["led_on"] / FS / step) * step
    if lift["hand_stop"] / FS > start + SPAN:
        raise ValueError("the lift does not fit into one window")
    return int(mark.series), float(start), int(mark.lift)


def same(a, b, what: str, tol: float) -> None:
    worst = float(np.abs(np.asarray(a, float) - np.asarray(b, float)).max())
    print(f"{what}: largest difference from the stored values {worst:.2g}")
    if worst > tol:
        raise ValueError(f"{what} differs from the stored values")


def wide(x, columns, rate: float) -> pd.DataFrame:
    return pd.DataFrame(np.asarray(x), columns=columns).assign(t=np.arange(len(x)) / rate)


def low_high(x, bins: int) -> pd.DataFrame:
    """Smallest and largest value in each of `bins` equal pieces."""
    x = np.asarray(x)[:len(x) // bins * bins].reshape(bins, -1)
    return pd.DataFrame({"t": (np.arange(bins) + .5) * SPAN / bins, "lo": x.min(1), "hi": x.max(1)})


def signals(series: int, start: float) -> dict:
    data = tokens(PERSON)
    test = next(t for t in data["tokens"]["test"] if int(t["series"]) == series)
    hs = load_hs(DEFAULT_RAW_DIR / f"P{PERSON}" / f"HS_P{PERSON}_S{series}.mat")
    names, raw_eeg, raw_emg = list(hs["eeg_names"]), np.asarray(hs["eeg"], float), np.asarray(hs["emg"], float)
    with np.load(ROOT / "data/cache_main_stride500_square_pose_force_sg51" / f"P{PERSON}_test_S{series}.npz") as z:
        clean, envelope = z["eeg"], z["emg"]
    s = lambda rate: slice(int(start * rate), int((start + SPAN) * rate))

    # EEG: filter, ICA (stored result), band power, tokens
    filtered = _batch_mne_filters(raw_eeg, FS, .5, 40., 50., .5, 40., names).get_data().T
    power = eeg_bandpower(clean, FS, bands=CONFIG_PURE["eeg"]["bands"], smooth_hz=CONFIG_PURE["eeg"]["smooth_hz"]).reshape(-1, 4, 32).transpose(0, 2, 1)
    same(to_tokens(power.reshape(len(power), -1)).reshape(-1, 32, 4), test["eeg"], "band power", 1e-3)
    z = normalise_eeg(test, data["norm"], CONFIG_PURE["eeg"]["clip"])[s(FT)]
    e, eye = names.index(ELECTRODE), names.index(EYE)
    step = pd.DataFrame({"t": np.arange(SPAN * FS) / FS, "raw": raw_eeg[s(FS), e], "filtered": filtered[s(FS), e], "clean": clean[s(FS), e],
                         "eye_raw": raw_eeg[s(FS), eye], "eye_filtered": filtered[s(FS), eye], "eye_clean": clean[s(FS), eye]})
    out = {"f1_raw_eeg": wide(raw_eeg[s(FS)][::2], names, FS / 2), "f1_eeg_steps": step.iloc[::2],
           "f1_power": wide(power[s(FS), e][::5], BANDS, FS / 5), "f1_power_z": wide(z[:, e], BANDS, FT),
           "f1_input": pd.DataFrame(z.transpose(0, 2, 1).reshape(SPAN * FT, -1), columns=[f"{b}|{n}" for b in BANDS for n in names])}

    # EMG: band-pass, energy, low-pass, tokens (causal filters over the whole series, as in the pipeline)
    band = bandpass_emg(raw_emg, FE, 30., 300., order=4, causal=True)
    energy = np.abs(tkeo(band))
    root = np.sqrt(np.clip(energy, 0, 5 * np.percentile(energy, 99.5, axis=0, keepdims=True)))
    env = downsample_emg(lowpass_envelope(root, FE, 8., order=4, causal=True), 8, causal=True)
    n = min(len(env), len(envelope))
    same(env[:n] / envelope.std(0), envelope[:n] / envelope.std(0), "EMG envelope (in SD)", 1e-2)
    scale, m = data["norm"]["emg_scale"], MUSCLES.index(MUSCLE)
    out["f1_raw_emg"] = pd.concat([low_high(raw_emg[s(FE), i] - raw_emg[s(FE), i].mean(), 800).assign(muscle=name) for i, name in enumerate(MUSCLES)])
    out["f1_emg_steps"] = pd.concat([low_high(x[s(FE), m], 800).assign(step=k) for k, x in (("raw", raw_emg - raw_emg[s(FE)].mean(0)), ("band", band), ("root", root))])
    out["f1_envelope"] = wide(envelope[s(FS)][::2], MUSCLES, FS / 2)
    target = to_model_domain(test["emg"][s(FT)], scale)
    out["f1_target"] = wide(target, MUSCLES, FT)

    ev = pd.read_csv(HERE / "traces" / f"P{PERSON}_S{series:02d}_events.csv")
    ev = ev[(ev.t >= start) & (ev.t < start + SPAN)].assign(t=lambda x: x.t - start)[["event", "t"]]
    off = [x["led_off"] / FS - start for x in test["lifts"] if start <= x["led_off"] / FS < start + SPAN]
    out["f1_events"] = pd.concat([ev, pd.DataFrame({"event": "led_off", "t": off})])

    # the nine series: mean envelope of the five muscles (each scaled as the target), one value per 0.5 s
    rows = []
    for role in ("train", "val", "test"):
        for t in data["tokens"][role]:
            y = (t["emg"] / scale).mean(1)
            y = y[:len(y) // 25 * 25].reshape(-1, 25).mean(1)
            rows.append(pd.DataFrame({"series": int(t["series"]), "role": role, "lifts": len(t["lifts"]), "t": np.arange(len(y)) / 2, "v": y}))
    out["f1_series"] = pd.concat(rows).sort_values(["series", "t"])
    out["f1_window"] = pd.DataFrame({"subject": [f"P{PERSON}"], "series": [series], "start": [start], "seconds": [SPAN], "electrode": [ELECTRODE], "eye": [EYE], "muscle": [MUSCLE]})
    return out | layers(z, target, scale, series, start, names)


def layers(z, target, scale, series: int, start: float, names: list) -> dict:
    """What every layer of the decoder computes for this window."""
    import torch
    from pure_eeg.run import _load_checkpoint
    from v2.attention import _heads, recording
    from v3.model import build_student
    model = build_student(copy.deepcopy(CONFIG_PURE), tokens(PERSON)["muscle_prior"])
    _load_checkpoint(model, strict_run_dir(0, PERSON, ROOT / CONFIG_PURE["outputs"]["checkpoint_dir"]), torch.device("cpu"))
    model.eval()
    s, seen = model.eeg, {}
    keep = lambda name: lambda module, args, result: seen.__setitem__(name, result[0].numpy())
    hooks = [mod.register_forward_hook(keep(name)) for name, mod in (("embed", s.embed), ("graph 1", s.graph.layers[0]), ("graph 2", s.graph), ("pool", s.pool), ("token", s.up),
             ("time 1", s.enc.layers[0]), ("time 2", s.enc.norm), ("nodes", s.head.proj), ("muscle 1", s.head.graph.layers[0]), ("muscle 2", s.head.graph))]
    first = s.graph.layers[0]
    hooks.append(first.n1.register_forward_hook(lambda module, args, result: seen.__setitem__("normed", result)))
    with torch.no_grad(), recording(model) as tape:
        out = np.maximum(model(torch.from_numpy(np.ascontiguousarray(z))[None])["E"][0].numpy(), 0)
    for h in hooks:
        h.remove()
    stored = prediction(PERSON, series, 0)[int(start * FT) + 100:int(start * FT) + 300]                          # the joined prediction keeps the centre of a window
    same(from_model_domain(out, scale)[100:300] / scale, stored / scale, "prediction", 2e-2)
    a = {k: v[0].numpy() for k, v in tape.attn.items()}
    L = model.attention_layers()
    grid = lambda x, step: pd.DataFrame([(i, j, x[i, j]) for i in range(x.shape[0]) for j in range(x.shape[1])], columns=["row", "col", "v"]).assign(step=step)
    e = names.index(ELECTRODE)
    seen["embed"] = seen["embed"] + s.identity.detach().numpy()
    heat = {"embed": seen["embed"][:, e], "graph 1": seen["graph 1"][:, e], "graph 2": seen["graph 2"][:, e], "pool": seen["pool"], "token": seen["token"],
            "time 1": seen["time 1"], "time 2": seen["time 2"], "nodes": seen["nodes"], "muscle 1": seen["muscle 1"].reshape(400, -1), "muscle 2": seen["muscle 2"].reshape(400, -1)}
    half = lambda x: x.reshape(200, 2, -1).mean(1)                                                             # 0.04 s, enough for a small picture
    tables = {"f1_features": pd.concat([grid(half(x), k) for k, x in heat.items()]).rename(columns={"row": "t", "col": "feature"})}
    edges = [grid(a[k].mean((0, 1)), f"graph {i + 1}") for i, k in enumerate(L["electrode"])]                     # mean over the 8 s and the 4 heads; row reads, column is read
    tables["f1_links"] = pd.concat(edges).assign(to=lambda d: np.array(names)[d.row], source=lambda d: np.array(names)[d.col]).rename(columns={"source": "from"})[["step", "to", "from", "v"]]
    tables["f1_pool"] = pd.DataFrame({"name": names, "v": a[L["pool"]][:, 0, 0].mean(0)})
    bin4 = lambda x: x.reshape(100, 4, 100, 4).sum(-1).mean(1)
    tables["f1_time"] = pd.concat([grid(bin4(a[k].mean(0)), f"time {i + 1}") for i, k in enumerate(L["temporal"])])
    order = lambda x: pd.DataFrame([(MUSCLES[i], MUSCLES[j], x[i, j]) for i in range(5) for j in range(5)], columns=["to", "from", "v"])
    tables["f1_muscle"] = pd.concat([order(a[k].mean((0, 1))).assign(step=f"muscle {i + 1}") for i, k in enumerate(L["muscle"])])
    tables["f1_output"] = wide(out, MUSCLES, FT)

    # inside electrode graph 1, head 1, at the moment of lift-off (the middle of the figure's lift)
    x, attn = seen["normed"], first.attn
    q, k, v = (_heads(f(x), attn.h)[0].detach().numpy() for f in (attn.q, attn.k, attn.v))                    # (T, heads, electrodes, features)
    ev = pd.read_csv(HERE / "traces" / f"P{PERSON}_S{series:02d}_events.csv")
    now = int(round((ev[(ev.event == "lift_off") & (ev.t >= start)].t.min() - start) * FT))
    match = q[now] @ k[now].transpose(0, 2, 1) / np.sqrt(q.shape[-1])
    prior, edge = (first.prior_scale * first.prior).detach().numpy(), first.edge.detach().numpy()
    logits = match + prior + edge
    weights = np.exp(logits - logits.max(-1, keepdims=True))
    weights /= weights.sum(-1, keepdims=True)
    same(weights, a[L["electrode"][0]][now], "attention of one moment", 1e-4)
    spread = [float(-(w * np.log(w + 1e-12)).sum(-1).mean()) for w in weights]
    h = int(np.argmax(spread))                                                                                 # the head that spreads its attention most: every term is visible
    print("mean entropy of the heads:", np.round(spread, 2), "shown: head", h + 1)
    before = seen["embed"][now]
    inside = {"input": before, "query": q[now, h], "key": k[now, h], "value": v[now, h], "match": match[h], "distance": prior, "learned": edge[h], "attention": weights[h],
              "sum": weights[h] @ v[now, h], "output": seen["graph 1"][now]}
    tables["f1_inside"] = pd.concat([grid(x, k) for k, x in inside.items()]).assign(head=h + 1, moment=now / FT)
    return tables


def main() -> None:
    series, start, lift = pick_window()
    print(f"P{PERSON}, series {series}, lift {lift}, window {start:g} to {start + SPAN:g} s")
    tables = signals(series, start)
    for name, d in tables.items():
        d.to_csv(OUT / f"{name}.csv", index=False, float_format="%.5g")
    print(f"{len(tables)} tables")


if __name__ == "__main__":
    main()
