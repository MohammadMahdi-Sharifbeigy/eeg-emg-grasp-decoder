"""How many ICA components were removed from each recording series, and does the described route give the stored EEG?

The number was never saved when the EEG cache was built, so the cleaning is repeated for all 108 series (12 participants,
9 series) with the settings of main.ipynb and compared with the cache. Nothing is trained and the cache is only read.
In four series the FastICA result depends on the number of threads (three of them do not converge, one does). A series that
differs from the cache is therefore repeated alone with all threads of the machine, the default when the cache was made.

Writes paper/eeg_decoder/results/checks/ica_components.csv: participant, series, split, components, removed, eye_channel,
converged, min_r (lowest correlation with the cache over the 32 channels), max_diff (largest absolute difference, uV), threads.

    env/Scripts/python.exe -m paper.eeg_decoder.scripts.ica_components
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "2")                       # before numpy: three processes share the machine
import re
import subprocess
import sys
import warnings
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
CACHE = ROOT / "data" / "cache_main_stride500_square_pose_force_sg51"
OUT = ROOT / "paper" / "eeg_decoder" / "results" / "checks" / "ica_components.csv"
SAME = 0.999999                                                     # lowest channel correlation that counts as the same EEG
SETTINGS = dict(bp_low=0.5, bp_high=40.0, notch_freq=50.0, artifact_method="ica_auto", delta_low=0.5, delta_high=40.0, use_car=False)   # main.ipynb


def one(path: Path) -> dict:
    import mne
    from mne.preprocessing import ICA
    from main.dataloader import DEFAULT_RAW_DIR, load_hs
    from main.preprocessing_eeg import preprocess_eeg_from_config
    mne.set_log_level("ERROR")
    p, split, s = re.fullmatch(r"P(\d+)_(\w+)_S(\d+)", path.stem).groups()
    seen, find, apply = {}, ICA.find_bads_eog, ICA.apply

    def find_and_note(self, inst, ch_name=None, **kw):
        found = find(self, inst, ch_name=ch_name, **kw)
        seen["eye_channel"] = ch_name
        return found

    def apply_and_note(self, inst, **kw):
        seen.update(components=int(self.n_components_), removed=len(self.exclude))
        return apply(self, inst, **kw)

    ICA.find_bads_eog, ICA.apply = find_and_note, apply_and_note
    try:
        raw = load_hs(DEFAULT_RAW_DIR / f"P{p}" / f"HS_P{p}_S{s}.mat")
        with warnings.catch_warnings(record=True) as notes:
            warnings.simplefilter("always")
            eeg = preprocess_eeg_from_config(raw["eeg"], float(raw["fs_eeg"]), SETTINGS, channel_names=raw.get("eeg_names"))
    finally:
        ICA.find_bads_eog, ICA.apply = find, apply
    with np.load(path) as z:
        stored = z["eeg"]
    n = min(len(eeg), len(stored))
    r = [np.corrcoef(eeg[:n, c], stored[:n, c])[0, 1] for c in range(stored.shape[1])]
    return dict(participant=int(p), series=int(s), split=split, components=seen["components"], removed=seen["removed"], eye_channel=seen.get("eye_channel"),
                converged=not any("did not converge" in str(w.message) for w in notes), min_r=float(np.min(r)), max_diff=float(np.abs(eeg[:n] - stored[:n]).max()), threads=int(os.environ["OMP_NUM_THREADS"]))


def again(name: str) -> None:
    d = pd.read_csv(OUT)
    if "threads" not in d:
        d["threads"] = 2
    row = one(CACHE / f"{name}.npz")
    keep = (d.participant != row["participant"]) | (d.series != row["series"])
    pd.concat([d[keep], pd.DataFrame([row])]).sort_values(["participant", "series"]).to_csv(OUT, index=False)
    print(f"{name} with {row['threads']} threads: {row['removed']} removed, lowest r with the cache {row['min_r']:.6f}", flush=True)


def main() -> None:
    files = sorted(CACHE.glob("P*_S*.npz"))
    done = pd.read_csv(OUT).to_dict("records") if OUT.exists() else []
    have = {(d["participant"], d["series"]) for d in done}
    todo = [f for f in files if tuple(int(x) for x in re.findall(r"\d+", f.stem)) not in have]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with Pool(3) as pool:
        for row in pool.imap_unordered(one, todo):
            done.append(row)
            pd.DataFrame(done).sort_values(["participant", "series"]).to_csv(OUT, index=False)
            print(f"P{row['participant']} series {row['series']}: {row['removed']} of {row['components']} removed, lowest r with the cache {row['min_r']:.6f}", flush=True)
    for row in [r for r in done if r["min_r"] < SAME]:
        if row.get("threads", 2) == os.cpu_count():
            continue
        name = f"P{row['participant']}_{row['split']}_S{row['series']}"
        subprocess.run([sys.executable, "-m", "paper.eeg_decoder.scripts.ica_components", "--again", name], cwd=ROOT, check=True,
                       env={**os.environ, "OMP_NUM_THREADS": str(os.cpu_count())})
    d = pd.read_csv(OUT)
    print(f"{(d.min_r >= SAME).sum()} of {len(d)} series equal the cache")
    print(f"{len(d)} series: removed median {d.removed.median():g}, range {d.removed.min()} to {d.removed.max()}; lowest r with the cache {d.min_r.min():.6f}, "
          f"largest difference {d.max_diff.max():.3g} uV; not converged in {(~d.converged.astype(bool)).sum()}")


if __name__ == "__main__":
    again(sys.argv[2]) if sys.argv[1:2] == ["--again"] else main()
