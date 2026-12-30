"""Raw WAY-EEG-GAL recordings -> the cleaned EEG and the EMG envelopes that every later step reads.

Writes data/cache_main_stride500_square_pose_force_sg51/P{p}_{split}_S{series}.npz (108 files, about 4 GB); files that exist are
kept. The settings are those of the first version of this step (a notebook that is no longer in the repository). The kinematic
columns are stored too, but the EEG decoder never reads them. The raw files go to data/way-eeg/raw/P{p}/.

    env/Scripts/python.exe -m tools.build_cache            all participants
    env/Scripts/python.exe -m tools.build_cache 1 4        only P1 and P4
"""
import sys
from pathlib import Path

from main import WAYEEGDataset, preprocess_eeg_from_config, preprocess_emg_from_config, preprocess_kinematics_from_config

ROOT = Path(__file__).resolve().parents[1]
RAW, CACHE = ROOT / "data/way-eeg/raw", ROOT / "data/cache_main_stride500_square_pose_force_sg51"
EEG = {"bp_low": 0.5, "bp_high": 40.0, "artifact_method": "ica_auto", "filter_order": 4, "notch_freq": 50.0, "asr_window_ms": 500,
       "asr_std_thresh": 5.0, "delta_low": 0.5, "delta_high": 40.0, "use_car": False, "use_tkeo": True}
EMG = {"bp_low": 30.0, "bp_high": 300.0, "filter_order": 4, "lp_cutoff": 8.0, "lp_order": 4, "downsample_factor": 8,
       "envelope_method": "tkeo", "causal": True}
KIN = {"include_velocity": True, "include_acceleration": False, "gated_force": {"near_cm": 12.0, "far_cm": 20.0, "smooth_s": 0.1},
       "drop_indices": [12, 25], "velocity_method": "sg", "sg_window": 51, "sg_poly": 3, "bw_cutoff": 20.0, "bw_order": 4, "normalize": True}


def prepare(series: dict) -> dict:
    return {**series,
            "eeg": preprocess_eeg_from_config(series["eeg"], float(series["fs_eeg"]), EEG, channel_names=series.get("eeg_names")),
            "emg": preprocess_emg_from_config(series["emg"], float(series["fs_emg"]), EMG),
            "kin": preprocess_kinematics_from_config(series["kin"], float(series["fs_kin"]), KIN)}


def build(participants, splits=("train", "val", "test"), cache=CACHE) -> None:
    for p in participants:
        for split in splits:
            WAYEEGDataset(data_dir=RAW, participants=[p], split=split, window_size=500, stride=500, latency_shift_ms=0.0,
                          preprocess_fn=prepare, cache_dir=cache)
        print(f"P{p}: done")


if __name__ == "__main__":
    build([int(a) for a in sys.argv[1:]] or range(1, 13))
