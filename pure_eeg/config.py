"""Configuration of the pure EEG model (spec docs/superpowers/specs/2026-11-25-pure-eeg-analysis-design.md, 5.1).

The EEG-only network of v3 with nothing from kinematics: the per-hold loss term has weight 0 (its holds come from the
force sensors) and the guide (the kinematic teacher) is off. Everything else is as in the existing EEG-only runs.
"""
import copy
from pathlib import Path

from v3.config import CONFIG_V3

CONFIG_PURE = copy.deepcopy(CONFIG_V3)
CONFIG_PURE["loss"]["w_lift"] = 0.0
CONFIG_PURE["guide"].update({"scale": 0.0, "schedule": "off"})
CONFIG_PURE["outputs"] = {"checkpoint_dir": "outputs/checkpoints_pure_eeg/strict", "results_dir": "pure_eeg/results"}

# Protocol B (spec 5.3): the same pure model at their 10 Hz rate; window 80 tokens (8 s), stride 20, inference hop 40.
# One run per participant and repeat, seed = repeat. CONFIG_PURE and v2/v3 keep their 50 Hz tokens.
CONFIG_B = copy.deepcopy(CONFIG_PURE)
CONFIG_B["tokens"] = {"window": 80, "stride": 20, "hop": 40}
CONFIG_B["data"]["token_rate"] = 10
CONFIG_B["outputs"] = {"checkpoint_dir": "outputs/checkpoints_pure_eeg/B", "results_dir": "pure_eeg/results"}

# Protocol A (spec 5.4): CONFIG_B on their EEG features, 5 bands per electrode (delta, theta, alpha, beta, gamma; the
# model takes its number of bands from this list). Checkpoints in A/r{repeat}/P{p} (b_run_dir with this root).
CONFIG_A = copy.deepcopy(CONFIG_B)
CONFIG_A["eeg"]["bands"] = [[1, 4], [4, 8], [8, 12], [15, 30], [30, 50]]
CONFIG_A["outputs"] = {"checkpoint_dir": "outputs/checkpoints_pure_eeg/A", "results_dir": "pure_eeg/results"}

# seed -> participants. Seeds 1 and 2 only for the lowest, median and highest offline EEG-only r: P9, P6, P2.
SEED_PLAN = {0: list(range(1, 13)), 1: [2, 6, 9], 2: [2, 6, 9]}
# The paper stage (pure_eeg.paper): all three seeds for every participant, in the same checkpoint folders.
PAPER_SEED_PLAN = {seed: list(range(1, 13)) for seed in (0, 1, 2)}


def strict_run_dir(seed: int, p: int, root=CONFIG_PURE["outputs"]["checkpoint_dir"]) -> Path:
    """Checkpoint folder of one strict-protocol run: root/s{seed}/P{p}."""
    return Path(root) / f"s{int(seed)}" / f"P{int(p)}"


def b_run_dir(repeat: int, p: int, root=CONFIG_B["outputs"]["checkpoint_dir"]) -> Path:
    """Checkpoint folder of one protocol B run (protocol A: root = CONFIG_A's checkpoint dir): root/r{repeat}/P{p}."""
    return Path(root) / f"r{int(repeat)}" / f"P{int(p)}"


def check_kinematics_free(cfg) -> None:
    """Raise if the config would let kinematic data reach the training loss (per-hold term or the teacher's guide)."""
    problems = []
    if cfg["loss"]["w_lift"] != 0.0:
        problems.append(f"loss.w_lift is {cfg['loss']['w_lift']} (the per-hold term reads force-sensor holds)")
    if cfg["guide"]["scale"] != 0.0:
        problems.append(f"guide.scale is {cfg['guide']['scale']} (the guide reads the kinematic teacher)")
    if cfg["guide"]["schedule"] != "off":
        problems.append(f"guide.schedule is {cfg['guide']['schedule']!r}, not 'off'")
    if problems:
        raise ValueError("not a pure EEG config: " + "; ".join(problems))
