"""The pure EEG notebook (tools/build_pure_eeg_notebook.py -> pure_eeg.ipynb), its figures (pure_eeg.plots) and the
results README."""
import importlib.util
import json
import re
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import pytest

matplotlib.use("Agg")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pure_eeg.run import STEP_NAMES, STEPS  # noqa: E402

STAGES = ["SETUP", "G0", "G1", "B", "A"]
MARKER = re.compile(r"^# PURE-(SETUP|G0|G1|B|A)(-TRAIN)? (\w+)$")
TRAINING_STEPS = [name for name, _, trains in STEPS if trains]


def _builder():
    spec = importlib.util.spec_from_file_location("build_pure_eeg", ROOT / "tools" / "build_pure_eeg_notebook.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _code(nb):
    return ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]


def _markers(nb):
    return [MARKER.match(c.split("\n")[0]) for c in _code(nb)]


def test_notebook_on_disk_equals_the_generators_output():
    """Ruling R10: the notebook on disk is the generator's output. Once run and saved it holds outputs, so only the
    cells' kind and text are compared; the generator itself writes no outputs."""
    nb = json.loads((ROOT / "pure_eeg.ipynb").read_text(encoding="utf-8"))
    built = _builder().build()
    cells = lambda book: [(c["cell_type"], "".join(c["source"])) for c in book["cells"]]
    assert cells(nb) == cells(built)
    for c in built["cells"]:
        if c["cell_type"] == "code":
            assert c["outputs"] == [] and c["execution_count"] is None


def test_every_code_cell_has_a_marker_in_stage_order():
    found = _markers(_builder().build())
    assert all(found), [m for m in found]
    order = [STAGES.index(m.group(1)) for m in found]
    assert order == sorted(order)
    assert sorted(set(order)) == list(range(len(STAGES)))       # setup, then G0, G1, B and A each have cells


def test_every_code_cell_parses():
    for i, c in enumerate(_code(_builder().build())):
        compile("\n".join(l for l in c.split("\n") if not l.startswith("%")), f"cell{i}", "exec")


def test_no_cell_calls_a_training_step_unless_its_marker_says_train():
    nb = _builder().build()
    for cell, m in zip(_code(nb), _markers(nb)):
        calls = [n for n in TRAINING_STEPS if f"step_{n}(" in cell]
        if m.group(2):
            assert calls == [m.group(3)], cell.split("\n")[0]       # a TRAIN cell trains exactly its own step
        else:
            assert calls == [], cell.split("\n")[0]
        assert "run_steps(" not in cell and "run.main(" not in cell


def test_training_cells_train_only_when_run_training_is_set():
    """M7: "Run All" starts no training. RUN_TRAINING is False in the setup cell; each TRAIN cell calls its step only
    under `if RUN_TRAINING:` and otherwise prints the command that runs it."""
    nb = _builder().build()
    code, markers = _code(nb), _markers(nb)
    assert "\nRUN_TRAINING = False" in code[0]
    indent = lambda line: len(line) - len(line.lstrip())
    for cell, m in zip(code, markers):
        if not m.group(2):
            continue
        name, lines = m.group(3), cell.split("\n")
        step = next(i for i, l in enumerate(lines) if f"run.step_{name}(ctx)" in l)
        guard = next(i for i, l in enumerate(lines) if l.strip() == "if RUN_TRAINING:")
        assert guard < step and indent(lines[step]) > indent(lines[guard]), name
        assert f'print(train_command("{name}"))' in cell, name
    src = code[0][code[0].index("def train_command"):]
    ns = {"PARTICIPANTS": "1-4", "DEVICE": None}
    exec(src[:src.index("\n\n")], ns)
    assert ns["train_command"]("train_b") == "env/Scripts/python.exe -m pure_eeg.run --step train_b --participants 1-4"
    ns["DEVICE"] = "cuda"
    assert ns["train_command"]("train_a").endswith("--step train_a --participants 1-4 --device cuda")


def test_every_step_runs_in_exactly_one_cell_named_after_it():
    nb = _builder().build()
    code, markers = _code(nb), _markers(nb)
    for name in STEP_NAMES:
        cells = [i for i, c in enumerate(code) if f"run.step_{name}(ctx)" in c]
        assert len(cells) == 1, name
        assert markers[cells[0]].group(3) == name
    assert sorted(m.group(3) for m in markers) == sorted(STEP_NAMES)   # one cell per step, nothing else
    assert not re.search(r"to_csv|savefig", "\n".join(code))       # the runner writes; the cells only call it


def test_protocol_a_cells_are_gated_on_the_b_verdict():
    nb = _builder().build()
    for cell, m in zip(_code(nb), _markers(nb)):
        if m.group(1) == "A":
            lines = cell.split("\n")
            gate = next(i for i, l in enumerate(lines) if "protocol_a_allowed(" in l)
            step = next(i for i, l in enumerate(lines) if "run.step_" in l)
            assert gate < step, lines[0]


def test_every_step_shows_its_results():
    code = {m.group(3): c for c, m in zip(_code(_builder().build()), _markers(_builder().build()))}
    for step, needles in {
        "g0_maps": ("scalp_figure", "time_figure", "G0_SEEDS"),
        "g0_criteria": ("criteria.csv", "exploratory"),
        "train_strict": ("history_table", "training_figure"),
        "strict_eval": ("standard.csv", "nulls.csv", "phase_swap.csv", "comparison.csv", "swap_figure"),
        "strict_maps": ("scalp_figure", "time_figure", "graph_figure", "deletion_figure", "shuffle_table",
                        "rest_table", "rest_figure"),
        "strict_criteria": ("criteria.csv", "meaningful"),
        "b_timing": ("timing.csv", "gap_s"),
        "train_b": ("history_table", "training_figure"),
        "setup": ("model.csv", "summary.csv", "table2_participants", "table2_figure", "run.b_positive("),
        "b_eval": ('protocol_tables("B")', "b_verdict()", "b_positive"),
        "a_mlr": ("mlr.csv", "reproduction_gate"),
        "a_eval": ('protocol_tables("A")',),
        "a_strict_linear": ("strict_linear.csv",),
    }.items():
        for n in needles:
            assert n in code[step], (step, n)


def test_title_states_the_question_the_rules_and_the_run_order():
    nb = _builder().build()
    md = "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "markdown")
    for needle in ("kinematic", "C1", "C5", "gradient-weighted rollout", "0.58", "0.56", "train_strict", "train_b",
                   "train_a", "b_positive", "pure_eeg/README.md", "pure_eeg.run --step"):
        assert needle in md, needle
    order = ["g0_maps", "train_strict", "strict_maps", "strict_criteria", "b_data", "b_timing", "train_b", "b_eval"]
    run_order = md[md.index("## Run order"):]
    assert [run_order.index(f"`{s}`") for s in order] == sorted(run_order.index(f"`{s}`") for s in order)


def test_readme_states_how_to_run_the_outputs_and_the_deviations():
    text = (ROOT / "pure_eeg" / "README.md").read_text(encoding="utf-8")
    for needle in ("--step train_strict", "--step train_b", "--step train_a", "pure_eeg/results/g0_first_look",
                   "g1_strict", "protocol_B", "protocol_A", "outputs/checkpoints_pure_eeg", "ICA", "z-score",
                   "zero-phase", "R7", "R9", "high-pass at 30 Hz", "stratified", "guard gap", "reproduction gate"):
        assert needle in text, needle


def test_files_are_plain_ascii():
    """No emojis in any file: the notebook, its generator and the README are kept to ASCII."""
    for path in ("pure_eeg.ipynb", "tools/build_pure_eeg_notebook.py", "pure_eeg/README.md", "pure_eeg/plots.py"):
        assert (ROOT / path).read_text(encoding="utf-8").isascii(), path


# ---- pure_eeg.plots on synthetic map files ------------------------------------------------------------------------

def _fake_maps(p, rng, n_t=40, n_e=32, n_m=5, n_l=2):
    from v2.electrodes import EEG_NAMES
    return {"event": "lift_off", "participant": p, "n_events": 7, "n_rest_pairs": 5, "electrodes": list(EEG_NAMES),
            "muscles": ["AD", "BR", "FD", "ED", "FDI"][::-1] if p == 2 else ["AD", "BR", "FD", "ED", "FDI"],
            "methods": ["rollout", "grad"], "fractions": np.array([0.05, 0.1, 0.2, 0.4]),
            "rollout_elec": rng.random(n_e), "rollout_time": rng.random(n_t), "rollout_time_elec": rng.random((n_t, n_e)),
            "electrode_layers": rng.random((n_l, n_e, n_e)), "muscle_graph": rng.random((n_m, n_m)),
            "grad_elec": rng.random((n_m, n_e)), "grad_time": rng.random((n_m, n_t)),
            "grad_time_elec": rng.random((n_t, n_e)), "grad_electrode_layers": rng.random((n_m, n_l, n_e, n_e)),
            "grad_muscle_graph": rng.random((n_m, n_m)), "deletion": rng.random((2, 4)),
            "random_deletion": rng.random(4), "random_deletion_draws": rng.random((10, 4)),
            "shuffle_rho": {"rollout": 0.1, "grad": -0.05}, "rest_t": rng.standard_normal(n_e),
            "rest_p": rng.random(n_e)}


@pytest.fixture
def maps_on_disk(tmp_path):
    from pure_eeg.maps import maps_path, save_maps
    rng = np.random.default_rng(0)
    for seed, p in [(0, 1), (0, 2), (1, 2)]:
        save_maps(_fake_maps(p, rng), maps_path(tmp_path, "g1_strict", seed, p, "lift_off"))
    return tmp_path


def test_stage_maps_reads_what_exists_and_filters_seeds(maps_on_disk):
    from pure_eeg import plots
    assert sorted(plots.stage_maps(maps_on_disk, "g1_strict", "lift_off")) == [(0, 1), (0, 2), (1, 2)]
    assert sorted(plots.stage_maps(maps_on_disk, "g1_strict", "lift_off", seeds=[0])) == [(0, 1), (0, 2)]
    assert plots.stage_maps(maps_on_disk, "g1_strict", "first_touch") == {}


def test_group_electrodes_averages_seeds_first_and_aligns_muscles(maps_on_disk):
    from pure_eeg import plots
    maps = plots.stage_maps(maps_on_disk, "g1_strict", "lift_off")
    group, names, muscles = plots.group_electrodes(maps)
    share = lambda x: np.asarray(x, float) / np.sum(x)
    p2 = np.mean([share(maps[s, 2]["rollout_elec"]) for s in (0, 1)], axis=0)
    assert np.allclose(group["rollout"], (share(maps[0, 1]["rollout_elec"]) + p2) / 2)
    assert muscles == ["AD", "BR", "FD", "ED", "FDI"]
    # P2 stores its muscles in reverse order: its AD row is its last row
    ad = lambda m, k: share(np.asarray(m["grad_elec"])[k])
    want = (ad(maps[0, 1], 0) + np.mean([ad(maps[s, 2], 4) for s in (0, 1)], axis=0)) / 2
    assert np.allclose(group["AD"], want)
    assert len(names) == 32 and np.isclose(group["gradient-weighted"].sum(), 1.0)


def test_figures_and_tables_render_from_map_files(maps_on_disk):
    import matplotlib.pyplot as plt
    from pure_eeg import plots
    maps = plots.stage_maps(maps_on_disk, "g1_strict", "lift_off")
    for fig in (plots.scalp_figure(maps, "t"), plots.time_figure(maps, "t", rate=10.0), plots.graph_figure(maps, "t"),
                plots.graph_figure(maps, "t", kind="electrode"), plots.deletion_figure(maps, "t"),
                plots.rest_figure(maps, "t")):
        assert isinstance(fig, plt.Figure)
        plt.close(fig)
    shuffle = plots.shuffle_table(maps)
    assert list(shuffle.columns) == ["seed", "subject", "rollout", "grad"] and len(shuffle) == 3
    rest = plots.rest_table(maps)
    assert {"seed", "subject", "n_rest_pairs", "n_significant", "top_electrode"} <= set(rest.columns)


def test_history_and_table2_helpers(tmp_path):
    import matplotlib.pyplot as plt
    from pure_eeg import plots
    run = tmp_path / "s0" / "P1"
    run.mkdir(parents=True)
    (run / "history.json").write_text(json.dumps({"val_e": [0.5, 0.4, 0.45], "best_epoch": 2, "epochs_run": 3}))
    hist = plots.history_table({("seed 0", "P1"): run, ("seed 0", "P2"): tmp_path / "missing"})
    assert len(hist) == 3 and set(hist.run) == {"seed 0"} and hist.best_epoch.iloc[0] == 2
    plt.close(plots.training_figure(hist))
    plt.close(plots.training_figure(hist.iloc[:0]))
    model = pd.DataFrame({"subject": ["P1"] * 5, "repeat": 0, "muscle": ["AD", "BR", "FD", "ED", "FDI"],
                          "cc": 0.6, "r2": 0.3, "nrmse": 0.2})
    per = plots.table2_participants(model)
    assert per.loc["P1", "pure model"] == pytest.approx(0.6)
    assert {"CNN-LSTM", "mLR", "MLP"} <= set(per.columns)
    plt.close(plots.table2_figure(model))
    comparison = pd.DataFrame({"subject": ["P1", "P2"], "seed": 0, "pure_r": [0.5, 0.6], "e0_r": [0.55, 0.62],
                               "phase_r": [0.8, 0.81], "cue_r": [0.5, 0.6]})
    swap = pd.DataFrame({"subject": ["P1", "P2"], "seed": 0, "muscle": "AD", "r_true": [0.5, 0.6], "r_swap": [0.45, 0.6]})
    for fig in (plots.accuracy_figure(comparison), plots.accuracy_figure(None), plots.swap_figure(swap),
                plots.swap_figure(None)):
        assert isinstance(fig, plt.Figure)
        plt.close(fig)
