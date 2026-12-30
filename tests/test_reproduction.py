"""Two inputs of the paper's pipeline that used to depend on code that has been removed."""
import numpy as np
import pandas as pd

from eeg_controls import reference_maps as RM
from paper.eeg_decoder.scripts import figure_data as F
from v2.electrodes import EEG_NAMES


def test_electrode_positions_need_no_stored_file(tmp_path, monkeypatch):
    monkeypatch.setattr(F, "HERE", tmp_path)
    xy = F.positions()
    assert list(xy.columns) == ["name", "x", "y"] and list(xy.name) == list(EEG_NAMES)
    r = np.hypot(xy.x, xy.y)
    assert r.max() < 1.0 and xy.set_index("name").loc["Cz"].pipe(lambda c: np.hypot(c.x, c.y)) < 0.05


def test_reference_maps_are_written_without_any_older_model(tmp_path, monkeypatch):
    one = pd.DataFrame({"kind": ["erd", "cmc"], "band": "beta", "window": ["lift_off", "hold"], "electrode": "C3",
                        "value": [-20.0, 0.1], "n": 3, "muscle": ["", "AD"], "subject": "P1", "cmc_sig_level": 0.5})
    monkeypatch.setattr(RM, "run_participant", lambda p, splits: one)
    RM.main(["--participants", "1", "--out", str(tmp_path)])
    pd.testing.assert_frame_equal(pd.read_csv(tmp_path / "reference_maps.csv").fillna({"muscle": ""}), one)
