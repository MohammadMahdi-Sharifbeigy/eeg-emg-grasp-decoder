"""Retraining without a band or region: the removed input can never reach the decoder, and the rules follow the design."""
import copy

import numpy as np
import pandas as pd
import pytest
import torch

from pure_eeg import retrain as R
from pure_eeg.config import CONFIG_PURE
from v3.model import build_student

SIZE = {"beta": 32, "alpha": 32, "low gamma": 32, "sensorimotor": 11 * 4, "edge": 13 * 4}


def models(condition):
    out = []
    for make in (lambda: build_student(CONFIG_PURE, np.eye(5)), lambda: R.build(CONFIG_PURE, np.eye(5), condition)):
        torch.manual_seed(0)
        out.append(make())
    return out


@pytest.mark.parametrize("condition", list(R.CONDITIONS))
def test_the_removed_input_is_unseen_and_nothing_else_changes(condition):
    full, less = models(condition)
    assert all(torch.equal(a, b) for a, b in zip(full.state_dict().values(), less.state_dict().values())) and list(full.state_dict()) == list(less.state_dict())
    mask = torch.from_numpy(R.removed(condition, CONFIG_PURE))
    assert int(mask.sum()) == SIZE[condition]
    x = torch.randn(1, 400, 32, 4)
    other, zero = x.clone(), x.clone()
    other[..., mask], zero[..., mask] = 5., 0.
    for train in (False, True):                                  # the block also works while training
        full.train(train), less.train(train)
        y = []
        for model, v in ((less, x), (less, other), (full, zero)):
            torch.manual_seed(1)
            y.append(model(v)["E"])
        assert torch.equal(y[0], y[1]) and torch.equal(y[0], y[2])
    seen = x.clone(); seen[..., ~mask] += 1
    less.eval()
    assert not torch.equal(less(seen)["E"], less(x)["E"])


def test_the_stored_configuration_names_the_condition():
    class Ctx: cfg = copy.deepcopy(CONFIG_PURE)
    cfg = R.config(Ctx, "beta")
    assert cfg["eeg"]["removed"] == "beta" and cfg["training"]["seed"] == 0 and "removed" not in Ctx.cfg["eeg"]
    from v3.train import IDENTITY_BLOCKS
    assert "eeg" in IDENTITY_BLOCKS                              # a run of another condition is never continued


def table(**loss):
    rng = np.random.default_rng(0)
    return pd.concat([pd.DataFrame({"condition": c.replace("_", " "), "subject": [f"P{i}" for i in range(1, 13)], "loss": v + .01 * rng.normal(size=12)}) for c, v in loss.items()])


def test_rules_hold_only_for_a_real_difference_and_wait_for_all_runs():
    t = R.rules(table(beta=.2, alpha=.05, low_gamma=.02, sensorimotor=.05, edge=.1)).set_index("comparison")
    r1, r2 = t[t.rule == "R1"], t[t.rule == "R2"]
    assert (r1.outcome == "holds").all() and (r1.p_rule >= r1.p).all() and (r2.outcome == "does not hold").all()
    half = R.rules(table(beta=.2, alpha=.05))
    assert (half.outcome == "").all() and len(half) == 3                          # R1 waits for low gamma
    few = table(sensorimotor=.2, edge=.1); few = few[few.subject != "P3"]
    assert (R.rules(few).outcome == "").all()


def test_losses_use_seed_0_of_the_finished_decoders():
    people, rows = [f"P{i}" for i in range(1, 13)], []
    for seed, full in ((0, .7), (1, .9)):
        for s in people:
            rows += [dict(subject=s, seed=seed, kind="none", name="nothing removed", fill="mean", muscle="AD", r=full, drop=0.), dict(subject=s, seed=seed, kind="band", name="beta", fill="mean", muscle="AD", r=.5, drop=full - .5)]
    t = R.losses(pd.DataFrame([dict(condition="beta", subject=s, seed=0, muscle="AD", r=.6) for s in people]), pd.DataFrame(rows))
    assert np.allclose(t.loss, .1) and np.allclose(t.loss_not_retrained, .2)
