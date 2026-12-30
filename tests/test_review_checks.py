"""Controls for paper/eeg_decoder/scripts/review_checks.py on made-up signals with a known answer."""
import numpy as np
import pandas as pd
import pytest

from paper.eeg_decoder.scripts import review_checks as R

T, M = 6000, 5


@pytest.fixture
def rng():
    return np.random.default_rng(1)


def smooth(v, n=25):
    return np.stack([np.convolve(c, np.ones(n) / n, "same") for c in v.T], axis=1) * np.sqrt(n)


def test_specific_is_zero_for_interchangeable_outputs_and_positive_for_real_ones(rng):
    y = smooth(rng.normal(size=(T, 1))) + .7 * smooth(rng.normal(size=(T, M)))
    same = y[:, [0]] + .3 * smooth(rng.normal(size=(T, M)))                                   # five noisy copies of one output
    a, b = R.specific(y, np.repeat(y.mean(1, keepdims=True), M, 1) + .01 * rng.normal(size=(T, M))), R.specific(y, y + .5 * smooth(rng.normal(size=(T, M))))
    assert np.abs(a[:, 0] - a[:, 1]).max() < .03 and (b[:, 0] - b[:, 1]).min() > .4
    c = R.specific(y, same)
    assert abs((c[:, 0] - c[:, 1]).mean()) < .05                                              # one muscle leaking into all: no gain on average
    assert np.allclose(R.specific(y, y)[:, 0], 1)


def lifts_and_signal(rng, own=0., drift=0., n=30):
    """Lifts every 8 to 10 s; the envelope is an average lift, plus a level per lift (own) and a slow drift."""
    on = np.cumsum(rng.integers(400, 500, n)); off = on + rng.integers(150, 190, n)
    lifts = [dict(led_on=int(a * 10), led_off=int(b * 10)) for a, b in zip(on, off)]
    base, level = np.zeros((on[-1] + 450, M)), rng.normal(size=n) * own + np.sin(np.arange(n) / 5) * drift
    for a, b, k in zip(on, off, level):
        base[a + 20:b + 40] += 1 + k
    return lifts, base


def test_timing_finds_a_signal_of_the_lift_but_not_the_average_lift(rng):
    lifts, y = lifts_and_signal(rng, own=.3)
    noise = lambda: .15 * rng.normal(size=y.shape)            # level .3 in a quarter of the time: expected r about .02 / (.02 + .15 ** 2) = .5
    run = lambda x: {k: v.mean() for k, v in R.timing([R.remainder(y + noise(), lifts)], [R.remainder(x + noise(), lifts)], [lifts], rng).items()}
    follows = run(y)
    flat = run(average_lift(lifts, y))
    assert follows["same"] > .3 and abs(follows["random"]) < .08 and abs(flat["same"]) < .1


def average_lift(lifts, y):
    """The same course in every lift: what LED timing knows."""
    x = np.zeros_like(y)
    for l in lifts:
        x[l["led_on"] // 10 + 20:l["led_off"] // 10 + 40] = 1
    return x


def test_the_length_of_the_led_can_be_taken_out(rng):
    """An envelope whose level follows the time from LED-on to LED-off: nothing is left once this length is known."""
    lifts, y = lifts_and_signal(rng)
    for l in lifts:
        y[l["led_on"] // 10 + 20:l["led_off"] // 10 + 40] *= (l["led_off"] - l["led_on"]) / 1700
    r = lambda length: R.timing([R.remainder(y, lifts, length)], [R.remainder(y + 1e-3 * rng.normal(size=y.shape), lifts, length)], [lifts], rng)
    assert r(False)["same"].mean() > .9 and np.nanvar(R.remainder(y, lifts, True)[:, 30:140]) < 1e-3 * np.nanvar(R.remainder(y, lifts)[:, 30:140])


def test_a_slow_drift_shows_in_neighbouring_lifts(rng):
    lifts, y = lifts_and_signal(rng, drift=.4)
    t = R.timing([R.remainder(y, lifts)], [R.remainder(y + .1 * rng.normal(size=y.shape), lifts)], [lifts], rng)
    assert t["neighbour"].mean() > .5 * t["same"].mean() > 5 * abs(t["random"].mean())


def test_pairings_never_use_the_lift_itself(rng):
    for n in (9, 28, 34):
        assert all((R.neighbours(n, s) != np.arange(n)).all() and set(R.neighbours(n, s)) <= set(range(n)) for s in (-2, -1, 1, 2))
        assert (R._derangement(n, rng) != np.arange(n)).all()


@pytest.mark.parametrize("link, low, high", [(0., .01, 1.), (.5, 0., .01)])
def test_permutation_gives_a_small_p_only_for_a_real_link(rng, link, low, high):
    rows = []
    for p in range(12):
        for s in (1, 2):
            lift = rng.normal(size=(30, 2)); lift[:, 1] += link * lift[:, 0]
            for m in range(3):
                v = lift + .3 * rng.normal(size=lift.shape); v -= v.mean(0)
                rows.append(pd.DataFrame(dict(subject=f"P{p}", seed=0, muscle=m, series=s, lift=range(30), x=v[:, 0], y=v[:, 1])))
    seen, null = R.permuted(pd.concat(rows, ignore_index=True), 400, rng)
    p = (1 + (null.mean(axis=1) >= seen.mean()).sum()) / 401
    assert low <= p <= high and abs(null.to_numpy().mean()) < .02
