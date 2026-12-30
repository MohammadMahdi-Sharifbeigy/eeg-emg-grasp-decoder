"""The numbers, tables and captions of the manuscript: every number has a source, and the fixed rules follow from the numbers."""
import re
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "paper" / "eeg_decoder"
TEX, CHECKS = PAPER / "manuscript", PAPER / "results" / "checks"
pytestmark = pytest.mark.skipif(not (CHECKS / "numbers.csv").exists(), reason="run paper.eeg_decoder.scripts.numbers first")


@pytest.fixture(scope="module")
def fresh():
    from paper.eeg_decoder.scripts import numbers
    return numbers.build()


@pytest.fixture(scope="module")
def value(fresh):
    return fresh.set_index("key").value


def written(name):
    return (TEX / name).read_text(encoding="utf-8")


def used():
    text = "".join(written(f) for f in ("captions.tex", "methods.tex", "results.tex", "discussion.tex", "introduction.tex", "abstract.tex", "supplement.tex", "statements.tex")) + "".join(f.read_text(encoding="utf-8") for f in sorted((TEX / "tables").glob("*.tex")))
    return set(re.findall(r"\\val\{([^}]+)\}", re.sub(r"^%(?!%).*$", "", text, flags=re.M)))


def test_the_saved_numbers_and_macros_are_up_to_date(fresh):
    from paper.eeg_decoder.scripts import numbers
    saved = pd.read_csv(CHECKS / "numbers.csv", dtype={"text": str})
    assert list(saved.key) == list(fresh.key) and list(saved.text) == list(fresh.text)
    assert written("numbers.tex") == numbers.macros(fresh)
    assert (PAPER / "figures" / "captions.md").read_text(encoding="utf-8") == numbers.readable(written("captions.tex"), fresh)


def test_every_number_used_exists_and_none_is_typed():
    defined = set(re.findall(r"\\@namedef\{val@([^}]+)\}", written("numbers.tex")))
    assert used() and used() <= defined
    captions = re.sub(r"\\val\{[^}]+\}", "", written("captions.tex").split("%% begin")[1])
    assert not re.search(r"(?<![\d.])[01]?\.\d+(?!\d| s\b)", captions)           # no r, p or share by hand; bin widths in seconds may stay


def test_no_result_is_typed_into_the_sections():
    """Methods may hold filter settings and the gap of the baseline check, Results one bin width; every other decimal must be a macro."""
    for name, allowed in (("methods.tex", {"0.5", "0.7", "0.25", "1.5", "1.96", "2.5", "97.5"}), ("results.tex", {"0.5", "1.5"}), ("discussion.tex", set()), ("introduction.tex", set()), ("abstract.tex", set())):
        text = re.sub(r"\\val\{[^}]+\}", "", written(name))
        assert set(re.findall(r"\d+\.\d+", text)) <= allowed, name


def test_every_citation_is_in_the_bibliography_and_no_internal_name_is_used():
    keys = set(re.findall(r"@\w+\{(\w+),", (ROOT / "paper/literature/references.bib").read_text(encoding="utf-8")))
    text = written("methods.tex") + written("results.tex") + written("discussion.tex") + written("introduction.tex") + written("abstract.tex") + written("statements.tex")
    cited = {k.strip() for group in re.findall(r"\\cite[pt]?\{([^}]+)\}", text) for k in group.split(",")}
    assert cited and cited <= keys
    assert not re.search(r"\bv[23]\b|\bE0\b|\bG[01]\b|pure[_ ]eeg|protocol [AB]\b|phase_swap|KG-GT", text, re.I)
    assert not re.search(r"better than (the )?(LED|timing)|outperform|state of the art|preregister|for the first time", text, re.I)


def test_the_baseline_check_is_complete():
    m = pd.read_csv(CHECKS / "beta_baseline_match.csv")
    assert (m.groupby("map").subject.nunique() == 12).all() and set(m["map"]) == {"test", "clean", "test_odd", "test_even"}
    assert len(pd.read_csv(CHECKS / "lift_gaps.csv")) == 12 * 62 and len(pd.read_csv(CHECKS / "beta_baseline.csv")) == 384


def test_every_number_names_a_source_that_exists(fresh):
    for source in fresh.source.unique():
        for part in re.split(r", (?=\S+\.csv)", source):
            if part.endswith((".csv", ".py")):
                places = [ROOT / part, ROOT / "pure_eeg/results/paper" / part, PAPER / "results" / part]
                assert any(p.exists() for p in places), part


def test_the_whole_lift_reference_is_reported_wherever_the_decoder_is_judged(value, fresh):
    """The LED reference that covers the whole lift beats the decoder; the reader must see it, and the hold level stays out."""
    assert value["r.led_whole"] > value["r.decoder"] and value["ba.led_whole"] > value["ba.decoder"] and value["cc.led_whole"] > value["cc.decoder"]
    for name in ("abstract.tex", "results.tex", "discussion.tex"):
        assert r"\val{r.led_whole}" in written(name), name
    assert "ba.led_whole" in written("tables/table2.tex") and "cc.led_whole" in written("supplement.tex")
    assert not fresh.key.str.contains("hold_level").any()


def test_figure_7_shows_the_published_table_and_our_runs(value):
    """Published models: every participant and muscle as printed in their Table 2. Ours: held-out series and their protocol."""
    shown = pd.read_csv(PAPER / "results/figures/f7_muscles.csv").query("view == 'all seeds'").set_index(["model", "subject", "muscle"]).value
    table = pd.read_csv(ROOT / "pure_eeg/amiri2025_table2.csv").query("participant != 'overall'")
    for t in table.itertuples():
        assert shown[f"{t.method} (published)", f"P{t.participant}", t.muscle] == pytest.approx(t.cc_mean)
    mean = shown.groupby("model").mean()
    assert len(mean) == 9 and mean["cue timing, whole lift"] == pytest.approx(value["cc.led_whole"]) and mean["decoder"] == pytest.approx(value["cc.decoder"]) and mean["decoder, their split"] == pytest.approx(value["theirs.their_features"])


def test_the_review_checks_support_their_sentences(value):
    """Results and Discussion: no muscle-specific signal beyond LED timing, a very small signal of the single lift, onsets followed very weakly."""
    assert value["rv.own.gain"] > 0 and value["rv.own_led.gain"] > value["rv.own.gain"] and value["rv.own_both.p"] < .05
    assert 0 < value["rv.length.decoder.random.low"] and value["rv.length.decoder.random.value"] < .05 and abs(value["rv.length.timing.random.value"]) < .005
    assert abs(value["rv.led.timing.random.value"]) > .05                                        # why the second version exists
    assert value["rv.onset.value"] == pytest.approx(value["onset.r"]) and value["rv.offset.value"] == pytest.approx(value["offset.r"]) and value["rv.offset_led.value"] == pytest.approx(value["offset.r.given_led_off"])
    assert max(value[f"rv.{k}.p"] for k in ("onset", "offset", "offset_led")) < .001 and value["rv.onset.value"] < .1
    assert all(value[f"rv.sign.{k}.beta.below"] >= 11 for k in ("sensorimotor", "frontal", "temporal", "occipital")) and value["rv.sign.P1"] > .1
    for name in ("abstract.tex", "introduction.tex", "results.tex"):
        assert "not track single onsets" not in written(name) and "only very weakly" in written(name), name


def test_the_retrained_decoders_support_their_sentences(value):
    """60 runs; both rules fail; beta has the largest mean loss but no significant lead, and more than half of its old loss is gone."""
    d = pd.read_csv(ROOT / "pure_eeg/results/paper/retrain.csv")
    assert len(d) == 5 * 12 * 5 and (d.groupby("condition").subject.nunique() == 12).all() and set(d.seed) == {0}
    assert all(value[f"rt.{k}.outcome"] == "does not hold" and value[f"rt.{k}.p"] >= .05 for k in ("beta_alpha", "beta_low_gamma", "sensorimotor_edge"))
    names = ("beta", "alpha", "low_gamma", "sensorimotor", "edge")
    assert value["rt.beta"] == max(value[f"rt.{k}"] for k in names) and value["rt.beta"] < .5 * value["rt.beta.old"]
    assert max(value[f"rt.{k}.p"] for k in names) == value["rt.low_gamma.p"] < .05 and all(value[f"rt.{k}"] < value[f"rt.{k}.old"] for k in names)
    assert all("trained without beta" in written(f).lower() or "never received beta" in written(f) for f in ("abstract.tex", "introduction.tex", "discussion.tex"))


def test_the_outcome_of_every_rule_follows_from_the_numbers(value):
    says = lambda r: value[f"rule.{r}"] == "passed"
    assert says("C1") == (value["rule.C1.value"] >= 10)
    assert says("C2") == (value["rule.C2.value"] >= .6 and value["rule.C2.n"] >= 9)
    assert says("C3") == (value["rule.C3.value"] < .05 and value["rule.C3.rho"] > 0)
    assert says("C4") == (value["rule.C4.value"] <= .406 + 1e-9)
    assert says("C5") == (value["rule.C5.value"] < .05 and value["rule.C5.difference"] > 0)
    assert says("O1") == all(value[f"beta_above.{b}.p"] < .05 for b in ("alpha", "low_gamma", "theta"))
    assert says("O2") == (value["drop.sensorimotor.n"] >= 10 and value["drop.sensorimotor.p"] < .05)
    assert says("O3") == (value["drop.edge"] < value["drop.edge.random"] and value["drop.edge.p"] < .05)
    assert says("T1") == (value["ba.decoder"] > value["ba.led"] and value["ba.led.p"] < .05)
    assert says("T2") == (value["offset.r"] > value["offset.r.null"] and value["offset.r.p"] < .05 and value["offset.r.given_led_off"] > 0 and value["offset.r.given_led_off.p0"] < .05)
    assert {r for r in ("C1", "C2", "C3", "C4", "C5", "O1", "O2", "O3", "T1", "T2") if not says(r)} == {"C5", "O1", "O3"}


def test_table_2_shows_every_rule_and_the_range_of_the_led_reference():
    text = written("tables/table2.tex")
    assert all(re.search(rf"^{r} & ", text, re.M) for r in ("C1", "C2", "C3", "C4", "C5", "O1", "O2", "O3", "T1", "T2"))
    assert "against the reference as fixed" in text and all(rf"\textbf{{\val{{rule.{r}}}}}" in text for r in ("C5", "O1", "O3"))


def test_the_random_sets_pair_up_in_both_fillings_and_every_run_is_in():
    new, old = (pd.read_csv(ROOT / "pure_eeg/results/paper" / f"{n}.csv") for n in ("occlusion_random_shuffled", "occlusion"))
    key = ["name", "draw", "muscle", "subject", "seed"]
    a, b = (d[(d.kind == "random")].drop_duplicates(key)[key].sort_values(key).reset_index(drop=True) for d in (new, old[old["fill"] == "mean"]))
    pd.testing.assert_frame_equal(a, b)
    assert new.groupby(["subject", "seed"]).ngroups == 36
    again = new[new.kind == "region"].merge(old, on=["kind", "name", "fill", "draw", "muscle", "subject", "seed"], suffixes=("", "_old"))
    assert len(again) and (again.r - again.r_old).abs().max() < 1e-3


def test_figure_s10_shows_the_numbers_of_its_caption(value):
    d = pd.read_csv(PAPER / "results/figures/fs_fill.csv").groupby(["kind", "name", "fill"]).agg(v=("value", "mean"), n=("subject", "nunique"))
    assert (d.n == 12).all() and len(d) == 20
    for region in ("sensorimotor", "edge", "other"):
        for fill, tail in (("mean", ""), ("shuffled", ".shuffled")):
            assert d.v["region", region, fill] == pytest.approx(value[f"drop.{region}{tail}"]) and d.v["random", region, fill] == pytest.approx(value[f"drop.{region}{tail}.random"])


def test_ica_was_repeated_for_every_series_and_gives_the_stored_eeg():
    d = pd.read_csv(CHECKS / "ica_components.csv")
    assert len(d) == 108 and (d.min_r > .999999).all() and d.max_diff.max() < .01


def test_the_limitation_sentence_has_its_source():
    """An LED average over the whole lift predicts the envelopes more accurately than the decoder: from the stored file."""
    d = pd.read_csv(CHECKS / "led_full_lift.csv").query("measure == 'r'")
    d = d.groupby(["source", "subject", "seed"]).value.mean().groupby(["source", "subject"]).mean().unstack("source")
    assert len(d) == 12 and round(d["LED time, whole lift"].mean(), 2) == .75 > round(d["decoder"].mean(), 2) == .65
