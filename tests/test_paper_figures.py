"""The figures of the paper: data tables, labels, sizes and the preview stamp."""
import re
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
FIGS = ROOT / "paper" / "eeg_decoder" / "figures"
DATA = ROOT / "paper" / "eeg_decoder" / "results" / "figures"
SCRIPTS = sorted(FIGS.glob("fig[0-9S]*.R"))
HEIGHTS = {"fig1_workflow": 209, "fig2_prediction": 132, "fig3_onset_offset": 154, "fig4_attention": 158, "fig5_layers": 172,
           "fig6_what_it_needs": 128, "fig7_comparison": 72, "figS1_accuracy_runs": 125, "figS2_maps_participants": 131, "figS3_maps_seeds": 142,
           "figS4_layers_participants": 107, "figS5_layers_seeds": 165, "figS6_timing_runs": 120, "figS7_examples": 168, "figS8_plain_attention": 145, "figS9_heights": 128, "figS10_fillings": 175, "figS11_retrained": 78}
SEED0 = ["fig2_prediction", "fig3_onset_offset", "fig4_attention", "fig5_layers", "fig6_what_it_needs", "fig7_comparison", "figS4_layers_participants"]
needs_data = pytest.mark.skipif(not (DATA / "status.csv").exists(), reason="run paper.eeg_decoder.scripts.figure_data first")
table = lambda name: pd.read_csv(DATA / f"{name}.csv")
views = lambda name: table(name).groupby("view")


def test_every_figure_has_a_script_and_run_all_draws_them():
    assert [f.stem for f in SCRIPTS] == sorted(HEIGHTS)
    text = (FIGS / "run_all.R").read_text(encoding="utf-8")
    assert all(f'"{name}"' in text for name in HEIGHTS)
    code = re.sub(r"#.*", "", text)
    assert "Rscript" in code and "source(" not in code              # one process per figure: a shared session mixed up colours


def test_every_script_finds_the_project_folder_itself():
    first = {next(line for line in f.read_text(encoding="utf-8").splitlines() if line and not line.startswith("#")) for f in [*SCRIPTS, FIGS / "run_all.R"]}
    assert len(first) == 1 and "setwd(d)" in first.pop()


def test_missing_packages_are_named_before_anything_is_drawn():
    line = [[x for x in (FIGS / f).read_text(encoding="utf-8").splitlines() if x.startswith("lost <- ")] for f in ("style.R", "run_all.R")]
    assert line[0] == line[1] and len(line[0]) == 1
    used = set(re.findall(r"library\((\w+)\)", (FIGS / "style.R").read_text(encoding="utf-8")))
    assert used == set(re.findall(r'"(\w+)"', line[0][0].split("c(")[1])) - {""}


def _page_size(raw: bytes) -> tuple:
    """Width and height in points; cairo keeps the page object in a compressed stream."""
    for block in [raw, *re.findall(rb"stream\r?\n(.*?)endstream", raw, re.S)]:
        try:
            text = block if block is raw else zlib.decompressobj().decompress(block)
        except zlib.error:
            continue
        m = re.search(rb"/MediaBox\s*\[\s*0 0 ([\d.]+) ([\d.]+)", text)
        if m:
            return float(m[1]), float(m[2])
    raise AssertionError("no page size in the PDF")


@pytest.mark.parametrize("name", [*HEIGHTS, *(f"seed0/{n}" for n in SEED0)])
def test_pdf_has_the_planned_size(name):
    pdf = FIGS / f"{name}.pdf"
    name = pdf.stem
    if not pdf.exists():
        pytest.skip("not drawn")
    w, h = _page_size(pdf.read_bytes())
    assert abs(w - 174 * 72 / 25.4) < 1.5 and abs(h - HEIGHTS[name] * 72 / 25.4) < 1.5
    assert HEIGHTS[name] <= 230


def test_no_internal_name_reaches_a_figure_or_caption():
    text = "\n".join(re.sub(r"#.*", "", f.read_text(encoding="utf-8")) for f in SCRIPTS) + (FIGS / "captions.md").read_text(encoding="utf-8")
    assert not re.search(r"\bv[23]\b|\bE0\b|\bG[01]\b|pure[_ ]eeg|pure model|protocol [AB]\b|phase_swap|KG-GT", text, re.I)
    assert text.isascii()


def test_only_the_shared_style_saves_and_stamps():
    style = (FIGS / "style.R").read_text(encoding="utf-8")
    assert 'paste("preview:", STATUS$runs, "of 36 runs")' in style and "if (!COMPLETE)" in style
    assert 'paste0("one run per participant (", VIEW, ")")' in style
    for f in SCRIPTS:
        text = f.read_text(encoding="utf-8")
        assert text.count("save_fig(") == 1 and "ggsave" not in text, f.name
        assert f'"{f.stem}", ' in text


def test_the_layer_weights_in_figure_1_add_up_to_the_decoder():
    torch = pytest.importorskip("torch")
    from pure_eeg.config import CONFIG_PURE
    from v3.model import build_student
    model = build_student(CONFIG_PURE, np.eye(5, dtype=np.float32))
    text = (FIGS / "fig1_workflow.R").read_text(encoding="utf-8")
    shown = [int(x.replace(",", "")) for x in re.findall(r'"([\d,]+) weights"', text)]
    norms = sum(p.numel() for m in (model.eeg.graph.norm, model.eeg.enc.norm, model.eeg.head.graph.norm) for p in m.parameters())
    assert len(shown) == 11 and norms == 256
    assert sum(shown) + norms == sum(p.numel() for p in model.parameters()) == 140722 and "140,722" in text


@needs_data
def test_every_participant_table_has_all_twelve_in_every_view():
    for name, by in (("f2_muscle", ["muscle"]), ("f2_refs", ["source"]), ("f3_activity", ["source"]), ("f3_error", ["edge", "source"]),
                     ("f3_r", ["source", "edge", "what"]), ("f5_muscle_give", ["layer", "muscle"]), ("f7_models", ["model"]), ("f7_muscles", ["model", "muscle"]),
                     ("fs_layer_time", ["layer"]), ("fs_layer_links", ["layer"]), ("fs_layer_muscle", ["layer"])):
        d = table(name)
        assert {"all seeds", "seed 0"} <= set(d["view"]) and (d.groupby(["view", *by]).subject.nunique() == 12).all(), name


@needs_data
def test_one_seed_is_shown_as_a_view_only_when_every_participant_has_it():
    runs = table("fs_accuracy").groupby("seed").subject.nunique()
    want = {"all seeds"} | {f"seed {s}" for s, n in runs.items() if n == 12}
    assert set(table("status")["views"][0].split("|")) == want == set(table("f4_electrodes")["view"])


@needs_data
def test_seeds_are_averaged_within_a_participant_first():
    """A participant with three runs must not weigh three times as much as one with a single run."""
    runs = table("fs_accuracy").groupby(["subject", "seed"]).r.mean()
    shown = table("f2_refs").query("source == 'decoder'").set_index(["view", "subject"]).value
    maps = table("fs_maps").groupby(["name", "subject", "seed"]).att.mean()
    att = table("f4_electrodes").set_index(["view", "name"]).att
    for view, runs_v, maps_v in (("all seeds", runs, maps), ("seed 0", runs.xs(0, level="seed", drop_level=False), maps.xs(0, level="seed", drop_level=False))):
        pd.testing.assert_series_equal(shown[view].sort_index(), runs_v.groupby("subject").mean(), check_names=False)
        pd.testing.assert_series_equal(att[view].sort_index(), maps_v.groupby(["name", "subject"]).mean().groupby("name").mean(), check_names=False)


@needs_data
def test_figure_3a_shows_five_muscles_in_two_neighbouring_lifts_and_marks_the_crossings():
    marks, curves = table("f3_marks"), table("f3_curves")
    first, second = sorted(marks.lift.unique())
    assert set(marks.subject) == {"P4"} and second == first + 1 and len(marks) == 10 and not marks.isna().any().any()
    assert marks.groupby("lift").muscle.nunique().eq(5).all() and len(marks[["subject", "series"]].drop_duplicates()) == 1
    for row in marks.itertuples():
        for source, on, off in (("recorded", row.onset, row.offset), ("decoder", row.onset_pred, row.offset_pred)):
            c = curves[(curves.source == source) & (curves.muscle == row.muscle) & (curves.lift == row.lift)]
            v = lambda t: np.interp(t, c.t, c.v)
            assert v(on - .02) <= .5 + 1e-6 <= v(on) + 2e-6 and v(off) <= .5 + 1e-6 <= v(off - .02) + 2e-6, (row.muscle, source)


@needs_data
def test_the_example_stretch_starts_at_an_led_holds_three_whole_lifts_and_every_muscle_is_followed():
    ex, ev = table("f2_example"), table("f2_events")
    led = np.sort(ev[(ev.event == "led_on") & ev.t.between(0, 20)].t)
    assert led[0] == pytest.approx(.3, abs=.02) and ev[(ev.event == "hand_stop") & ev.t.between(0, 20)].shape[0] == 3 == len(led)
    r = ex.groupby("muscle")[["a", "d"]].apply(lambda g: np.corrcoef(g.a, g.d)[0, 1])
    assert len(r) == 5 and r.min() > .7


@needs_data
def test_figure_1_shows_a_real_test_window_with_the_first_lift_of_figure_3a():
    from paper.eeg_decoder.scripts import figure_data as F
    w, first = table("f1_window").iloc[0], table("f3_marks").sort_values("lift").iloc[0]
    assert (w.subject, w.series, w.seconds) == (first.subject, first.series, 8) and w.start % 4 == 0          # test windows start every 4 s
    ev = table("f1_events")
    assert ev[ev.event == "led_on"].t.min() < ev[ev.event == "hand_stop"].t.min() < 8
    k = int(w.start * 50)
    test = F.tokens(4)["tokens"]["test"]
    emg = next(t for t in test if int(t["series"]) == w.series)["emg"][k:k + 400] / F.tokens(4)["norm"]["emg_scale"]
    assert np.allclose(table("f1_target")[F.MUSCLES] ** 2, emg, atol=1e-3)
    joined = F.prediction(4, int(w.series), 0)[k + 100:k + 300] / F.tokens(4)["norm"]["emg_scale"]             # the middle 4 s of a window are kept
    assert np.allclose(table("f1_output")[F.MUSCLES][100:300] ** 2, joined, atol=5e-3)
    assert table("f1_input").shape == (400, 128) and table("f1_raw_eeg").shape[1] == 33 and set(table("f1_raw_emg").muscle) == set(F.MUSCLES)
    for name, by in (("f1_links", ["step", "to"]), ("f1_muscle", ["step", "to"]), ("f1_time", ["step", "row"])):
        assert np.allclose(table(name).groupby(by).v.sum(), 1, atol=1e-3), name
    assert table("f1_pool").v.sum() == pytest.approx(1, abs=1e-3)
    s = table("f1_series").drop_duplicates("series").set_index("series").role
    assert list(s[s == "test"].index) == [4, 5] and list(s[s == "val"].index) == [9]


@needs_data
def test_figure_2b_averages_twelve_participants_and_its_caption_numbers_hold():
    d = table("f2_people")
    assert (d.groupby(["view", "muscle", "t"]).subject.nunique() == 12).all()
    assert np.allclose(d.pivot_table(index=["subject", "muscle", "t"], columns="view", values="a").std(axis=1, ddof=0), 0, atol=1e-9)   # recorded EMG has no seed
    r = d[d["view"] == "all seeds"].groupby(["muscle", "subject"])[["a", "d"]].apply(lambda g: np.corrcoef(g.a, g.d)[0, 1]).groupby("muscle").median()
    text = " ".join((FIGS / "captions.md").read_text(encoding="utf-8").split())
    assert "median r of [{AD:.2f}] AD, [{BR:.2f}] BR, [{FD:.2f}] FD, [{ED:.2f}] ED and [{FDI:.2f}] FDI".format(**r) in text
    phases = table("f2_phases").iloc[0]
    assert phases["hand_start"] < phases["first_touch"] < 0 < phases["replace"] < phases["hand_stop"]


@needs_data
def test_figure_s7_shows_the_typical_and_the_weakest_participant_and_the_caption_numbers_hold():
    r = table("fs_accuracy").query("seed == 0").pivot(index="subject", columns="muscle", values="r")
    who = table("fs_example_r").drop_duplicates("kind").set_index("kind").subject
    assert who["weak"] == r.mean(axis=1).idxmin() and who["typical"] == ((r - r.mean()) ** 2).sum(axis=1).idxmin()
    marks = table("fs_example_marks")
    assert (marks.groupby("kind").size() == 10).all() and not marks.isna().any().any()
    missed, text = table("fs_missed").groupby("subject").missed.mean(), " ".join((FIGS / "captions.md").read_text(encoding="utf-8").split())
    assert f"[{table('fs_missed').missed.mean() * 100:.1f}]% of all test lifts, none in [{(missed == 0).sum()}] of 12" in text
    assert f"but [{missed[who['typical']] * 100:.1f}]% in this one" in text


def test_the_captions_say_that_the_example_was_chosen():
    text = " ".join((FIGS / "captions.md").read_text(encoding="utf-8").split())
    assert "not the typical participant" in text and text.count("participant P4") >= 4


@needs_data
def test_a_lift_counts_once_however_many_seeds_read_it():
    seeds = table("fs_accuracy").groupby("subject").seed.nunique()
    for view, d in views("f3_offsets"):
        assert np.allclose(d.w, 1 / d.subject.map(seeds) if view == "all seeds" else 1), view


def test_no_electrode_label_is_typed_in():
    """Which electrodes are named must follow the data."""
    for f in SCRIPTS:
        code = re.sub(r"#.*", "", f.read_text(encoding="utf-8"))
        assert not re.search(r'"(C[34]|CP[1256]|F[3478]|FC[1256]|T[78]|PO?[3478910]+|O[12z])"', code), f.name


@needs_data
def test_figure_values_equal_the_stored_results():
    """The preview must show the stored numbers; the final version the final tables."""
    final = table("status").complete.all()
    std = pd.read_csv(ROOT / "pure_eeg/results" / ("paper/accuracy.csv" if final else "g1_strict/standard.csv"))
    std = std if final else std.query("rate == 500")
    seed0 = table("f2_refs").query("view == 'seed 0'").groupby("source").value.mean()
    assert seed0["decoder"] == pytest.approx(std.query("seed == 0").r.mean(), abs=1e-9)
    if final:
        assert table("status").runs[0] == 36
    for _, d in views("f2_refs"):
        refs = d.groupby("source").value.mean()
        assert refs["shuffled EEG"] < refs["cue timing"] < refs["decoder"] < refs["cue timing, whole lift"] < refs["event timing"]


@needs_data
def test_references_are_the_same_in_every_view():
    for name, key in (("f2_refs", "source"), ("f3_activity", "source"), ("f3_error", "source"), ("f7_models", "model")):
        d = table(name)
        d = d[~d[key].isin(["decoder", "decoder moved in time", "shuffled EEG", "another trial's EEG"])]
        by = [c for c in d.columns if c not in ("view", "value")]
        assert np.allclose(d.groupby(by).value.std(ddof=0), 0, atol=1e-12) and len(d), name


@needs_data
def test_attention_tables_are_shares():
    for view, d in views("f4_electrodes"):
        assert d.att.sum() == pytest.approx(100), view
    assert np.allclose(table("fs_maps").groupby(["subject", "seed"]).att.sum(), 100)
    assert np.allclose(table("f4_time").groupby(["view", "t"]).v.sum(), 100) and np.allclose(table("f4_graph").groupby(["view", "to"]).v.sum(), 100)
    assert np.allclose(table("f5_time").groupby(["view", "layer", "reads"]).v.mean(), 1, atol=1e-3)
    assert np.allclose(table("f5_muscle").groupby(["view", "layer", "to"]).v.mean(), 1, atol=1e-3)
    assert np.allclose(table("fs_layer_muscle").groupby(["view", "subject", "layer", "to"]).v.mean(), 1, atol=1e-3)
    give = table("f5_give").query("view == 'seed 0' and step == 'graph 1'")
    assert set(give.nlargest(3, "v").name) == {"C3", "CP1", "C4"}


@needs_data
def test_a_newly_scored_run_joins_the_preview_and_an_incomplete_one_is_named(tmp_path, monkeypatch, capsys):
    from paper.eeg_decoder.scripts import figure_data as F
    before = F.stored_accuracy()
    assert not before.duplicated(["subject", "seed", "muscle"]).any()
    new = before[(before.seed == 0) & (before.subject == "P3")].assign(seed=1, r=.5)
    (tmp_path / "runs").mkdir()
    new.to_csv(tmp_path / "runs" / "accuracy_s1_P3.csv", index=False)
    before[(before.seed == 0) & (before.subject == "P1")].assign(r=.9).to_csv(tmp_path / "runs" / "accuracy_s0_P1.csv", index=False)       # already scored
    monkeypatch.setattr(F, "PAPER", tmp_path)
    after = F.stored_accuracy()
    assert (after[(after.seed == 1) & (after.subject == "P3")].r == .5).all() and not after.duplicated(["subject", "seed", "muscle"]).any()
    assert (after[(after.seed == 0) & (after.subject == "P1")].r != .9).all()
    lost = {(s, p): why for s, p, why in F.not_used_yet([], {(1, "P3")})}
    assert "accuracy" not in lost[1, 3] and "accuracy" in lost[1, 1]


def test_the_shift_measures_how_far_hot_spots_move():
    from paper.eeg_decoder.scripts.figure_data import shift
    xy = np.array([[0., 0.], [1., 0.], [0., 2.], [3., 0.]])
    spot = lambda i: np.eye(4)[i] + 1
    assert shift(spot(0), spot(0), xy, xy) == pytest.approx(0, abs=1e-9)
    assert shift(spot(0), spot(1), xy, xy) == pytest.approx(1) and shift(spot(0), spot(2), xy, xy) == pytest.approx(2)       # Spearman: the same for both
    assert shift(spot(0) * 5, spot(1), xy, xy) == pytest.approx(shift(spot(1), spot(0), xy, xy))                              # no effect of scale or order


@needs_data
def test_the_match_numbers_in_the_captions_hold():
    a, b = table("fs_alike"), table("fs_beta_shift")
    assert len(b) == 12 and (a[(a.p1 == a.p2) & (a.s1 == a.s2)].score == 1).all() and a.score.between(-1, 1).all() and b.score.between(-1, 1).all()
    a = a[(a.p1 != a.p2) | (a.s1 != a.s2)]
    own, other = a[a.p1 == a.p2].groupby("p1").score.mean(), a[a.p1 != a.p2].groupby("p1").score.mean()
    text = " ".join((FIGS / "captions.md").read_text(encoding="utf-8").split())
    for part in (f"three pairs, [{own.mean():.2f}]", f"the beta map, [{b.score.mean():.2f}]", f"decoders of other participants ([{other.mean():.2f}])",
                 f"turned maps in [{(b['shift'] < b.chance).sum()}] of 12, Wilcoxon", f"than other participants in [{(own > other).sum()}] of 12"):
        assert part in text, part


@needs_data
def test_figure_6_equals_the_stored_losses_and_its_caption():
    paper = ROOT / "pure_eeg" / "results" / "paper"
    one, lost, shown = pd.read_csv(paper / "electrodes.csv"), pd.read_csv(paper / "occlusion.csv").query("fill == 'mean'"), table("f6_electrodes").query("view == 'all seeds'").set_index("name")
    assert len(shown) == 32 and shown["drop"]["C3"] == pytest.approx(one[one.electrode == "C3"]["drop"].mean())
    part = table("f6_lost").query("view == 'all seeds'")
    assert (part.groupby(["kind", "name"]).subject.nunique() == 12).all()
    value = lambda k, n: part[(part.kind == k) & (part.name == n)].set_index("subject").value
    assert value("band", "beta").mean() == pytest.approx(lost[(lost.kind == "band") & (lost.name == "beta")]["drop"].mean())
    text = " ".join((FIGS / "captions.md").read_text(encoding="utf-8").split())
    rho = table("f6_follows").query("view == 'all seeds'").rho
    for x in (f"C3 [{shown['drop']['C3']:.3f}] and C4 [{shown['drop']['C4']:.3f}]", f"mean Spearman r [{rho.mean():.2f}], above 0 in [{(rho > 0).sum()}] of 12",
              f"more than random sets in [{(value('region', 'sensorimotor') > value('random', 'sensorimotor')).sum()}] of 12", f"edge electrodes in [{(value('region', 'edge') > value('random', 'edge')).sum()}] of 12"):
        assert x in text, x
