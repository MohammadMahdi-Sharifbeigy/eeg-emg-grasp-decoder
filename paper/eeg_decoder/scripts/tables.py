"""Tables of the manuscript as LaTeX, from numbers.csv and the result files. Run numbers.py first.

  tables/table1.tex   data, split, signals, decoder
  tables/table2.tex   every fixed rule: threshold, value, outcome, the failed ones included
  tables/tableS1.tex  correlation per participant and muscle, active or at rest, onset and offset error
  tables/tableS2.tex  loss of every participant without sensorimotor electrodes, edge electrodes, beta, low gamma, both fillings
  tables/tableS4.tex  attention against the beta drop with a baseline far from the previous lift (post hoc check)
  tables/tableS5.tex  checks from stored data that were added after all other results (post hoc)
  tables/tableS3.tex  output for each muscle against the envelope of each muscle, and the recorded muscles

    env/Scripts/python.exe -m paper.eeg_decoder.scripts.tables
"""
import pandas as pd

from paper.eeg_decoder.scripts.figure_data import MUSCLES, PAPER
from paper.eeg_decoder.scripts.numbers import CHECKS, PEOPLE, TEX, read

OUT = TEX / "tables"
v = lambda key: rf"\val{{{key}}}"
col = lambda share: rf">{{\raggedright\arraybackslash}}p{{{share}\textwidth}}"      # needs the packages array and booktabs


def table(columns: str, head: list, rows: list) -> str:
    line = lambda cells: " & ".join(cells) + r" \\"
    body = [r"\midrule" if r is None else line(r) for r in rows]
    return "\n".join([rf"\begin{{tabular}}{{{columns}}}", r"\toprule", line([rf"\textbf{{{h}}}" for h in head]), r"\midrule", *body, r"\bottomrule", r"\end{tabular}", ""])


def table1() -> str:
    return table("@{}" + col(.22) + col(.70) + "@{}", ["Item", "Value"], [
        ["Data", rf"WAY-EEG-GAL, 12 participants, nine series each, {v('n.lifts.all')} lifts per participant"],
        ["Task", "Reach, grip, lift, hold and put back an object; an LED starts and ends each lift"],
        ["Test", rf"Two whole series, {v('n.lifts.test')} lifts per participant"],
        ["Validation, training", "Series 9; the other six series"],
        None,
        ["EEG", r"32 electrodes, 500 Hz, 0.5 to 40 Hz, 50 Hz notch, no re-referencing"],
        ["Cleaning", rf"ICA for each series by itself, test series included, without labels; components that follow Fp1 removed (median {v('ica.removed')} of {v('ica.components')}, range {v('ica.removed.min')} to {v('ica.removed.max')})"],
        ["Features", rf"Log power at 4 to 8, 8 to 13, 13 to 30 and 30 to 40 Hz, smoothed at {v('set.smooth_hz')} Hz, {v('set.rate')} values per second"],
        ["Target", rf"Envelope of five muscles: 30 to 300 Hz, Teager--Kaiser energy, square root, 8 Hz low-pass, {v('set.rate')} values per second"],
        None,
        ["Decoder", rf"{v('n.weights')} weights; windows of {v('set.window_s')} s; one decoder per participant"],
        ["Training", rf"Three seeds per participant, {v('n.runs')} decoders; median {v('train.minutes')} min each"],
    ])


def table2() -> str:
    o = lambda r: rf"\textbf{{{v('rule.' + r)}}}" if pd.read_csv(CHECKS / "numbers.csv").set_index("key").text[f"rule.{r}"] == "failed" else v(f"rule.{r}")
    return table("@{}l" + col(.22) + col(.25) + col(.22) + col(.13) + "@{}", ["Rule", "Question", "Threshold", "Value", "Outcome"], [
        ["C1", "Does removing marked input change the output?", "top 5\\% above random in at least 10 of 12", rf"{v('rule.C1.value')} of 12", o("C1")],
        ["C2", "Does the map repeat?", "split-half at least 0.6; seeds above the null in at least 9 of 12", rf"{v('rule.C2.value')}; {v('rule.C2.n')} of 12", o("C2")],
        ["C3", "Does it follow the beta drop?", "$p<0.05$, positive, top three electrodes sensorimotor", rf"mean Spearman {v('rule.C3.rho')}, $p={v('rule.C3.value')}$; beta drop of all {v('n.lifts.all')} lifts, as fixed", o("C3")],
        ["C4", "Do edge electrodes get no more than an even share?", "share of 13 edge electrodes at most 0.406 (13 of 32)", v("rule.C4.value"), o("C4")],
        ["C5", "Does each muscle have its own map?", "maps differ more between muscles than between seeds, $p<0.05$", rf"difference {v('rule.C5.difference')}", o("C5")],
        None,
        ["O1", "Is beta the band that matters most?", "beta above each other band, $p<0.05$ (Holm)", rf"theta $p={v('beta_above.theta.p')}$, alpha $p={v('beta_above.alpha.p')}$, low gamma $p={v('beta_above.low_gamma.p')}$", o("O1")],
        ["O2", "Do sensorimotor electrodes matter?", "above random sets of 11 in at least 10 of 12, $p<0.05$", rf"{v('drop.sensorimotor:3')} against {v('drop.sensorimotor.random:3')}; {v('drop.sensorimotor.n')} of 12, $p={v('drop.sensorimotor.p')}$", o("O2")],
        ["O3", "Do edge electrodes matter less?", "below random sets of 13, $p<0.05$", rf"{v('drop.edge:3')} against {v('drop.edge.random:3')}; higher in {v('drop.edge.n')} of 12, $p={v('drop.edge.p:2')}$", o("O3")],
        None,
        ["T1", "Active or at rest?", rf"above LED timing, $p<0.05$", rf"{v('ba.decoder:3')} against {v('ba.led:3')}; {v('ba.led.n')} of 12, $p={v('ba.led.p')}$", rf"{v('rule.T1')}, against the reference as fixed ($-${v('set.led.from')} to +{v('set.led.to')} s); LED timing over the whole lift is higher ({v('ba.led_whole:3')})"],
        ["T2", "Offsets lift by lift?", "above the prediction moved in time and above 0, also with LED-off accounted for", rf"$r={v('offset.r')}$ against {v('offset.r.null')}, $p={v('offset.r.p')}$; {v('offset.r.given_led_off')} against {v('offset.r.given_led_off.null')}, $p={v('offset.r.given_led_off.p')}$ (above 0: $p={v('offset.r.given_led_off.p0')}$)", o("T2")],
    ])


def table_s1() -> str:
    acc, act, edge = (read(f) for f in ("accuracy", "activity", "edges"))
    act, edge = act[(act.frac == 0.5) & (act.source == "decoder")], edge[(edge.frac == 0.5) & (edge.source == "decoder")]
    r = acc.groupby(["subject", "muscle"]).r.mean().unstack()[MUSCLES]
    more = pd.DataFrame({"r": acc.groupby(["subject", "seed"]).r.mean().groupby("subject").mean(), "ba": act.groupby(["subject", "seed"]).balanced_accuracy.mean().groupby("subject").mean(),
                         **{e: edge[edge.edge == e].groupby(["subject", "seed"]).abs_error.mean().groupby("subject").mean() for e in ("onset", "offset")}})
    rows = [[p, *(f"{x:.2f}" for x in r.loc[p]), *(f"{x:.2f}" for x in more.loc[p])] for p in PEOPLE]
    rows += [None, ["Mean", *(f"{x:.2f}" for x in r.mean()), *(f"{x:.2f}" for x in more.mean())]]
    return table("@{}l" + "r" * 9 + "@{}", ["", *MUSCLES, "All", "Active", "Onset (s)", "Offset (s)"], rows)


def table_s2() -> str:
    names = ("sensorimotor", "edge", "beta", "low_gamma")
    rows = [[p, *(v(f"drop.{n}{tail}.{p}") for tail in ("", ".shuffled") for n in names)] for p in PEOPLE]
    rows += [None, ["Mean", *(v(f"drop.{n}{tail}") for tail in ("", ".shuffled") for n in names)]]
    text = table("@{}l" + "r" * 8 + "@{}", ["", *("Sensorim.", "Edge", "Beta", "Low gamma") * 2], rows)
    return text.replace(r"\toprule", r"\toprule" + "\n" + r" & \multicolumn{4}{c}{Training mean} & \multicolumn{4}{c}{Time-shuffled} \\", 1)


def table_s3() -> str:
    m = pd.read_csv(CHECKS / "muscle_matrix.csv")
    rec = m[m.seed == -1].groupby(["output", "envelope"]).r.mean().unstack().loc[MUSCLES, MUSCLES]
    rows = [[f"Output for {a}", *(rf"\textbf{{{v(f'transfer.{a}.{b}')}}}" if a == b else v(f"transfer.{a}.{b}") for b in MUSCLES)] for a in MUSCLES]
    rows += [None, *([f"Recorded {a}", *(f"{rec.loc[a, b]:.2f}" for b in MUSCLES)] for a in MUSCLES)]
    return table("@{}l" + "r" * 5 + "@{}", ["Envelope of", *MUSCLES], rows)


def table_s4() -> str:
    half = lambda k: [v(f"base.{k}.rho"), v(f"base.{k}.rho.p"), v(f"base.{k}.match"), rf"{v(f'base.{k}.match.n')} of 12", v(f"base.{k}.match.p")]
    return table("@{}p{0.34\\textwidth}rrrrr@{}", ["Lifts used for the beta drop", "Rho", "$p$", "Match", "Nearer", "$p$"],
                 [["All test lifts", *half("all")], ["Baseline at least 1.5 s after the previous lift", *half("clean")], ["Odd test lifts, any baseline", *half("odd")], ["Even test lifts, any baseline", *half("even")]])


def table_s5() -> str:
    row = lambda text, key, d="": [text, v(f"rv.{key}.value{d}"), v(f"rv.{key}.against{d}"), rf"{v(f'rv.{key}.n')} of 12", v(f"rv.{key}.p")]
    sign = lambda text, key: [text, v(f"rv.sign.{key}.value"), "0", rf"{v(f'rv.sign.{key}.below')} of 12 below", v(f"rv.sign.{key}.p")]
    return table("@{}p{0.52\\textwidth}rrrr@{}", ["Check", "Value", "Reference", "Participants", "$p$"], [
        ["\\emph{Part of a muscle that the others do not explain: own output against the other outputs}", "", "", "", ""],
        row("Decoder", "own"), row("LED timing, whole lift", "own_led"), ["Own minus other: decoder against LED timing", v("rv.own.gain"), v("rv.own_led.gain"), rf"{v('rv.own_both.n')} of 12", v("rv.own_both.p")], None,
        ["\\emph{Average lift after LED on and LED off removed: same lift against random lifts}", "", "", "", ""],
        row("Decoder", "led.decoder.random"), row("LED timing, whole lift", "led.timing.random"), None,
        ["\\emph{The time from LED on to LED off also removed}", "", "", "", ""],
        row("Decoder", "length.decoder.random"), row("Decoder, against neighbouring lifts", "length.decoder.neighbour"), row("LED timing, whole lift", "length.timing.random"), None,
        ["\\emph{Correlation over single lifts against permuted lifts}", "", "", "", ""],
        row("Onset", "onset"), row("Offset", "offset"), row("Offset, LED off accounted for", "offset_led"), None,
        ["\\emph{Output and band power over time}", "", "", "", ""],
        *(sign(f"{band}, {name}", f"{key}.{b}") for band, b in (("Beta", "beta"), ("Low gamma", "low_gamma")) for name, key in (("sensorimotor", "sensorimotor"), ("frontal edge", "frontal"), ("temporal edge", "temporal"), ("occipital edge", "occipital")))])


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for name, build in (("table1", table1), ("table2", table2), ("tableS1", table_s1), ("tableS2", table_s2), ("tableS3", table_s3), ("tableS4", table_s4), ("tableS5", table_s5)):
        (OUT / f"{name}.tex").write_text("% Written by paper/eeg_decoder/scripts/tables.py. Do not edit.\n" + build(), encoding="utf-8", newline="")
    print("7 tables in", OUT.relative_to(PAPER.parents[2]) if PAPER.parents[2] in OUT.parents else OUT)


if __name__ == "__main__":
    main()
