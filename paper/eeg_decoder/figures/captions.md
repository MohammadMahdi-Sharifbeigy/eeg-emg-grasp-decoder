# Figure captions (drafts)

Numbers in square brackets come from the result files (scripts/numbers.py); none is typed by hand. This file is written from
manuscript/captions.tex: change the text there.
In every figure one dot is one participant (n = 12; muscles averaged first, then seeds) and a dark bar is the mean, unless
the caption says otherwise. Figures 2 to 7 average the three trained decoders (seeds) of each participant. The rules that
were fixed before the runs test the attention map with seed 0 only; the same figures for seed 0 alone are in `seed0/`.
The examples in Figures 1a, 2a and 3a come from participant P4 (r = [0.78], [second highest] of 12; group mean [0.65]),
chosen because all five muscles are clear. They show what the decoder can do, not the typical participant; Figure S7 shows
a typical and the weakest one.

**Figure 1. From the recording to the prediction.** (a) One 8 s window of a test series of participant P4 on its way
through the whole pipeline. It is one of the windows that the decoder reads and holds the first lift of Figure 3a. All traces and
pictures are measured. (1) EEG and EMG as recorded; dashed: LED on and off. (2) The steps of the preparation for one electrode (C3;
cleaning is shown at Fp1, where ICA removes a blink; pale: before the step) and one muscle (AD, anterior deltoid). Rows of the
tokens: theta, alpha, beta, low gamma. (3) Whole series are held out; red: this window. (4) The input, one row per electrode in each
band; purple: above, orange: below the mean of the training series. (5) Every layer of the decoder with the size of its output
(moments x nodes x features) and its number of weights; 256 further weights belong to normalisation. Shaded cards are attention
layers. Embedding, time tokens (before the position is added) and muscle nodes: features over the 8 s, the embedding for C3.
Electrode graphs: the 40 strongest links, and as size what each electrode gives to the others. Pooling: weight of each electrode.
Transformers: the moment that reads (down) against the moment that is read (right). Muscle graphs: width of a link is its attention.
(6) Recorded and decoded envelope of this window. In a whole series, only the middle 4 s of each window are kept and joined. EMG is used to train
and to score the decoder and is never an input. (b) The calculation inside an attention layer. Rows are the 32 electrodes; in match,
scalp distance, learned links and attention weights, columns are the electrodes that are read. Muscle graphs use co-activation in
place of scalp distance. Transformer layers have neither of the two added terms, and a feed-forward step follows their attention.

**Figure 2. Prediction of the envelope.** (a) Twenty seconds of a test series of participant P4, recorded (shaded) and
decoded (line, one decoder, seed 0). Of all stretches of this participant that start at an LED and hold three whole lifts, it
is the one whose weakest muscle has the highest correlation. Predictions are joined from 8 s windows every 4 s; small steps
can appear at the joins. (b) Average lift, aligned at lift-off. The 62 test lifts of a participant
are averaged first (the decoder also over seeds), scaled so that 0 is rest and 1 the mean level from reach to put-down of the
recorded envelope, and then averaged over the 12 participants; bands: standard error. Shading: median length of the task
phases. The two averages of a participant correlate with a median r of [0.98] AD, [0.95] BR, [0.92] FD, [0.96] ED and [0.91]
FDI; the short burst at lift-off is not reproduced. Bursts at put-down are blurred here because holds differ in length. (c) Correlation per
muscle; grey: within-window time-shuffled EEG. (d) The same accuracy next to five references: within-window time-shuffled EEG
(moments in random order inside consecutive 8 s windows of the test recording, which keeps the average of each window), two models of LED timing without EEG (terms from 2 s before to 3 s after the LED, and the average training envelope from 0 to 8 s after the LED, which covers the whole lift), the decoder with the EEG of another
trial whose events were aligned in time, and a model that knows the times of all eight task events from the sensors.

**Figure 3. Onset and offset.** (a) Two neighbouring lifts of participant P4, all five muscles, recorded (shaded) and
decoded (line, one decoder, seed 0), both smoothed at 2 Hz as the rule reads them. Onset and offset (dots) are the first and
last moment above half height (dotted) of the active period that starts within 3 s of the LED; the bars show this period. The
same rule reads both envelopes and uses no other event. Of all neighbouring pairs of this participant in which every onset and
offset was found, this pair has the smallest largest error; (c) gives the errors of all participants. Each row has its own
scale; very high peaks are cut at the top of the row. (b) Share of moments
correctly called active or at rest (balanced accuracy); LED timing: the two models of Figure 2d. (c) Median error of onset and offset; fixed delay: the median delay
after LED on or LED off in the training series. (d) Offsets of single lifts, from the mean of their series; with several seeds
each lift counts once in total. (e) Correlation
over single lifts; grey: the same prediction moved in time by half a series. The decoder reads EEG from before and after
each moment, so these are errors of timing, not of advance warning.

**Figure 4. Where the decoder looks.** Gradient-weighted attention composed over all layers, 8 s around lift-off. (a) Share
per electrode; rings: the three largest. (b) Drop of beta power (13 to 30 Hz) in the second before lift-off, against 2 to 1 s before the hand
starts to move. Both come from the [62] test lifts of each participant (attention: the [60] to [62] whose 8 s window fits into the series). (c) Both, per electrode, with standard errors of
the attention. (d) Share per electrode in each 0.1 s. (e) What each muscle takes from the others. (f) The map for each
muscle. The explained moment in (d) and each muscle's own share in (e) are left out: the method adds them by construction.

**Figure 5. What each layer does.** Attention weights as a multiple of an even share, averaged over four heads, 8 s around
lift-off and 12 participants; nothing is composed across layers. (a, b) Electrode graph: the 45 strongest links, from the
electrode that gives to the one that receives; size and colour of a node: what it gives to the others; labels: the largest. (c) The same per
electrode through the two graph layers and the pooling. (d, e) Transformer: which moment reads which. (f) Attention against
distance in time, for moments within 1 s of lift-off; bands: standard error. (g, h) Muscle graph. (i) What each muscle gives.

**Figure 6. What the decoder needs.** The trained decoder predicts the test series with a part of the EEG set to its training
mean; nothing is trained again. (a) Loss of correlation when one electrode is removed; largest for C3 [0.017] and C4 [0.009],
above 0 in [10] and [10] of 12 participants. (b) The same loss against the attention of Figure 4a, with standard errors.
Within participants the two agree weakly but reliably: mean Spearman r [0.25], above 0 in [12] of 12 (Wilcoxon p = [0.0005]).
(c) Change of the output when the most important 5 to 40% of the input are removed, ranked by the map, by attention
without gradients, or at random; bands: standard error. (d) One region removed (coloured) and, in grey, the same number of electrodes
taken at random from the whole head (mean of 20 sets). Sensorimotor electrodes cost more than random sets in [12] of 12 (p = [0.0005]), edge electrodes in [4] of 12
(p = [0.47]); P2 relies on them most. (e) One frequency band (Hz) removed at every electrode. Beta costs most on
average; its lead over alpha is not significant after correction ([0.052]). (f) One band removed in one region.

**Figure 7. Comparison with published models.** Correlation on the EMG target of Amiri and Shalchyan (2025), 12 participants.
Our split: whole recording series held out; our decoder is the mean of three seeds. Next to it, on the same series: their linear
model fitted by us, and three references without EEG, namely the two models of LED timing of Figure 2d and the model that knows all
event times. Their split: the test lifts are not used for training but come from the same series as the training lifts. For this
split our decoder was trained on their features and target; each value is the mean of five repeats, each with another random test
part and another seed. Published: the values of their Table 2 for every participant and muscle. (a) Mean of the five muscles.
(b) Per muscle; dots and bars: mean and standard error over the 12 participants.

## Supplement: participants and seeds apart

**Figure S1. Accuracy of every participant and seed.** (a) Correlation of each trained decoder; bar: mean of the seeds.
(b) Per muscle, seeds averaged. (c) The group in each seed, for the participants with all three seeds.

**Figure S2. Attention map of every participant and seed.** Share per electrode around lift-off, as in Figure 4a, for each
seed and their mean, next to the participant's own drop of beta power in the same test lifts. All heads of one kind share one colour scale.
Numbers: match of the hot spots, 1 - d / d0. d is the earth mover's distance over the head between the shares above the mean
of each map, and d0 its mean when one map is turned by 30 to 330 degrees, which keeps the shape and changes the place. 1: the
same place; 0: chance; below 0: farther apart than chance. Between seeds: mean of the three pairs, [0.50] over
participants. With beta: mean map of the seeds against the beta map, [0.27] over participants (above its turned
maps in [11] of 12, Wilcoxon p = [0.0015]).

**Figure S3. Does the map depend on the seed?** (a) Group map in each seed for the same participants. (b) Match of the hot
spots, as in Figure S2, between every two trained decoders; boxes: one participant; white: chance. (c) Mean match with the
participant's other seeds ([0.50]) and with the decoders of other participants ([0.16]); dotted line: turned
maps, 0 by definition. Seeds match better than other participants in [12] of 12 (p = [0.0005]), and other
participants better than turned maps in [12] of 12 (p = [0.0005]). Criterion C2, fixed
before the runs, uses the Spearman correlation over electrodes ([0.71] between seeds, [0.17] between
participants).

**Figure S4. Every layer of every participant.** Attention weights as in Figure 5, seeds averaged. Electrode graph: the 14
strongest links and, as size, what each electrode gives to the others. Transformer: the moment that reads (up) against the
moment that is read (right), -4 to 4 s from lift-off. Muscle graph: rows read, columns are read. Rows of one kind share one
scale.

**Figure S5. The layers in each seed.** The same participants in every seed. (a) What the three strongest electrodes of
Figure 5a give to the others through the layers; thin lines: all 32 electrodes. (b) Attention against distance in time; bands: standard error.
(c) What each muscle gives; one dot is one participant.

**Figure S6. Muscle timing of every participant and seed.** (a) Balanced accuracy of active or at rest. (b, c) Median error
of onset and offset. Bar: mean of the seeds; participants in the order of (a).

**Figure S7. A typical and the weakest participant.** The panels of Figures 2a and 3a (one decoder, seed 0). Typical: the
participant whose five muscle correlations are closest to the group means. Weakest: the lowest mean correlation. (a, c) Of
all stretches of 20 s that start at an LED and hold two whole lifts, the middle one by mean correlation; right: correlation
in this stretch. (b, d) Of all neighbouring lifts in which every onset and offset was found, the pair with median errors
closest to the medians of this participant. In (a) the decoder misses one whole lift. This is rare: [1.7]% of all test lifts,
none in [7] of 12 participants, but [9.7]% in this one. The sudden steps in (c) are joins of 8 s windows that disagree.

**Figure S8. The map with and without gradients.** Attention at lift-off, 12 participants, seeds averaged. (a) Attention
composed over all layers without gradients. (b) The gradient-weighted map of Figure 4a, on the same scale. (c) Both, per
electrode, with standard errors. Without gradients there is one map for all muscles. (d) Sanity check: Spearman correlation
between the map of a trained decoder and the map of the same decoder after the entries of each weight matrix were shuffled;
one dot is one of the 36 trained decoders. Mean [0.05] with gradients and [0.16] without.

**Figure S9. Muscle timing read at other heights.** The rule of Figure 3 with onset and offset read at 20, 30 and 50% of the
height between rest and activity; the fixed rules use 50%. (a) Active or at rest; LED timing: -2 to +3 s around the LED. (b,
c) Median error of onset and offset, next to the fixed delay. (d) Offsets lift by lift, next to the prediction moved in
time.

**Figure S10. Removal with two kinds of filling.** Removed cells are set to their training mean (the filling of Figure 6 and of
the fixed rules) or keep their own values in time-shuffled order inside consecutive 8 s windows of the test recording, which
keeps the average of each window.
(a) One region removed and, in grey, the same number of electrodes taken at random. The random sets with time-shuffled
filling were run after the other results were known (post hoc robustness check; the same sets). (b) One band removed. (c) Loss
of every participant without the edge electrodes and without low gamma; shaded: P1 and P2. A dark ring in (a) and (b) is P2.
With time-shuffled filling, sensorimotor electrodes cost [0.20] against [0.09] for random sets, more in [12] of 12
(p = [0.0005]); edge electrodes cost [0.05] against [0.13], more in [1] of 12 (p = [0.0015]). The outcomes of the rules rest on the first filling only.

**Figure S11. Decoders trained without an input.** Loss of r against the full decoder, seed 0, when a band or a group of electrodes
is removed from the test data of the finished decoder (as in Figure 6), and when a new decoder is trained from the start without
it. Lines join the two values of a participant; bars: mean. Rule R1: the retrained loss is larger for beta than for alpha
(p = [0.077]) and for low gamma (p = [0.068], both after Holm's correction). Rule R2: it is larger for the sensorimotor than for
the edge electrodes (p = [0.176]). Neither rule holds.
