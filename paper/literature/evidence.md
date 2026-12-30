# Evidence for paper 1

Date: 2026-12-27. One entry per paper. "Full" means that the whole main text was read; "part" says what is missing. A paper is
cited only for what stands here. Keys are those of `references.bib`. "Ours" marks our own inference, which the paper does
not state. Papers that could not be read are in `to_get.md` and are not cited yet. The PDFs supplied by the user are in
`docs/litreture/`.

## 1. EEG to muscle activity, and other decoders on the same dataset

| Key | Read | Data and target | Test data | Main number | Baseline without EEG, or surrogate | Was it checked what the model reads? |
|---|---|---|---|---|---|---|
| luciw2014 | full | 12 participants, grasp and lift, 32 EEG, 5 EMG | - | - | - | - |
| amiri2025 | full (22 pages) | same dataset, mixed and surface series only, 5 envelopes (rectified, 20-point average, 0.7 Hz) | 1 of 40 parts, random, 5 times (page 11) | CC 0.58 over 5 muscles and 12 participants (page 13) | none | accuracy with single bands, for one participant and one muscle (page 16) |
| kumarasinghe2021 | full, without the supplement | **same dataset**, 12 participants, 5 muscles and 24 movement signals, about 15 lifts for training; spiking network, separate models for alpha, beta and gamma | how test lifts were chosen is not stated in the main text | r 0.74 AD, 0.70 BR, 0.69 FD, 0.72 ED, 0.67 FDI (Table 1); their linear model 0.74, 0.69, 0.67, 0.71, 0.64. **Largest value over three bands and over shifts of up to 100 ms** | none | connections of the network mapped to brain areas, shown for participants 1 and 3; not tested by removal or repeated training |
| yoshimura2012 | full | 5 participants, static wrist flexion and extension, envelope below 2.2 Hz, trials cut at EMG onset | random fifths of the trials, 8 times (page 1331) | R2 0.57 and 0.58 from the electrodes, 0.74 and 0.70 from estimated brain sources (with fMRI) | none | weights of sources and electrodes; random sources were worse |
| sun2026 (preprint) | full | 10 participants, wrist, 12 EMG channels; five standard models also on **our dataset** | our dataset: the last session held out | on our dataset PCC 0.63 (1D-CNN), 0.68 (CNN-LSTM), 0.70 (LSTM, EEGNet), 0.72 (Transformer), Table II; target: rectified EMG summed over 500 ms | none | only parts of the model removed, 3 participants |
| paek2013 | full | 5 participants used, biceps controls a gripper, envelope below 0.16 Hz, linear model | leave one trial out; electrodes chosen by a genetic algorithm on the same accuracy | median r 0.59 | none | no |
| dangi2025 (preprint) | full | same dataset, grip force | data shuffled at random, 7:2:1 | R2 0.815 (network), 0.425 (linear) | none | removal of preprocessing steps |
| dangi2026 (preprint) | full | same dataset, 24 force, position and angle signals | 7:2:1; how it was divided is not stated | R2 0.80 (transformer) | none | no |
| li2026 (preprint) | full | same dataset, hand position, 5 participants | 30 random trials | PCC 0.87 for the participant with the best result (P4) | none | no |

What this means for us
- **We are not the first and not clearly the most accurate.** Standard networks reach 0.63 to 0.72 on this dataset
  (sun2026), on a smoother target than ours. Ours: r 0.65 on the 8 Hz envelope and 0.70 on the published 0.7 Hz target. The
  numbers are not comparable one to one (other target, other test series), and the text must say so.
- **Two earlier papers decode these five muscles from this dataset** (kumarasinghe2021, amiri2025), and sun2026 does so as a comparison. kumarasinghe2021
  also set out to make its model interpretable, so we cannot say that nobody looked inside such a decoder. What we add is
  testing the maps: removal, random sets, three seeds, shuffled weights and rules fixed beforehand. Its r values are near ours, but they
  are the best of three bands and of several time shifts, so they are not comparable one to one.
- None of the eight decoding papers of this table (all but luciw2014, which has no decoder) reports a model that knows only the timing of the task, or
  shuffled EEG. This is a count over eight papers, not a statement about the field. agashe2015 (section 2) did use surrogates.
- **yoshimura2012 supports our message at the level of electrodes and limits it at the level of sources.** From the electrodes, the outputs for
  flexor and extensor were nearly the same although the muscles were not (page 1333), and force levels were not told apart. From
  estimated brain sources both worked. So "a largely shared state" is a statement about what our decoder takes from
  electrode signals, not about what the brain or EEG contains. Ours: their trials start at EMG onset, so timing is known there too.
- amiri2025 used no ICA on purpose (pages 5 and 15) and names two limits that fit our Discussion: muscle synergies were not considered (page 19), and
  activity before the movement in cued tasks may influence decoding (page 20).
- sun2026 finds a mean correlation of 0.65 between the muscles of this dataset (0.47 for wrist movement). Ours: 0.64. It also
  finds that all five models are much worse when the muscles are less alike (0.19 to 0.26). This is the closest outside
  support for "a state largely shared by the muscles".
- dangi2026 reports that its transformer decodes 24 signals together (R2 0.80) but fails on them one by one (0.01), and explains
  it by the correlation between the signals.
- luciw2014: the LED tells the participant to reach and lift; it goes off after the object has been in place for 2 s. Ten
  series per participant, 328 lifts; one weight series has no published EMG, which leaves the 294 lifts we use. No artifact
  rejection was applied to the EEG.

## 2. Timing, slow signals and the way test data are chosen

- **antelis2013** (part: the Discussion only as a summary). 7 participants, self-paced reaching, linear model on EEG below 1 Hz. Models
  trained on shuffled or synthetic data did as well as the real one. Correlation ignores scale and is high for slow,
  sinusoid-like signals. *Use:* why a decoder needs surrogate controls and why r alone is not enough. *Limit:* not a cued
  task; linear models only.
- **agashe2015** (full). 5 participants, self-initiated grasps; r 0.49 for joint velocities. Two surrogates (scrambled phase; EEG
  of another trial) gave accuracies near zero. *Use:* the example that goes against the simple view. Single joints and
  low-dimensional components were decoded about equally well.
- **xu2021** (full). 9 participants, sound-cued grasps; 75% for grasp against rest. Chance is a formula, not a surrogate; the authors
  say that the cue itself can evoke EEG. *Use:* cue responses are a known problem.
- **brookshire2024** (full). Segments of the same person in training and test: 99.8% against 53.0% (Alzheimer's disease) and 79.1% against 65.1%
  (seizures) for people held out. *Limit:* held out were people, not recordings of the same person.
- **li2021** (part: an earlier version, arXiv 1812.07697; its Discussion only as a summary). Slow drift shared by neighbouring trials lets
  classifiers reach high accuracy without any stimulus information. The size of the effect in the original data is
  disputed (Palazzo et al., arXiv 2012.03849, not read). *Use:* why whole series are held out.

No paper read tests our exact contrast: random parts of one recording against a whole recording held out, same person. We
may say "can raise accuracy", not by how much.

## 3. Beta rhythm

- **pfurtscheller1999** (full, review). The drop starts about 2 s before a self-paced movement on the opposite side and becomes equal on both sides right
  before it (page 1847). It is similar for finger, thumb and hand. After the movement, beta rises above rest with a maximum about 1 s after its end (page 1851).
  At least about 10 s between movements are recommended for this measure (page 1844).
- **kilavik2013** (full, review). Beta is lowest during movement, on both sides, and in the studies reviewed the drop during movement does not depend on speed, grip or force
  (page 17). It also appears without muscle activity: imagined, watched and passive movement. Beta rises again during a static hold
  (page 18) and before a cue whose time can be predicted (pages 18 to 20). *Best support for "movement state"; also a
  way in which EEG can carry task timing.*
- **zaepffel2013** (full). 14 participants, cued grasps with two grips and two forces. Beta falls during execution at all five central
  electrodes, on both sides, with no effect of grip or force. *Best support for "movement state".*
- **nakayashiki2021** (full). 10 participants, isometric grasp. No significant force effect on beta at C3 (p 0.062, close). The drop depends on
  visual feedback; mu at CP3 is stronger at 25% than at 10% of maximum force.
- **pierrieau2023** (full). 31 participants, reaching. Beta before movement follows the cost of the action, not its speed. *Goes against* a
  plain on or off state.
- **caliandro2021** (full). 10 participants, reach and grasp with each arm. Alpha and beta fall widely, more on the opposite side.
- **gwin2012** (full). 8 participants, leg. Alpha and beta differ between contraction types. *Goes against* a plain state.

None of these papers compares single muscles, and none relates the size of the beta drop to decoding accuracy across people.
Our exploratory result (rho 0.78) has no direct precedent among the papers read.

## 4. Muscles that work together

- **santello2013** (full, review). Muscle activity of the hand is correlated in few patterns in many tasks, probably through shared input to
  motor neurons. Counter-evidence is given: finger studies in which all muscle dimensions carry variance. The neural origin is
  proposed, not shown. *Limit:* hand and forearm muscles; nothing on the shoulder (our AD).

## 5. Scalp-muscle artifacts

- **muthukumaraswamy2013** (full, review). Muscle activity spans about 20 to 300 Hz, starts to show near 20 Hz, has about 5 times the EEG power at 40 Hz,
  and is largest at the edge of the cap, but also reaches central electrodes. ICA helps only in part.
- **shackman2009** (full, review). Muscle activity can be seen over the whole scalp down to the alpha band. Leaving out edge electrodes protects
  little. ICA does not always protect enough.
- **mcmenamin2009** (full). 17 participants; clenching the face raises even alpha power at frontal electrodes.

For 4.4: these papers support "a loss without edge electrodes or 30 to 40 Hz can come from muscles". They also say that **beta
and central electrodes are not free of muscle activity**, so our sensorimotor result does not exclude it either.

## 6. What attention maps can show

- **abnar2020** (full). Composing attention over layers agrees better with input removal than raw attention (0.71 against 0.29 at the last of six layers).
  On a second model the agreement is low for all methods (about 0.13).
- **chefer2021cvpr, chefer2021iccv** (full). Attention times its gradient, positive part, averaged over heads, multiplied or added over layers.
  Better than rollout when marked input is removed. Our map uses attention itself with the gradient (as in the second paper) and
  composes layers as rollout does; to be compared line by line with our code before Methods are written.
- **jain2019** (full abstract, introduction and discussion). Attention in recurrent text models agrees weakly with other importance measures, and very different
  attention can give the same output. The authors note better agreement without recurrent layers.
- **wiegreffe2019** (full abstract, introduction and conclusion). The claim depends on what counts as an explanation; they propose controls, among them several
  random seeds. *Supports our three seeds.*
- **adebayo2018** (full, appendices as a summary). Some maps do not change when the weights of the model are randomised. *Supports Figure S8d.* Our test
  shuffles the entries of each weight matrix; theirs re-initialises layers from the top down.
- **hooker2019** (abstract, method and conclusion). Removing marked input creates inputs the model never saw; without retraining, a loss can come from that. Many
  methods are no better than random after retraining. *The main limit of our removal tests:* we did not retrain. Our two
  fillings and random sets address it only in part.
- **ravindran2023** (full). Simulated EEG: several common maps stay the same after randomising the model. Attention models were not tested.
- **haufe2014** (abstract, main examples and conclusions). Large weights can sit on channels without the signal of interest, because they cancel noise.
  *Consequence:* we write "electrodes over sensorimotor areas", never "sources".

## 7. Does anything contradict our plan?

1. Accuracy: see section 1. The Introduction must not suggest that decoding the envelope from EEG is new, that ours is the best, or that
   earlier decoders were never made interpretable (kumarasinghe2021).
2. amiri2025 says that higher bands contribute more. Their figure shows one participant and one muscle (page 16), without ICA, with gamma above
   30 Hz. We find beta largest and low gamma small over 12 participants. This belongs in 4.1 as a difference with these reasons.
3. Beta also carries effects of cost, feedback and type of contraction. "Movement state" is our summary, not a law.
4. Muscle artifacts are possible at central electrodes too.
5. **Our beta baseline is short of rest.** It is the second from 2 to 1 s before the hand starts. In 20% of the test lifts it overlaps the previous
   movement and in another 34% it starts less than 1.5 s after it, where the beta rebound is expected. Check on 2026-12-27 (`scripts/beta_baseline.py`,
   table S4): with the 29 to 31 lifts per participant that have a clean baseline, the four largest electrodes are still C4, CP2, C3 and CP1 and the mean drop is
   the same (30.7% against 30.4%), but the match with attention falls from rho 0.218 (p 0.0024) to 0.137 (p 0.0195), and the
   exploratory link with accuracy from rho 0.78 (p 0.003) to 0.62 (p 0.031). Odd and even halves of the lifts, any
   baseline, give rho 0.230 and 0.192, so fewer lifts explain only part of the fall. The user decided to keep the baseline and report the check.

## Added after the review (2026-12-27)
- **pintoneto2026** (abstract, methods start, Table 5 text and part of the discussion). Same dataset, 12 participants, leave one participant out. Classifies
  object weight and surface. EEG alone 0.34 to 0.37 and 0.36 to 0.38 (three classes), EMG 0.712 and 0.584. A classification study: not one of our eight.
- **barachant2015** (README of the winning code of the 2015 Kaggle challenge). Six events per lift, causal filters only, much predictive information at low
  frequencies (low-pass filters from 0.5 to 30 Hz). The Kaggle page itself could not be read, so organiser and dates are not stated in the paper.
- **luciw2014**: 8 of 12 female, age 19 to 35, consent, Ethical Committee at Umea University, ActiCap and BrainAmp; the reference electrode is not named in
  the paper (Supplementary File 1 was not read). Data: figshare 10.6084/m9.figshare.988376.
- **engel2010** (review, read from the user's PDF). Beta is attenuated by voluntary movement and greatest in holding periods after movements (page 157). Proposal:
  beta is stronger when the current state is kept than when a change is expected. Supports the smaller drop in the hold; warns that the drop may end in a long hold.

## Sources of standard formulas (2026-12-27)
hyvarinen1999, kaiser1990, solnik2010, vaswani2017, velickovic2018, huber1964, lin1989, loshchilov2017, loshchilov2019, hoerl1970, brodersen2010, spearman1904,
rubner2000, bonett2000, phipson2010, brown1910, wilcoxon1945, holm1979, nichols2002: cited only as the origin or a standard reference of a formula in Methods. Their
bibliographic data were checked (Crossref, OpenAlex, arXiv); the papers themselves were not read for this project.
