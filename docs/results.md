# Reported results

These tables summarise completed experiments. They were not rerun by the core-code
refactor. Errors are macro MAE in steering-wheel degrees. The original current-angle
and anticipation test results average eight training seeds. The last two sections
are separate, exploratory validation analyses: a training comparison with three
paired seeds per model, and a check on windows with naturally missing frames. See [experiments.md](experiments.md) for the original experiment settings
and statistical qualifications.

## Fixed 0-degree baseline

This baseline predicts 0 degrees for every target, without fitting any parameters.
The values below were computed from archived targets on 2026-11-14, without running
a model. They differ from the best-constant diagnostic, which chose a constant
using evaluation targets, and from the trained single-frame model.

Bins use the absolute ground-truth steering angle. Within each bin, MAE measures
the error on signed angles; for the zero predictor this is simply the mean of
the absolute target angles. Macro MAE is the unweighted mean of the three
nonempty bin MAEs, as implemented in `metrics.macro_mae`. Each angle bin receives
equal weight, so frequent near-straight frames cannot dominate the average.

| Task / horizon | Split | Targets | Macro MAE | [0, 5) MAE | [5, 15) MAE | [15, infinity) MAE |
|---|---|---:|---:|---:|---:|---:|
| Current angle | Validation | 188,961 | 31.179 | 2.372 | 8.331 | 82.835 |
| Current angle | Test | 402,711 | 32.347 | 2.353 | 8.274 | 86.413 |
| Anticipation, 0 s | Validation | 188,318 | 31.247 | 2.372 | 8.325 | 83.043 |
| Anticipation, 0.5 s | Validation | 188,318 | 29.888 | 2.374 | 8.325 | 78.965 |
| Anticipation, 1 s | Validation | 188,318 | 28.562 | 2.371 | 8.310 | 75.003 |
| Anticipation, 2 s | Validation | 188,318 | 26.685 | 2.366 | 8.298 | 69.392 |
| Anticipation, 0 s | Test | 400,457 | 32.303 | 2.353 | 8.270 | 86.284 |
| Anticipation, 0.5 s | Test | 400,457 | 31.067 | 2.358 | 8.278 | 82.564 |
| Anticipation, 1 s | Test | 400,457 | 29.773 | 2.358 | 8.266 | 78.694 |
| Anticipation, 2 s | Test | 400,457 | 27.846 | 2.359 | 8.247 | 72.932 |

All errors are in degrees. The source is the `y` array in the archived
`results/{sparse,anticipation}/pred_lstm_s0_{val,test}.npz` files; anticipation
horizons are read from `horizons`. Raw predictions and targets remain on the
workstation. Anticipation uses targets valid at all four horizons, so its 0 s
baseline differs from the current-angle baseline. The fixed-zero score is
independent of the history-retention mask and training seed.

Model comparisons below use the matching task, split and eligible targets.
Reported reductions are baseline macro MAE minus model macro MAE, calculated
from the displayed three-decimal values. These are descriptive comparisons;
no confidence interval or significance test against the zero baseline was computed.

## Current-angle prediction

Test evaluation completed on 2026-09-25, on 21 sessions in 16 route groups.

| Model | Full history | Keep 50% | Keep 25% |
|---|---:|---:|---:|
| LSTM with elapsed time | 16.000 | 16.020 | 16.315 |
| CfC | 17.702 | 16.665 | 16.459 |
| LTC, 24 integration substeps | 18.857 | 18.965 | 19.376 |
| Transformer, descriptive | 14.906 | 14.998 | 15.312 |

All four models have lower test macro MAE than the fixed-zero baseline of
32.347 degrees at each retention rate. Their reductions relative to zero are:

| Model | Full history | Keep 50% | Keep 25% |
|---|---:|---:|---:|
| LSTM with elapsed time | 16.347 | 16.327 | 16.032 |
| CfC | 14.645 | 15.682 | 15.888 |
| LTC, 24 integration substeps | 13.490 | 13.382 | 12.971 |
| Transformer, descriptive | 17.441 | 17.349 | 17.035 |

For example, full-history Transformer reduces macro MAE from 32.347 to
14.906 degrees and retains a 17.035-degree advantage with 25% history.
The zero predictor has only 2.353 degrees of MAE in the smallest-angle bin but
86.413 degrees in the largest. The macro metric therefore exposes the errors
that an always-straight prediction makes on turns.

The primary CfC-minus-LSTM difference at keep 25% is +0.144 degrees, with a 95%
interval [-0.170, +0.440], inside the specified +/-0.5 degree equivalence bound.
This supports practical equivalence for that comparison, not superiority of CfC.
CfC is worse under full and half history, and LTC is worse across conditions in
the Holm-corrected secondary comparisons. Transformer results are descriptive
because its configuration was selected after seeing validation comparisons.

Validation-only retraining with elapsed times divided by the median frame interval
did not meet the predeclared criterion for a material improvement. That exploratory
check does not establish that time units are irrelevant in general. A fixed-weight
LTC 24-versus-48-substep diagnostic was within 0.1 degree in the checked conditions;
this is not a universal numerical-convergence claim.

## Anticipation

Test evaluation completed on 2026-10-08, using the same 21 sessions and common
target frames valid at all four horizons.

| Model | Retention | 0 s | 0.5 s | 1 s | 2 s |
|---|---|---:|---:|---:|---:|
| Single-frame | No history | 21.770 | 20.600 | 20.761 | 23.370 |
| LSTM | Full | 17.805 | 18.152 | 19.454 | 23.278 |
| LSTM | 50% | 17.857 | 18.221 | 19.511 | 23.278 |
| LSTM | 25% | 18.255 | 18.524 | 19.718 | 23.308 |
| CfC | Full | 19.397 | 19.103 | 20.096 | 23.815 |
| CfC | 50% | 18.423 | 18.578 | 19.770 | 23.644 |
| CfC | 25% | 18.080 | 18.460 | 19.739 | 23.652 |
| LTC | Full | 20.912 | 21.007 | 21.926 | 24.897 |
| LTC | 50% | 21.014 | 20.995 | 21.913 | 24.721 |
| LTC | 25% | 21.324 | 21.115 | 21.962 | 24.707 |
| Transformer | Full | 16.261 | 16.778 | 18.084 | 22.228 |
| Transformer | 50% | 16.325 | 16.784 | 18.066 | 22.222 |
| Transformer | 25% | 16.624 | 16.958 | 18.185 | 22.329 |

Every entry above is lower than its horizon-matched fixed-zero test baseline
(32.303, 31.067, 29.773 and 27.846 degrees). For full-history temporal models
and the single-frame model, the reductions relative to zero are:

| Model | 0 s | 0.5 s | 1 s | 2 s |
|---|---:|---:|---:|---:|
| Single-frame, no history | 10.533 | 10.467 | 9.012 | 4.476 |
| LSTM, full history | 14.498 | 12.915 | 10.319 | 4.568 |
| CfC, full history | 12.906 | 11.964 | 9.677 | 4.031 |
| LTC, full history | 11.391 | 10.060 | 7.847 | 2.949 |
| Transformer, full history | 16.042 | 14.289 | 11.689 | 5.618 |

Full-history Transformer's advantage over zero narrows from 16.042 degrees
at 0 s to 5.618 degrees at 2 s. The zero baseline itself also changes with
the horizon. To isolate the benefit of using history rather than a single
image, the original analysis instead compares LSTM with the trained
single-frame model below.

The history gain, single-frame MAE minus full-history LSTM MAE, is +3.965 degrees
at 0 s and +1.307 degrees at 1 s. The primary difference in gains is -2.658 degrees,
95% interval [-3.577, -1.854]: history helps 1 s anticipation less than current-angle
prediction. At 2 s the gain is +0.092 degrees.

For anticipation, CfC versus LSTM is inconclusive at 1 s after multiple-comparison
correction; this is not evidence of equivalence. LTC is worse and the Transformer
is better in the corresponding secondary comparisons. The extension reused
sessions already tested for current-angle prediction, which limits claims about
an untouched holdout.

## Temporal-module computational cost

**Source check pending:** these values match the archived 2026-09-25 benchmark
record and the 2026-11-14 cost table. Direct verification against
`cost_seed0.json` remains pending: the file is absent from the shared results
directory, and its original location is not readable by the group account.

The recorded benchmark follows the preregistered plan: RTX 5090, float32, TF32
disabled for both matmul and cuDNN, and eager execution with a Python loop over
time steps. It uses `eval()` and `inference_mode()`, with 50 warm-up calls followed
by three rounds of 200 synchronised timed calls per shape. Only the temporal
module is timed; visual encoding, projection, readout, mask generation, disk
access and host/device transfers are excluded.

| History retained | Temporal model | Median latency (ms, batch 1) | Throughput (windows/s, batch 256) |
|---|---|---:|---:|
| 100% | LSTMCell | 0.608 | 417,340 |
| 100% | CfC | 1.682 | 134,403 |
| 100% | LTC | 39.37 | 6,353 |
| 50% | LSTMCell | 0.292 | 540,286 |
| 50% | CfC | 0.796 | 172,507 |
| 50% | LTC | 18.26 | 8,307 |
| 25% | LSTMCell | 0.133 | 810,083 |
| 25% | CfC | 0.353 | 265,065 |
| 25% | LTC | 7.90 | 12,634 |

Inputs have width 64 and come from 30-frame windows. The three seed 0 models
share 256 validation windows and masks generated with seed 7; batch 1 uses the
first window. LSTMCell copies the trained LSTM weights, and LTC uses 24
integration substeps. The actual execution lengths differ from the nominal
retention rates because the masks are sampled and batches are padded:

| History retained | Batch 1 steps | Batch 256 padded steps | Batch 256 mean retained steps |
|---|---:|---:|---:|
| 100% | 30 | 30 | 30.0 |
| 50% | 14 | 23 | 15.5 |
| 25% | 6 | 15 | 8.3 |

In this eager implementation, LSTMCell is fastest and LTC is slowest at every
retention rate. Fewer retained frames reduce latency and increase throughput
for all three. These measurements describe the temporal block on this GPU,
not end-to-end inference or hardware-independent architecture speed. The
separate cuDNN LSTM and compiled CfC/LTC paths are excluded from this table.

## History-dropping training comparison (exploratory validation)

This comparison contains 24 completed current-angle runs: four models, two
training conditions and seeds 0, 1 and 2 in each condition. Random-drop training
samples a history-retention rate for each minibatch; full-history training always
retains the history. Both conditions were evaluated on the same 188,961 validation
windows. The test split was not evaluated. These results are separate from the
eight-seed test results above. The [training protocol](no_drop_training.md)
documents the settings, original source revision and post-run additions.

### Evaluation

Both training conditions use the same checkpoint-selection rule: the lowest
qualifying validation macro MAE averaged over 100%, 50% and 25% history retention.
Selection uses one fixed mask, seed 7, at each sparse retention rate. Training
stops after eight epochs without a score decrease greater than 1e-6 degrees,
with a maximum of 60 epochs.

Final scoring evaluates the selected checkpoint once at 100% retention and with
five masks at each sparse rate, using seeds 7, 1007, 2007, 3007 and 4007. Scores
are averaged across masks within a training seed before averaging the three
training seeds. Retention is the probability of keeping each history frame;
the current frame is always retained. Macro MAE averages the MAEs of the nonempty
absolute-angle bins [0, 5), [5, 15) and [15, infinity) degrees with equal weight.

The primary retention condition for this exploratory comparison is 25%; 50% and
100% are secondary conditions. In the tables, delta is full-history training
minus random-drop training. A positive delta means random-drop training had
lower validation macro MAE under the specified learning-rate settings. All
paired training-condition differences in the tables are computed before rounding.

### Mean validation macro MAE

| Model | History retained | Random-drop training (degrees) | Full-history training (degrees) | Delta (degrees) |
|---|---:|---:|---:|---:|
| LSTM | 100% | 15.178 | 14.994 | -0.184 |
| LSTM | 50% | 15.283 | 15.666 | +0.382 |
| LSTM | 25% | 15.706 | 17.104 | +1.398 |
| CfC | 100% | 17.851 | 17.643 | -0.208 |
| CfC | 50% | 16.575 | 18.279 | +1.704 |
| CfC | 25% | 16.360 | 20.999 | +4.639 |
| LTC | 100% | 19.099 | 19.896 | +0.797 |
| LTC | 50% | 19.199 | 21.554 | +2.355 |
| LTC | 25% | 19.631 | 23.569 | +3.938 |
| Transformer | 100% | 14.744 | 15.040 | +0.296 |
| Transformer | 50% | 14.861 | 15.283 | +0.423 |
| Transformer | 25% | 15.218 | 15.933 | +0.715 |

Both training conditions have lower mean macro MAE than the current-angle
validation zero baseline of 31.179 degrees in all listed conditions. Even the
largest mean error, 23.569 degrees for full-history-trained LTC evaluated at
25% retention, is 7.610 degrees below the zero baseline. This uses the validation
baseline; the 32.347-degree test baseline belongs to the original test results above.

### Paired differences by training seed

| Model | History retained | Seed 0 delta (degrees) | Seed 1 delta (degrees) | Seed 2 delta (degrees) |
|---|---:|---:|---:|---:|
| LSTM | 100% | +0.017 | -0.135 | -0.435 |
| LSTM | 50% | +0.559 | +0.537 | +0.051 |
| LSTM | 25% | +1.620 | +1.750 | +0.824 |
| CfC | 100% | -0.247 | -0.153 | -0.222 |
| CfC | 50% | +1.517 | +1.753 | +1.842 |
| CfC | 25% | +4.252 | +4.582 | +5.083 |
| LTC | 100% | +3.417 | -0.627 | -0.399 |
| LTC | 50% | +4.715 | +1.506 | +0.843 |
| LTC | 25% | +6.181 | +3.093 | +2.541 |
| Transformer | 100% | +0.642 | +0.296 | -0.050 |
| Transformer | 50% | +0.812 | +0.390 | +0.067 |
| Transformer | 25% | +1.216 | +0.606 | +0.322 |

### Error increase from 100% to 25% retention

Each increase is macro MAE at 25% retention minus macro MAE at 100%, averaged
over the three seeds. A negative value means the error decreased. The final
column compares those increases between the two training conditions.

| Model | Random-drop training (degrees) | Full-history training (degrees) | Full minus random (degrees) |
|---|---:|---:|---:|
| LSTM | +0.528 | +2.110 | +1.582 |
| CfC | -1.491 | +3.356 | +4.847 |
| LTC | +0.532 | +3.673 | +3.141 |
| Transformer | +0.474 | +0.893 | +0.419 |

### Interpretation and limitations

At 25% retention, random-drop training reduced mean validation macro MAE by
1.398 degrees for LSTM, 4.639 for CfC, 3.938 for LTC and 0.715 for Transformer.
It had lower error in all 12 same-seed model comparisons at 25% retention and
also in all 12 at 50% retention.

At 100% retention, random-drop training was slightly worse on average for LSTM
(MAE higher by 0.184 degrees) and CfC (higher by 0.208 degrees). LSTM favoured
full-history training in two of three seeds, and CfC in all three. LTC's mean
improvement of 0.797 degrees was driven by seed 0, which improved by 3.417 degrees;
seeds 1 and 2 instead became worse by 0.627 and 0.399 degrees. Transformer improved
by 0.296 degrees on average, but its seed 2 result was slightly worse. Random-drop
training was therefore not uniformly better across retention rates or seeds.

Both conditions reused learning rates selected under random-drop training in the
original experiments: LSTM and Transformer 3e-4, CfC 1e-4 and LTC 1e-3.
Full-history training was not tuned independently, and no additional learning-rate
sweep was performed for this comparison. Differences may partly depend on that
choice, so these results compare the policies under fixed settings rather than
their best performance after separate tuning.

This is a three-seed exploratory validation comparison. No confidence intervals,
p-values or formal equivalence tests were computed for it. The original study's
0.5-degree margin is only a reference scale here; neither a small mean difference
nor three same-sign paired differences establishes statistical significance or
equivalence. The observed validation differences do not establish a test-set
improvement.

## Windows with naturally missing frames (exploratory validation)

Some windows already have missing frames in the original recordings: somewhere in
the 30-frame window, two neighbouring frames are more than 0.2 s apart. The main
evaluation leaves these windows out. This check scores them separately, using the
eight-seed current-angle checkpoints with full history, so no frames are dropped
on top of the real gaps. It uses the validation split only and was run after the
test split was sealed; the test split was not evaluated. It is exploratory. The
[plan](natural_gap_plan.md) was written before the run.

The validation split has 188,961 ordinary windows and 1,855 windows with missing
frames, about 1%. The windows with missing frames come from only 5 of the 7
validation route groups, and in every one of them the largest gap is between 0.2
and 0.5 s. Before scoring, each model's restored checkpoint reproduced its stored
validation predictions on one session to within 3.85e-4 degrees.

| Model (learning rate) | Missing-frame windows | Ordinary windows | Missing-frame minus reweighted ordinary | All windows minus ordinary |
|---|---:|---:|---:|---:|
| LSTM (3e-4) | 15.96 ± 0.73 | 15.44 ± 0.20 | +2.37 [-2.58, +6.45] | -0.001 [-0.076, +0.117] |
| CfC (1e-4) | 16.74 ± 0.73 | 17.42 ± 0.41 | +1.47 [-4.31, +5.00] | -0.019 [-0.096, +0.084] |
| LTC (1e-3) | 15.55 ± 1.42 | 18.55 ± 0.67 | -0.75 [-4.98, +1.18] | -0.059 [-0.122, -0.005] |
| Transformer (3e-4) | 15.46 ± 0.49 | 14.76 ± 0.24 | +2.40 [-1.39, +5.29] | -0.000 [-0.051, +0.068] |

Scores are macro MAE in degrees, the mean ± standard deviation over the eight
seeds. Brackets are 95% intervals from resampling whole route groups (2,000
draws). "Reweighted ordinary" gives the ordinary windows the same speed mix as the
missing-frame windows within each angle bin. "All windows minus ordinary" is how
much the reported score would change if the missing-frame windows were kept.

Leaving these windows out did not make the reported score look better: adding them
back changes it by at most 0.06 degrees for every model, because they are so few.
Whether real missing frames make the error larger is unclear, since every interval
in the reweighted comparison includes zero. The model order also differs: LTC is
last on ordinary windows but second on missing-frame windows. We do not read
anything into this, because LTC's score on those windows varies the most between
seeds (standard deviation 1.42 degrees).

The check covers only 5 route groups and gaps of at most 0.5 s, so it says nothing
about longer interruptions. The Transformer results stay descriptive, as above.
