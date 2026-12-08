# Steering prediction with missing history frames

CSC413 project code for LSTM with elapsed-time input, CfC, LTC and a causal
Transformer. A single-frame MLP provides a no-history baseline. Inputs are
precomputed visual features and camera timestamps; outputs are steering-wheel
angles in degrees, for the current frame or at 0, 0.5, 1 and 2 seconds ahead.

The reported results were produced with the original scripts in
[`experiments/`](experiments/). For a single run, [`training.py`](training.py)
and [`inference.py`](inference.py) provide equivalent training and prediction
interfaces with a simpler checkpoint format.

The final model is the Transformer for current-angle prediction, with learning
rate 3e-4. We fixed this setting only after we had seen the validation results of
the other models, so its comparisons with those models are descriptive, not
confirmatory.

## Installation

Use Python 3.10 or newer. Install a PyTorch build for your platform, then:

```console
python -m pip install -r requirements.txt
```

Run the examples from this directory. The numerical reference for CfC and the
LTC cell both use `ncps==1.0.1`.

## Model architecture

![Steering prediction architecture. The four temporal models support both tasks. The single-frame MLP is used only for anticipation.](figures/architecture.svg)

Each model is trained separately for its task. Frame times come from the
original timestamps after history sampling. LSTM takes elapsed time as an
extra input, CfC uses it in its gate, and LTC integrates each interval in
24 substeps. The Transformer encodes time relative to the current frame.

### Trainable parameters

| Model | Model block | Input projection | Current-angle total | Anticipation total |
|---|---:|---:|---:|---:|
| LSTM | 33,536 | 98,368 | 131,969 | 132,164 |
| CfC | 33,024 | 98,368 | 131,457 | 131,652 |
| LTC | 33,216 | 98,368 | 131,649 | 131,844 |
| Transformer | 33,472 | 98,368 | 131,905 | 132,100 |
| Single-frame MLP | 33,088 | 98,368 | — | 131,716 |

Totals include the model block, input projection and linear readout. The
readout has 65 parameters for the current angle and 260 for anticipation.
The counts exclude the frozen DINOv2 encoder and LTC's 8,192 frozen mask
entries. The single-frame baseline was used only for anticipation.

## Data

We use the [Honda Research Institute Driving Dataset (HDD)](https://usa.honda-ri.com/hdd),
104 hours of driving in the San Francisco Bay Area, released for non-commercial
use to approved university requesters. Models see only frozen visual features and
camera timestamps; steering-wheel angles are the targets, vehicle speed filters the
targets, and GPS is used only to build the split and the route groups. Recordings,
features, the split manifest and weights are not in this repository.

**Sessions.** Of 137 sessions, 5 have no GPS, 4 have invalid GPS and 1 mixes frame
rates. A further 33 candidate validation or test sessions failed the camera/CAN
synchronisation check and were dropped. The remaining 94 sessions are used.

**Split.** Whole sessions are held out. Validation and test sessions were chosen by
a deterministic greedy search on 1 Hz GPS tracks that minimises their spatial overlap
with the remaining sessions; no labels or model outputs were used. Route groups,
sessions whose GPS tracks overlap, were formed afterwards and serve only as
resampling units in the statistics, so one group can span several splits. The largest
group has 56 training, 2 validation and 4 test sessions. Of all recorded frames,
21.3% in validation but only 6.7% in test lie within 50 m of a training track, so
validation scores may be optimistic, while test scores mostly reflect roads not
driven in training.

| | Train | Validation | Test |
|---|---:|---:|---:|
| Sessions | 65 | 8 | 21 |
| Route groups | 7 | 7 | 16 |
| Driving time (h) | 34.87 | 5.32 | 11.01 |
| Current-angle target frames | 1,223,312 | 188,961 | 402,711 |
| \|angle\| < 5° | 61.4% | 59.0% | 62.0% |
| 5° ≤ \|angle\| < 15° | 21.3% | 22.8% | 22.9% |
| \|angle\| ≥ 15° | 17.3% | 18.2% | 15.2% |

Driving time counts 1 Hz GPS samples with GPS speed above 3 m/s and a valid steering
label. Angle shares use absolute steering-wheel angles of the target frames.

**Features and targets.** Each frame is resized to 392 × 224 and encoded by a frozen
DINOv2 ViT-B/14; its CLS token and mean patch token give a 1536-dimensional feature,
cached at 10 Hz. A target frame needs a valid steering angle, speed above 3 m/s and a
complete 30-frame window in the same session whose intervals are all positive and at
most 0.2 s. Among frames with valid angle and speed, 38%, 34% and 44% are at or below
3 m/s in train, validation and test. Windows with a real gap above 0.2 s (about 1.5%
in train and 1.0% in validation and test) are excluded from all main experiments.
Only the validation ones were scored, in an
[exploratory check](docs/results.md#windows-with-naturally-missing-frames-exploratory-validation);
the test windows with gaps were never evaluated.
Anticipation keeps only targets valid at all four horizons, which leaves 400,457 test
frames.

See [docs/data.md](docs/data.md) for the cache format,
[docs/experiments.md](docs/experiments.md) for the split, and
[`preprocessing/`](preprocessing/), [`scripts/data_stats.py`](scripts/data_stats.py)
and [`scripts/data_summary.py`](scripts/data_summary.py) for the code that produced
these numbers and the data-distribution figure.

## Train one model

Prepare the cache described in [docs/data.md](docs/data.md). Replace the paths
below with local paths to licensed data and an output directory.

```python
from data import FeatureCache
from training import TrainConfig, fit

cache = "/path/to/features"
train = FeatureCache(cache, "train", device="cpu")
val = FeatureCache(cache, "val", device="cpu")

checkpoint = fit(
    "lstm",  # lstm, cfc, ltc, transformer, or single_frame
    train,
    val,
    config=TrainConfig(lr=3e-4, seed=0),
    checkpoint_path="/path/to/outputs/lstm.pt",
)
print(checkpoint["best_epoch"], checkpoint["best_score"])
```

Use `device="cuda"` for both datasets to train on a CUDA device. For anticipation,
set `task="anticipation"` on both datasets; the same call then trains a four-output
readout. The temporal architecture is unchanged. Training uses mixed history
retention rates, standardised targets, AdamW and validation-based early stopping.
`fit` accepts only the train and validation splits. It saves the best model and
its normalisation/configuration; it does not save a resumable optimiser state.

## Infer from a checkpoint

```python
from inference import Predictor

predictor = Predictor("/path/to/outputs/lstm.pt", device="cpu")

# Supply actual feature windows and their original timestamps from your input pipeline.
# features: (batch, time, feature_dim), float; times: (batch, time), seconds.
angles = predictor.predict(features, times)
print(angles.shape)  # (batch,) for current angles, (batch, 4) for anticipation

# Optional controlled removal of history; the current frame is always retained.
sparse_angles = predictor.predict(features, times, keep=0.25, mask_seed=7)
```

Inference needs no steering labels, speed or data split. To predict a whole
prepared split, use `FeatureCache.batches()` in your own driver and keep the same
batch order as `FeatureCache.labels()` when scoring.

## Hyperparameter tuning

For each model and task, the original learning-rate search tried `1e-3`, `3e-4`,
`1e-4` and `3e-5` at seed 0. Each candidate was ranked by its best validation
checkpoint. Temporal models used mean macro MAE across 100%, 50% and 25%
history retention, with one fixed mask (seed 7) per sparse condition. Anticipation
selection also averaged the 0.5, 1 and 2 s outputs. The single-frame model used
only the current image, so it had no history-dropping augmentation. Final model
results use eight training seeds, 0–7. Final scoring averages five masks per
sparse condition before averaging seeds. Test scores were not used for selection.

Temporal width 64 kept the model blocks similar in parameter count. The
30-frame window and batch size 256 were fixed across temporal models to keep
the input context and training protocol consistent; they were not tuned.
Validation checks and later explorations addressed three other settings:

- LTC was retrained and retuned at 24 integration substeps after a fixed-weight
  check found a 0.398-degree change in sparse-history macro MAE
  between 6 and 24 substeps, above the 0.1-degree threshold. The
  [diagnostic results](docs/results.md#ltc-integration-substeps) distinguish this
  from the later 24-versus-48 check, which stayed within 0.1 degree.
- Normalising elapsed times by the median frame interval did not meet the
  specified improvement criterion. Reported recurrent models keep elapsed times
  in seconds.
- A separate Transformer comparison found lower validation error with real
  relative-time encoding: full-history macro MAE was 14.762 degrees, versus
  15.522 for compacted frame indices and 15.869 without time encoding. Most of
  the advantage was already present with full history; the index variant's
  extra error increase from full history to 25% retention was only 0.087 degrees.
  The [time-encoding comparison](docs/results.md#transformer-time-encoding)
  therefore does not attribute the overall advantage to recovering missing-frame
  intervals.

See [experiment settings](docs/experiments.md#training) for the selected learning
rates, early stopping and commands, and [model definitions](docs/models.md) for
the time inputs. Each model trains its own projection and readout weights.

## Training curves

These curves show the final Transformer runs at the selected learning rate:
`3e-4` for current-angle prediction and `1e-4` for anticipation. Seed 0 is blue;
seeds 1–7 are gray. The circle marks seed 0's selected checkpoint.

![Transformer current-angle training loss and validation selection score.](figures/transformer_current_training.png)

![Transformer anticipation training loss and validation selection score.](figures/transformer_anticipation_training.png)

The left panels show minibatch-averaged MSE on standardised targets. The right
panels show validation macro MAE in degrees, averaged over 100%, 50% and 25%
history retention. Anticipation training includes all four outputs; its validation
selection score averages only the 0.5, 1 and 2 s horizons. Lines use the recorded
epochs without smoothing or averaging across seeds.

See [curve sources and plotting instructions](docs/training_curves.md) for metric
details and vector figures. The [LSTM reproduction check](docs/lstm_reproduction.md)
documents the separate investigation of the 0.36-degree validation difference.

## Results

Macro MAE averages errors equally across three absolute target-angle bins:
`[0,5)`, `[5,15)` and `[15,infinity)` degrees. This prevents frequent near-straight
frames from dominating the score. The fixed 0-degree baseline predicts zero for
every target. Current-angle test scores below are in steering-wheel degrees
and average eight seeds for each trained model; lower is better.

| Model | Full history | Keep 50% | Keep 25% |
|---|---:|---:|---:|
| Fixed 0-degree baseline | 32.347 | 32.347 | 32.347 |
| LSTM with elapsed time | 16.000 | 16.020 | 16.315 |
| CfC | 17.702 | 16.665 | 16.459 |
| LTC, 24 integration substeps | 18.857 | 18.965 | 19.376 |
| Transformer | 14.906 | 14.998 | 15.312 |

All four models improve on the zero baseline at every retention rate. At 25%
retention, the primary CfC-minus-LSTM difference is 0.144 degrees, with a 95%
interval of [-0.170, 0.440], within the specified +/-0.5-degree equivalence bound.
Transformer has the lowest mean errors here; this comparison is descriptive
because its configuration was set after the other models' validation results.
For anticipation at 2 s, full-history Transformer scores 22.228 degrees versus
the horizon-matched zero baseline of 27.846 degrees.

In the separate 24-run validation comparison, random-drop training improved
sparse-history scores for all four models. When evaluated with full history,
the LSTM and CfC models trained with random dropping were slightly worse on
average than those trained with full history, by 0.184 and 0.208 degrees.
Random-drop training's mean benefit for LTC at full history was driven by seed 0.
Both training policies reused learning rates selected under random dropping;
full-history training was not tuned independently.

The [post-hoc angle and speed breakdown](docs/results.md#error-by-target-angle-and-speed-post-hoc-test-description)
helps explain the size of these errors. Near-straight targets (below 5 degrees)
make up 61.95% of the test set, and all four models have higher MAE there than
predicting zero. Their benefit comes mainly from turns: at angles of at least
15 degrees, full-history Transformer reduces MAE from the zero baseline's
86.413 to 33.863 degrees. That angle bin contains only 15.18% of targets but
contributes 75.72% of Transformer's macro MAE, so a substantial macro
MAE remains despite the improvement. Errors also concentrate at speeds between
3 and 10 m/s, where most large turns occur; this overlap does not establish a
separate causal effect of speed.

See [reported results](docs/results.md) for all horizons, the validation-only
training comparison, baseline comparisons, computational cost and statistical
qualifications.

## Success and Failure Examples

To better understand model behaviour beyond aggregate evaluation
metrics, we examine the test-set predictions of the full-history
Transformer trained with seed 0.

### Segment Selection

Each segment covers 15 seconds and contains at least 100
eligible target frames.

- A turning frame is defined as a frame with an absolute
  ground-truth steering-wheel angle of at least 15°.
- A segment is classified as containing turns if at least
  20% of its target frames are turning frames.
- Segment performance is evaluated using ordinary mean
  absolute error (MAE), rather than the macro MAE used
  in the main experiments.

A total of 2,412 segments were identified, including 688
segments containing turns. The median segment MAE is 5.724°,
and the 95th percentile is 23.466°.

The following examples are selected using predefined
selection rules rather than manual inspection:

- **Success:** The segment with the lowest MAE among
  segments containing turns.
- **Extreme failure:** The segment with the highest MAE
  among all eligible segments.
- **95th percentile example:** The segment whose MAE is
  closest to the 95th percentile of all segment MAEs.

### Selected Examples

| Metric | Success | Extreme Failure | 95th Percentile Example |
|---|---:|---:|---:|
| Segment MAE (°) | 2.129 | 135.502 | 23.464 |
| Mean vehicle speed (m/s) | 11.7 | 4.4 | 5.4 |
| Proportion of turning frames | 52% | 74% | 40% |
| Maximum absolute target angle (°) | 27.7 | 253.5 | 261.7 |
| Steering direction agreement during turns | 100% | 28.8% | 90% |
| Predicted-to-ground-truth magnitude ratio | 0.940 | 0.758 | 0.659 |
| Maximum interval between eligible target frames (s) | 0.10 | 0.10 | 1.79 |

The magnitude ratio is calculated by dividing the mean
absolute predicted steering-wheel angle by the mean absolute
ground-truth steering-wheel angle over turning frames.
It is a dimensionless ratio rather than a percentage.

Segment MAE weights eligible target frames equally, whereas
macro MAE weights the three steering-angle ranges equally.
Therefore, the segment MAE values reported here should not
be directly compared with the macro MAE values from the
main experiments.

### Observations

- **Success:** The predicted steering direction agrees
  with the ground truth in 100% of turning frames.
  The predicted-to-ground-truth magnitude ratio is 0.940,
  with a segment MAE of 2.129°.

- **Extreme failure:** This segment involves relatively
  low vehicle speed and large steering-wheel angles.
  The predicted steering direction agrees with the ground
  truth in only 28.8% of turning frames, resulting in
  substantial prediction errors.

- **95th percentile example:** The predicted steering
  direction agrees with the ground truth in 90% of turning
  frames, but the magnitude ratio of 0.659 indicates an
  underestimation of steering magnitude. The maximum interval
  between eligible target frames is 1.79 seconds, indicating
  that the evaluated target frames are not fully continuous.

These examples illustrate that aggregate evaluation metrics
can conceal substantial errors in individual driving segments.
The selected failure cases highlight potential difficulties
during low-speed manoeuvres involving large steering-wheel
angles. However, these examples alone do not establish the
general causes of prediction failures.

### Reproducibility and Data Access

The example selection procedure is implemented in
[`scripts/pick_examples.py`](scripts/pick_examples.py).

Due to data-access and privacy restrictions, individual
driving images and session identifiers are not publicly
distributed. Only aggregated example statistics are presented.
The inclusion of additional visual examples is subject to
confirmation of the applicable data-sharing permissions.

## Layout

- `models/cfc.py`: handwritten CfC cell and sequence wrapper.
- `models/steering.py`: shared projection/readout, temporal models and history masking.
- `data.py`: feature-cache loading and current/future target construction.
- `training.py`: train one configuration and select its best validation weights.
- `inference.py`: restore the model and return predictions in degrees.
- `metrics.py`: the macro MAE used for checkpoint selection.
- `experiments/`: original training, evaluation, statistical analysis and timing scripts,
  and the evaluation of windows with naturally missing frames (`natural_gap_eval.py`).
- `scripts/`: analysis of finished runs: test-set examples (`pick_examples.py`), data
  statistics (`data_stats.py`) and the history-dropping comparison
  (`run_history_comparison.py`). They read the licensed data and write their output
  outside the repository; none of their output is committed. The committed figures in
  `figures/` contain no driving data.
- `docs/`: [input format](docs/data.md), [architectures](docs/models.md),
  [experiment settings](docs/experiments.md), [reported results](docs/results.md) and the
  [natural missing-frame plan](docs/natural_gap_plan.md).

## Verification

```console
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

Tests use synthetic inputs. They check the CfC equations and reference outputs,
model parameter counts, causal attention, timestamp handling, labels, training
and checkpoint inference. No driving data or GPU is needed.

The Honda HDD videos, CAN records, feature caches, split manifest and trained
weights are not distributed here. The experiment scripts take frozen features
in the [documented cache format](docs/data.md). See
[docs/experiments.md](docs/experiments.md) for the scripts and settings used
to produce the reported results and the data needed to reproduce them.

## Ethics

- **Not a control system.** The models predict recorded human steering offline. A low
  macro MAE does not show that a model is safe to drive with, and macro MAE does not
  measure safety-critical failures directly. The worst test segment in
  [Success and Failure Examples](#success-and-failure-examples) has an MAE of 135.502°,
  with the predicted direction matching the driver in only 28.8% of turning frames.
- **Imitation and region.** The models imitate recorded drivers, including their
  mistakes and local habits, and all recordings come from one region. 56 of the 65
  training sessions fall in one route group, and validation lies closer to the training
  routes than test, so validation scores may be optimistic.
- **Privacy.** Recordings can show pedestrians and licence plates without the consent of
  the people involved, and GPS tracks can reveal travel patterns. Session identifiers,
  frames, per-frame predictions and GPS tracks stay on the project server under
  restricted access; this repository holds code and aggregate results only.
- **Licence.** HDD is used under its data-use agreement. Recordings, extracted
  features and trained weights are not distributed, because frozen image features may
  still carry identifying information.

## Authors

**Jizheng Huang**
- Built the HDD pipeline: preprocessing, the synchronization check, DINOv2 feature extraction and the session split.
- Implemented the models, wrote the preregistration, and ran training and test evaluation for the missing-history and steering-anticipation experiments.
- Reviewed and merged pull requests #1–#10 and checked the numbers in the result tables and reproduction instructions.
- Maintained the shared server account, read-only data access and GPU scheduling, fixed teammates' environment problems, and shared the timing and LTC-check results.
- Exported the training-curve data used for the Transformer training curves (report Figure 3).
- Reviewed three rounds of report drafts.

**Xurui Zhang**
- Checked the format of the data-loading interface (PR #1) and the route-group overlap across splits, and corrected an error in the split documentation.
- Produced the data statistics and report Figure 1 (`scripts/data_summary.py`), and selected and summarized the test-set success and failure examples.
- Ran the natural-gap evaluation and an independent LSTM reproduction, which did not reach the 0.1° agreement target; the cause of the difference is unresolved.
- Wrote the report's Abstract, Introduction, Data, Ethical Considerations and Conclusion, and the README's Data, Success and Failure Examples, Ethics and Authors sections.

**Haoyang Yu**
- Organized the training and inference interfaces, the reproduction instructions, the architecture figure (report Figure 2) and the parameter table.
- Ran the 24 training/validation-only runs comparing training with and without history dropping.
- Plotted the Transformer training curves from Jizheng Huang's exported logs, and compiled the computational-cost table from his timing runs.
- Computed the 0° baseline and the angle- and speed-binned error analysis from saved test predictions.
- Wrote Background and Related Work, Model Architecture, Results, Discussion and Limitations.
