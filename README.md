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
