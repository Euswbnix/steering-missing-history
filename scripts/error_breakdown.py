r"""Describe saved current-angle test errors by target angle and speed.

Reads metadata and the 32 original prediction archives; never trains a model or
loads a checkpoint. Target ordering comes directly from pick_examples.targets.
Only aggregate counts, error statistics and source hashes are exported.

    python scripts/error_breakdown.py \
        --cache /srv/csc413/hdd/cache/dinov2_10hz \
        --results-dir /srv/csc413/hdd/results/sparse \
        --out ~/workspace/error-breakdown-summary
"""

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

if __package__:
    from . import pick_examples
else:
    import pick_examples


MODELS = ("lstm", "cfc", "ltc", "transformer")
SEEDS = tuple(range(8))
CONDITIONS = (("keep_1", ("k1_m0",)),
              ("keep_0.5", tuple(f"k0.5_m{i}" for i in range(5))),
              ("keep_0.25", tuple(f"k0.25_m{i}" for i in range(5))))
ANGLE_BINS = ("[0,5)", "[5,15)", "[15,inf)")
SPEED_BINS = ("(3,10)", "[10,20)", "[20,inf)")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def check_output_path(path):
    path = Path(path).resolve()
    if path.exists():
        raise ValueError("output path already exists; choose a new directory")
    for parent in (path, *path.parents):
        if (parent / ".git").exists():
            raise ValueError("output must be outside every Git working tree")
    return path


def rebuild_targets(cache):
    """Keep identifiers in memory for alignment checks, never in the output."""
    cache = Path(cache)
    items = pick_examples.targets(str(cache), "test")
    if not items:
        raise ValueError("the cache contains no eligible test targets")
    index = json.loads((cache / "index.json").read_text())
    y = np.concatenate([it["y"] for it in items])
    speed = np.concatenate([it["speed"] for it in items])
    session = np.concatenate([np.repeat(it["session"], len(it["y"])) for it in items])
    cluster = np.concatenate([np.repeat(index["sessions"][it["session"]]["cluster"],
                                       len(it["y"])) for it in items])
    if y.ndim != 1 or speed.shape != y.shape:
        raise ValueError("rebuilt targets and speeds have inconsistent shapes")
    if not np.isfinite(y).all() or not np.isfinite(speed).all() or not (speed > 3).all():
        raise ValueError("rebuilt targets violate the finite-angle/speed > 3 rule")
    if not all(np.isfinite(it["t"]).all() for it in items):
        raise ValueError("rebuilt target timestamps are non-finite")
    # Metadata contents are fingerprinted without exporting session names.
    metadata_hash = hashlib.sha256()
    for it in items:
        metadata_hash.update(bytes.fromhex(sha256(cache / f'{it["session"]}.meta.npy')))
    provenance = dict(index_sha256=sha256(cache / "index.json"),
                      selected_metadata_sha256=metadata_hash.hexdigest(),
                      contributing_sessions=len(items),
                      contributing_route_groups=int(len(np.unique(cluster))))
    return y, speed, session, cluster, provenance


def cell_counts(y, speed):
    """Flatten a 3-angle by 3-speed grid, using left-closed internal edges."""
    y, speed = np.asarray(y), np.asarray(speed)
    if y.ndim != 1 or speed.shape != y.shape or not len(y):
        raise ValueError("angle and speed must be matching nonempty vectors")
    if not np.isfinite(y).all() or not np.isfinite(speed).all() or not (speed > 3).all():
        raise ValueError("angle and speed must be finite, with speed > 3 m/s")
    cells = 3 * np.digitize(np.abs(y), (5, 15)) + np.digitize(speed, (10, 20))
    counts = np.bincount(cells, minlength=9).reshape(3, 3)
    return cells, counts


def error_sums(prediction, y, cells):
    prediction = np.asarray(prediction)
    if prediction.shape != y.shape or prediction.ndim != 1:
        raise ValueError("prediction must match the one-dimensional target shape")
    if prediction.dtype.kind not in "fiu":
        raise ValueError("prediction must contain real numeric values")
    if not np.isfinite(prediction).all():
        raise ValueError("prediction contains non-finite values")
    error = np.abs(prediction.astype(np.float64) - y.astype(np.float64))
    return np.bincount(cells, weights=error, minlength=9).reshape(3, 3)


def divide(numerator, denominator):
    return np.divide(numerator, denominator, out=np.full(np.shape(numerator), np.nan),
                     where=np.asarray(denominator) > 0)


def measures(sums, counts):
    """Additive contributions refer to the complete target population."""
    angle_counts = counts.sum(axis=1)
    active = angle_counts > 0
    angle_mae = divide(sums.sum(axis=1), angle_counts)
    # Each nonempty angle bin has equal macro weight, irrespective of its size.
    macro_cells = np.zeros((3, 3), dtype=np.float64)
    macro_cells[active] = sums[active] / angle_counts[active, None] / active.sum()
    ordinary_cells = sums / counts.sum()
    error_total = sums.sum()
    error_share = divide(sums, np.full((3, 3), error_total))
    return dict(
        macro_mae_deg=float(angle_mae[active].mean()),
        ordinary_mae_deg=float(error_total / counts.sum()),
        angle_mae_deg=angle_mae,
        speed_mae_deg=divide(sums.sum(axis=0), counts.sum(axis=0)),
        cell_mae_deg=divide(sums, counts),
        angle_ordinary_contribution_deg=ordinary_cells.sum(axis=1),
        speed_ordinary_contribution_deg=ordinary_cells.sum(axis=0),
        cell_ordinary_contribution_deg=ordinary_cells,
        angle_macro_contribution_deg=macro_cells.sum(axis=1),
        speed_macro_contribution_deg=macro_cells.sum(axis=0),
        cell_macro_contribution_deg=macro_cells,
        angle_absolute_error_share=error_share.sum(axis=1),
        speed_absolute_error_share=error_share.sum(axis=0),
        cell_absolute_error_share=error_share,
    )


def serializable(value):
    if isinstance(value, np.ndarray):
        return serializable(value.tolist())
    if isinstance(value, (list, tuple)):
        return [serializable(v) for v in value]
    if isinstance(value, dict):
        return {k: serializable(v) for k, v in value.items()}
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, np.integer):
        return int(value)
    return value


def summarize_seeds(seed_sums, counts):
    """Seed inputs already average absolute-error sums over their masks."""
    point = measures(np.mean(seed_sums, axis=0), counts)
    per_seed = [measures(s, counts) for s in seed_sums]
    # Shares use pooled mean error mass; all MAEs/contributions are seed means.
    sd = {k: np.std([r[k] for r in per_seed], axis=0, ddof=1)
          for k in point if not k.endswith("_share")}
    return serializable(dict(mean=point, seed_sd=sd,
                             per_seed=[dict(seed=s, macro_mae_deg=r["macro_mae_deg"],
                                            ordinary_mae_deg=r["ordinary_mae_deg"])
                                       for s, r in zip(SEEDS, per_seed)]))


def check_archive(z, y, session, cluster, filename):
    required = {"y", "session", "cluster"}
    prediction_keys = {key for _, keys in CONDITIONS for key in keys}
    if not required.issubset(z.files) or {k for k in z.files if k.startswith("k")} != prediction_keys:
        raise ValueError(f"{filename}: expected target/session/cluster arrays and all 11 prediction keys")
    for key, expected in (("y", y), ("session", session), ("cluster", cluster)):
        actual = z[key]
        if actual.shape != expected.shape or not np.array_equal(actual, expected):
            raise ValueError(f"{filename}: {key} does not exactly match rebuilt target order")
    if not np.isfinite(z["y"]).all():
        raise ValueError(f"{filename}: target contains non-finite values")


def analyse(cache, results_dir):
    y, speed, session, cluster, provenance = rebuild_targets(cache)
    cells, counts = cell_counts(y, speed)
    expected = [Path(results_dir) / f"pred_{model}_s{seed}_test.npz"
                for model in MODELS for seed in SEEDS]
    missing = [p.name for p in expected if not p.is_file()]
    if missing:
        raise ValueError("missing expected prediction files: " + ", ".join(missing))
    models, files = {}, []
    for model in MODELS:
        by_keep = {keep: [] for keep, _ in CONDITIONS}
        for seed in SEEDS:
            path = Path(results_dir) / f"pred_{model}_s{seed}_test.npz"
            with np.load(path, allow_pickle=False) as z:
                check_archive(z, y, session, cluster, path.name)
                for keep, keys in CONDITIONS:
                    # Average scores after taking absolute errors, not predictions.
                    mask_sums = [error_sums(z[key], y, cells) for key in keys]
                    by_keep[keep].append(np.mean(mask_sums, axis=0))
            files.append(dict(filename=path.name, sha256=sha256(path)))
        models[model] = {keep: summarize_seeds(sums, counts) for keep, sums in by_keep.items()}
    population = dict(targets=len(y), angle_bins_deg=list(ANGLE_BINS),
                      speed_bins_mps=list(SPEED_BINS), cell_counts=counts,
                      angle_counts=counts.sum(axis=1), speed_counts=counts.sum(axis=0),
                      angle_target_share=counts.sum(axis=1) / len(y),
                      speed_target_share=counts.sum(axis=0) / len(y))
    provenance.update(prediction_files=files,
                      target_builder_sha256=sha256(pick_examples.__file__),
                      analysis_script_sha256=sha256(__file__))
    return serializable(dict(
        analysis="Post-hoc descriptive analysis of saved current-angle test predictions",
        population=population,
        settings=dict(models=list(MODELS), seeds=list(SEEDS), split="test", steps=30,
                      max_step_s=0.2, min_speed_exclusive_mps=3.0,
                      prediction_keys={keep: list(keys) for keep, keys in CONDITIONS},
                      target_alignment="Exact y, session and cluster equality to rebuilt targets",
                      aggregation="Absolute errors, then mean over masks within seed, then mean over eight seeds",
                      speed_bins_source="Same edges as experiments/natural_gap_eval.py; descriptive post-hoc grouping",
                      error_shares="Shares of error mass after averaging mask and seed error sums",
                      uncertainty="seed_sd is sample standard deviation across eight seed scores; no confidence intervals or hypothesis tests"),
        zero_baseline=measures(error_sums(np.zeros_like(y), y, cells), counts),
        models=models, provenance=provenance))


def markdown(result):
    pop = result["population"]
    out = ["# Current-angle error breakdown", "",
           "Post-hoc descriptive analysis of stored test predictions. No model was retrained or selected.",
           "", f'Targets: {pop["targets"]:,}. Seeds: 0–7. Absolute errors are averaged over masks within each seed, then over seeds.',
           "Angle bins use absolute target angle; errors use signed angles. Speed is in m/s and all targets have speed > 3.",
           ""]
    def fmt(value):
        return "—" if value is None else f"{value:.3f}"
    for keep, keys in CONDITIONS:
        out += [f"## {keep} ({len(keys)} mask(s) per seed)", "",
                "| Model | Macro MAE (deg) | Ordinary MAE (deg) |",
                "|---|---:|---:|"]
        rows = [("0°", result["zero_baseline"])] + [
            (m, result["models"][m][keep]["mean"]) for m in MODELS]
        for name, row in rows:
            out.append(f'| {name} | {fmt(row["macro_mae_deg"])} | {fmt(row["ordinary_mae_deg"])} |')
        for dimension, names in (("angle", ANGLE_BINS), ("speed", SPEED_BINS)):
            out += ["", f"### By {dimension}", "",
                    "| Bin | Targets | Share | 0° MAE | LSTM MAE | CfC MAE | LTC MAE | Transformer MAE |",
                    "|---|---:|---:|---:|---:|---:|---:|---:|"]
            for i, name in enumerate(names):
                counts = pop[f"{dimension}_counts"][i]
                share = pop[f"{dimension}_target_share"][i]
                values = " | ".join(fmt(row[f"{dimension}_mae_deg"][i]) for _, row in rows)
                out.append(f"| {name} | {counts:,} | {share:.3%} | {values} |")
            out += ["", "| Model | Bin | Ordinary MAE contribution (deg) | Global macro MAE contribution (deg) | Share of absolute error |",
                    "|---|---|---:|---:|---:|"]
            for name, row in rows:
                for i, bin_name in enumerate(names):
                    ordinary = row[f"{dimension}_ordinary_contribution_deg"][i]
                    macro = row[f"{dimension}_macro_contribution_deg"][i]
                    share = row[f"{dimension}_absolute_error_share"][i]
                    share_text = "—" if share is None else f"{share:.3%}"
                    out.append(f"| {name} | {bin_name} | {fmt(ordinary)} | {fmt(macro)} | {share_text} |")
        out += ["", "### Angle × speed", "",
                "| Angle bin | Speed bin | Targets | 0° MAE | LSTM MAE | CfC MAE | LTC MAE | Transformer MAE |",
                "|---|---|---:|---:|---:|---:|---:|---:|"]
        for i, a in enumerate(ANGLE_BINS):
            for j, s in enumerate(SPEED_BINS):
                values = " | ".join(fmt(row["cell_mae_deg"][i][j]) for _, row in rows)
                out.append(f'| {a} | {s} | {pop["cell_counts"][i][j]:,} | {values} |')
        out.append("")
    out += ["## Interpretation of the summaries", "",
            "Bin MAE describes severity within that bin. Ordinary MAE contributions weight each bin by its target count; their sum is the ordinary MAE.",
            "Global macro contributions first weight frames inversely by the count of their angle bin and then give equal weight to nonempty angle bins. Speed contributions sum to the global macro MAE; they are not macro MAEs recomputed within speed subsets.",
            "Absolute-error shares describe the averaged total error mass. They can be large because a bin is common, because its errors are large, or both.",
            "The angle-by-speed table helps separate these associations, but is not a causal speed effect. These test-data groupings are descriptive and must not guide further model selection.",
            "The JSON contains source hashes and sample standard deviations across eight seeds; no confidence intervals or significance claims are made.", ""]
    return "\n".join(out)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cache", required=True)
    parser.add_argument("--results-dir", required=True)
    parser.add_argument("--out", required=True, help="new output directory outside any Git working tree")
    args = parser.parse_args(argv)
    try:
        out = check_output_path(args.out)
        result = analyse(args.cache, args.results_dir)
        out.mkdir(parents=True, mode=0o700, exist_ok=False)
        (out / "error_breakdown.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        (out / "error_breakdown.md").write_text(markdown(result))
    except (ValueError, OSError) as exc:
        parser.exit(1, f"error: {exc}\n")
    print(f'Checked {len(result["provenance"]["prediction_files"])} archives; {result["population"]["targets"]:,} aligned targets.')
    print(f"Aggregate summaries written to {out}")


if __name__ == "__main__":
    main()
