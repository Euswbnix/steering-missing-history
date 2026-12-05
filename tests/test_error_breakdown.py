"""Saved-prediction analysis tested on synthetic metadata and predictions only."""

import json

import numpy as np
import pytest

from metrics import macro_mae
from scripts import error_breakdown as eb


def make_inputs(tmp_path):
    cache, predictions = tmp_path / "cache", tmp_path / "predictions"
    cache.mkdir()
    predictions.mkdir()
    sessions = {}
    # Reversed insertion order tests the target builder's sorted-session order.
    for i, name in enumerate(("fake_session_z", "fake_session_a")):
        t = np.arange(36) * 0.1
        y = np.resize(np.array([0, 4, 5, -15, 30, -2]), 36)
        speed = np.resize(np.array([3, 4, 9, 10, 19, 20]), 36)
        np.save(cache / f"{name}.meta.npy", np.column_stack((t, y, speed)))
        sessions[name] = dict(split="test", cluster=i)
    (cache / "index.json").write_text(json.dumps(dict(sessions=sessions)))
    y, _, session, cluster, _ = eb.rebuild_targets(cache)
    for model in eb.MODELS:
        for seed in eb.SEEDS:
            payload = dict(y=y, session=session, cluster=cluster)
            for _, keys in eb.CONDITIONS:
                for i, key in enumerate(keys):
                    payload[key] = y + (seed + 1) * (-1 if i % 2 else 1)
            np.savez(predictions / f"pred_{model}_s{seed}_test.npz", **payload)
    return cache, predictions


def rewrite_archive(path, transform):
    with np.load(path, allow_pickle=False) as z:
        payload = {key: z[key] for key in z.files}
    transform(payload)
    np.savez(path, **payload)


def test_bin_boundaries_and_additive_contributions():
    y = np.array([0, 4, 5, -15], dtype=np.float32)
    speed = np.array([3.1, 10, 20, 9])
    prediction = y + np.array([2, 2, 6, 9])
    cells, counts = eb.cell_counts(y, speed)
    assert counts.tolist() == [[1, 1, 0], [0, 0, 1], [1, 0, 0]]
    row = eb.measures(eb.error_sums(prediction, y, cells), counts)
    assert row["macro_mae_deg"] == pytest.approx(macro_mae(prediction, y))
    assert row["macro_mae_deg"] == pytest.approx(17 / 3)
    assert row["ordinary_mae_deg"] == pytest.approx(19 / 4)
    assert row["angle_mae_deg"].tolist() == [2, 6, 9]
    assert row["speed_mae_deg"].tolist() == [5.5, 2, 6]
    assert row["speed_ordinary_contribution_deg"].tolist() == [11 / 4, 2 / 4, 6 / 4]
    np.testing.assert_allclose(row["speed_macro_contribution_deg"], [10 / 3, 1 / 3, 2])
    for dimension in ("angle", "speed", "cell"):
        assert row[f"{dimension}_ordinary_contribution_deg"].sum() == pytest.approx(row["ordinary_mae_deg"])
        assert row[f"{dimension}_macro_contribution_deg"].sum() == pytest.approx(row["macro_mae_deg"])
        assert row[f"{dimension}_absolute_error_share"].sum() == pytest.approx(1)


def test_empty_bins_are_missing_not_zero_and_macro_uses_nonempty_bins():
    y, speed = np.array([1.0, -2.0]), np.array([4.0, 5.0])
    cells, counts = eb.cell_counts(y, speed)
    row = eb.measures(eb.error_sums(np.zeros(2), y, cells), counts)
    assert row["macro_mae_deg"] == pytest.approx(1.5)
    assert row["macro_mae_deg"] == pytest.approx(macro_mae(np.zeros(2), y))
    assert row["speed_macro_contribution_deg"].sum() == pytest.approx(1.5)
    saved = eb.serializable(row)
    assert saved["angle_mae_deg"] == [1.5, None, None]
    assert saved["speed_mae_deg"] == [1.5, None, None]
    assert saved["cell_mae_deg"][0][1] is None
    json.dumps(saved, allow_nan=False)


def test_zero_total_error_has_defined_mae_but_no_error_shares():
    y, speed = np.array([1.0, 20.0]), np.array([4.0, 20.0])
    cells, counts = eb.cell_counts(y, speed)
    row = eb.serializable(eb.measures(eb.error_sums(y, y, cells), counts))
    assert row["macro_mae_deg"] == 0
    assert row["ordinary_mae_deg"] == 0
    assert row["speed_absolute_error_share"] == [None, None, None]


def test_rebuilt_targets_use_original_rules_and_sorted_sessions(tmp_path):
    cache, _ = make_inputs(tmp_path)
    y, speed, session, cluster, _ = eb.rebuild_targets(cache)
    # Original 30-frame windows keep target indices 29..35, except index30 at speed3.
    assert len(y) == 12
    assert np.all(speed > 3)
    assert session[:6].tolist() == ["fake_session_a"] * 6
    assert session[6:].tolist() == ["fake_session_z"] * 6
    assert cluster.tolist() == [1] * 6 + [0] * 6
    expected = [-2, 4, 5, -15, 30, -2] * 2
    np.testing.assert_array_equal(y, expected)


def test_end_to_end_averages_errors_not_predictions_and_exports_no_ids(tmp_path):
    cache, predictions = make_inputs(tmp_path)
    out = tmp_path / "aggregate"
    eb.main(["--cache", str(cache), "--results-dir", str(predictions), "--out", str(out)])
    text = (out / "error_breakdown.json").read_text()
    result = json.loads(text)
    assert result["population"]["targets"] == 12
    assert len(result["provenance"]["prediction_files"]) == 32
    for model in eb.MODELS:
        for keep, _ in eb.CONDITIONS:
            row = result["models"][model][keep]
            # Sparse predictions alternate signs: averaging predictions first gives
            # 0.9 rather than 4.5, so this checks the aggregation order.
            assert row["mean"]["ordinary_mae_deg"] == pytest.approx(4.5)
            assert row["mean"]["macro_mae_deg"] == pytest.approx(4.5)
            assert row["seed_sd"]["macro_mae_deg"] == pytest.approx(np.std(np.arange(1, 9), ddof=1))
            assert [r["macro_mae_deg"] for r in row["per_seed"]] == list(range(1, 9))
    for filename in ("error_breakdown.json", "error_breakdown.md"):
        content = (out / filename).read_text()
        assert "fake_session" not in content
        assert str(cache) not in content
        assert "Post-hoc descriptive" in content
        assert "NaN" not in content
    assert "Angle × speed" in (out / "error_breakdown.md").read_text()


@pytest.mark.parametrize("key", ["y", "session", "cluster"])
def test_alignment_failure_is_not_silently_truncated_or_reordered(tmp_path, key):
    cache, predictions = make_inputs(tmp_path)
    def change(payload):
        payload[key] = np.roll(payload[key], 1)
    rewrite_archive(predictions / "pred_lstm_s0_test.npz", change)
    with pytest.raises(ValueError, match=f"{key} does not exactly match"):
        eb.analyse(cache, predictions)


def test_rejects_tiny_target_change_instead_of_using_relative_tolerance(tmp_path):
    cache, predictions = make_inputs(tmp_path)
    def change(payload):
        payload["y"][0] = np.nextafter(payload["y"][0], np.float32(np.inf))
    rewrite_archive(predictions / "pred_lstm_s0_test.npz", change)
    with pytest.raises(ValueError, match="y does not exactly match"):
        eb.analyse(cache, predictions)


@pytest.mark.parametrize("fault", ["missing_file", "missing_mask", "extra_mask", "nan", "shape", "pickle", "complex"])
def test_incomplete_or_invalid_prediction_sets_fail(tmp_path, fault):
    cache, predictions = make_inputs(tmp_path)
    path = predictions / "pred_transformer_s7_test.npz"
    if fault == "missing_file":
        path.unlink()
    else:
        def change(payload):
            if fault == "missing_mask":
                del payload["k0.25_m4"]
            elif fault == "extra_mask":
                payload["k0.25_m5"] = payload["y"]
            elif fault == "nan":
                payload["k1_m0"][0] = np.nan
            elif fault == "shape":
                payload["k1_m0"] = payload["k1_m0"][:, None]
            elif fault == "complex":
                payload["k1_m0"] = payload["k1_m0"].astype(complex) + 1j
            else:
                payload["k1_m0"] = payload["k1_m0"].astype(object)
        rewrite_archive(path, change)
    with pytest.raises(ValueError):
        eb.analyse(cache, predictions)


def test_output_refuses_existing_paths_and_git_worktrees_even_through_symlinks(tmp_path):
    existing = tmp_path / "existing"
    existing.mkdir()
    with pytest.raises(ValueError, match="already exists"):
        eb.check_output_path(existing)
    checkout = tmp_path / "checkout"
    checkout.mkdir()
    (checkout / ".git").write_text("gitdir: elsewhere")
    link = tmp_path / "link"
    link.symlink_to(checkout, target_is_directory=True)
    with pytest.raises(ValueError, match="Git working tree"):
        eb.check_output_path(link / "output")


@pytest.mark.parametrize("speed", [3.0, np.nan, np.inf])
def test_invalid_speed_cannot_enter_a_bin(speed):
    with pytest.raises(ValueError):
        eb.cell_counts(np.array([1.0]), np.array([speed]))
