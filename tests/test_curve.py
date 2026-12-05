"""Learning-curve bookkeeping: rows from finished runs, and the same-test-set check."""

from __future__ import annotations

import json

from lensprobe import curve


def _run(root, name, n_train, mae, test_lenses, remaining=None, train_remaining=None):
    d = root / name
    d.mkdir(parents=True)
    (d / curve.RESULT).write_text(json.dumps({
        "n_train_lenses": n_train, "n_lenses": len(test_lenses), "eval_images_per_lens": 16,
        "metrics": {"mtf50_mae": mae, "corner_mtf50_mae": mae * 1.5},
        "basis_ceiling": {"mtf50_mae": 0.0025}, "retrieval": {"recall@1": 0.5},
        "per_lens": {n: {"mtf50_mae": mae} for n in test_lenses},
    }), encoding="utf-8")
    if remaining is not None:
        (d / curve.GAP).write_text(json.dumps({
            "summary": {"test": {"remaining": remaining, "remaining_ci": [remaining - .05, remaining + .05],
                                 "mean_baseline": 0.078},
                        "train": {"remaining": train_remaining}},
            "comparison": {"test_over_train_remaining": remaining / train_remaining},
        }), encoding="utf-8")


class TestCollect:
    def test_rows_are_ordered_by_the_number_of_training_lenses(self, tmp_path):
        lenses = [f"l{i}" for i in range(5)]
        _run(tmp_path, "big", 2691, 0.012, lenses, 0.15, 0.10)
        _run(tmp_path, "small", 400, 0.0226, lenses, 0.264, 0.095)
        _run(tmp_path, "mid", 800, 0.017, lenses)
        rows = curve.collect(tmp_path)
        assert [r["run"] for r in rows] == ["small", "mid", "big"]
        assert rows[0]["gap_ratio"] == 0.264 / 0.095 and "gap_ratio" not in rows[1]

    def test_directories_without_a_result_are_skipped(self, tmp_path):
        (tmp_path / "empty").mkdir()
        _run(tmp_path, "a", 400, 0.02, ["x"])
        assert [r["run"] for r in curve.collect(tmp_path)] == ["a"]

    def test_missing_root_is_an_empty_table(self, tmp_path):
        assert curve.collect(tmp_path / "nope") == []

    def test_a_corrupt_file_does_not_stop_the_others(self, tmp_path):
        _run(tmp_path, "good", 400, 0.02, ["x"])
        (tmp_path / "bad").mkdir()
        (tmp_path / "bad" / curve.RESULT).write_text("{not json", encoding="utf-8")
        assert [r["run"] for r in curve.collect(tmp_path)] == ["good"]


class TestComparable:
    def test_same_test_lenses_are_comparable(self, tmp_path):
        _run(tmp_path, "a", 400, 0.02, ["x", "y"])
        _run(tmp_path, "b", 800, 0.01, ["y", "x"])
        assert curve.comparable(curve.collect(tmp_path))["ok"]

    def test_different_test_lenses_are_flagged_and_the_overlap_reported(self, tmp_path):
        _run(tmp_path, "a", 400, 0.02, ["x", "y", "z"])
        _run(tmp_path, "b", 800, 0.01, ["y", "z", "w"])
        verdict = curve.comparable(curve.collect(tmp_path))
        assert not verdict["ok"] and verdict["common"] == ["y", "z"] and "DIFFERENT" in verdict["detail"]

    def test_table_prints_the_warning(self, tmp_path):
        _run(tmp_path, "a", 400, 0.02, ["x"])
        _run(tmp_path, "b", 800, 0.01, ["y"])
        text = curve.format_table(curve.collect(tmp_path))
        assert "WARNING" in text and "400" in text and "800" in text

    def test_missing_gap_file_prints_dashes_not_errors(self, tmp_path):
        _run(tmp_path, "a", 400, 0.02, ["x"])
        assert "-" in curve.format_table(curve.collect(tmp_path))
