"""Verification tests for Lab 9 R1a splitting, timestamps, and warm/unseen logic."""

import csv
import json
from pathlib import Path
import sys

import pytest

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from lab9.evaluate_splitting import (
    build_summary_rows,
    classify_testset_cases,
    make_chronological_split,
    make_random_split,
    OUTPUT_DIR,
    parse_timestamp,
    run_experiment,
    save_outputs,
    SUMMARY_CSV_COLUMNS,
)
from surprise import Dataset, Reader


def test_parse_timestamp_validates_values():
    """Valid integer/string timestamps parse cleanly; invalid inputs raise ValueError."""
    assert parse_timestamp(" 881250949\n") == 881250949
    assert parse_timestamp(100) == 100

    for bad_value in (None, "", "   ", "abc", True, False):
        with pytest.raises(ValueError):
            parse_timestamp(bad_value)


def test_make_random_split_is_reproducible_and_disjoint():
    """Seeded random 80/20 split preserves counts, coverage, and repeatability."""
    raw = [
        (f"u{i % 5}", f"m{i % 4}", float((i % 5) + 1), str(1000 + i))
        for i in range(20)
    ]

    train_a, test_a, meta_a = make_random_split(raw, test_ratio=0.2, seed=42)
    train_b, test_b, _ = make_random_split(raw, test_ratio=0.2, seed=42)

    assert len(train_a) == 16
    assert len(test_a) == 4
    assert train_a == train_b
    assert test_a == test_b
    assert set(train_a).isdisjoint(set(test_a))
    assert sorted(train_a + test_a) == sorted(raw)
    assert meta_a["strategy"] == "random"
    assert meta_a["seed"] == 42


def test_make_chronological_split_orders_numerically_and_deterministically():
    """Chronological 80/20 split sorts integer timestamps and resolves ties reliably."""
    # Mix 2-digit and 4-digit timestamp strings to verify integer (not string) order.
    ordered_input = [
        ("u2", "i1", 4.0, "90"),
        ("u1", "i1", 5.0, "100"),
        ("u1", "i2", 3.0, "100"),
        ("u3", "i1", 2.0, "200"),
        ("u4", "i2", 1.0, "1000"),
    ]
    shuffled_input = list(reversed(ordered_input))

    train_a, test_a, meta_a = make_chronological_split(ordered_input, test_ratio=0.2)
    train_b, test_b, meta_b = make_chronological_split(shuffled_input, test_ratio=0.2)

    assert train_a == train_b
    assert test_a == test_b
    assert [int(r[3]) for r in train_a] == [90, 100, 100, 200]
    assert [int(r[3]) for r in test_a] == [1000]
    assert meta_a["train_max_timestamp"] <= meta_a["test_min_timestamp"]
    assert meta_a == meta_b


def test_classify_testset_cases_identifies_warm_and_unseen_entities(tmp_path):
    """Warm/unseen classification uses raw-to-inner lookup across all four cases."""
    ratings_file = tmp_path / "toy_ratings.tsv"
    ratings_file.write_text(
        "\n".join(
            [
                "u1\ti1\t5\t10",
                "u1\ti2\t4\t20",
                "u2\ti1\t3\t30",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    data = Dataset.load_from_file(str(ratings_file), Reader("ml-100k"))
    trainset = data.build_full_trainset()

    testset = [
        ("u2", "i2", 4.0),  # warm
        ("u_new", "i1", 3.0),  # unseen_user_only
        ("u1", "i_new", 2.0),  # unseen_item_only
        ("u_new", "i_new", 1.0),  # both_unseen
    ]
    classified = classify_testset_cases(trainset, testset)

    assert classified["categories"] == [
        "warm",
        "unseen_user_only",
        "unseen_item_only",
        "both_unseen",
    ]
    assert classified["warm_indices"] == [0]
    counts = classified["counts"]
    assert counts["total_test_ratings"] == 4
    assert counts["warm_ratings"] == 1
    assert counts["unseen_user_only_ratings"] == 1
    assert counts["unseen_item_only_ratings"] == 1
    assert counts["both_unseen_ratings"] == 1
    assert counts["total_unseen_entity_ratings"] == 3
    assert counts["unseen_unique_users"] == 1
    assert counts["unseen_unique_items"] == 1


def test_run_experiment_and_save_outputs_on_small_ml(small_ml, tmp_path):
    """Run bounded R1a evaluation on small_ml fixture and verify CSV/JSON outputs."""
    assert OUTPUT_DIR == ROOT_DIR / "lab9" / "results"

    splits = run_experiment(data=small_ml, test_ratio=0.2, seed=42)
    assert set(splits.keys()) == {"random", "chronological"}

    for split_name in ("random", "chronological"):
        split_data = splits[split_name]
        cov = split_data["testset_coverage"]
        assert split_data["trainset_stats"]["n_ratings"] == 1600
        assert cov["total_test_ratings"] == 400
        assert (
            cov["warm_ratings"]
            + cov["unseen_user_only_ratings"]
            + cov["unseen_item_only_ratings"]
            + cov["both_unseen_ratings"]
            == 400
        )
        for algo_name in ("SVD", "KNNBasic"):
            full_metrics = split_data["models"][algo_name]["full"]
            warm_metrics = split_data["models"][algo_name]["warm"]
            assert full_metrics["n_predictions"] == 400
            assert full_metrics["rmse"] > 0.0
            assert full_metrics["mae"] > 0.0
            assert full_metrics["rank_rmse"] in {1, 2}
            assert full_metrics["rank_mae"] in {1, 2}
            assert warm_metrics["n_predictions"] == cov["warm_ratings"]

    report = {
        "dataset": "ml-100k-small",
        "test_ratio": 0.2,
        "random_seed": 42,
        "configs": {"SVD": {"random_state": 42}, "KNNBasic": {"k": 40}},
        "environment": {
            "git_commit_sha": "test-sha",
            "python_version": "3.12",
            "platform": "test",
            "surprise_version": "1.1.5",
            "surprise_file": "surprise/__init__.py",
            "loaded_from_repo_checkout": True,
            "numpy_version": "test",
            "scipy_version": "test",
            "joblib_version": "test",
        },
        "splits": splits,
    }

    rows = build_summary_rows(report)
    assert len(rows) == 8

    saved = save_outputs(report, output_dir=tmp_path)
    assert saved["csv_path"].is_file()
    assert saved["json_path"].is_file()
    assert saved["md_path"].is_file()

    with saved["csv_path"].open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        assert reader.fieldnames == SUMMARY_CSV_COLUMNS
        csv_rows = list(reader)
        assert len(csv_rows) == 8

    parsed_json = json.loads(saved["json_path"].read_text(encoding="utf-8"))
    assert parsed_json["splits"]["chronological"]["trainset_stats"]["n_ratings"] == 1600
