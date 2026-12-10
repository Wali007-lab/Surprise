"""Reproducible Lab 9 (R1a) evaluation of data-splitting sensitivity in Surprise.

Compares seeded random 80/20 splitting against global chronological 80/20
splitting on MovieLens 100K using fixed Lab 8 SVD and KNNBasic configurations,
reporting full-test and shared warm-subset RMSE/MAE, unseen entity counts,
PredictionImpossible fallbacks, and runtimes.
"""

import csv
import json
from pathlib import Path
import platform
import sys
import time

import joblib
import numpy as np
import scipy

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from lab8.evaluate_recommenders import (
    compute_metrics,
    get_git_commit_sha,
    KNN_CONFIG,
    SVD_CONFIG,
    verify_fork_installation,
)
from surprise import Dataset, KNNBasic, SVD

OUTPUT_DIR = Path(__file__).resolve().parent / "results"
TEST_RATIO = 0.2
RANDOM_SEED = 42

SUMMARY_CSV_COLUMNS = [
    "split",
    "subset",
    "algorithm",
    "n_train_ratings",
    "n_train_users",
    "n_train_items",
    "n_test_ratings",
    "warm_ratings",
    "unseen_user_only_ratings",
    "unseen_item_only_ratings",
    "both_unseen_ratings",
    "rmse",
    "mae",
    "rank_rmse",
    "rank_mae",
    "impossible_count",
    "impossible_unknown_count",
    "impossible_neighbors_count",
    "fit_time_sec",
    "test_time_sec",
]


def parse_timestamp(value):
    """Parse a rating timestamp into an integer Unix timestamp."""
    if value is None or isinstance(value, bool):
        raise ValueError(f"Missing or invalid timestamp: {value!r}")
    if isinstance(value, int):
        return value
    text = str(value).strip()
    if not text:
        raise ValueError("Timestamp string is empty.")
    try:
        return int(text)
    except ValueError as exc:
        raise ValueError(f"Non-integer timestamp: {value!r}") from exc


def _compute_split_sizes(n_ratings, test_ratio=TEST_RATIO):
    """Return validated (train_size, test_size) for a target test proportion."""
    if not 0.0 < test_ratio < 1.0:
        raise ValueError(f"test_ratio must be in (0, 1), got {test_ratio}")
    if n_ratings < 2:
        raise ValueError(f"Need at least 2 ratings to split, got {n_ratings}")
    test_size = int(round(n_ratings * test_ratio))
    test_size = max(1, min(n_ratings - 1, test_size))
    train_size = n_ratings - test_size
    return train_size, test_size


def load_ml100k_with_timestamps():
    """Load built-in MovieLens 100K (u.data) and verify timestamps are present."""
    data = Dataset.load_builtin("ml-100k", prompt=False)
    if not getattr(data, "raw_ratings", None):
        raise ValueError("MovieLens 100K raw_ratings is empty.")
    for _, _, _, ts in data.raw_ratings:
        parse_timestamp(ts)
    return data


def make_random_split(raw_ratings, test_ratio=TEST_RATIO, seed=RANDOM_SEED):
    """Create a reproducible seeded random train/test split from raw_ratings."""
    train_size, test_size = _compute_split_sizes(len(raw_ratings), test_ratio)
    rng = np.random.default_rng(seed)
    indices = rng.permutation(len(raw_ratings))
    raw_train = [raw_ratings[i] for i in indices[:train_size]]
    raw_test = [raw_ratings[i] for i in indices[train_size:]]
    metadata = {
        "strategy": "random",
        "seed": seed,
        "test_ratio": test_ratio,
        "train_ratings": len(raw_train),
        "test_ratings": len(raw_test),
        "expected_test_ratings": test_size,
    }
    return raw_train, raw_test, metadata


def make_chronological_split(raw_ratings, test_ratio=TEST_RATIO):
    """Create a global timestamp-ordered train/test split from raw_ratings."""
    train_size, _ = _compute_split_sizes(len(raw_ratings), test_ratio)
    keyed = [
        (
            parse_timestamp(ts),
            str(uid),
            str(iid),
            float(rating),
            (uid, iid, rating, ts),
        )
        for uid, iid, rating, ts in raw_ratings
    ]
    keyed.sort(key=lambda item: (item[0], item[1], item[2], item[3]))
    sorted_ratings = [item[4] for item in keyed]

    raw_train = sorted_ratings[:train_size]
    raw_test = sorted_ratings[train_size:]

    train_min_ts = keyed[0][0]
    train_max_ts = keyed[train_size - 1][0]
    test_min_ts = keyed[train_size][0]
    test_max_ts = keyed[-1][0]
    if train_max_ts > test_min_ts:
        raise AssertionError(
            f"Chronological invariant violated: train_max={train_max_ts} > test_min={test_min_ts}"
        )

    metadata = {
        "strategy": "chronological_global",
        "test_ratio": test_ratio,
        "train_ratings": len(raw_train),
        "test_ratings": len(raw_test),
        "train_min_timestamp": train_min_ts,
        "train_max_timestamp": train_max_ts,
        "test_min_timestamp": test_min_ts,
        "test_max_timestamp": test_max_ts,
        "cutoff_timestamp": train_max_ts,
        "boundary_tie_count": sum(
            1 for item in keyed[train_size:] if item[0] == train_max_ts
        ),
    }
    return raw_train, raw_test, metadata


def classify_testset_cases(trainset, testset):
    """Classify test cases as warm or unseen user/item relative to trainset."""
    warm_indices = []
    categories = []
    counts = {
        "total_test_ratings": len(testset),
        "warm_ratings": 0,
        "unseen_user_only_ratings": 0,
        "unseen_item_only_ratings": 0,
        "both_unseen_ratings": 0,
    }
    test_users = set()
    test_items = set()
    unseen_users = set()
    unseen_items = set()

    for idx, (uid, iid, _) in enumerate(testset):
        test_users.add(uid)
        test_items.add(iid)

        try:
            trainset.to_inner_uid(uid)
            known_user = True
        except ValueError:
            known_user = False
            unseen_users.add(uid)

        try:
            trainset.to_inner_iid(iid)
            known_item = True
        except ValueError:
            known_item = False
            unseen_items.add(iid)

        if known_user and known_item:
            category = "warm"
            counts["warm_ratings"] += 1
            warm_indices.append(idx)
        elif not known_user and known_item:
            category = "unseen_user_only"
            counts["unseen_user_only_ratings"] += 1
        elif known_user and not known_item:
            category = "unseen_item_only"
            counts["unseen_item_only_ratings"] += 1
        else:
            category = "both_unseen"
            counts["both_unseen_ratings"] += 1

        categories.append(category)

    counts["total_unseen_entity_ratings"] = (
        counts["total_test_ratings"] - counts["warm_ratings"]
    )
    counts["test_unique_users"] = len(test_users)
    counts["test_unique_items"] = len(test_items)
    counts["unseen_unique_users"] = len(unseen_users)
    counts["unseen_unique_items"] = len(unseen_items)

    return {
        "warm_indices": warm_indices,
        "categories": categories,
        "counts": counts,
    }


def _count_impossible_reasons(predictions):
    """Tally PredictionImpossible reasons from Surprise prediction details."""
    unknown_count = 0
    neighbors_count = 0
    other_count = 0
    for pred in predictions:
        if not pred.details.get("was_impossible", False):
            continue
        reason = str(pred.details.get("reason", ""))
        if "unknown" in reason.lower():
            unknown_count += 1
        elif "neighbor" in reason.lower():
            neighbors_count += 1
        else:
            other_count += 1
    return {
        "unknown": unknown_count,
        "not_enough_neighbors": neighbors_count,
        "other": other_count,
    }


def _fit_and_predict(algo_factory, trainset, testset):
    """Fit an algorithm instance on trainset and return predictions + timings."""
    algo = algo_factory()
    t0 = time.perf_counter()
    algo.fit(trainset)
    fit_time = time.perf_counter() - t0

    t1 = time.perf_counter()
    predictions = algo.test(testset)
    test_time = time.perf_counter() - t1

    if len(predictions) != len(testset):
        raise ValueError(
            f"Expected {len(testset)} predictions, got {len(predictions)}"
        )
    return predictions, fit_time, test_time


def _summarize_subset(predictions):
    """Compute metrics and impossible-reason breakdown for a prediction list."""
    if not predictions:
        return {
            "n_predictions": 0,
            "rmse": None,
            "mae": None,
            "impossible_count": 0,
            "impossible_reasons": {
                "unknown": 0,
                "not_enough_neighbors": 0,
                "other": 0,
            },
        }
    metrics = compute_metrics(predictions, expected_count=len(predictions))
    metrics["impossible_reasons"] = _count_impossible_reasons(predictions)
    return metrics


def _rank_models(model_results, subset_key):
    """Assign 1-based RMSE and MAE ranks (1 = lowest error) within a subset."""
    for metric_key, rank_key in [("rmse", "rank_rmse"), ("mae", "rank_mae")]:
        def _sort_key(name):
            val = model_results[name][subset_key][metric_key]
            return (val is None, float("inf") if val is None else val)

        ranked = sorted(model_results.keys(), key=_sort_key)
        for rank_idx, name in enumerate(ranked, start=1):
            val = model_results[name][subset_key][metric_key]
            model_results[name][subset_key][rank_key] = (
                rank_idx if val is not None else None
            )


def evaluate_split(split_name, trainset, testset, split_meta):
    """Evaluate SVD and KNNBasic on identical trainset/testset for one split."""
    case_info = classify_testset_cases(trainset, testset)
    warm_indices = case_info["warm_indices"]

    factories = {
        "SVD": lambda: SVD(**SVD_CONFIG),
        "KNNBasic": lambda: KNNBasic(**KNN_CONFIG),
    }

    model_results = {}
    for name, factory in factories.items():
        predictions, fit_time, test_time = _fit_and_predict(
            factory, trainset, testset
        )
        warm_predictions = [predictions[i] for i in warm_indices]
        model_results[name] = {
            "fit_time_sec": fit_time,
            "test_time_sec": test_time,
            "full": _summarize_subset(predictions),
            "warm": _summarize_subset(warm_predictions),
        }

    _rank_models(model_results, "full")
    _rank_models(model_results, "warm")

    return {
        "split": split_name,
        "split_metadata": split_meta,
        "trainset_stats": {
            "n_ratings": trainset.n_ratings,
            "n_users": trainset.n_users,
            "n_items": trainset.n_items,
            "global_mean": float(trainset.global_mean),
        },
        "testset_coverage": case_info["counts"],
        "models": model_results,
    }


def run_experiment(data=None, test_ratio=TEST_RATIO, seed=RANDOM_SEED):
    """Execute the Lab 9 random vs. chronological splitting experiment."""
    if data is None:
        data = load_ml100k_with_timestamps()

    raw_ratings = list(data.raw_ratings)
    rand_train, rand_test, rand_meta = make_random_split(
        raw_ratings, test_ratio=test_ratio, seed=seed
    )
    chrono_train, chrono_test, chrono_meta = make_chronological_split(
        raw_ratings, test_ratio=test_ratio
    )

    splits = {}
    for split_name, raw_train, raw_test, meta in [
        ("random", rand_train, rand_test, rand_meta),
        ("chronological", chrono_train, chrono_test, chrono_meta),
    ]:
        trainset = data.construct_trainset(raw_train)
        testset = data.construct_testset(raw_test)
        splits[split_name] = evaluate_split(split_name, trainset, testset, meta)

    return splits


def build_summary_rows(report):
    """Flatten split results into tidy rows matching SUMMARY_CSV_COLUMNS."""
    rows = []
    for split_name in ("random", "chronological"):
        split_data = report["splits"][split_name]
        tr = split_data["trainset_stats"]
        cov = split_data["testset_coverage"]
        for subset_key in ("full", "warm"):
            for algo_name in ("SVD", "KNNBasic"):
                model_data = split_data["models"][algo_name]
                sub = model_data[subset_key]
                reasons = sub["impossible_reasons"]
                rows.append(
                    {
                        "split": split_name,
                        "subset": subset_key,
                        "algorithm": algo_name,
                        "n_train_ratings": tr["n_ratings"],
                        "n_train_users": tr["n_users"],
                        "n_train_items": tr["n_items"],
                        "n_test_ratings": sub["n_predictions"],
                        "warm_ratings": cov["warm_ratings"],
                        "unseen_user_only_ratings": cov["unseen_user_only_ratings"],
                        "unseen_item_only_ratings": cov["unseen_item_only_ratings"],
                        "both_unseen_ratings": cov["both_unseen_ratings"],
                        "rmse": (
                            f"{sub['rmse']:.6f}" if sub["rmse"] is not None else ""
                        ),
                        "mae": f"{sub['mae']:.6f}" if sub["mae"] is not None else "",
                        "rank_rmse": sub["rank_rmse"],
                        "rank_mae": sub["rank_mae"],
                        "impossible_count": sub["impossible_count"],
                        "impossible_unknown_count": reasons["unknown"],
                        "impossible_neighbors_count": reasons[
                            "not_enough_neighbors"
                        ],
                        "fit_time_sec": f"{model_data['fit_time_sec']:.6f}",
                        "test_time_sec": f"{model_data['test_time_sec']:.6f}",
                    }
                )
    return rows


def format_markdown_report(report):
    """Render a concise Markdown summary of the Lab 9 splitting experiment."""
    env = report["environment"]
    lines = [
        "# Lab 9 (R1a) Data-Splitting Sensitivity Report (MovieLens 100K)",
        "",
        "## Environment and Provenance",
        f"- **Git commit SHA:** `{env['git_commit_sha']}`",
        f"- **Python:** `{env['python_version']}` (`{env['platform']}`)",
        f"- **Surprise:** `{env['surprise_version']}` (`{env['surprise_file']}`)",
        f"- **Loaded from repo checkout:** `{env['loaded_from_repo_checkout']}`",
        (
            f"- **Dependencies:** `numpy=={env['numpy_version']}`, "
            f"`scipy=={env['scipy_version']}`, `joblib=={env['joblib_version']}`"
        ),
        "",
        "## Dataset and Fixed Settings",
        f"- **Dataset:** `{report['dataset']}` (`test_ratio={report['test_ratio']}`, `seed={report['random_seed']}`)",
        f"- **SVD settings:** `{json.dumps(report['configs']['SVD'], sort_keys=True)}`",
        f"- **KNNBasic settings:** `{json.dumps(report['configs']['KNNBasic'], sort_keys=True)}`",
        "",
        "## Split Coverage and Unseen Entities",
        "",
        (
            "| Split | Train Ratings | Test Ratings | Warm | Unseen User Only | "
            "Unseen Item Only | Both Unseen | Unseen Users | Unseen Items |"
        ),
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for split_name in ("random", "chronological"):
        s = report["splits"][split_name]
        tr = s["trainset_stats"]
        c = s["testset_coverage"]
        lines.append(
            f"| {split_name} | {tr['n_ratings']} | {c['total_test_ratings']} | "
            f"{c['warm_ratings']} | {c['unseen_user_only_ratings']} | "
            f"{c['unseen_item_only_ratings']} | {c['both_unseen_ratings']} | "
            f"{c['unseen_unique_users']} | {c['unseen_unique_items']} |"
        )

    lines.extend(
        [
            "",
            "## Full-Test and Shared Warm-Subset Metrics",
            "",
            (
                "| Split | Subset | Algorithm | Cases | RMSE | Rank | MAE | "
                "Rank | Impossible (Unknown / Neighbors) | Fit (s) | Test (s) |"
            ),
            "|---|---|---|---:|---:|---:|---:|---:|---|---:|---:|",
        ]
    )

    for split_name in ("random", "chronological"):
        models = report["splits"][split_name]["models"]
        for subset_key in ("full", "warm"):
            for algo_name in ("SVD", "KNNBasic"):
                m = models[algo_name]
                sub = m[subset_key]
                r = sub["impossible_reasons"]
                rmse_str = f"{sub['rmse']:.4f}" if sub["rmse"] is not None else "N/A"
                mae_str = f"{sub['mae']:.4f}" if sub["mae"] is not None else "N/A"
                lines.append(
                    f"| {split_name} | {subset_key} | {algo_name} | "
                    f"{sub['n_predictions']} | {rmse_str} | {sub['rank_rmse']} | "
                    f"{mae_str} | {sub['rank_mae']} | "
                    f"{sub['impossible_count']} ({r['unknown']} / {r['not_enough_neighbors']}) | "
                    f"{m['fit_time_sec']:.2f} | {m['test_time_sec']:.2f} |"
                )

    return "\n".join(lines) + "\n"


def save_outputs(report, output_dir=OUTPUT_DIR):
    """Write CSV, JSON, and Markdown outputs to output_dir."""
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "evaluation_summary.csv"
    json_path = output_dir / "evaluation_results.json"
    md_path = output_dir / "evaluation_report.md"

    rows = build_summary_rows(report)
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=SUMMARY_CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)

    json_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    md_text = format_markdown_report(report)
    md_path.write_text(md_text, encoding="utf-8")

    return {
        "csv_path": csv_path,
        "json_path": json_path,
        "md_path": md_path,
        "md_text": md_text,
    }


def main():
    """Run Lab 9 R1a evaluation and save reproducible CSV, JSON, and Markdown files."""
    fork_info = verify_fork_installation()
    if not fork_info["loaded_from_repo_checkout"]:
        raise RuntimeError(
            "Surprise must be imported from the checked-out repository, "
            f"got: {fork_info['surprise_file']}"
        )

    env_info = {
        **fork_info,
        "git_commit_sha": get_git_commit_sha(),
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "numpy_version": np.__version__,
        "scipy_version": scipy.__version__,
        "joblib_version": joblib.__version__,
    }

    splits = run_experiment()
    report = {
        "dataset": "ml-100k",
        "test_ratio": TEST_RATIO,
        "random_seed": RANDOM_SEED,
        "configs": {"SVD": SVD_CONFIG, "KNNBasic": KNN_CONFIG},
        "environment": env_info,
        "splits": splits,
    }

    saved = save_outputs(report, output_dir=OUTPUT_DIR)
    print(saved["md_text"])
    print(f"Saved CSV summary to: {saved['csv_path']}")
    print(f"Saved JSON report to: {saved['json_path']}")
    print(f"Saved Markdown report to: {saved['md_path']}")


if __name__ == "__main__":
    main()
