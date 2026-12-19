"""Baseline modeling workflow for EEG decoding."""

from __future__ import annotations

import csv
import json
import statistics
from collections import Counter
from pathlib import Path
from typing import Any


def _load_rows(features_path: Path) -> list[dict[str, str]]:
    with features_path.open("r", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        return list(reader)


def _safe_float(value: str, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _safe_int(value: str, default: int = 0) -> int:
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return default


def _is_float(value: str | None) -> bool:
    if value is None:
        return False
    try:
        float(value)
        return True
    except (TypeError, ValueError):
        return False


def _infer_feature_columns(rows: list[dict[str, str]]) -> list[str]:
    if not rows:
        return []

    excluded = {
        "subject",
        "task",
        "run",
        "trial_index",
        "onset_sec",
        "duration_sec",
        "sample",
        "isi_sec",
        "event_code",
        "label",
        "label_binary",
    }
    candidates = [column for column in rows[0].keys() if column not in excluded]

    numeric_columns: list[str] = []
    for column in candidates:
        if all(_is_float(row.get(column)) for row in rows):
            numeric_columns.append(column)
    return numeric_columns


def _balanced_accuracy(y_true: list[int], y_pred: list[int]) -> float:
    positives = sum(1 for value in y_true if value == 1)
    negatives = sum(1 for value in y_true if value == 0)

    tp = sum(1 for truth, pred in zip(y_true, y_pred) if truth == 1 and pred == 1)
    tn = sum(1 for truth, pred in zip(y_true, y_pred) if truth == 0 and pred == 0)

    tpr = tp / positives if positives else 0.0
    tnr = tn / negatives if negatives else 0.0
    return (tpr + tnr) / 2.0


def _predict_with_threshold(scores: list[float], threshold: float) -> list[int]:
    return [1 if score >= threshold else 0 for score in scores]


def _select_balanced_threshold(y_true: list[int], y_score: list[float]) -> float:
    best_threshold = 0.5
    best_score = -1.0

    for idx in range(101):
        threshold = idx / 100.0
        y_pred = _predict_with_threshold(y_score, threshold)
        score = _balanced_accuracy(y_true, y_pred)

        is_better = score > best_score
        is_tie_with_better_centering = (
            score == best_score and abs(threshold - 0.5) < abs(best_threshold - 0.5)
        )
        if is_better or is_tie_with_better_centering:
            best_score = score
            best_threshold = threshold

    return best_threshold


def run_modeling(config: dict[str, Any], outputs_dir: Path) -> dict[str, Any]:
    """Train and evaluate a baseline logistic regression model with subject-wise CV."""
    try:
        from sklearn.linear_model import LogisticRegression
        from sklearn.metrics import roc_auc_score, roc_curve
        from sklearn.model_selection import GroupKFold
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import StandardScaler
    except ImportError as exc:
        raise RuntimeError(
            "scikit-learn is required for modeling. Install dependencies from requirements.txt."
        ) from exc

    modeling_cfg = config.get("modeling", {}) if isinstance(config.get("modeling", {}), dict) else {}
    n_splits = int(modeling_cfg.get("n_splits", 5))
    threshold_strategy = str(modeling_cfg.get("decision_threshold_strategy", "train_balanced_optimal"))
    fixed_threshold = float(modeling_cfg.get("decision_threshold", 0.5))
    random_seed = int(config.get("project", {}).get("random_seed", 42))

    features_path = outputs_dir / "tables" / "baseline_features.csv"
    if not features_path.exists():
        raise FileNotFoundError(f"Feature table not found: {features_path}")

    rows = _load_rows(features_path)
    if not rows:
        raise ValueError("Feature table is empty; cannot run modeling.")

    feature_names = _infer_feature_columns(rows)
    if not feature_names:
        raise ValueError("No numeric feature columns found in baseline_features.csv.")
    X = [[_safe_float(row.get(name, "0")) for name in feature_names] for row in rows]
    y = [_safe_int(row.get("label_binary", "0")) for row in rows]
    groups = [row.get("subject", "") for row in rows]

    unique_groups = sorted({group for group in groups if group})
    if len(unique_groups) < 2:
        raise ValueError("Need at least 2 subjects for subject-wise cross-validation.")

    n_splits = max(2, min(n_splits, len(unique_groups)))
    splitter = GroupKFold(n_splits=n_splits)

    model = Pipeline(
        steps=[
            ("scale", StandardScaler()),
            (
                "clf",
                LogisticRegression(
                    max_iter=1000,
                    random_state=random_seed,
                    class_weight="balanced",
                ),
            ),
        ]
    )

    fold_rows: list[dict[str, object]] = []
    model_scores: list[float] = []
    baseline_scores: list[float] = []
    applied_thresholds: list[float] = []
    prediction_rows: list[dict[str, object]] = []

    for fold_idx, (train_idx, test_idx) in enumerate(splitter.split(X, y, groups), start=1):
        X_train = [X[i] for i in train_idx]
        y_train = [y[i] for i in train_idx]
        X_test = [X[i] for i in test_idx]
        y_test = [y[i] for i in test_idx]

        model.fit(X_train, y_train)
        train_score = model.predict_proba(X_train)[:, 1].tolist()
        y_score = model.predict_proba(X_test)[:, 1].tolist()

        if threshold_strategy == "fixed_0_5":
            decision_threshold = 0.5
        elif threshold_strategy == "fixed":
            decision_threshold = fixed_threshold
        else:
            decision_threshold = _select_balanced_threshold(y_train, train_score)

        decision_threshold = max(0.0, min(1.0, float(decision_threshold)))
        applied_thresholds.append(decision_threshold)
        y_pred = _predict_with_threshold(y_score, decision_threshold)

        majority_label = Counter(y_train).most_common(1)[0][0]
        y_base = [majority_label for _ in y_test]

        model_bal_acc = _balanced_accuracy(y_test, y_pred)
        base_bal_acc = _balanced_accuracy(y_test, y_base)
        model_scores.append(model_bal_acc)
        baseline_scores.append(base_bal_acc)

        test_subjects = sorted({groups[i] for i in test_idx})
        fold_rows.append(
            {
                "fold": fold_idx,
                "n_train": len(train_idx),
                "n_test": len(test_idx),
                "n_test_subjects": len(test_subjects),
                "test_subjects": ",".join(test_subjects),
                "decision_threshold": round(decision_threshold, 6),
                "model_balanced_accuracy": round(model_bal_acc, 6),
                "baseline_balanced_accuracy": round(base_bal_acc, 6),
            }
        )

        for local_idx, global_idx in enumerate(test_idx):
            prediction_rows.append(
                {
                    "fold": fold_idx,
                    "subject": groups[global_idx],
                    "y_true": y_test[local_idx],
                    "y_pred": y_pred[local_idx],
                    "y_score": y_score[local_idx],
                }
            )

    metrics_dir = outputs_dir / "metrics"
    tables_dir = outputs_dir / "tables"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)

    folds_path = tables_dir / "modeling_fold_metrics.csv"
    with folds_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(fold_rows[0].keys()))
        writer.writeheader()
        writer.writerows(fold_rows)

    predictions_path = tables_dir / "modeling_predictions.csv"
    with predictions_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(prediction_rows[0].keys()))
        writer.writeheader()
        writer.writerows(prediction_rows)

    y_true_all = [int(row["y_true"]) for row in prediction_rows]
    y_pred_all = [int(row["y_pred"]) for row in prediction_rows]
    y_score_all = [float(row["y_score"]) for row in prediction_rows]

    tp = sum(1 for truth, pred in zip(y_true_all, y_pred_all) if truth == 1 and pred == 1)
    tn = sum(1 for truth, pred in zip(y_true_all, y_pred_all) if truth == 0 and pred == 0)
    fp = sum(1 for truth, pred in zip(y_true_all, y_pred_all) if truth == 0 and pred == 1)
    fn = sum(1 for truth, pred in zip(y_true_all, y_pred_all) if truth == 1 and pred == 0)

    roc_auc = float(roc_auc_score(y_true_all, y_score_all)) if len(set(y_true_all)) > 1 else 0.0
    fpr, tpr, thresholds = roc_curve(y_true_all, y_score_all)

    roc_path = metrics_dir / "roc_curve_points.csv"
    with roc_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["fpr", "tpr", "threshold"])
        writer.writeheader()
        for fpr_value, tpr_value, threshold in zip(fpr.tolist(), tpr.tolist(), thresholds.tolist()):
            writer.writerow(
                {
                    "fpr": fpr_value,
                    "tpr": tpr_value,
                    "threshold": threshold,
                }
            )

    summary = {
        "n_rows": len(rows),
        "n_subjects": len(unique_groups),
        "n_splits": n_splits,
        "feature_columns": feature_names,
        "mean_model_balanced_accuracy": statistics.mean(model_scores),
        "mean_baseline_balanced_accuracy": statistics.mean(baseline_scores),
        "std_model_balanced_accuracy": statistics.pstdev(model_scores) if len(model_scores) > 1 else 0.0,
        "std_baseline_balanced_accuracy": statistics.pstdev(baseline_scores)
        if len(baseline_scores) > 1
        else 0.0,
        "decision_threshold_strategy": threshold_strategy,
        "mean_applied_threshold": statistics.mean(applied_thresholds) if applied_thresholds else 0.5,
        "std_applied_threshold": statistics.pstdev(applied_thresholds) if len(applied_thresholds) > 1 else 0.0,
        "confusion_matrix": {
            "tn": tn,
            "fp": fp,
            "fn": fn,
            "tp": tp,
        },
        "roc_auc": roc_auc,
    }

    summary_path = metrics_dir / "modeling_baseline_metrics.json"
    with summary_path.open("w", encoding="utf-8") as stream:
        json.dump(summary, stream, indent=2)

    return {
        "fold_metrics_output": str(folds_path),
        "predictions_output": str(predictions_path),
        "roc_points_output": str(roc_path),
        "summary_output": str(summary_path),
        "mean_model_balanced_accuracy": summary["mean_model_balanced_accuracy"],
        "roc_auc": roc_auc,
    }
