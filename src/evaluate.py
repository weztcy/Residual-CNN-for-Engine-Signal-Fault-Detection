"""Evaluation, confidence audit, failure saliency, and controlled jitter stress test.

Run from project root:
    python -m src.evaluate
    python -m src.evaluate --smoke
"""

from __future__ import annotations

import argparse
import pickle
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
)

from src.config import (
    ARTIFACTS_DIR,
    ID_TO_RAW_LABEL,
    JITTER_SIGMAS,
    STRESS_TEST_SEED,
)
from src.features import extract_numerical_features
from src.inference import (
    compute_gradient_saliency,
    load_neural_checkpoint,
    predict_neural_batch,
)
from src.utils import load_json, save_json


def _resolve_dirs(smoke: bool) -> tuple[Path, Path, Path]:
    if smoke:
        return (
            ARTIFACTS_DIR / "processed_smoke",
            ARTIFACTS_DIR / "models_smoke",
            ARTIFACTS_DIR / "metrics_smoke",
        )
    return (
        ARTIFACTS_DIR / "processed",
        ARTIFACTS_DIR / "models",
        ARTIFACTS_DIR / "metrics",
    )


def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    probs: np.ndarray,
) -> dict[str, Any]:
    """Compute macro-F1, balanced accuracy, per-class precision/recall, AP, ROC-AUC, and CM."""
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    bal_acc = float(balanced_accuracy_score(y_true, y_pred))
    acc = float(accuracy_score(y_true, y_pred))

    prec, rec, f1_cls, sup = precision_recall_fscore_support(
        y_true, y_pred, labels=[0, 1], zero_division=0
    )
    ap_pos = float(average_precision_score(y_true, probs[:, 1]))
    try:
        roc_auc = float(roc_auc_score(y_true, probs[:, 1]))
    except ValueError:
        roc_auc = float("nan")

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))

    return {
        "macro_f1": macro_f1,
        "balanced_accuracy": bal_acc,
        "accuracy": acc,
        "precision_neg1": float(prec[0]),
        "recall_neg1": float(rec[0]),
        "f1_neg1": float(f1_cls[0]),
        "precision_pos1": float(prec[1]),
        "recall_pos1": float(rec[1]),
        "f1_pos1": float(f1_cls[1]),
        "average_precision_pos1": ap_pos,
        "roc_auc": roc_auc,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "support_neg1": int(sup[0]),
        "support_pos1": int(sup[1]),
        "support_total": int(len(y_true)),
    }


def _predict_run(run_info: dict[str, Any], X: np.ndarray, device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    key = run_info["model_key"]
    art_path = Path(run_info["artifact_path"])
    if key == "majority":
        with art_path.open("rb") as f:
            bundle = pickle.load(f)
        clf = bundle["classifier"]
        dummy = np.zeros((len(X), 1))
        preds = clf.predict(dummy).astype(np.int64)
        probs = clf.predict_proba(dummy).astype(np.float64)
        return preds, probs

    if key == "logreg":
        with art_path.open("rb") as f:
            bundle = pickle.load(f)
        feats = extract_numerical_features(X)
        feats_s = bundle["scaler"].transform(feats)
        preds = bundle["classifier"].predict(feats_s).astype(np.int64)
        probs = bundle["classifier"].predict_proba(feats_s).astype(np.float64)
        return preds, probs

    model, payload = load_neural_checkpoint(art_path, device=device)
    prep = payload["preprocessing"]
    return predict_neural_batch(
        model,
        X,
        norm_mean=prep["train_mean"],
        norm_std=prep["train_std"],
        device=device,
    )


def run_evaluation(smoke: bool = False) -> dict[str, Any]:
    """Evaluate all trained runs on val and test splits, audit confidence, and run jitter stress test."""
    processed_dir, models_dir, metrics_dir = _resolve_dirs(smoke)
    metrics_dir.mkdir(parents=True, exist_ok=True)

    registry_path = models_dir / "model_registry.json"
    if not registry_path.exists():
        raise FileNotFoundError(f"Missing {registry_path}. Run `python -m src.train` first.")
    registry = load_json(registry_path)

    X_val = np.load(processed_dir / "val_X.npy")
    y_val = np.load(processed_dir / "val_y.npy")
    X_test = np.load(processed_dir / "test_X.npy")
    y_test = np.load(processed_dir / "test_y.npy")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[evaluate] Device: {device} | Evaluating {len(registry['runs'])} runs...")

    metric_rows: list[dict[str, Any]] = []
    pred_rows: list[dict[str, Any]] = []

    for run_info in registry["runs"]:
        for split_name, X_sp, y_sp in [("val", X_val, y_val), ("test", X_test, y_test)]:
            preds, probs = _predict_run(run_info, X_sp, device=device)
            m = compute_classification_metrics(y_sp, preds, probs)
            m.update(
                {
                    "model_key": run_info["model_key"],
                    "model_display_name": run_info["model_display_name"],
                    "seed": int(run_info["seed"]),
                    "split": split_name,
                    "param_count": int(run_info["param_count"]),
                    "best_epoch": int(run_info.get("best_epoch", 1)),
                    "duration_sec": float(run_info.get("duration_sec", 0.0)),
                }
            )
            metric_rows.append(m)

            if split_name == "test":
                conf = np.max(probs, axis=1)
                for idx in range(len(X_sp)):
                    t_id = int(y_sp[idx])
                    p_id = int(preds[idx])
                    pred_rows.append(
                        {
                            "model_key": run_info["model_key"],
                            "model_display_name": run_info["model_display_name"],
                            "seed": int(run_info["seed"]),
                            "test_index": idx,
                            "true_class_id": t_id,
                            "true_raw_label": ID_TO_RAW_LABEL[t_id],
                            "pred_class_id": p_id,
                            "pred_raw_label": ID_TO_RAW_LABEL[p_id],
                            "prob_neg1": float(probs[idx, 0]),
                            "prob_pos1": float(probs[idx, 1]),
                            "confidence": float(conf[idx]),
                            "is_correct": bool(t_id == p_id),
                        }
                    )

    metrics_df = pd.DataFrame(metric_rows)
    metrics_df.to_csv(metrics_dir / "metrics_by_seed.csv", index=False, encoding="utf-8")

    # Aggregate mean & std across seeds per (model_key, split)
    agg_cols = [
        "macro_f1",
        "balanced_accuracy",
        "accuracy",
        "precision_neg1",
        "recall_neg1",
        "precision_pos1",
        "recall_pos1",
        "average_precision_pos1",
        "roc_auc",
    ]
    summary_rows: list[dict[str, Any]] = []
    for (mkey, mname, split_name), grp in metrics_df.groupby(["model_key", "model_display_name", "split"], sort=False):
        row: dict[str, Any] = {
            "model_key": mkey,
            "model_display_name": mname,
            "split": split_name,
            "n_seeds": int(len(grp)),
            "param_count": int(grp["param_count"].iloc[0]),
            "support_total": int(grp["support_total"].iloc[0]),
        }
        for col in agg_cols:
            row[f"{col}_mean"] = float(grp[col].mean())
            row[f"{col}_std"] = float(grp[col].std(ddof=1)) if len(grp) > 1 else 0.0
        summary_rows.append(row)

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(metrics_dir / "metrics_summary.csv", index=False, encoding="utf-8")

    preds_df = pd.DataFrame(pred_rows)
    preds_df.to_csv(metrics_dir / "test_predictions.csv", index=False, encoding="utf-8")

    # Confidence audit & error analysis for the selected best model
    selected = registry["selected_model"]
    best_preds = preds_df[
        (preds_df["model_key"] == selected["model_key"]) & (preds_df["seed"] == int(selected["seed"]))
    ].copy()

    def _conf_stats(sub: pd.DataFrame) -> dict[str, Any]:
        if sub.empty:
            return {"count": 0, "min": None, "mean": None, "median": None, "max": None}
        c = sub["confidence"].to_numpy()
        return {
            "count": int(len(c)),
            "min": float(c.min()),
            "q25": float(np.quantile(c, 0.25)),
            "mean": float(c.mean()),
            "median": float(np.median(c)),
            "q75": float(np.quantile(c, 0.75)),
            "max": float(c.max()),
        }

    confidence_audit = {
        "selected_model": selected,
        "overall_correct": _conf_stats(best_preds[best_preds["is_correct"]]),
        "overall_error": _conf_stats(best_preds[~best_preds["is_correct"]]),
        "class_neg1_correct": _conf_stats(best_preds[(best_preds["true_raw_label"] == -1) & best_preds["is_correct"]]),
        "class_neg1_error_fp": _conf_stats(best_preds[(best_preds["true_raw_label"] == -1) & (~best_preds["is_correct"])]),
        "class_pos1_correct": _conf_stats(best_preds[(best_preds["true_raw_label"] == 1) & best_preds["is_correct"]]),
        "class_pos1_error_fn": _conf_stats(best_preds[(best_preds["true_raw_label"] == 1) & (~best_preds["is_correct"])]),
        "top_confident_errors": best_preds[~best_preds["is_correct"]]
        .sort_values("confidence", ascending=False)
        .head(10)
        .to_dict(orient="records"),
        "low_confidence_correct": best_preds[best_preds["is_correct"]]
        .sort_values("confidence", ascending=True)
        .head(6)
        .to_dict(orient="records"),
    }
    save_json(confidence_audit, metrics_dir / "confidence_audit.json")

    # Optional gradient saliency on representative error & success samples for best checkpoint
    best_model, best_payload = load_neural_checkpoint(models_dir / "best_model.pt", device=device)
    prep = best_payload["preprocessing"]
    sample_indices: list[int] = []
    for rec in confidence_audit["top_confident_errors"][:4]:
        sample_indices.append(int(rec["test_index"]))
    for cls_lbl in (-1, 1):
        sub_ok = best_preds[(best_preds["true_raw_label"] == cls_lbl) & best_preds["is_correct"]].sort_values(
            "confidence", ascending=False
        )
        if not sub_ok.empty:
            sample_indices.append(int(sub_ok.iloc[0]["test_index"]))

    sample_indices = sorted(set(sample_indices))
    saliency_map: dict[str, np.ndarray] = {}
    for sidx in sample_indices:
        sal = compute_gradient_saliency(
            best_model,
            X_test[sidx],
            norm_mean=prep["train_mean"],
            norm_std=prep["train_std"],
            device=device,
        )
        saliency_map[f"test_{sidx}"] = sal
    np.savez(metrics_dir / "saliency_samples.npz", **saliency_map)

    # Controlled Jitter Stress Test (strictly separate from standard test evaluation)
    # Deterministic noise generated once per sigma using STRESS_TEST_SEED
    rng = np.random.default_rng(STRESS_TEST_SEED)
    test_std_scale = float(X_test.std())
    stress_rows: list[dict[str, Any]] = []

    for sigma in JITTER_SIGMAS:
        if sigma == 0.0:
            X_noisy = X_test
        else:
            noise = rng.normal(loc=0.0, scale=sigma * test_std_scale, size=X_test.shape).astype(np.float32)
            X_noisy = X_test + noise

        for run_info in registry["runs"]:
            preds, probs = _predict_run(run_info, X_noisy, device=device)
            m = compute_classification_metrics(y_test, preds, probs)
            stress_rows.append(
                {
                    "model_key": run_info["model_key"],
                    "model_display_name": run_info["model_display_name"],
                    "seed": int(run_info["seed"]),
                    "jitter_sigma": float(sigma),
                    "macro_f1": m["macro_f1"],
                    "balanced_accuracy": m["balanced_accuracy"],
                    "average_precision_pos1": m["average_precision_pos1"],
                }
            )

    stress_df = pd.DataFrame(stress_rows)
    stress_df.to_csv(metrics_dir / "jitter_stress_test.csv", index=False, encoding="utf-8")

    stress_summary_rows = []
    for (mkey, mname, sigma), grp in stress_df.groupby(
        ["model_key", "model_display_name", "jitter_sigma"], sort=False
    ):
        stress_summary_rows.append(
            {
                "model_key": mkey,
                "model_display_name": mname,
                "jitter_sigma": float(sigma),
                "macro_f1_mean": float(grp["macro_f1"].mean()),
                "macro_f1_std": float(grp["macro_f1"].std(ddof=1)) if len(grp) > 1 else 0.0,
                "balanced_accuracy_mean": float(grp["balanced_accuracy"].mean()),
            }
        )
    stress_summary_df = pd.DataFrame(stress_summary_rows)

    summary_payload = {
        "smoke_mode": smoke,
        "selected_model": selected,
        "stress_test_seed": STRESS_TEST_SEED,
        "jitter_sigmas": JITTER_SIGMAS,
        "summary_table": summary_rows,
        "jitter_stress_summary": stress_summary_rows,
    }
    save_json(summary_payload, metrics_dir / "metrics_summary.json")

    test_summary = summary_df[summary_df["split"] == "test"]
    print("[evaluate] Locked Test Summary (mean +- std across seeds):")
    for _, r in test_summary.iterrows():
        print(
            f"  - {r['model_display_name']}: macro_f1={r['macro_f1_mean']:.4f}+-{r['macro_f1_std']:.4f}, "
            f"bal_acc={r['balanced_accuracy_mean']:.4f}, AP={r['average_precision_pos1_mean']:.4f}"
        )
    return summary_payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate trained models and run jitter stress test.")
    parser.add_argument("--smoke", action="store_true", help="Evaluate smoke-run models.")
    args = parser.parse_args()
    run_evaluation(smoke=args.smoke)


if __name__ == "__main__":
    main()
