"""Training pipeline for baselines, Residual CNN 1D, Plain CNN ablation, and train-only jitter variant.

Run from project root:
    python -m src.train
    python -m src.train --smoke
"""

from __future__ import annotations

import argparse
import pickle
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

from src.config import (
    ARTIFACTS_DIR,
    CLASS_NAMES,
    EXPERIMENT_SEEDS,
    ID_TO_RAW_LABEL,
    RAW_LABEL_TO_ID,
    SERIES_LENGTH,
)
from src.features import FEATURE_NAMES, extract_numerical_features
from src.models import build_plain_cnn_1d, build_residual_cnn_1d
from src.utils import get_environment_metadata, save_json, set_global_seed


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


def _load_splits(processed_dir: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    required = ["train_X.npy", "train_y.npy", "val_X.npy", "val_y.npy", "test_X.npy", "test_y.npy"]
    for fname in required:
        if not (processed_dir / fname).exists():
            raise FileNotFoundError(
                f"Missing processed file {processed_dir / fname}. Run `python -m src.data_prep` first."
            )
    return (
        np.load(processed_dir / "train_X.npy"),
        np.load(processed_dir / "train_y.npy"),
        np.load(processed_dir / "val_X.npy"),
        np.load(processed_dir / "val_y.npy"),
        np.load(processed_dir / "test_X.npy"),
        np.load(processed_dir / "test_y.npy"),
    )


def train_baselines(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    models_dir: Path,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Train Majority and Logistic Regression baselines using train-only preprocessing."""
    results: list[dict[str, Any]] = []

    # 1. Majority class baseline
    t0 = time.perf_counter()
    maj = DummyClassifier(strategy="most_frequent")
    maj.fit(np.zeros((len(y_train), 1)), y_train)
    val_pred_maj = maj.predict(np.zeros((len(y_val), 1)))
    val_f1_maj = float(f1_score(y_val, val_pred_maj, average="macro", zero_division=0))
    maj_dur = time.perf_counter() - t0
    with (models_dir / "majority_baseline.pkl").open("wb") as f:
        pickle.dump({"classifier": maj, "model_key": "majority", "model_display_name": "Majority Baseline"}, f)
    results.append(
        {
            "model_key": "majority",
            "model_display_name": "Majority Baseline",
            "seed": seed,
            "val_macro_f1": val_f1_maj,
            "param_count": 1,
            "duration_sec": maj_dur,
            "best_epoch": 1,
            "artifact_path": str((models_dir / "majority_baseline.pkl").as_posix()),
        }
    )

    # 2. Logistic Regression on numerical statistical + spectral features
    t0 = time.perf_counter()
    feats_tr = extract_numerical_features(X_train)
    feats_val = extract_numerical_features(X_val)

    scaler = StandardScaler()
    feats_tr_s = scaler.fit_transform(feats_tr)
    feats_val_s = scaler.transform(feats_val)

    best_c = 1.0
    best_clf = None
    best_val_f1 = -1.0
    for c_val in (0.01, 0.1, 1.0, 10.0):
        clf = LogisticRegression(C=c_val, max_iter=2000, random_state=seed)
        clf.fit(feats_tr_s, y_train)
        pred_v = clf.predict(feats_val_s)
        f1_v = float(f1_score(y_val, pred_v, average="macro", zero_division=0))
        if f1_v > best_val_f1:
            best_val_f1 = f1_v
            best_c = c_val
            best_clf = clf
    assert best_clf is not None
    lr_dur = time.perf_counter() - t0
    param_count = int(best_clf.coef_.size + best_clf.intercept_.size)
    with (models_dir / "logreg_baseline.pkl").open("wb") as f:
        pickle.dump(
            {
                "classifier": best_clf,
                "scaler": scaler,
                "feature_names": FEATURE_NAMES,
                "best_C": best_c,
                "model_key": "logreg",
                "model_display_name": "Logistic Regression (Stats+Spectral)",
            },
            f,
        )
    results.append(
        {
            "model_key": "logreg",
            "model_display_name": "Logistic Regression (Stats+Spectral)",
            "seed": seed,
            "val_macro_f1": best_val_f1,
            "best_C": best_c,
            "param_count": param_count,
            "duration_sec": lr_dur,
            "best_epoch": 1,
            "artifact_path": str((models_dir / "logreg_baseline.pkl").as_posix()),
        }
    )
    return results


def train_single_neural_run(
    model_key: str,
    model_display_name: str,
    use_residual: bool,
    train_jitter_sigma: float,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    seed: int,
    device: torch.device,
    models_dir: Path,
    max_epochs: int = 50,
    patience: int = 12,
    batch_size: int = 64,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Train one neural model run with early stopping on validation macro-F1."""
    set_global_seed(seed)

    # Fit global scaling statistics strictly on train partition
    train_mean = float(X_train.mean())
    train_std = float(X_train.std())

    X_tr_norm = ((X_train.astype(np.float32) - train_mean) / (train_std + 1e-8))
    X_va_norm = ((X_val.astype(np.float32) - train_mean) / (train_std + 1e-8))

    tr_ds = TensorDataset(torch.from_numpy(X_tr_norm).unsqueeze(1), torch.from_numpy(y_train).long())
    va_ds = TensorDataset(torch.from_numpy(X_va_norm).unsqueeze(1), torch.from_numpy(y_val).long())

    generator = torch.Generator()
    generator.manual_seed(seed)
    tr_loader = DataLoader(tr_ds, batch_size=batch_size, shuffle=True, generator=generator)
    va_loader = DataLoader(va_ds, batch_size=256, shuffle=False)

    model = build_residual_cnn_1d() if use_residual else build_plain_cnn_1d()
    model.to(device)
    param_count = model.count_parameters()

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_epochs, eta_min=1e-5)

    best_val_f1 = -1.0
    best_epoch = 0
    best_state = None
    no_improve = 0
    history_rows: list[dict[str, Any]] = []

    t0 = time.perf_counter()
    for epoch in range(1, max_epochs + 1):
        model.train()
        tr_loss_sum = 0.0
        tr_total = 0
        tr_preds_list: list[np.ndarray] = []
        tr_targets_list: list[np.ndarray] = []

        for xb, yb in tr_loader:
            xb = xb.to(device)
            yb = yb.to(device)
            if train_jitter_sigma > 0.0:
                noise = torch.randn_like(xb) * train_jitter_sigma
                xb = xb + noise

            optimizer.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()

            bs = yb.size(0)
            tr_loss_sum += float(loss.item()) * bs
            tr_total += bs
            tr_preds_list.append(torch.argmax(logits.detach(), dim=-1).cpu().numpy())
            tr_targets_list.append(yb.cpu().numpy())

        scheduler.step()
        train_loss = tr_loss_sum / max(1, tr_total)
        train_f1 = float(
            f1_score(
                np.concatenate(tr_targets_list),
                np.concatenate(tr_preds_list),
                average="macro",
                zero_division=0,
            )
        )

        # Validation pass
        model.eval()
        va_loss_sum = 0.0
        va_total = 0
        va_preds_list: list[np.ndarray] = []
        va_targets_list: list[np.ndarray] = []
        with torch.no_grad():
            for xb, yb in va_loader:
                xb = xb.to(device)
                yb = yb.to(device)
                logits = model(xb)
                loss = criterion(logits, yb)
                bs = yb.size(0)
                va_loss_sum += float(loss.item()) * bs
                va_total += bs
                va_preds_list.append(torch.argmax(logits, dim=-1).cpu().numpy())
                va_targets_list.append(yb.cpu().numpy())

        val_loss = va_loss_sum / max(1, va_total)
        val_f1 = float(
            f1_score(
                np.concatenate(va_targets_list),
                np.concatenate(va_preds_list),
                average="macro",
                zero_division=0,
            )
        )

        history_rows.append(
            {
                "model_key": model_key,
                "model_display_name": model_display_name,
                "seed": seed,
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "train_macro_f1": train_f1,
                "val_macro_f1": val_f1,
                "lr": float(optimizer.param_groups[0]["lr"]),
            }
        )

        if val_f1 > best_val_f1 + 1e-6:
            best_val_f1 = val_f1
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    duration = time.perf_counter() - t0
    assert best_state is not None

    ckpt_path = models_dir / f"{model_key}_seed{seed}.pt"
    payload = {
        "model_key": model_key,
        "model_display_name": model_display_name,
        "seed": seed,
        "model_config": model.config,
        "param_count": param_count,
        "train_jitter_sigma": train_jitter_sigma,
        "best_epoch": best_epoch,
        "epochs_ran": len(history_rows),
        "val_macro_f1": best_val_f1,
        "duration_sec": duration,
        "preprocessing": {
            "train_mean": train_mean,
            "train_std": train_std,
            "series_length": SERIES_LENGTH,
        },
        "hyperparameters": {
            "max_epochs": max_epochs,
            "patience": patience,
            "batch_size": batch_size,
            "lr": lr,
            "weight_decay": weight_decay,
            "optimizer": "AdamW",
            "scheduler": "CosineAnnealingLR",
        },
        "state_dict": best_state,
    }
    torch.save(payload, ckpt_path)

    run_summary = {
        "model_key": model_key,
        "model_display_name": model_display_name,
        "seed": seed,
        "val_macro_f1": best_val_f1,
        "best_epoch": best_epoch,
        "epochs_ran": len(history_rows),
        "param_count": param_count,
        "train_jitter_sigma": train_jitter_sigma,
        "duration_sec": duration,
        "artifact_path": str(ckpt_path.as_posix()),
    }
    return run_summary, history_rows


def run_training(smoke: bool = False) -> dict[str, Any]:
    """Run full training suite across baselines and multi-seed neural models."""
    processed_dir, models_dir, metrics_dir = _resolve_dirs(smoke)
    models_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)

    X_train, y_train, X_val, y_val, _, _ = _load_splits(processed_dir)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    seeds = [42] if smoke else EXPERIMENT_SEEDS
    max_epochs = 4 if smoke else 50
    patience = 4 if smoke else 12

    print(f"[train] Device: {device} | Smoke: {smoke} | Seeds: {seeds}")
    print(f"[train] Train shape: {X_train.shape}, Val shape: {X_val.shape}")

    registry_runs: list[dict[str, Any]] = []
    all_history: list[dict[str, Any]] = []

    # 1. Baselines
    baseline_runs = train_baselines(X_train, y_train, X_val, y_val, models_dir=models_dir, seed=seeds[0])
    registry_runs.extend(baseline_runs)
    for b in baseline_runs:
        print(f"[train] {b['model_display_name']}: val_macro_f1={b['val_macro_f1']:.4f} (params={b['param_count']})")

    # 2. Neural architectures: Residual CNN (primary), Plain CNN (ablation), Residual CNN + Train Jitter (aug ablation)
    neural_specs = [
        ("residual_cnn", "Residual CNN 1D", True, 0.0),
        ("plain_cnn", "Plain CNN 1D (No Skip Ablation)", False, 0.0),
        ("residual_cnn_jitter", "Residual CNN 1D + Train Jitter (sigma=0.05)", True, 0.05),
    ]

    for model_key, display_name, use_residual, jitter_sigma in neural_specs:
        for seed in seeds:
            run_info, hist = train_single_neural_run(
                model_key=model_key,
                model_display_name=display_name,
                use_residual=use_residual,
                train_jitter_sigma=jitter_sigma,
                X_train=X_train,
                y_train=y_train,
                X_val=X_val,
                y_val=y_val,
                seed=seed,
                device=device,
                models_dir=models_dir,
                max_epochs=max_epochs,
                patience=patience,
            )
            registry_runs.append(run_info)
            all_history.extend(hist)
            print(
                f"[train] {display_name} [seed={seed}]: val_macro_f1={run_info['val_macro_f1']:.4f} "
                f"@ epoch {run_info['best_epoch']}/{run_info['epochs_ran']} "
                f"(params={run_info['param_count']:,}, {run_info['duration_sec']:.1f}s)"
            )

    # Select best neural model strictly via validation macro-F1
    neural_runs = [r for r in registry_runs if r["model_key"] not in ("majority", "logreg")]
    # Rank architecture families by mean val_macro_f1, then pick best seed of winning family
    by_family: dict[str, list[dict[str, Any]]] = {}
    for r in neural_runs:
        by_family.setdefault(r["model_key"], []).append(r)

    family_scores = {
        k: float(np.mean([x["val_macro_f1"] for x in runs]))
        for k, runs in by_family.items()
    }
    best_family = max(family_scores, key=lambda k: family_scores[k])
    best_run = max(by_family[best_family], key=lambda x: x["val_macro_f1"])

    best_ckpt_src = Path(best_run["artifact_path"])
    best_ckpt_dst = models_dir / "best_model.pt"
    best_payload = torch.load(best_ckpt_src, map_location="cpu", weights_only=False)
    torch.save(best_payload, best_ckpt_dst)

    hist_df = pd.DataFrame(all_history)
    hist_df.to_csv(metrics_dir / "training_history.csv", index=False, encoding="utf-8")

    output_schema = {
        "input_shape": [1, SERIES_LENGTH],
        "input_dtype": "float32",
        "expected_length": SERIES_LENGTH,
        "preprocessing": best_payload["preprocessing"],
        "class_mapping": {str(k): v for k, v in CLASS_NAMES.items()},
        "raw_label_to_id": {str(k): v for k, v in RAW_LABEL_TO_ID.items()},
        "id_to_raw_label": {str(k): v for k, v in ID_TO_RAW_LABEL.items()},
        "outputs": {
            "pred_class_id": "int in {0, 1}",
            "pred_raw_label": "int in {-1, 1}",
            "pred_class_name": "string",
            "prob_class_neg1": "float in [0, 1]",
            "prob_class_pos1": "float in [0, 1]",
            "confidence": "max(prob_class_neg1, prob_class_pos1)",
        },
    }
    save_json(output_schema, models_dir / "output_schema.json")

    registry = {
        "smoke_mode": smoke,
        "device_used": str(device),
        "environment": get_environment_metadata(),
        "selection_criterion": (
            "Model family selected by highest mean validation macro-F1 across experiment seeds; "
            "representative checkpoint chosen by highest validation macro-F1 within the winning family. "
            "Test split is never accessed during training or selection."
        ),
        "family_mean_val_macro_f1": family_scores,
        "selected_model": best_run,
        "best_model_path": str(best_ckpt_dst.as_posix()),
        "runs": registry_runs,
    }
    save_json(registry, models_dir / "model_registry.json")
    print(
        f"[train] Selected best checkpoint: {best_run['model_display_name']} (seed={best_run['seed']}, "
        f"val_macro_f1={best_run['val_macro_f1']:.4f}) -> {best_ckpt_dst}"
    )
    return registry


def main() -> None:
    parser = argparse.ArgumentParser(description="Train FordA baselines and 1D CNN models.")
    parser.add_argument("--smoke", action="store_true", help="Run fast smoke training on smoke dataset.")
    args = parser.parse_args()
    run_training(smoke=args.smoke)


if __name__ == "__main__":
    main()
