"""TSML dataset parser, SHA-256 verifier, deduplicator, splitter, and EDA module.

Run from project root:
    python -m src.data_prep
    python -m src.data_prep --smoke
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.model_selection import StratifiedGroupKFold, StratifiedShuffleSplit

from src.config import (
    ARTIFACTS_DIR,
    CLASS_NAMES,
    DATASET_DIR,
    EXPECTED_SHA256,
    ID_TO_RAW_LABEL,
    PROCESSED_DIR,
    RAW_LABEL_TO_ID,
    SERIES_LENGTH,
    SPLIT_SEED,
    TEST_FILENAME,
    TRAIN_FILENAME,
    VAL_FRACTION,
)
from src.utils import compute_file_sha256, compute_series_hash, get_environment_metadata, save_json


def parse_tsml_file(file_path: Path, expected_length: int = SERIES_LENGTH) -> tuple[dict[str, str], np.ndarray, np.ndarray]:
    """Parse a TSML `.ts` / `.ts.txt` file with strict length and finiteness validation."""
    if not file_path.exists():
        raise FileNotFoundError(f"Dataset file not found: {file_path}")

    metadata: dict[str, str] = {}
    comments: list[str] = []
    sequences: list[list[float]] = []
    raw_labels: list[int] = []
    in_data = False

    with file_path.open("r", encoding="utf-8") as f:
        for line_num, raw_line in enumerate(f, start=1):
            line = raw_line.strip()
            if not line:
                continue
            if not in_data:
                if line.startswith("#"):
                    comments.append(line[1:].strip())
                    continue
                if line.lower() == "@data":
                    in_data = True
                    continue
                if line.startswith("@"):
                    parts = line[1:].split(maxsplit=1)
                    key = parts[0]
                    val = parts[1] if len(parts) > 1 else ""
                    metadata[key] = val
                    continue
                raise ValueError(f"Unexpected header line {line_num} before @data in {file_path.name}: {line[:80]}")

            # Inside @data section
            if ":" not in line:
                raise ValueError(f"Missing ':' label separator at line {line_num} in {file_path.name}")
            values_str, label_str = line.rsplit(":", 1)
            try:
                raw_label = int(label_str.strip())
            except ValueError as exc:
                raise ValueError(f"Invalid integer label '{label_str}' at line {line_num} in {file_path.name}") from exc

            if raw_label not in RAW_LABEL_TO_ID:
                raise ValueError(
                    f"Unexpected class label {raw_label} at line {line_num} in {file_path.name}; "
                    f"expected one of {sorted(RAW_LABEL_TO_ID.keys())}"
                )

            tokens = [t.strip() for t in values_str.split(",")]
            if len(tokens) != expected_length:
                raise ValueError(
                    f"Expected {expected_length} values at line {line_num} in {file_path.name}, got {len(tokens)}"
                )
            try:
                vals = [float(tok) for tok in tokens]
            except ValueError as exc:
                raise ValueError(f"Non-numeric value encountered at line {line_num} in {file_path.name}") from exc

            arr_row = np.asarray(vals, dtype=np.float64)
            if not np.all(np.isfinite(arr_row)):
                raise ValueError(f"Non-finite (NaN/Inf) values found at line {line_num} in {file_path.name}")

            sequences.append(vals)
            raw_labels.append(raw_label)

    if not in_data:
        raise ValueError(f"No @data section found in {file_path.name}")
    if not sequences:
        raise ValueError(f"No sequences parsed from {file_path.name}")

    metadata["_comments"] = "\n".join(comments)
    X = np.asarray(sequences, dtype=np.float32)
    y_raw = np.asarray(raw_labels, dtype=np.int64)
    return metadata, X, y_raw


def verify_dataset_hashes(dataset_dir: Path = DATASET_DIR) -> dict[str, Any]:
    """Verify SHA-256 digests of source dataset files against expected values."""
    report: dict[str, Any] = {}
    for fname, expected in EXPECTED_SHA256.items():
        fpath = dataset_dir / fname
        if not fpath.exists():
            raise FileNotFoundError(f"Missing required source file: {fpath}")
        actual = compute_file_sha256(fpath)
        match = actual.lower() == expected.lower()
        report[fname] = {
            "path": str(fpath.relative_to(dataset_dir.parent)).replace("\\", "/"),
            "size_bytes": fpath.stat().st_size,
            "expected_sha256": expected,
            "actual_sha256": actual,
            "verified": match,
        }
        if not match:
            raise ValueError(f"SHA-256 mismatch for {fname}: expected {expected}, got {actual}")
    return report


def _audit_duplicates(hashes: list[str], y_raw: np.ndarray) -> dict[str, Any]:
    """Count exact waveform duplicates and label conflicts within a split."""
    hash_to_indices: dict[str, list[int]] = defaultdict(list)
    for idx, h in enumerate(hashes):
        hash_to_indices[h].append(idx)

    dup_groups = {h: idxs for h, idxs in hash_to_indices.items() if len(idxs) > 1}
    conflict_groups = {}
    for h, idxs in dup_groups.items():
        labels = set(int(y_raw[i]) for i in idxs)
        if len(labels) > 1:
            conflict_groups[h] = {"indices": idxs, "labels": sorted(labels)}

    return {
        "total_rows": len(hashes),
        "unique_waveforms": len(hash_to_indices),
        "duplicate_extra_rows": len(hashes) - len(hash_to_indices),
        "duplicate_groups": len(dup_groups),
        "conflicting_label_groups": len(conflict_groups),
        "conflicting_details": conflict_groups,
    }


def _profile_signals(X: np.ndarray, y_id: np.ndarray) -> dict[str, Any]:
    """Compute distribution statistics for amplitude, per-series mean/var/peak, and extremes."""
    row_means = X.mean(axis=1)
    row_stds = X.std(axis=1)
    row_vars = X.var(axis=1)
    row_mins = X.min(axis=1)
    row_maxs = X.max(axis=1)
    row_abs_peaks = np.abs(X).max(axis=1)
    row_ptp = row_maxs - row_mins

    class_counts = {str(ID_TO_RAW_LABEL[k]): int((y_id == k).sum()) for k in sorted(ID_TO_RAW_LABEL)}

    # Check pairwise cosine similarity on a deterministic subsample for EDA speed
    rng = np.random.default_rng(SPLIT_SEED)
    sample_n = min(300, len(X))
    idx_sub = rng.choice(len(X), size=sample_n, replace=False)
    X_sub = X[idx_sub].astype(np.float64)
    norms = np.linalg.norm(X_sub, axis=1, keepdims=True) + 1e-12
    X_norm = X_sub / norms
    sim_mat = X_norm @ X_norm.T
    np.fill_diagonal(sim_mat, -np.inf)
    max_nn_cos = np.max(sim_mat, axis=1)

    return {
        "count": int(len(X)),
        "series_length": int(X.shape[1]),
        "non_finite_count": int((~np.isfinite(X)).sum()),
        "class_counts_raw_label": class_counts,
        "global_amplitude": {
            "mean": float(X.mean()),
            "std": float(X.std()),
            "min": float(X.min()),
            "q01": float(np.quantile(X, 0.01)),
            "median": float(np.median(X)),
            "q99": float(np.quantile(X, 0.99)),
            "max": float(X.max()),
            "pct_abs_gt_3": float((np.abs(X) > 3.0).mean() * 100.0),
            "pct_abs_gt_4": float((np.abs(X) > 4.0).mean() * 100.0),
        },
        "per_series_mean": {
            "mean": float(row_means.mean()),
            "std": float(row_means.std()),
            "min": float(row_means.min()),
            "max": float(row_means.max()),
        },
        "per_series_variance": {
            "mean": float(row_vars.mean()),
            "std": float(row_vars.std()),
            "min": float(row_vars.min()),
            "max": float(row_vars.max()),
        },
        "per_series_std": {
            "mean": float(row_stds.mean()),
            "min": float(row_stds.min()),
            "max": float(row_stds.max()),
        },
        "per_series_abs_peak": {
            "mean": float(row_abs_peaks.mean()),
            "median": float(np.median(row_abs_peaks)),
            "q95": float(np.quantile(row_abs_peaks, 0.95)),
            "max": float(row_abs_peaks.max()),
        },
        "per_series_ptp": {
            "mean": float(row_ptp.mean()),
            "min": float(row_ptp.min()),
            "max": float(row_ptp.max()),
        },
        "nearest_neighbor_cosine_sim_sample": {
            "sample_size": int(sample_n),
            "mean": float(max_nn_cos.mean()),
            "median": float(np.median(max_nn_cos)),
            "q95": float(np.quantile(max_nn_cos, 0.95)),
            "max": float(max_nn_cos.max()),
        },
    }


def _group_stratified_split(
    y_id: np.ndarray,
    groups: list[str],
    val_fraction: float = VAL_FRACTION,
    seed: int = SPLIT_SEED,
) -> tuple[np.ndarray, np.ndarray]:
    """Split indices into train/val stratified by class while keeping identical waveform hashes together."""
    n = len(y_id)
    unique_groups = len(set(groups))
    if unique_groups == n:
        splitter = StratifiedShuffleSplit(n_splits=1, test_size=val_fraction, random_state=seed)
        train_idx, val_idx = next(splitter.split(np.zeros(n), y_id))
        return train_idx, val_idx

    # StratifiedGroupKFold ensures identical waveforms stay in the same partition
    n_splits = max(2, int(round(1.0 / val_fraction)))
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    best_train, best_val = None, None
    best_diff = float("inf")
    target_val = val_fraction
    for tr_idx, va_idx in sgkf.split(np.zeros(n), y_id, groups=groups):
        frac = len(va_idx) / n
        diff = abs(frac - target_val)
        if diff < best_diff:
            best_diff = diff
            best_train, best_val = tr_idx, va_idx
    assert best_train is not None and best_val is not None
    return best_train, best_val


def run_data_preparation(smoke: bool = False) -> dict[str, Any]:
    """Run full data ingestion, SHA-256 verification, deduplication, split, and EDA."""
    out_dir = ARTIFACTS_DIR / ("processed_smoke" if smoke else "processed")
    out_dir.mkdir(parents=True, exist_ok=True)

    sha_report = verify_dataset_hashes(DATASET_DIR)

    train_meta, train_X_raw, train_y_raw = parse_tsml_file(DATASET_DIR / TRAIN_FILENAME)
    test_meta, test_X_raw, test_y_raw = parse_tsml_file(DATASET_DIR / TEST_FILENAME)

    if smoke:
        # Stratified small subset intentionally separated from full experiment
        rng = np.random.default_rng(SPLIT_SEED)
        tr_pos = np.where(train_y_raw == 1)[0][:60]
        tr_neg = np.where(train_y_raw == -1)[0][:60]
        tr_sel = np.concatenate([tr_neg, tr_pos])
        rng.shuffle(tr_sel)

        te_pos = np.where(test_y_raw == 1)[0][:30]
        te_neg = np.where(test_y_raw == -1)[0][:30]
        te_sel = np.concatenate([te_neg, te_pos])
        rng.shuffle(te_sel)

        train_X_raw = train_X_raw[tr_sel]
        train_y_raw = train_y_raw[tr_sel]
        test_X_raw = test_X_raw[te_sel]
        test_y_raw = test_y_raw[te_sel]
        train_orig_idx = tr_sel
        test_orig_idx = te_sel
    else:
        train_orig_idx = np.arange(len(train_X_raw))
        test_orig_idx = np.arange(len(test_X_raw))

    train_hashes = [compute_series_hash(row) for row in train_X_raw]
    test_hashes = [compute_series_hash(row) for row in test_X_raw]

    train_dup_audit = _audit_duplicates(train_hashes, train_y_raw)
    test_dup_audit = _audit_duplicates(test_hashes, test_y_raw)

    # Check cross-split exact overlap between train and official test
    test_hash_set = set(test_hashes)
    overlap_indices = [i for i, h in enumerate(train_hashes) if h in test_hash_set]
    overlap_count = len(overlap_indices)

    # Remove any train rows overlapping with test to strictly prevent leakage
    keep_mask = np.ones(len(train_X_raw), dtype=bool)
    if overlap_indices:
        keep_mask[overlap_indices] = False

    train_X_clean = train_X_raw[keep_mask]
    train_y_raw_clean = train_y_raw[keep_mask]
    train_hashes_clean = [h for h, keep in zip(train_hashes, keep_mask) if keep]
    train_orig_idx_clean = train_orig_idx[keep_mask]

    # Map raw labels {-1, 1} to classifier IDs {0, 1}
    train_y_id_clean = np.array([RAW_LABEL_TO_ID[int(v)] for v in train_y_raw_clean], dtype=np.int64)
    test_y_id = np.array([RAW_LABEL_TO_ID[int(v)] for v in test_y_raw], dtype=np.int64)

    # Create stratified ~15% validation split grouped by waveform hash
    tr_idx, val_idx = _group_stratified_split(
        train_y_id_clean,
        train_hashes_clean,
        val_fraction=VAL_FRACTION,
        seed=SPLIT_SEED,
    )

    X_train = train_X_clean[tr_idx]
    y_train = train_y_id_clean[tr_idx]
    X_val = train_X_clean[val_idx]
    y_val = train_y_id_clean[val_idx]
    X_test = test_X_raw
    y_test = test_y_id

    # Verify zero group leakage across train, val, and test
    tr_hash_set = set(train_hashes_clean[i] for i in tr_idx)
    val_hash_set = set(train_hashes_clean[i] for i in val_idx)
    leak_tr_val = len(tr_hash_set & val_hash_set)
    leak_tr_test = len(tr_hash_set & test_hash_set)
    leak_val_test = len(val_hash_set & test_hash_set)

    # Cross-split distribution mismatch check (KS test on per-series std and abs peak)
    ks_peak_tr_val = stats.ks_2samp(np.abs(X_train).max(axis=1), np.abs(X_val).max(axis=1))
    ks_peak_tr_test = stats.ks_2samp(np.abs(X_train).max(axis=1), np.abs(X_test).max(axis=1))
    ks_mean_tr_test = stats.ks_2samp(X_train.mean(axis=1), X_test.mean(axis=1))
    ks_std_tr_test = stats.ks_2samp(X_train.std(axis=1), X_test.std(axis=1))

    # Max cosine similarity between train and test (near-duplicate diagnostic)
    X_tr_norm = X_train.astype(np.float64) / (np.linalg.norm(X_train, axis=1, keepdims=True) + 1e-12)
    X_te_norm = X_test.astype(np.float64) / (np.linalg.norm(X_test, axis=1, keepdims=True) + 1e-12)
    cross_sim = X_te_norm @ X_tr_norm.T
    test_to_train_max_cos = np.max(cross_sim, axis=1)

    # Save arrays
    np.save(out_dir / "train_X.npy", X_train)
    np.save(out_dir / "train_y.npy", y_train)
    np.save(out_dir / "val_X.npy", X_val)
    np.save(out_dir / "val_y.npy", y_val)
    np.save(out_dir / "test_X.npy", X_test)
    np.save(out_dir / "test_y.npy", y_test)

    # Build manifest DataFrame
    manifest_rows: list[dict[str, Any]] = []
    for split_name, indices, X_arr, y_arr, orig_idxs, hashes_list, src_file in [
        ("train", tr_idx, X_train, y_train, train_orig_idx_clean[tr_idx], [train_hashes_clean[i] for i in tr_idx], TRAIN_FILENAME),
        ("val", val_idx, X_val, y_val, train_orig_idx_clean[val_idx], [train_hashes_clean[i] for i in val_idx], TRAIN_FILENAME),
        ("test", np.arange(len(X_test)), X_test, y_test, test_orig_idx, test_hashes, TEST_FILENAME),
    ]:
        for local_i in range(len(X_arr)):
            row = X_arr[local_i]
            cid = int(y_arr[local_i])
            manifest_rows.append(
                {
                    "sample_id": f"{split_name}_{local_i:04d}",
                    "split": split_name,
                    "source_file": src_file,
                    "source_row_index": int(orig_idxs[local_i]),
                    "class_id": cid,
                    "raw_label": ID_TO_RAW_LABEL[cid],
                    "class_name": CLASS_NAMES[cid],
                    "waveform_hash": hashes_list[local_i],
                    "mean": float(row.mean()),
                    "std": float(row.std()),
                    "min": float(row.min()),
                    "max": float(row.max()),
                    "abs_peak": float(np.abs(row).max()),
                }
            )
    manifest_df = pd.DataFrame(manifest_rows)
    manifest_df.to_csv(out_dir / "manifest.csv", index=False, encoding="utf-8")

    label_mapping = {
        "raw_label_to_id": {str(k): v for k, v in RAW_LABEL_TO_ID.items()},
        "id_to_raw_label": {str(k): v for k, v in ID_TO_RAW_LABEL.items()},
        "class_names": {str(k): v for k, v in CLASS_NAMES.items()},
        "domain_convention": (
            "FordA engine noise diagnosis (IEEE WCCI 2008 / TSML Archive). "
            "Raw label -1 (class_id=0) indicates symptom absent (Normal), "
            "and raw label 1 (class_id=1) indicates symptom present (Fault)."
        ),
        "tsml_header_train": {k: v for k, v in train_meta.items() if k != "_comments"},
        "tsml_header_test": {k: v for k, v in test_meta.items() if k != "_comments"},
    }
    save_json(label_mapping, out_dir / "label_mapping.json")
    save_json(sha_report, out_dir / "sha256_verification.json")

    data_audit = {
        "smoke_mode": smoke,
        "unit_of_observation": "Single fixed-length engine noise measurement sequence (500 ordered numeric samples, no sampling rate provided).",
        "target_definition": "Binary classification of engine symptom existence: raw label -1 -> class_id 0 (No Symptom), raw label 1 -> class_id 1 (Symptom Detected).",
        "primary_metric": "macro-F1",
        "secondary_metrics": ["balanced_accuracy", "per_class_precision", "per_class_recall", "average_precision_class_1", "confusion_matrix"],
        "usage_constraints": [
            "Sample index 0..499 represents discrete measurement order, NOT seconds (no sampling rate metadata).",
            "Do not convert signals to audio, spectrograms, or 2D images.",
            "Official test split is locked strictly for final evaluation and stress-testing; all model tuning uses internal validation only.",
        ],
        "counts_pipeline": {
            "raw_train_loaded": int(len(train_X_raw)),
            "raw_test_loaded": int(len(test_X_raw)),
            "train_removed_test_overlap": int(overlap_count),
            "train_after_overlap_removal": int(len(train_X_clean)),
            "train_split_final": int(len(X_train)),
            "val_split_final": int(len(X_val)),
            "test_split_final": int(len(X_test)),
        },
        "duplicates_and_conflicts": {
            "train": train_dup_audit,
            "test": test_dup_audit,
            "train_test_exact_overlap_count": int(overlap_count),
        },
        "leakage_verification": {
            "train_val_hash_overlap": int(leak_tr_val),
            "train_test_hash_overlap": int(leak_tr_test),
            "val_test_hash_overlap": int(leak_val_test),
        },
        "split_protocol": {
            "val_fraction_target": VAL_FRACTION,
            "val_fraction_actual": float(len(X_val) / len(train_X_clean)),
            "split_seed": SPLIT_SEED,
            "stratified": True,
            "grouped_by_waveform_hash": True,
        },
        "environment": get_environment_metadata(),
    }
    save_json(data_audit, out_dir / "data_audit.json")

    eda_summary = {
        "smoke_mode": smoke,
        "splits": {
            "train": _profile_signals(X_train, y_train),
            "val": _profile_signals(X_val, y_val),
            "test": _profile_signals(X_test, y_test),
        },
        "cross_split_diagnostics": {
            "ks_abs_peak_train_vs_val": {"statistic": float(ks_peak_tr_val.statistic), "pvalue": float(ks_peak_tr_val.pvalue)},
            "ks_abs_peak_train_vs_test": {"statistic": float(ks_peak_tr_test.statistic), "pvalue": float(ks_peak_tr_test.pvalue)},
            "ks_mean_train_vs_test": {"statistic": float(ks_mean_tr_test.statistic), "pvalue": float(ks_mean_tr_test.pvalue)},
            "ks_std_train_vs_test": {"statistic": float(ks_std_tr_test.statistic), "pvalue": float(ks_std_tr_test.pvalue)},
            "test_to_train_max_cosine_sim": {
                "mean": float(test_to_train_max_cos.mean()),
                "median": float(np.median(test_to_train_max_cos)),
                "q95": float(np.quantile(test_to_train_max_cos, 0.95)),
                "max": float(test_to_train_max_cos.max()),
            },
        },
    }
    save_json(eda_summary, out_dir / "eda_summary.json")

    return {
        "out_dir": str(out_dir),
        "data_audit": data_audit,
        "eda_summary": eda_summary,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare and audit FordA TSML dataset.")
    parser.add_argument("--smoke", action="store_true", help="Run small smoke dataset preparation separated from full artifacts.")
    args = parser.parse_args()
    result = run_data_preparation(smoke=args.smoke)
    counts = result["data_audit"]["counts_pipeline"]
    print(f"[data_prep] Saved processed artifacts to: {result['out_dir']}")
    print(f"[data_prep] Counts: {counts}")


if __name__ == "__main__":
    main()
