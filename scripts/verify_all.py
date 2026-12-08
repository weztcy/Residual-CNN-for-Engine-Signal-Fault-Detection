"""Full verification suite for artifacts, inference parity, input validation, and Streamlit routes.

Run from project root:
    python -m scripts.verify_all
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

from src.config import (
    ARTIFACTS_DIR,
    METRICS_DIR,
    MODELS_DIR,
    PROCESSED_DIR,
    PROJECT_ROOT,
    SCREENSHOTS_DIR,
    SERIES_LENGTH,
    VISUALIZATIONS_DIR,
)
from src.inference import parse_and_validate_signal_text, predict_single_signal


def main() -> None:
    print("=== 1. Required File & Structure Checks ===")
    required_files = [
        PROJECT_ROOT / "TASK.md",
        PROJECT_ROOT / "streamlit" / "app.py",
        PROJECT_ROOT / "requirements.txt",
        PROJECT_ROOT / ".streamlit" / "config.toml",
        PROCESSED_DIR / "train_X.npy",
        PROCESSED_DIR / "val_X.npy",
        PROCESSED_DIR / "test_X.npy",
        PROCESSED_DIR / "data_audit.json",
        PROCESSED_DIR / "eda_summary.json",
        PROCESSED_DIR / "sha256_verification.json",
        PROCESSED_DIR / "label_mapping.json",
        MODELS_DIR / "best_model.pt",
        MODELS_DIR / "model_registry.json",
        MODELS_DIR / "output_schema.json",
        METRICS_DIR / "metrics_summary.csv",
        METRICS_DIR / "metrics_by_seed.csv",
        METRICS_DIR / "test_predictions.csv",
        METRICS_DIR / "training_history.csv",
        METRICS_DIR / "jitter_stress_test.csv",
        METRICS_DIR / "confidence_audit.json",
        VISUALIZATIONS_DIR / "jumlah-per-kelas.png",
        VISUALIZATIONS_DIR / "contoh-gelombang.png",
        VISUALIZATIONS_DIR / "kurva-training.png",
        VISUALIZATIONS_DIR / "confusion-matrix.png",
        VISUALIZATIONS_DIR / "ketahanan-jitter.png",
        SCREENSHOTS_DIR / "full page" / "01-ikhtisar-full-page.png",
        SCREENSHOTS_DIR / "full page" / "02-evaluasi-full-page.png",
        SCREENSHOTS_DIR / "full page" / "03-demo-full-page.png",
        SCREENSHOTS_DIR / "full page" / "04-galeri-kesalahan-full-page.png",
        SCREENSHOTS_DIR / "16 9" / "01-ikhtisar-16-9.png",
        SCREENSHOTS_DIR / "16 9" / "02-evaluasi-16-9.png",
        SCREENSHOTS_DIR / "16 9" / "03-demo-16-9.png",
        SCREENSHOTS_DIR / "16 9" / "04-galeri-kesalahan-16-9.png",
    ]
    for p in required_files:
        assert p.exists() and p.stat().st_size > 0, f"Missing or empty required file: {p}"
    print(f"Verified {len(required_files)} required files exist and are non-empty.")

    print("=== 2. PNG Resolution Checks ===")
    for png in VISUALIZATIONS_DIR.glob("*.png"):
        with Image.open(png) as im:
            w, h = im.size
        assert w >= 1600, f"Chart {png.name} width {w} < 1600px"
    for png in (SCREENSHOTS_DIR / "full page").glob("*.png"):
        with Image.open(png) as im:
            w, h = im.size
        assert w == 2880 and h >= 2000, f"Screenshot {png.name} unexpected size {w}x{h}"
    for png in (SCREENSHOTS_DIR / "16 9").glob("*.png"):
        with Image.open(png) as im:
            w, h = im.size
        assert w == 3840 and h == 2160, f"Screenshot 16:9 {png.name} unexpected size {w}x{h}"

    print("=== 3. Full-Model Demo vs Evaluation Pipeline Parity ===")
    test_X = np.load(PROCESSED_DIR / "test_X.npy")
    preds_df = pd.read_csv(METRICS_DIR / "test_predictions.csv")
    best_ckpt = MODELS_DIR / "best_model.pt"
    ckpt = torch.load(best_ckpt, map_location="cpu", weights_only=False)

    sub_eval = preds_df[
        (preds_df["model_key"] == ckpt["model_key"]) & (preds_df["seed"] == int(ckpt["seed"]))
    ]
    for idx in [0, 1, 312, 1048, 1319]:
        row = sub_eval[sub_eval["test_index"] == idx].iloc[0]
        raw_txt = ",".join(f"{v:.8g}" for v in test_X[idx])
        sig_arr, _ = parse_and_validate_signal_text(raw_txt, expected_length=SERIES_LENGTH)
        demo_out = predict_single_signal(sig_arr, checkpoint_path=best_ckpt, device="cpu")
        assert demo_out["pred_raw_label"] == int(row["pred_raw_label"]), f"Label mismatch at idx={idx}"
        assert abs(demo_out["prob_class_pos1"] - float(row["prob_pos1"])) < 1e-4, f"Prob mismatch at idx={idx}"
        assert abs(demo_out["confidence"] - float(row["confidence"])) < 1e-4, f"Conf mismatch at idx={idx}"
    print("Full-model parity confirmed across 5 test samples (including error indices 312 and 1048).")

    print("=== 4. Strict Validator Negative Tests ===")
    invalid_cases = [
        "",
        "   \n  ",
        "1.0,2.0,3.0",
        ",".join(["0.1"] * 501),
        ",".join(["0.1"] * 499 + ["inf"]),
        ",".join(["0.1"] * 499 + ["nan"]),
        "@problemName FordA\n" + ",".join(["0.1"] * 500),
        "val_0,val_1\n" + ",".join(["0.1"] * 500),
        ",".join(["0.1"] * 500) + ":1\n" + ",".join(["0.2"] * 500) + ":-1",
    ]
    for case in invalid_cases:
        try:
            parse_and_validate_signal_text(case, expected_length=SERIES_LENGTH)
            raise AssertionError(f"Validator failed to reject invalid input: {case[:40]!r}")
        except ValueError:
            pass
    print(f"Rejected all {len(invalid_cases)} invalid input cases cleanly.")

    print("=== 5. Galeri Kesalahan Filter & Confidence Audit Consistency ===")
    with (METRICS_DIR / "confidence_audit.json").open("r", encoding="utf-8") as f:
        audit = json.load(f)
    err_df = sub_eval[~sub_eval["is_correct"]]
    assert len(err_df) == audit["overall_error"]["count"]
    assert abs(float(err_df["confidence"].mean()) - float(audit["overall_error"]["mean"])) < 1e-6
    print(f"Galeri filter verified: {len(err_df)} errors, mean confidence {err_df['confidence'].mean():.4f}.")
    print("[verify_all] ALL FULL VERIFICATION CHECKS PASSED!")


if __name__ == "__main__":
    main()
