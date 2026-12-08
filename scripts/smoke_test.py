"""End-to-end smoke verification for data_prep, train, evaluate, and inference parity.

Run from project root:
    python -m scripts.smoke_test
"""

from __future__ import annotations

import numpy as np

from src.config import ARTIFACTS_DIR, SERIES_LENGTH
from src.data_prep import run_data_preparation
from src.evaluate import run_evaluation
from src.inference import parse_and_validate_signal_text, predict_single_signal
from src.train import run_training


def main() -> None:
    print("=== 1. Smoke Data Preparation ===")
    prep_res = run_data_preparation(smoke=True)
    leak = prep_res["data_audit"]["leakage_verification"]
    assert leak["train_val_hash_overlap"] == 0, "Leakage between train and val!"
    assert leak["train_test_hash_overlap"] == 0, "Leakage between train and test!"

    print("=== 2. Verify Split Determinism on Repeat ===")
    y_val_1 = np.load(ARTIFACTS_DIR / "processed_smoke" / "val_y.npy")
    run_data_preparation(smoke=True)
    y_val_2 = np.load(ARTIFACTS_DIR / "processed_smoke" / "val_y.npy")
    assert np.array_equal(y_val_1, y_val_2), "Split must be deterministic across repeated runs!"

    print("=== 3. Smoke Training & Evaluation ===")
    run_training(smoke=True)
    run_evaluation(smoke=True)

    print("=== 4. Strict Input Validator Checks ===")
    bad_inputs = [
        ("", "empty input"),
        ("1,2,3", "wrong length"),
        (",".join(["0.5"] * 499 + ["nan"]), "NaN value"),
        ("@relation FordA\n" + ",".join(["0.1"] * SERIES_LENGTH), "invalid TSML header"),
    ]
    for bad_txt, desc in bad_inputs:
        try:
            parse_and_validate_signal_text(bad_txt)
            raise AssertionError(f"Expected ValueError for {desc}")
        except ValueError:
            pass

    print("=== 5. Inference Parity Check (Smoke Checkpoint vs Evaluation Pipeline) ===")
    import pandas as pd

    smoke_test_X = np.load(ARTIFACTS_DIR / "processed_smoke" / "test_X.npy")
    smoke_preds_df = pd.read_csv(ARTIFACTS_DIR / "metrics_smoke" / "test_predictions.csv")
    best_ckpt = ARTIFACTS_DIR / "models_smoke" / "best_model.pt"

    import torch
    ckpt = torch.load(best_ckpt, map_location="cpu", weights_only=False)
    eval_row = smoke_preds_df[
        (smoke_preds_df["model_key"] == ckpt["model_key"])
        & (smoke_preds_df["seed"] == int(ckpt["seed"]))
        & (smoke_preds_df["test_index"] == 0)
    ].iloc[0]

    single_txt = ",".join(f"{v:.8g}" for v in smoke_test_X[0])
    parsed_sig, _ = parse_and_validate_signal_text(single_txt)
    demo_res = predict_single_signal(parsed_sig, checkpoint_path=best_ckpt, device="cpu")
    assert demo_res["pred_raw_label"] == int(eval_row["pred_raw_label"]), "Label mismatch!"
    assert abs(demo_res["prob_class_pos1"] - float(eval_row["prob_pos1"])) < 1e-5, "Probability mismatch!"

    print("[smoke_test] ALL SMOKE CHECKS PASSED!")


if __name__ == "__main__":
    main()
