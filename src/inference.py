"""Shared inference and strict input validation pipeline for CLI evaluation and Streamlit Demo."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from src.config import CLASS_NAMES, ID_TO_RAW_LABEL, MODELS_DIR, RAW_LABEL_TO_ID, SERIES_LENGTH
from src.features import extract_numerical_features
from src.models import SignalCNN1D


def parse_and_validate_signal_text(
    raw_text: str,
    expected_length: int = SERIES_LENGTH,
) -> tuple[np.ndarray, int | None]:
    """Parse and strictly validate a single 500-point signal from CSV, TXT, or TSML line.

    Supported single-sequence formats:
    - Comma-separated 500 floats (or whitespace/newline-separated 500 floats).
    - Single TSML data row (`v1,v2,...,v500:label`) where label is `-1` or `1`.
    - Optional single-column CSV with 500 numeric rows (and optional numeric/known header rejected if invalid).

    Rejects:
    - Empty input
    - Multi-row datasets (>1 sequence)
    - Invalid headers or non-numeric tokens
    - Wrong length (!= 500)
    - Non-finite values (NaN, Inf, -Inf)
    """
    if raw_text is None or not isinstance(raw_text, str):
        raise ValueError("Input must be a non-empty UTF-8 text string.")

    text = raw_text.strip()
    if not text:
        raise ValueError("Input is empty. Provide exactly 500 finite numeric measurements.")

    # Reject TSML header metadata if someone uploads an entire .ts file instead of one sequence
    lines = [ln.strip() for ln in text.splitlines() if ln.strip() and not ln.strip().startswith("#")]
    if not lines:
        raise ValueError("No numeric signal values found after stripping comments/blank lines.")

    if any(ln.startswith("@") for ln in lines):
        raise ValueError(
            "Invalid header detected ('@...' TSML header). "
            "Upload or paste a single 500-point sequence (comma/newline-separated numbers or a single 'v1,...,v500:label' row)."
        )

    optional_raw_label: int | None = None

    if len(lines) == 1:
        single = lines[0]
        if ":" in single:
            values_part, label_part = single.rsplit(":", 1)
            try:
                lbl = int(label_part.strip())
            except ValueError as exc:
                raise ValueError(f"Invalid TSML label after ':': '{label_part.strip()}'.") from exc
            if lbl not in RAW_LABEL_TO_ID:
                raise ValueError(f"Invalid class label '{lbl}'. Expected -1 or 1.")
            optional_raw_label = lbl
            single = values_part
        # Split by comma first, fallback to whitespace if no commas
        tokens = [t.strip() for t in single.split(",") if t.strip()] if "," in single else single.split()
    else:
        # Multi-line single sequence (e.g., 500 lines of 1 number, or 10 lines of 50 numbers)
        # Reject multi-sequence CSVs (e.g., multiple lines each having 500 values or headers)
        if ":" in lines[0]:
            raise ValueError("Multiple TSML rows detected. Please provide exactly one sequence of 500 values.")
        tokens = []
        for idx, ln in enumerate(lines):
            row_toks = [t.strip() for t in ln.split(",") if t.strip()] if "," in ln else ln.split()
            if idx == 0 and any(_is_non_numeric(tok) for tok in row_toks):
                raise ValueError(
                    f"Invalid header or non-numeric token on line 1 ('{ln[:60]}'). "
                    "Remove headers and provide 500 finite numbers."
                )
            tokens.extend(row_toks)

    if len(tokens) != expected_length:
        raise ValueError(
            f"Invalid signal length: expected {expected_length} values, got {len(tokens)}."
        )

    vals: list[float] = []
    for i, tok in enumerate(tokens):
        try:
            v = float(tok)
        except ValueError as exc:
            raise ValueError(f"Invalid non-numeric value at index {i}: '{tok}'.") from exc
        if not np.isfinite(v):
            raise ValueError(f"Non-finite value ({tok}) found at index {i}; all 500 values must be finite.")
        vals.append(v)

    arr = np.asarray(vals, dtype=np.float32)
    return arr, optional_raw_label


def _is_non_numeric(token: str) -> bool:
    try:
        float(token)
        return False
    except ValueError:
        return True


def load_neural_checkpoint(checkpoint_path: Path, device: str | torch.device = "cpu") -> tuple[SignalCNN1D, dict[str, Any]]:
    """Load a saved SignalCNN1D checkpoint and its preprocessing metadata."""
    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Model checkpoint not found at {checkpoint_path}. Run `python -m src.train` first."
        )
    payload = torch.load(checkpoint_path, map_location=device, weights_only=False)
    cfg = payload["model_config"]
    model = SignalCNN1D(
        in_channels=int(cfg["in_channels"]),
        num_classes=int(cfg["num_classes"]),
        channels=tuple(cfg["channels"]),
        kernel_sizes=tuple(cfg["kernel_sizes"]),
        dropout=float(cfg["dropout"]),
        use_residual=bool(cfg["use_residual"]),
    )
    model.load_state_dict(payload["state_dict"])
    model.to(device)
    model.eval()
    return model, payload


@torch.no_grad()
def predict_neural_batch(
    model: SignalCNN1D,
    X: np.ndarray,
    norm_mean: float = 0.0,
    norm_std: float = 1.0,
    batch_size: int = 256,
    device: str | torch.device = "cpu",
) -> tuple[np.ndarray, np.ndarray]:
    """Run deterministic inference on shape (N, 500) returning (pred_ids, probs)."""
    if X.ndim == 1:
        X = X[None, :]
    if X.shape[1] != SERIES_LENGTH:
        raise ValueError(f"Expected sequence length {SERIES_LENGTH}, got {X.shape[1]}")
    if not np.all(np.isfinite(X)):
        raise ValueError("Input contains non-finite values.")

    X_norm = (X.astype(np.float32) - float(norm_mean)) / (float(norm_std) + 1e-8)
    tensor_x = torch.from_numpy(X_norm).unsqueeze(1)  # (N, 1, 500)

    probs_list: list[np.ndarray] = []
    model.eval()
    for start in range(0, len(tensor_x), batch_size):
        xb = tensor_x[start : start + batch_size].to(device)
        logits = model(xb)
        probs = torch.softmax(logits, dim=-1).cpu().numpy()
        probs_list.append(probs)

    all_probs = np.vstack(probs_list)
    preds = np.argmax(all_probs, axis=1)
    return preds.astype(np.int64), all_probs.astype(np.float64)


def predict_single_signal(
    signal: np.ndarray,
    checkpoint_path: Path = MODELS_DIR / "best_model.pt",
    device: str | torch.device = "cpu",
) -> dict[str, Any]:
    """Run inference for a single 500-point sequence using the exact evaluation preprocessing."""
    if signal.ndim != 1 or signal.shape[0] != SERIES_LENGTH:
        raise ValueError(f"Signal must have shape ({SERIES_LENGTH},), got {signal.shape}.")
    if not np.all(np.isfinite(signal)):
        raise ValueError("Signal contains NaN or Inf values.")

    model, payload = load_neural_checkpoint(checkpoint_path, device=device)
    prep = payload.get("preprocessing", {"train_mean": 0.0, "train_std": 1.0})
    preds, probs = predict_neural_batch(
        model,
        signal[None, :],
        norm_mean=prep["train_mean"],
        norm_std=prep["train_std"],
        device=device,
    )
    pred_id = int(preds[0])
    prob_neg = float(probs[0, 0])
    prob_pos = float(probs[0, 1])
    confidence = float(probs[0, pred_id])
    return {
        "model_key": payload.get("model_key", "residual_cnn"),
        "model_display_name": payload.get("model_display_name", "Residual CNN 1D"),
        "seed": payload.get("seed"),
        "pred_class_id": pred_id,
        "pred_raw_label": ID_TO_RAW_LABEL[pred_id],
        "pred_class_name": CLASS_NAMES[pred_id],
        "prob_class_neg1": prob_neg,
        "prob_class_pos1": prob_pos,
        "confidence": confidence,
    }


def compute_gradient_saliency(
    model: SignalCNN1D,
    signal: np.ndarray,
    norm_mean: float = 0.0,
    norm_std: float = 1.0,
    target_class: int | None = None,
    device: str | torch.device = "cpu",
) -> np.ndarray:
    """Compute |d(logit[target_class])/d(input)| as an optional model-association saliency profile."""
    model.eval()
    x_norm = (signal.astype(np.float32) - float(norm_mean)) / (float(norm_std) + 1e-8)
    tx = torch.from_numpy(x_norm).unsqueeze(0).unsqueeze(0).to(device)
    tx.requires_grad_(True)
    logits = model(tx)
    if target_class is None:
        target_class = int(torch.argmax(logits, dim=-1).item())
    score = logits[0, target_class]
    model.zero_grad(set_to_none=True)
    score.backward()
    sal = tx.grad.detach().abs().squeeze().cpu().numpy()
    return sal


def predict_logreg_batch(logreg_artifact_path: Path, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Run LogisticRegression baseline inference on shape (N, 500)."""
    import pickle

    with logreg_artifact_path.open("rb") as f:
        bundle = pickle.load(f)
    feats = extract_numerical_features(X)
    feats_scaled = bundle["scaler"].transform(feats)
    probs = bundle["classifier"].predict_proba(feats_scaled)
    preds = np.argmax(probs, axis=1)
    return preds.astype(np.int64), probs.astype(np.float64)


def load_output_schema(models_dir: Path = MODELS_DIR) -> dict[str, Any]:
    path = models_dir / "output_schema.json"
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)
