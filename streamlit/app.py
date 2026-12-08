"""Streamlit multipage application: Residual CNN for Engine Signal Fault Detection.

Run from project root:
    python -m streamlit run app.py
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.config import (
    CLASS_NAMES,
    ID_TO_RAW_LABEL,
    METRICS_DIR,
    MODELS_DIR,
    PROCESSED_DIR,
    PROJECT_TITLE,
    SERIES_LENGTH,
)
from src.inference import (
    compute_gradient_saliency,
    load_neural_checkpoint,
    parse_and_validate_signal_text,
    predict_single_signal,
)

st.set_page_config(
    page_title=PROJECT_TITLE,
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Subtle dark-theme CSS polish without breaking Streamlit layout or causing horizontal overflow
st.markdown(
    """
    <style>
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2.5rem;
        max-width: 1320px;
    }
    div[data-testid="stMetric"] {
        background-color: #161B22;
        border: 1px solid #30363D;
        border-radius: 8px;
        padding: 0.75rem 1rem;
    }
    .stDataFrame {
        border: 1px solid #30363D;
        border-radius: 8px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

PLOTLY_LAYOUT_BASE = dict(
    template="plotly_dark",
    paper_bgcolor="#161B22",
    plot_bgcolor="#0E1117",
    font=dict(color="#E6EDF3", size=12),
    margin=dict(l=55, r=25, t=50, b=45),
    legend=dict(bgcolor="rgba(22,27,34,0.85)", bordercolor="#30363D", borderwidth=1),
)


@st.cache_data(show_spinner=False)
def load_processed_arrays() -> dict[str, Any]:
    required = ["train_X.npy", "train_y.npy", "val_X.npy", "val_y.npy", "test_X.npy", "test_y.npy"]
    missing = [f for f in required if not (PROCESSED_DIR / f).exists()]
    if missing:
        raise FileNotFoundError(
            f"Data olahan belum tersedia ({', '.join(missing)}). "
            "Jalankan `python -m src.data_prep` dari root proyek."
        )
    data = {
        "train_X": np.load(PROCESSED_DIR / "train_X.npy"),
        "train_y": np.load(PROCESSED_DIR / "train_y.npy"),
        "val_X": np.load(PROCESSED_DIR / "val_X.npy"),
        "val_y": np.load(PROCESSED_DIR / "val_y.npy"),
        "test_X": np.load(PROCESSED_DIR / "test_X.npy"),
        "test_y": np.load(PROCESSED_DIR / "test_y.npy"),
    }
    for jname, key in [
        ("data_audit.json", "data_audit"),
        ("eda_summary.json", "eda_summary"),
        ("sha256_verification.json", "sha256"),
        ("label_mapping.json", "label_mapping"),
    ]:
        p = PROCESSED_DIR / jname
        if p.exists():
            with p.open("r", encoding="utf-8") as f:
                data[key] = json.load(f)
    return data


@st.cache_data(show_spinner=False)
def load_metrics_artifacts() -> dict[str, Any]:
    required = [
        METRICS_DIR / "metrics_summary.csv",
        METRICS_DIR / "metrics_by_seed.csv",
        METRICS_DIR / "test_predictions.csv",
        METRICS_DIR / "jitter_stress_test.csv",
        METRICS_DIR / "training_history.csv",
        MODELS_DIR / "model_registry.json",
    ]
    missing = [str(p.relative_to(PROCESSED_DIR.parent.parent)) for p in required if not p.exists()]
    if missing:
        raise FileNotFoundError(
            "Artefak evaluasi atau model belum lengkap:\n- "
            + "\n- ".join(missing)
            + "\nJalankan `python -m src.train` lalu `python -m src.evaluate` dari root proyek."
        )

    with (MODELS_DIR / "model_registry.json").open("r", encoding="utf-8") as f:
        registry = json.load(f)

    conf_audit = {}
    if (METRICS_DIR / "confidence_audit.json").exists():
        with (METRICS_DIR / "confidence_audit.json").open("r", encoding="utf-8") as f:
            conf_audit = json.load(f)

    return {
        "summary": pd.read_csv(METRICS_DIR / "metrics_summary.csv"),
        "by_seed": pd.read_csv(METRICS_DIR / "metrics_by_seed.csv"),
        "predictions": pd.read_csv(METRICS_DIR / "test_predictions.csv"),
        "stress": pd.read_csv(METRICS_DIR / "jitter_stress_test.csv"),
        "history": pd.read_csv(METRICS_DIR / "training_history.csv"),
        "registry": registry,
        "confidence_audit": conf_audit,
    }


@st.cache_resource(show_spinner=False)
def get_best_checkpoint() -> tuple[Any, dict[str, Any]]:
    ckpt_path = MODELS_DIR / "best_model.pt"
    return load_neural_checkpoint(ckpt_path, device="cpu")


def _plot_waveform(
    signal: np.ndarray,
    title: str,
    color: str = "#38BDF8",
    saliency: np.ndarray | None = None,
) -> go.Figure:
    x_idx = np.arange(len(signal))
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=x_idx,
            y=signal,
            mode="lines",
            name="Amplitude",
            line=dict(color=color, width=1.8),
        )
    )
    if saliency is not None and len(saliency) == len(signal):
        sal_norm = saliency / (float(saliency.max()) + 1e-12)
        scaled = sal_norm * float(np.max(np.abs(signal))) * 0.9
        fig.add_trace(
            go.Scatter(
                x=x_idx,
                y=scaled,
                mode="lines",
                name="Model Gradient Saliency (Scaled)",
                line=dict(color="#FBBF24", width=1.2, dash="dot"),
                opacity=0.8,
            )
        )
    fig.update_layout(
        **PLOTLY_LAYOUT_BASE,
        title=title,
        xaxis_title="Sample Index (0–499 discrete steps; sampling rate unspecified)",
        yaxis_title="Normalized Amplitude",
        height=380,
    )
    return fig


def page_ikhtisar() -> None:
    st.title(PROJECT_TITLE)
    st.caption(
        "Klasifikasi kondisi mesin dari sekuens 500 pengukuran numerik (Dataset FordA · TSML Archive / IEEE WCCI 2008, "
        "DOI: 10.5281/zenodo.11191164, lisensi CC BY 4.0 · Kredit: TSML Archive Maintainers & A. Bagnall)."
    )

    try:
        data = load_processed_arrays()
    except FileNotFoundError as exc:
        st.error(str(exc))
        return

    audit = data.get("data_audit", {})
    counts = audit.get("counts_pipeline", {})
    leak = audit.get("leakage_verification", {})

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Train Split", f"{len(data['train_y']):,}", "Stratified Group (85%)")
    c2.metric("Validation Split", f"{len(data['val_y']):,}", "Stratified Group (~15%)")
    c3.metric("Locked Test Split", f"{len(data['test_y']):,}", "Official Holdout")
    c4.metric("Sequence Length", f"{SERIES_LENGTH}", f"Overlap: {leak.get('train_test_hash_overlap', 0)}")

    st.subheader("Distribusi Kelas per Partisi & Audit Integritas")
    split_rows = []
    for sp_label, y_arr in [("Train", data["train_y"]), ("Validation", data["val_y"]), ("Test (Locked)", data["test_y"])]:
        n0 = int((y_arr == 0).sum())
        n1 = int((y_arr == 1).sum())
        split_rows.append(
            {
                "Split": sp_label,
                "Class -1": n0,
                "Class 1": n1,
                "Total": n0 + n1,
                "Fault (%)": round(100.0 * n1 / max(1, n0 + n1), 2),
            }
        )
    split_df = pd.DataFrame(split_rows)

    col_tbl, col_fig = st.columns([1.0, 1.35])
    with col_tbl:
        st.dataframe(split_df, use_container_width=True, hide_index=True)
        sha_info = data.get("sha256", {})
        if sha_info:
            all_ok = all(v.get("verified", False) for v in sha_info.values())
            st.info(
                f"Verifikasi SHA-256 sumber `dataset/`: **{'TERVERIFIKASI' if all_ok else 'GAGAL'}** · "
                f"Overlap Train–Test dihapus: **{counts.get('train_removed_test_overlap', 0)}** · "
                f"Nilai tidak hingga: **0**."
            )
    with col_fig:
        fig_bar = go.Figure()
        fig_bar.add_trace(
            go.Bar(
                name="Class -1 (No Symptom)",
                x=split_df["Split"],
                y=split_df["Class -1"],
                marker_color="#38BDF8",
                text=split_df["Class -1"],
                textposition="outside",
            )
        )
        fig_bar.add_trace(
            go.Bar(
                name="Class 1 (Symptom Detected)",
                x=split_df["Split"],
                y=split_df["Class 1"],
                marker_color="#FB7185",
                text=split_df["Class 1"],
                textposition="outside",
            )
        )
        fig_bar.update_layout(
            **PLOTLY_LAYOUT_BASE,
            barmode="group",
            title="Jumlah Sekuens per Kelas di Setiap Split",
            yaxis_title="Jumlah Sekuens",
            height=340,
            yaxis_range=[0, max(split_df["Class -1"].max(), split_df["Class 1"].max()) * 1.2],
        )
        st.plotly_chart(fig_bar, use_container_width=True)

    st.subheader("Contoh Sinyal Representatif (Indeks Sampel 0–499)")
    sc1, sc2, sc3 = st.columns(3)
    split_choice = sc1.selectbox("Pilih Split", ["train", "val", "test"], index=0)
    class_choice = sc2.selectbox("Pilih Kelas", [0, 1], format_func=lambda k: CLASS_NAMES[k])
    X_sp = data[f"{split_choice}_X"]
    y_sp = data[f"{split_choice}_y"]
    matching_idx = np.where(y_sp == class_choice)[0]
    pos_in_class = sc3.number_input(
        f"Indeks Sampel dalam Kelas (0–{len(matching_idx)-1})",
        min_value=0,
        max_value=max(0, len(matching_idx) - 1),
        value=0,
        step=1,
    )
    sel_idx = int(matching_idx[int(pos_in_class)])
    sig = X_sp[sel_idx]
    color = "#38BDF8" if class_choice == 0 else "#FB7185"
    st.plotly_chart(
        _plot_waveform(
            sig,
            title=f"Sample {split_choice}[{sel_idx}] — {CLASS_NAMES[class_choice]}",
            color=color,
        ),
        use_container_width=True,
    )
    st.caption(
        f"Statistik sekuens terpilih — Mean: `{sig.mean():.4f}` · Std: `{sig.std():.4f}` · "
        f"Min: `{sig.min():.4f}` · Max: `{sig.max():.4f}` · Abs Peak: `{np.abs(sig).max():.4f}`."
    )


def page_evaluasi() -> None:
    st.title("Evaluasi Model & Perbandingan Baseline")
    st.caption("Perbandingan Residual CNN 1D, Plain CNN 1D (ablation tanpa skip connection), Logistic Regression (fitur statistik+spektral), dan Majority Baseline.")

    try:
        art = load_metrics_artifacts()
    except FileNotFoundError as exc:
        st.error(str(exc))
        return

    summary_df = art["summary"]
    by_seed_df = art["by_seed"]
    stress_df = art["stress"]
    hist_df = art["history"]
    registry = art["registry"]
    selected_best = registry["selected_model"]

    st.subheader("Ringkasan Metrik pada Locked Test Split (Mean ± Std Lintas Seed)")
    test_sum = summary_df[summary_df["split"] == "test"].copy()
    display_rows = []
    for _, r in test_sum.iterrows():
        display_rows.append(
            {
                "Model": r["model_display_name"],
                "Seeds": int(r["n_seeds"]),
                "Params": f"{int(r['param_count']):,}",
                "Macro-F1": f"{r['macro_f1_mean']:.4f} ± {r['macro_f1_std']:.4f}",
                "Bal. Acc": f"{r['balanced_accuracy_mean']:.4f} ± {r['balanced_accuracy_std']:.4f}",
                "AP (1)": f"{r['average_precision_pos1_mean']:.4f}",
                "ROC-AUC": f"{r['roc_auc_mean']:.4f}",
                "Prec (-1/1)": f"{r['precision_neg1_mean']:.3f}/{r['precision_pos1_mean']:.3f}",
                "Rec (-1/1)": f"{r['recall_neg1_mean']:.3f}/{r['recall_pos1_mean']:.3f}",
                "N": int(r["support_total"]),
            }
        )
    st.dataframe(pd.DataFrame(display_rows), use_container_width=True, hide_index=True)
    st.info(
        f"**Model Terpilih (Seleksi via Validation Macro-F1):** `{selected_best['model_display_name']}` "
        f"(Seed `{selected_best['seed']}`, Val Macro-F1 `{selected_best['val_macro_f1']:.4f}`)."
    )

    st.subheader("Inspeksi Detail per Model dan Seed")
    model_options = list(dict.fromkeys(by_seed_df["model_display_name"].tolist()))
    default_model_idx = model_options.index(selected_best["model_display_name"]) if selected_best["model_display_name"] in model_options else 0
    col_sel1, col_sel2, col_sel3 = st.columns([1.6, 0.8, 0.8])
    chosen_model_name = col_sel1.selectbox("Pilih Model", model_options, index=default_model_idx)

    sub_model_rows = by_seed_df[by_seed_df["model_display_name"] == chosen_model_name]
    seed_options = sorted(sub_model_rows["seed"].unique().tolist())
    default_seed_idx = seed_options.index(int(selected_best["seed"])) if int(selected_best["seed"]) in seed_options else 0
    chosen_seed = int(col_sel2.selectbox("Pilih Seed", seed_options, index=default_seed_idx))
    chosen_split = col_sel3.selectbox("Split Evaluasi", ["test", "val"], index=0)

    row = sub_model_rows[(sub_model_rows["seed"] == chosen_seed) & (sub_model_rows["split"] == chosen_split)].iloc[0]

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Macro-F1", f"{row['macro_f1']:.4f}")
    m2.metric("Balanced Accuracy", f"{row['balanced_accuracy']:.4f}")
    m3.metric("AP (Class 1)", f"{row['average_precision_pos1']:.4f}")
    m4.metric("ROC-AUC", f"{row['roc_auc']:.4f}" if pd.notna(row["roc_auc"]) else "N/A")
    m5.metric("Support", f"{int(row['support_total']):,}")

    col_cm, col_curve = st.columns([1.0, 1.25])
    with col_cm:
        cm = np.array([[int(row["tn"]), int(row["fp"])], [int(row["fn"]), int(row["tp"])]])
        cm_pct = cm / np.maximum(1, cm.sum(axis=1, keepdims=True)) * 100.0
        text_mat = [[f"{cm[i, j]:,}<br>({cm_pct[i, j]:.1f}%)" for j in range(2)] for i in range(2)]
        fig_cm = go.Figure(
            data=go.Heatmap(
                z=cm_pct,
                x=["Pred: Class -1 (No Symptom)", "Pred: Class 1 (Fault)"],
                y=["True: Class -1 (No Symptom)", "True: Class 1 (Fault)"],
                text=text_mat,
                texttemplate="%{text}",
                textfont=dict(size=15, color="#FFFFFF"),
                colorscale=[[0.0, "#161B22"], [0.45, "#1E3A5F"], [0.8, "#1D4ED8"], [1.0, "#0284C7"]],
                zmin=0,
                zmax=100,
                showscale=True,
            )
        )
        fig_cm.update_layout(
            **PLOTLY_LAYOUT_BASE,
            title=f"Confusion Matrix ({chosen_split.upper()} · Seed {chosen_seed})",
            height=380,
        )
        fig_cm.update_yaxes(autorange="reversed")
        st.plotly_chart(fig_cm, use_container_width=True)

    with col_curve:
        mkey = str(row["model_key"])
        h_sub = hist_df[(hist_df["model_key"] == mkey) & (hist_df["seed"] == chosen_seed)]
        if h_sub.empty:
            # Show per-class precision/recall bar for non-neural baselines
            fig_pr = go.Figure()
            fig_pr.add_trace(
                go.Bar(
                    name="Precision",
                    x=["Class -1 (No Symptom)", "Class 1 (Fault)"],
                    y=[row["precision_neg1"], row["precision_pos1"]],
                    marker_color="#38BDF8",
                )
            )
            fig_pr.add_trace(
                go.Bar(
                    name="Recall",
                    x=["Class -1 (No Symptom)", "Class 1 (Fault)"],
                    y=[row["recall_neg1"], row["recall_pos1"]],
                    marker_color="#34D399",
                )
            )
            fig_pr.update_layout(
                **PLOTLY_LAYOUT_BASE,
                barmode="group",
                title=f"Precision & Recall per Kelas ({chosen_model_name})",
                yaxis_range=[0, 1.05],
                height=380,
            )
            st.plotly_chart(fig_pr, use_container_width=True)
        else:
            fig_hist = go.Figure()
            fig_hist.add_trace(
                go.Scatter(x=h_sub["epoch"], y=h_sub["train_loss"], mode="lines", name="Train Loss", line=dict(color="#38BDF8"))
            )
            fig_hist.add_trace(
                go.Scatter(x=h_sub["epoch"], y=h_sub["val_loss"], mode="lines", name="Val Loss", line=dict(color="#FB7185"))
            )
            fig_hist.add_trace(
                go.Scatter(
                    x=h_sub["epoch"],
                    y=h_sub["val_macro_f1"],
                    mode="lines+markers",
                    name="Val Macro-F1",
                    line=dict(color="#34D399", width=2.2),
                    yaxis="y2",
                )
            )
            hist_layout = dict(PLOTLY_LAYOUT_BASE)
            hist_layout["margin"] = dict(l=55, r=60, t=50, b=75)
            hist_layout["legend"] = dict(
                orientation="h",
                yanchor="top",
                y=-0.22,
                xanchor="center",
                x=0.5,
                bgcolor="rgba(22,27,34,0.85)",
                bordercolor="#30363D",
                borderwidth=1,
            )
            fig_hist.update_layout(
                **hist_layout,
                title=f"Kurva Training ({chosen_model_name} · Seed {chosen_seed})",
                xaxis_title="Epoch",
                yaxis=dict(title="Loss"),
                yaxis2=dict(title="Val Macro-F1", overlaying="y", side="right", range=[0.4, 1.02]),
                height=400,
            )
            st.plotly_chart(fig_hist, use_container_width=True)

    st.subheader("Stress Test Jitter Terkontrol (Terpisah dari Evaluasi Test Standar)")
    fig_st = go.Figure()
    color_map = {
        "residual_cnn": "#38BDF8",
        "residual_cnn_jitter": "#34D399",
        "plain_cnn": "#FBBF24",
        "logreg": "#A78BFA",
        "majority": "#9BA3B4",
    }
    for mkey, grp_m in stress_df.groupby("model_key", sort=False):
        agg = grp_m.groupby("jitter_sigma")["macro_f1"].mean().reset_index()
        disp = grp_m["model_display_name"].iloc[0]
        fig_st.add_trace(
            go.Scatter(
                x=agg["jitter_sigma"],
                y=agg["macro_f1"],
                mode="lines+markers",
                name=disp,
                line=dict(color=color_map.get(str(mkey), "#E6EDF3"), width=2.2),
            )
        )
    fig_st.update_layout(
        **PLOTLY_LAYOUT_BASE,
        title="Ketahanan Macro-F1 terhadap Gangguan Gaussian Jitter (Seed Tetap = 2026)",
        xaxis_title="Level Gangguan Jitter (sigma × Test Signal Std)",
        yaxis_title="Macro-F1 (Mean Lintas Seed)",
        yaxis_range=[0.25, 1.02],
        height=370,
    )
    st.plotly_chart(fig_st, use_container_width=True)


def page_demo() -> None:
    st.title("Demo Inferensi Sinyal Mesin")
    st.caption(
        "Jalankan checkpoint model terpilih langsung pada sekuens numerik 500 pengukuran. "
        "Input dengan panjang keliru, nilai tidak hingga (NaN/Inf), atau header tidak valid akan ditolak."
    )

    try:
        _, ckpt_payload = get_best_checkpoint()
        data = load_processed_arrays()
    except FileNotFoundError as exc:
        st.error(str(exc))
        return

    st.info(
        f"**Checkpoint Aktif:** `{ckpt_payload['model_display_name']}` (Seed `{ckpt_payload['seed']}`, "
        f"Val Macro-F1 `{ckpt_payload['val_macro_f1']:.4f}`, Input: `(batch, 1, {SERIES_LENGTH})`)."
    )

    test_X = data["test_X"]
    test_y = data["test_y"]
    neg_indices = np.where(test_y == 0)[0]
    pos_indices = np.where(test_y == 1)[0]

    presets = {
        f"Contoh Test — Class -1: No Symptom (test_idx={int(neg_indices[0])})": int(neg_indices[0]),
        f"Contoh Test — Class 1: Symptom Detected (test_idx={int(pos_indices[0])})": int(pos_indices[0]),
        f"Contoh Test — Class -1 #2 (test_idx={int(neg_indices[1])})": int(neg_indices[1]),
        f"Contoh Test — Class 1 #2 (test_idx={int(pos_indices[1])})": int(pos_indices[1]),
    }

    mode = st.radio(
        "Sumber Input Sinyal",
        ["Pilih Contoh Bawaan", "Upload File CSV / TXT (500 angka)", "Tempel Teks Sekuens (500 angka)"],
        horizontal=True,
    )

    raw_text_to_parse: str | None = None
    ground_truth_raw: int | None = None

    if mode == "Pilih Contoh Bawaan":
        chosen_preset = st.selectbox("Pilih Sekuens Contoh dari Test Split", list(presets.keys()))
        sidx = presets[chosen_preset]
        arr_sample = test_X[sidx]
        ground_truth_raw = ID_TO_RAW_LABEL[int(test_y[sidx])]
        raw_text_to_parse = ",".join(f"{v:.8g}" for v in arr_sample)
    elif mode == "Upload File CSV / TXT (500 angka)":
        uploaded = st.file_uploader("Upload file .txt atau .csv berisi tepat 500 angka hingga", type=["txt", "csv"])
        if uploaded is not None:
            try:
                raw_text_to_parse = uploaded.getvalue().decode("utf-8")
            except UnicodeDecodeError:
                st.error("Gagal membaca file sebagai UTF-8. Pastikan file teks/CSV menggunakan encoding UTF-8.")
                return
        else:
            st.warning("Unggah file `.txt` atau `.csv` berisi 500 angka untuk menjalankan inferensi.")
            return
    else:
        default_paste = ",".join(f"{v:.6f}" for v in test_X[int(pos_indices[0])])
        raw_text_to_parse = st.text_area(
            "Tempel 500 nilai numerik (dipisah koma atau spasi/baris baru, atau baris TSML `v1,...,v500:label`)",
            value=default_paste,
            height=130,
        )

    show_saliency = st.checkbox("Tampilkan profil asosiasi model (Gradient Saliency)", value=True)

    if st.button("Jalankan Inferensi", type="primary") or mode == "Pilih Contoh Bawaan":
        if raw_text_to_parse is None:
            st.error("Input kosong.")
            return
        try:
            signal_arr, parsed_lbl = parse_and_validate_signal_text(raw_text_to_parse, expected_length=SERIES_LENGTH)
        except ValueError as err:
            st.error(f"Input ditolak: {err}")
            return

        if ground_truth_raw is None and parsed_lbl is not None:
            ground_truth_raw = parsed_lbl

        result = predict_single_signal(signal_arr, checkpoint_path=MODELS_DIR / "best_model.pt", device="cpu")

        c1, c2, c3, c4 = st.columns([1.25, 0.9, 0.95, 0.95])
        short_pred = "Normal (-1)" if result["pred_raw_label"] == -1 else "Fault (1)"
        sub_pred = "No Symptom" if result["pred_raw_label"] == -1 else "Symptom Detected"
        c1.metric("Prediksi Kelas", short_pred, sub_pred)
        c2.metric("Confidence", f"{result['confidence'] * 100:.2f}%")
        c3.metric("Prob. Class -1", f"{result['prob_class_neg1'] * 100:.2f}%")
        c4.metric("Prob. Class 1", f"{result['prob_class_pos1'] * 100:.2f}%")

        if ground_truth_raw is not None:
            status_txt = "BENAR" if result["pred_raw_label"] == ground_truth_raw else "KELIRU"
            st.caption(f"Label Ground Truth Referensi: `{ground_truth_raw}` · Kecocokan: **{status_txt}**")

        sal = None
        if show_saliency:
            model_obj, payload = get_best_checkpoint()
            prep = payload["preprocessing"]
            sal = compute_gradient_saliency(
                model_obj,
                signal_arr,
                norm_mean=prep["train_mean"],
                norm_std=prep["train_std"],
                target_class=result["pred_class_id"],
                device="cpu",
            )

        plot_color = "#38BDF8" if result["pred_class_id"] == 0 else "#FB7185"
        st.plotly_chart(
            _plot_waveform(
                signal_arr,
                title=f"Plot Gelombang Input — Prediksi: {result['pred_class_name']} ({result['confidence']*100:.2f}%)",
                color=plot_color,
                saliency=sal,
            ),
            use_container_width=True,
        )
        st.caption(
            "Catatan: Kurva Gradient Saliency bersifat asosiasi lokal model terhadap amplitudo input, bukan bukti kausalitas fisik."
        )


def page_galeri_kesalahan() -> None:
    st.title("Galeri Kesalahan & Audit Prediksi")
    st.caption("Inspeksi kasus benar dan keliru pada locked test split beserta distribusi confidence dan visualisasi gelombang.")

    try:
        art = load_metrics_artifacts()
        data = load_processed_arrays()
    except FileNotFoundError as exc:
        st.error(str(exc))
        return

    preds_df = art["predictions"]
    registry = art["registry"]
    selected_best = registry["selected_model"]
    test_X = data["test_X"]

    model_options = list(dict.fromkeys(preds_df["model_display_name"].tolist()))
    default_m_idx = model_options.index(selected_best["model_display_name"]) if selected_best["model_display_name"] in model_options else 0

    fc1, fc2, fc3, fc4 = st.columns([1.4, 0.7, 0.9, 1.0])
    chosen_model = fc1.selectbox("Model", model_options, index=default_m_idx)
    sub_m = preds_df[preds_df["model_display_name"] == chosen_model]
    seed_opts = sorted(sub_m["seed"].unique().tolist())
    default_s_idx = seed_opts.index(int(selected_best["seed"])) if int(selected_best["seed"]) in seed_opts else 0
    chosen_seed = int(fc2.selectbox("Seed", seed_opts, index=default_s_idx))
    status_filter = fc3.selectbox("Filter Kasus", ["Salah Prediksi (Errors)", "Semua Kasus", "Benar (Correct)"])
    cls_filter = fc4.selectbox("Filter Kelas Asli", ["Semua", "Class -1 (No Symptom)", "Class 1 (Fault)"])

    conf_range = st.slider("Rentang Confidence", min_value=0.50, max_value=1.00, value=(0.50, 1.00), step=0.01)

    filtered = sub_m[sub_m["seed"] == chosen_seed].copy()
    if status_filter == "Salah Prediksi (Errors)":
        filtered = filtered[~filtered["is_correct"]]
    elif status_filter == "Benar (Correct)":
        filtered = filtered[filtered["is_correct"]]

    if cls_filter == "Class -1 (No Symptom)":
        filtered = filtered[filtered["true_raw_label"] == -1]
    elif cls_filter == "Class 1 (Fault)":
        filtered = filtered[filtered["true_raw_label"] == 1]

    filtered = filtered[(filtered["confidence"] >= conf_range[0]) & (filtered["confidence"] <= conf_range[1])]
    filtered = filtered.sort_values(by=["is_correct", "confidence"], ascending=[True, False]).reset_index(drop=True)

    c1, c2, c3 = st.columns(3)
    c1.metric("Jumlah Kasus Terfilter", f"{len(filtered):,}")
    c2.metric("Jumlah Kesalahan pada Filter", f"{int((~filtered['is_correct']).sum()):,}" if not filtered.empty else "0")
    c3.metric("Rata-rata Confidence", f"{filtered['confidence'].mean() * 100:.2f}%" if not filtered.empty else "N/A")

    if filtered.empty:
        st.warning("Tidak ada kasus yang memenuhi kriteria filter saat ini.")
        return

    # Pagination to keep table crisp and avoid oversized DOM/overflow
    page_size = 10
    total_pages = max(1, (len(filtered) + page_size - 1) // page_size)
    col_pg, col_dl = st.columns([1.0, 1.0])
    page_num = int(col_pg.number_input("Halaman Tabel", min_value=1, max_value=total_pages, value=1, step=1))
    csv_bytes = filtered.to_csv(index=False).encode("utf-8")
    col_dl.download_button(
        label="Unduh Data Terfilter (CSV)",
        data=csv_bytes,
        file_name=f"galeri_{chosen_seed}_{len(filtered)}_kasus.csv",
        mime="text/csv",
    )

    start = (page_num - 1) * page_size
    page_df = filtered.iloc[start : start + page_size][
        ["test_index", "true_raw_label", "pred_raw_label", "confidence", "prob_neg1", "prob_pos1", "is_correct"]
    ].copy()
    page_df.columns = ["Test Index", "True Label", "Pred Label", "Confidence", "P(-1)", "P(1)", "Correct"]
    st.dataframe(
        page_df.style.format({"Confidence": "{:.4f}", "P(-1)": "{:.4f}", "P(1)": "{:.4f}"}),
        use_container_width=True,
        hide_index=True,
        height=390,
    )

    st.subheader("Inspeksi Gelombang Kasus Terpilih")
    inspect_options = filtered["test_index"].tolist()
    chosen_test_idx = int(
        st.selectbox(
            "Pilih Test Index untuk Diplot",
            inspect_options,
            format_func=lambda idx: (
                f"test_idx={idx} | True={int(filtered.loc[filtered['test_index']==idx, 'true_raw_label'].iloc[0])} "
                f"| Pred={int(filtered.loc[filtered['test_index']==idx, 'pred_raw_label'].iloc[0])} "
                f"| Conf={float(filtered.loc[filtered['test_index']==idx, 'confidence'].iloc[0])*100:.2f}%"
            ),
        )
    )
    rec = filtered[filtered["test_index"] == chosen_test_idx].iloc[0]
    sig = test_X[chosen_test_idx]
    sal = None
    if chosen_model == selected_best["model_display_name"] and chosen_seed == int(selected_best["seed"]):
        model_obj, payload = get_best_checkpoint()
        prep = payload["preprocessing"]
        sal = compute_gradient_saliency(
            model_obj,
            sig,
            norm_mean=prep["train_mean"],
            norm_std=prep["train_std"],
            target_class=int(rec["pred_class_id"]),
            device="cpu",
        )
    color = "#34D399" if bool(rec["is_correct"]) else "#FB7185"
    status_str = "BENAR" if bool(rec["is_correct"]) else "KELIRU"
    st.plotly_chart(
        _plot_waveform(
            sig,
            title=(
                f"test[{chosen_test_idx}] ({status_str}) — True: {int(rec['true_raw_label'])}, "
                f"Pred: {int(rec['pred_raw_label'])}, Confidence: {float(rec['confidence'])*100:.2f}%"
            ),
            color=color,
            saliency=sal,
        ),
        use_container_width=True,
    )


pg = st.navigation(
    [
        st.Page(page_ikhtisar, title="Ikhtisar", icon="📊", url_path="ikhtisar", default=True),
        st.Page(page_evaluasi, title="Evaluasi", icon="📈", url_path="evaluasi"),
        st.Page(page_demo, title="Demo", icon="🧪", url_path="demo"),
        st.Page(page_galeri_kesalahan, title="Galeri Kesalahan", icon="🔍", url_path="galeri-kesalahan"),
    ]
)
pg.run()
