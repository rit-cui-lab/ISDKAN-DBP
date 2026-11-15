import argparse
import gc
import os
from pathlib import Path
from typing import Dict, List, Tuple
import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, auc as calc_auc, precision_recall_curve, roc_auc_score, roc_curve

from config import (
    DEVICE, CACHE_DIR, MODEL_SAVE_DIR, FIGURE_DIR, WAVELET_TYPE, HIDDEN_DIMS, 
    K_GENERATIONS, RUN_SUMMARY_PATH,
)
from kan import KANBinaryClassifier
from utils_proj import (
    append_json_summary, build_teacher_model, compute_binary_metrics, extract_prott5, extract_protrek, 
    extract_esm2_embeddings, get_combined_cache_id, load_or_extract, predict_probs, print_metrics,
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate saved ISDKAN-DBP models on a new positive/negative dataset pair."
    )
    parser.add_argument("--positive-csv", required=True, help="CSV file with positive samples.")
    parser.add_argument("--negative-csv", required=True, help="CSV file with negative samples.")
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.50,
        help="User-defined decision threshold (e.g. 0.04 for imbalanced data, 0.50 for balanced data).",
    )
    parser.add_argument(
        "--dataset-name",
        default=None,
        help="Label used in saved figures and metrics.",
    )

    parser.add_argument(
        "--teacher-pt5-path",
        default=os.path.join(MODEL_SAVE_DIR, "Teacher_ProtT5.pt"),
    )
    parser.add_argument(
        "--teacher-protrek-path",
        default=os.path.join(MODEL_SAVE_DIR, "Teacher_ProTrek-Seq.pt"),
    )
    parser.add_argument(
        "--teacher-esm2-path",
        default=os.path.join(MODEL_SAVE_DIR, "Teacher_ESM2.pt"),
    )
    return parser.parse_args()



def ensure_output_dir(dataset_name):
    output_dir = Path(FIGURE_DIR) / f"{dataset_name}_evaluation"
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


def load_dataset(positive_csv, negative_csv):
    return pd.concat(
        [pd.read_csv(positive_csv).assign(label=1), pd.read_csv(negative_csv).assign(label=0)],
        ignore_index=True,
    )


def extract_features(df, cache_id):
    pt5_feats, pt5_mask = load_or_extract("ProtT5", df,
        os.path.join(CACHE_DIR, f"prott5_{cache_id}_feats.npy"),
        os.path.join(CACHE_DIR, f"prott5_{cache_id}_mask.npy"),
        extract_prott5,
    )
    protrek_feats, protrek_mask = load_or_extract("ProTrek", df,
        os.path.join(CACHE_DIR, f"protrek_{cache_id}_feats.npy"),
        os.path.join(CACHE_DIR, f"protrek_{cache_id}_mask.npy"),
        extract_protrek,
    )
    esm2_feats, esm2_mask = load_or_extract("ESM2", df,
        os.path.join(CACHE_DIR, f"esm2_{cache_id}_feats.npy"),
        os.path.join(CACHE_DIR, f"esm2_{cache_id}_mask.npy"),
        extract_esm2_embeddings,
    )
    return {
        "pt5": (pt5_feats, pt5_mask),
        "protrek": (protrek_feats, protrek_mask),
        "esm2": (esm2_feats, esm2_mask),
    }


def load_scalers():
    return {
        "pt5": joblib.load(os.path.join(MODEL_SAVE_DIR, "scaler_pt5.joblib")),
        "protrek": joblib.load(os.path.join(MODEL_SAVE_DIR, "scaler_protrek_seq.joblib")),
        "esm2": joblib.load(os.path.join(MODEL_SAVE_DIR, "scaler_esm2.joblib")),
    }


def make_fusion_inputs(features, scalers, dataset_mask):
    pt5_feats, _ = features["pt5"]
    protrek_feats, _ = features["protrek"]
    esm2_feats, _ = features["esm2"]

    X_pt5 = pt5_feats[dataset_mask]
    X_protrek = protrek_feats[dataset_mask]
    X_esm2 = esm2_feats[dataset_mask]

    X_pt5_norm = scalers["pt5"].transform(X_pt5)
    X_protrek_norm = scalers["protrek"].transform(X_protrek)
    X_esm2_norm = scalers["esm2"].transform(X_esm2)

    X_fusion = np.concatenate([X_pt5_norm, X_protrek_norm], axis=1)

    return {
        "fusion": X_fusion,
        "pt5": X_pt5_norm,
        "protrek": X_protrek_norm,
        "esm2": X_esm2_norm
    }


@torch.no_grad()
def evaluate_saved_model(model, X):
    return predict_probs(model, X, batch_size=256)


def load_teacher(path, input_dim, wavelet_type, hidden_dims):
    model = build_teacher_model(input_dim, wavelet_type=wavelet_type, hidden_dims=hidden_dims).to(DEVICE)
    checkpoint = torch.load(path, map_location=DEVICE)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model


def load_student(path, input_dim, wavelet_type, hidden_dims):
    model = KANBinaryClassifier(input_dim=input_dim, hidden_dims=hidden_dims, wavelet_type=wavelet_type).to(DEVICE)
    checkpoint = torch.load(path, map_location=DEVICE)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model


def save_roc_pr_plot(y_true, plot_data, output_path, title_suffix):
    import matplotlib.pyplot as plt

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    for name, probs, color, ls in plot_data:
        fpr, tpr, _ = roc_curve(y_true, probs)
        roc_auc = calc_auc(fpr, tpr)
        precision, recall, _ = precision_recall_curve(y_true, probs)
        pr_auc = average_precision_score(y_true, probs)
        line_width = 2.5 if "Student Ensemble" in name else 2.0
        ax1.plot(fpr, tpr, color=color, linestyle=ls, lw=line_width, label=f"{name} (AUC={roc_auc:.3f})")
        ax2.plot(recall, precision, color=color, linestyle=ls, lw=line_width, label=f"{name} (AP={pr_auc:.3f})")

    ax1.plot([0, 1], [0, 1], color="black", lw=1, linestyle="--")
    ax1.set_xlabel("False Positive Rate")
    ax1.set_ylabel("True Positive Rate")
    ax1.set_title(f"ROC - {title_suffix}")
    ax1.legend(loc="lower right")
    ax1.grid(alpha=0.3)

    ax2.set_xlabel("Recall")
    ax2.set_ylabel("Precision")
    ax2.set_title(f"Precision-Recall - {title_suffix}")
    ax2.legend(loc="lower left")
    ax2.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()


def main():
    args = parse_args()
    dataset_name = args.dataset_name or Path(args.positive_csv).stem
    output_dir = ensure_output_dir(dataset_name)
    user_thr = args.threshold

    if not os.path.exists(args.positive_csv):
        raise FileNotFoundError(f"Positive CSV not found: {args.positive_csv}")
    if not os.path.exists(args.negative_csv):
        raise FileNotFoundError(f"Negative CSV not found: {args.negative_csv}")

    print(f"Evaluating dataset: {dataset_name}")
    print(f"Positive CSV: {args.positive_csv}")
    print(f"Negative CSV: {args.negative_csv}")

    df_target = load_dataset(args.positive_csv, args.negative_csv)
    cache_id = get_combined_cache_id(args.positive_csv, args.negative_csv, f"eval_{dataset_name}")
    features = extract_features(df_target, cache_id)
    scalers = load_scalers()

    # Only mask valid ProtT5 and ProTrek extractions
    dataset_mask = features["pt5"][1] & features["protrek"][1]
    y_true = df_target["label"].values[dataset_mask].astype(np.float32).reshape(-1, 1)

    eval_df = df_target.loc[dataset_mask, ["sequence", "label"]].copy().reset_index(drop=True)
    eval_df.rename(columns={"label": "label_from_csv"}, inplace=True)
    eval_df["row_id"] = np.arange(len(eval_df))

    inputs = make_fusion_inputs(features, scalers, dataset_mask)

    results: Dict[str, Dict[str, float]] = {}
    saved_probabilities: Dict[str, np.ndarray] = {}

    # Student generations and ensemble
    fusion_input_dim = inputs["fusion"].shape[1]
    all_student_probs: List[np.ndarray] = []
    for generation in range(1, K_GENERATIONS + 1):
        model_path = os.path.join(MODEL_SAVE_DIR, f"Student_Gen{generation}_Multimodal.pt")
        if not os.path.exists(model_path):
            continue

        model = load_student(model_path, fusion_input_dim, WAVELET_TYPE, HIDDEN_DIMS)
        probs = evaluate_saved_model(model, inputs["fusion"])
        all_student_probs.append(probs)
        saved_probabilities[f"student_generation_{generation}"] = probs

        results[f"student_generation_{generation}"] = compute_binary_metrics(y_true, probs, thr=user_thr)
        print_metrics(
            y_true,
            probs,
            show_confmat=True,
            record_name=f"student_gen_{generation}",
            phase=dataset_name,
            sample_df=eval_df,
            export_partitions=True,
            partitions_dir=os.path.join(output_dir, f"student_gen_{generation}_partitions"),
            thr=user_thr,
        )
        del model
        torch.cuda.empty_cache()
        gc.collect()

    student_ensemble_probs = np.mean(all_student_probs, axis=0) if all_student_probs else np.array([])
    if len(student_ensemble_probs) > 0:
        saved_probabilities["student_ensemble"] = student_ensemble_probs
        results["student_ensemble"] = compute_binary_metrics(y_true, student_ensemble_probs, thr=user_thr)
        print(f"Ensemble on {dataset_name} [Threshold: {user_thr:.2f}]")
        print_metrics(
            y_true,
            student_ensemble_probs,
            show_confmat=True,
            record_name="student_ensemble",
            phase=dataset_name,
            sample_df=eval_df,
            export_partitions=True,
            partitions_dir=os.path.join(output_dir, "ensemble_partitions"),
            thr=user_thr,
        )

    # Teacher on fusion
    teacher_mm_path = os.path.join(MODEL_SAVE_DIR, "Teacher_Multimodal.pt")
    if os.path.exists(teacher_mm_path):
        teacher_mm = load_teacher(teacher_mm_path, fusion_input_dim, WAVELET_TYPE, HIDDEN_DIMS)
        teacher_mm_probs = evaluate_saved_model(teacher_mm, inputs["fusion"])
        saved_probabilities["teacher_mm"] = teacher_mm_probs
        results["teacher_mm"] = compute_binary_metrics(y_true, teacher_mm_probs, thr=user_thr)
        print("Teacher (Fusion Baseline):")
        print_metrics(
            y_true,
            teacher_mm_probs,
            show_confmat=True,
            record_name="teacher_baseline",
            phase=dataset_name,
            sample_df=eval_df,
            export_partitions=True,
            partitions_dir=os.path.join(output_dir, "teacher_partitions"),
            thr=user_thr,
        )
        del teacher_mm
        torch.cuda.empty_cache()
        gc.collect()

    # Modality-specific teachers
    modality_probabilities = {}
    modality_model_files = [
        ("ProtT5", args.teacher_pt5_path, "pt5"),
        ("ProTrek-Seq", args.teacher_protrek_path, "protrek"),
        ("ESM2", args.teacher_esm2_path, "esm2"),
    ]

    for modality_name, model_path, key in modality_model_files:
        if not os.path.exists(model_path):
            continue

        X_mod = inputs[key]
        model = load_teacher(model_path, X_mod.shape[1], WAVELET_TYPE, HIDDEN_DIMS)
        probs = evaluate_saved_model(model, X_mod)
        modality_probabilities[modality_name] = probs
        saved_probabilities[f"teacher_{modality_name}"] = probs
        results[f"teacher_{modality_name}"] = compute_binary_metrics(y_true, probs, thr=user_thr)
        print(f"Modality Teacher ({modality_name}):")
        print_metrics(
            y_true,
            probs,
            show_confmat=True,
            record_name=f"teacher_{modality_name}",
            phase=dataset_name,
            sample_df=eval_df,
            export_partitions=True,
            partitions_dir=os.path.join(output_dir, f"teacher_{modality_name}_partitions"),
            thr=user_thr,
        )
        del model
        torch.cuda.empty_cache()
        gc.collect()

    # Late-fusion ensemble from ProtT5 + ProTrek teachers
    if "ProtT5" in modality_probabilities and "ProTrek-Seq" in modality_probabilities:
        late_fusion_probs = np.mean(
            [modality_probabilities["ProtT5"], modality_probabilities["ProTrek-Seq"]], axis=0
        )
        saved_probabilities["late_fusion"] = late_fusion_probs
        results["late_fusion"] = compute_binary_metrics(y_true, late_fusion_probs, thr=user_thr)
        print("Late Fusion Ensemble (ProtT5 + ProTrek-Seq):")
        print_metrics(
            y_true,
            late_fusion_probs,
            show_confmat=True,
            record_name="late_fusion",
            phase=dataset_name,
            sample_df=eval_df,
            export_partitions=True,
            partitions_dir=os.path.join(output_dir, "late_fusion_partitions"),
            thr=user_thr,
        )

    summary = {
        "dataset_name": dataset_name,
        "positive_csv": args.positive_csv,
        "negative_csv": args.negative_csv,
        "user_threshold": user_thr,
        "num_valid_samples": int(len(y_true)),
        "results": results,
    }
    append_json_summary(summary, RUN_SUMMARY_PATH)

    plot_data = []
    if "teacher_mm" in saved_probabilities:
        plot_data.append(("Teacher (Fusion)", saved_probabilities["teacher_mm"], "blue", "--"))
    if "student_ensemble" in saved_probabilities:
        plot_data.append(("Student Ensemble", saved_probabilities["student_ensemble"], "red", "-"))
    if "late_fusion" in saved_probabilities:
        plot_data.append(("Late Fusion", saved_probabilities["late_fusion"], "purple", ":"))
    if "teacher_ESM2" in saved_probabilities:
        plot_data.append(("ESM2 Only", saved_probabilities["teacher_ESM2"], "brown", "--"))

    if plot_data:
        plot_path = output_dir / f"{dataset_name}_ROC_PR_Curves.png"
        save_roc_pr_plot(y_true, plot_data, plot_path, dataset_name)

    print("Evaluation completed successfully")


if __name__ == "__main__":
    main()