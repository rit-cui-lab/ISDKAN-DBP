import os
import gc
import random
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    matthews_corrcoef,
    roc_auc_score,
    f1_score,
    confusion_matrix,
    roc_curve,
    precision_recall_curve,
    auc as calc_auc,
    average_precision_score,
)

from config import (
    SEED, MODEL_SAVE_DIR, CACHE_DIR, FIGURE_DIR, METRICS_LOG_PATH, RUN_SUMMARY_PATH,
    POSITIVE_CSV, NEGATIVE_CSV, TEST_POSITIVE_CSV, TEST_NEGATIVE_CSV,
    WAVELET_TYPE, HIDDEN_DIMS, BEST_T, BEST_LAMBDA, K_GENERATIONS, TEACHER_EPOCHS, 
    SELF_DISTILL_EPOCHS, LEARNING_RATE, BATCH_SIZE, MODALITY_NAMES, N_FOLDS
)

from utils_proj import (
    set_seed, get_combined_cache_id, extract_prott5, extract_protrek, extract_esm2_embeddings,
    load_or_extract, print_metrics, build_teacher_model, train_supervised,
    predict_probs, train_distill, save_torch_model,
    append_metrics_log, compute_binary_metrics, append_json_summary
)

import shutil
from datetime import datetime

config_src = os.path.join(os.path.dirname(__file__), "config.py")
shutil.copy2(config_src, os.path.join(MODEL_SAVE_DIR, f"config_{datetime.now().strftime('%Y%m%d_%H%M%S')}.py"))

set_seed(SEED)

df = pd.concat(
    [pd.read_csv(POSITIVE_CSV).assign(label=1),
        pd.read_csv(NEGATIVE_CSV).assign(label=0)],
    ignore_index=True
)
df_test = pd.concat(
    [pd.read_csv(TEST_POSITIVE_CSV).assign(label=1),
        pd.read_csv(TEST_NEGATIVE_CSV).assign(label=0)],
    ignore_index=True
)

train_id = get_combined_cache_id(POSITIVE_CSV, NEGATIVE_CSV, "train")
test_id = get_combined_cache_id(TEST_POSITIVE_CSV, TEST_NEGATIVE_CSV, "test")

# Extract / load cached embeddings 
pt5_feats, pt5_mask = load_or_extract(
    "ProtT5",
    df,
    os.path.join(CACHE_DIR, f"prott5_{train_id}_feats.npy"),
    os.path.join(CACHE_DIR, f"prott5_{train_id}_mask.npy"),
    extract_prott5,
)

X_pt_seq, mask_p = load_or_extract(
    "ProTrek",
    df,
    os.path.join(CACHE_DIR, f"protrek_{train_id}_feats.npy"),
    os.path.join(CACHE_DIR, f"protrek_{train_id}_mask.npy"),
    extract_protrek,
)

pt5_feats_te, pt5_mask_te = load_or_extract(
    "ProtT5",
    df_test,
    os.path.join(CACHE_DIR, f"prott5_{test_id}_feats.npy"),
    os.path.join(CACHE_DIR, f"prott5_{test_id}_mask.npy"),
    extract_prott5,
)
X_pt_seq_te, mask_p_te = load_or_extract(
    "ProTrek",
    df_test,
    os.path.join(CACHE_DIR, f"protrek_{test_id}_feats.npy"),
    os.path.join(CACHE_DIR, f"protrek_{test_id}_mask.npy"),
    extract_protrek,
)

X_esm2, mask_esm2 = load_or_extract(
    "ESM2",
    df,
    os.path.join(CACHE_DIR, f"esm2_{train_id}_feats.npy"),
    os.path.join(CACHE_DIR, f"esm2_{train_id}_mask.npy"),
    extract_esm2_embeddings,
)

X_esm2_te, mask_esm2_te = load_or_extract(
    "ESM2",
    df_test,
    os.path.join(CACHE_DIR, f"esm2_{test_id}_feats.npy"),
    os.path.join(CACHE_DIR, f"esm2_{test_id}_mask.npy"),
    extract_esm2_embeddings,
)

# Mask invalid rows
mask = pt5_mask & mask_p
X_pt5 = pt5_feats[mask]
X_protrek_seq = X_pt_seq[mask]
X_esm2 = X_esm2[mask]
y = df["label"].values[mask].astype(np.float32).reshape(-1, 1)

mask_te = pt5_mask_te & mask_p_te
X_pt5_te = pt5_feats_te[mask_te]
X_protrek_seq_te = X_pt_seq_te[mask_te]
X_esm2_te = X_esm2_te[mask_te]
y_te = df_test["label"].values[mask_te].astype(np.float32).reshape(-1, 1)

eval_test_df = df_test.loc[mask_te, ["sequence", "label"]].copy().reset_index(drop=True)
eval_test_df.rename(columns={"label": "label_from_csv"}, inplace=True)
eval_test_df["row_id"] = np.arange(len(eval_test_df))

# Test 
print("Train extracted counts:")
print(f"  ProtT5 valid: {pt5_mask.sum()} / {len(df)}")
print(f"  ProTrek valid: {mask_p.sum()} / {len(df)}")
print(f"  ESM2 valid: {mask_esm2.sum()} / {len(df)}")

print("Test extracted counts:")
print(f"  ProtT5 valid: {pt5_mask_te.sum()} / {len(df_test)}")
print(f"  ProTrek valid: {mask_p_te.sum()} / {len(df_test)}")
print(f"  ESM2 valid: {mask_esm2_te.sum()} / {len(df_test)}")

print(f"Train shapes: X_pt5={X_pt5.shape}, X_protrek_seq={X_protrek_seq.shape}, X_esm2={X_esm2.shape}, y={y.shape}")
print(f"Test shapes: X_pt5_te={X_pt5_te.shape}, X_protrek_seq_te={X_protrek_seq_te.shape}, X_esm2_te={X_esm2_te.shape}, y_te={y_te.shape}")

# Normalize each modality separately
scaler_pt5 = StandardScaler()
scaler_seq = StandardScaler()
scaler_esm2 = StandardScaler()

X_pt5_norm = scaler_pt5.fit_transform(X_pt5)
X_protrek_seq_norm = scaler_seq.fit_transform(X_protrek_seq)
X_esm2_norm = scaler_esm2.fit_transform(X_esm2)

joblib.dump(scaler_pt5, os.path.join(MODEL_SAVE_DIR, "scaler_pt5.joblib"))
joblib.dump(scaler_seq, os.path.join(MODEL_SAVE_DIR, "scaler_protrek_seq.joblib"))
joblib.dump(scaler_esm2, os.path.join(MODEL_SAVE_DIR, "scaler_esm2.joblib"))

X_pt5_norm_te = scaler_pt5.transform(X_pt5_te)
X_protrek_seq_norm_te = scaler_seq.transform(X_protrek_seq_te)
X_esm2_norm_te = scaler_esm2.transform(X_esm2_te)

# Early fusion 
X_combined = np.concatenate([X_pt5_norm, X_protrek_seq_norm], axis=1)
X_combined_te = np.concatenate([X_pt5_norm_te, X_protrek_seq_norm_te], axis=1)

X_tr, y_tr = X_combined, y
X_te, y_te = X_combined_te, y_te

X_pt5_tr, X_seq_tr, X_esm2_tr = X_pt5_norm, X_protrek_seq_norm, X_esm2_norm
X_pt5_te, X_seq_te, X_esm2_te = X_pt5_norm_te, X_protrek_seq_norm_te, X_esm2_norm_te


#### 5-Fold CV Metrics

print("\nExtracting data for 5-Fold CV: ")
skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)

# Use original unscaled 'y' for splitting
y01 = y.reshape(-1).astype(int) 
cv_metrics = {"Acc": [], "MCC": [], "AUC-ROC": [], "AUC-PR": [], "F1": [], "Sn": [], "Sp": []}

# We split using X_pt5 just to get the indices, but we'll apply them to both arrays
for fold_idx, (train_idx, val_idx) in enumerate(skf.split(X_pt5, y01), 1):
    
    # Grab unscaled data for this fold directly from source arrays
    X_tr_pt5, X_val_pt5 = X_pt5[train_idx], X_pt5[val_idx]
    X_tr_seq, X_val_seq = X_protrek_seq[train_idx], X_protrek_seq[val_idx]
    y_f_tr, y_f_val = y[train_idx], y[val_idx]
    
    # Initialize scalers for this specific fold
    scaler_fold_pt5 = StandardScaler()
    scaler_fold_seq = StandardScaler()
    
    # Fit and transform only on the training fold
    X_tr_pt5_norm = scaler_fold_pt5.fit_transform(X_tr_pt5)
    X_tr_seq_norm = scaler_fold_seq.fit_transform(X_tr_seq)
    
    # Transform the validation fold using the training fold's parameters
    X_val_pt5_norm = scaler_fold_pt5.transform(X_val_pt5)
    X_val_seq_norm = scaler_fold_seq.transform(X_val_seq)
    
    # Concatenate the properly scaled features together (Early Fusion)
    X_f_tr = np.concatenate([X_tr_pt5_norm, X_tr_seq_norm], axis=1)
    X_f_val = np.concatenate([X_val_pt5_norm, X_val_seq_norm], axis=1)

    # Build and train the model using the leak-free fold data
    model = build_teacher_model(X_f_tr.shape[1], wavelet_type=WAVELET_TYPE, hidden_dims=HIDDEN_DIMS)
    model = train_supervised(
        model,
        X_f_tr,
        y_f_tr,
        epochs=TEACHER_EPOCHS,
        lr=LEARNING_RATE,
        batch_size=BATCH_SIZE,
        verbose=False,
    )

    # Evaluate
    probs = predict_probs(model, X_f_val, batch_size=BATCH_SIZE)
    preds = (probs > 0.5).astype(int)

    cv_metrics["Acc"].append(accuracy_score(y_f_val, preds))
    cv_metrics["MCC"].append(matthews_corrcoef(y_f_val, preds))
    cv_metrics["AUC-ROC"].append(roc_auc_score(y_f_val, probs))
    cv_metrics["AUC-PR"].append(average_precision_score(y_f_val, probs))
    cv_metrics["F1"].append(f1_score(y_f_val, preds))
    
    tn, fp, fn, tp = confusion_matrix(y_f_val, preds).ravel()
    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    cv_metrics["Sn"].append(sensitivity)
    cv_metrics["Sp"].append(specificity)

    append_metrics_log({
        "timestamp": pd.Timestamp.utcnow().isoformat(),
        "record_name": f"cv_fold_{fold_idx}",
        "phase": "cv",
        "accuracy": float(accuracy_score(y_f_val, preds)),
        "mcc": float(matthews_corrcoef(y_f_val, preds)),
        "auc": float(roc_auc_score(y_f_val, probs)),
        "f1": float(f1_score(y_f_val, preds)),
        "sensitivity": float(sensitivity),
        "specificity": float(specificity),
        "precision": float(tp / (tp + fp) if (tp + fp) > 0 else 0.0),
    }, log_path=METRICS_LOG_PATH)
    
    del model
    torch.cuda.empty_cache()
    gc.collect()

print("\n 5-fold CV metrics: ")
for metric, values in cv_metrics.items():
    print(f"{metric}: ", end="")
    for v in values:
        print(f"{v:.4f} ", end="")
    print(f"| Mean: {np.mean(values):.4f} ± {np.std(values):.4f}")



#### Train teacher on full train

set_seed(SEED)

teacher_model = build_teacher_model(X_tr.shape[1], wavelet_type=WAVELET_TYPE, hidden_dims=HIDDEN_DIMS)
print(teacher_model)
teacher_model = train_supervised(
    teacher_model, X_tr, y_tr,
    epochs=TEACHER_EPOCHS,
    lr=LEARNING_RATE,
    batch_size=BATCH_SIZE,
    verbose=True,
)

save_torch_model(teacher_model, os.path.join(MODEL_SAVE_DIR, "Teacher_Multimodal.pt"))

y_soft_tr = predict_probs(teacher_model, X_tr, batch_size=256)
y_soft_te = predict_probs(teacher_model, X_te, batch_size=256)



# Iterative Self Distillation

print(f"ITERATIVE SELF DISTILLATION: {K_GENERATIONS} Generations")

def train_student_generation(gen_idx, teacher_targets, distill_epochs, x_tr, y_tr_hard, x_te):
    print(f" Student Generation {gen_idx}")
    gen_seed = SEED + gen_idx * 1000
    random.seed(gen_seed)
    np.random.seed(gen_seed)
    torch.manual_seed(gen_seed)
    torch.cuda.manual_seed_all(gen_seed)

    student = build_teacher_model(x_tr.shape[1], wavelet_type=WAVELET_TYPE, hidden_dims=HIDDEN_DIMS)
    print(f"Training for {distill_epochs} epochs...")

    student = train_distill(
        student,
        X_tr=x_tr,
        y_tr=y_tr_hard,
        teacher_probs_tr=teacher_targets,
        epochs=distill_epochs,
        lr=LEARNING_RATE,
        batch_size=BATCH_SIZE,
        T=BEST_T,
        lam=BEST_LAMBDA,
        verbose=False,
    )

    probs_te = predict_probs(student, x_te, batch_size=256)
    new_targets = predict_probs(student, x_tr, batch_size=256)

    torch.cuda.empty_cache()
    gc.collect()

    return student, probs_te, new_targets

all_gen_test_probs = []
all_gen_train_probs = []
current_soft_targets = y_soft_tr.copy()
student_models = []

for k in range(1, K_GENERATIONS + 1):
    trained_student, probs_te, next_targets = train_student_generation(
        gen_idx=k,
        teacher_targets=current_soft_targets,
        distill_epochs=SELF_DISTILL_EPOCHS,
        x_tr=X_tr,
        y_tr_hard=y_tr,
        x_te=X_te,
    )

    all_gen_test_probs.append(probs_te)
    all_gen_train_probs.append(next_targets)
    current_soft_targets = next_targets
    student_models.append(trained_student)

    save_torch_model(
        trained_student,
        os.path.join(MODEL_SAVE_DIR, f"Student_Gen{k}_Multimodal.pt"),
        meta={
            "wavelet_type": WAVELET_TYPE,
            "hidden_dims": HIDDEN_DIMS,
            "input_dim": int(X_tr.shape[1]),
            "gen_idx": k,
            "T": BEST_T,
            "lambda": BEST_LAMBDA,
            "distill_epochs": SELF_DISTILL_EPOCHS,
            "seed": SEED + k * 1000,
        }
    )

    del trained_student
    torch.cuda.empty_cache()
    gc.collect()

ensemble_final_test_probs = np.mean(all_gen_test_probs, axis=0)
ensemble_final_train_probs = np.mean(all_gen_train_probs, axis=0)

# Performance comparison barplot (Teacher + Student generations + Ensemble model)
fig, ax = plt.subplots(figsize=(10, 5))

# Build model names
models = ["Teacher"] + [f"Student Gen {i}" for i in range(1, K_GENERATIONS + 1)] + ["Ensemble"]

# Pair test and train probabilities for calibration
test_probs_list = [y_soft_te] + all_gen_test_probs + [ensemble_final_test_probs]
train_probs_list = [y_soft_tr] + all_gen_train_probs + [ensemble_final_train_probs]

# Compute metrics
acc_list, auc_list, mcc_list, f1_list = [], [], [], []

for test_probs, train_probs in zip(test_probs_list, train_probs_list):
    preds = (test_probs > 0.5).astype(int)
    acc_list.append(accuracy_score(y_te, preds))
    auc_list.append(roc_auc_score(y_te, test_probs))
    mcc_list.append(matthews_corrcoef(y_te, preds))
    f1_list.append(f1_score(y_te, preds))

metrics = {
    "Accuracy": acc_list,
    "AUC": auc_list,
    "MCC": mcc_list,
    "F1": f1_list
}

x = np.arange(len(models))
width = 0.18

for i, (metric, values) in enumerate(metrics.items()):
    bar_colors = {
        "Accuracy": "#6d90b0",
        "AUC":      "#d99552",
        "MCC":      "#72a66b",
        "F1":       "#c95b5b"
    }

    bars = ax.bar(x + i * width, values, width, label=metric, color=bar_colors[metric], alpha=0.85)

    for bar in bars:
        height = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            height + 0.005,
            f"{height:.3f}",
            ha="center",
            va="bottom",
            fontsize=11
        )

ax.set_ylabel("Score", fontsize=14)
ax.set_title("Model Performance Comparison", fontsize=16, fontweight="bold")
ax.tick_params(axis='x', labelsize=12)  
ax.tick_params(axis='y', labelsize=12)  
ax.set_xticks(x + width * 1.5)
ax.set_xticklabels(models)

ax.legend(fontsize=12)
ax.grid(axis="y", alpha=0.3)
ax.set_ylim([0.5, 1.0])

plt.tight_layout()
plt.savefig(os.path.join(FIGURE_DIR, "Model_Performance_Comparison.png"), dpi=300)
plt.close()


#### Figure 3: Distillation progression 
print("\nGenerating Figure 3: Distillation Progression...")
cumulative_mccs = []
cumulative_aucs = []
for i in range(1, K_GENERATIONS + 1):
    cum_test_preds = np.mean(all_gen_test_probs[:i], axis=0)
    cum_train_preds = np.mean(all_gen_train_probs[:i], axis=0)
    cum_test_preds_bin = (cum_test_preds > 0.5).astype(int)
    cumulative_mccs.append(matthews_corrcoef(y_te, cum_test_preds_bin))
    cumulative_aucs.append(roc_auc_score(y_te, cum_test_preds))

fig, ax1 = plt.subplots(figsize=(8, 5))
x_gens = list(range(1, K_GENERATIONS + 1))

color = "tab:red"
ax1.set_xlabel("Number of Student Generations in Ensemble", fontsize=12)
ax1.set_ylabel("AUC", color=color, fontsize=12)
ax1.plot(x_gens, cumulative_aucs, marker="o", color=color, linewidth=2, label="AUC")
ax1.tick_params(axis="y", labelcolor=color)
ax1.set_xticks(x_gens)

ax2 = ax1.twinx()
color = "tab:blue"
ax2.set_ylabel("MCC", color=color, fontsize=12)
ax2.plot(x_gens, cumulative_mccs, marker="s", color=color, linewidth=2, linestyle="--", label="MCC")
ax2.tick_params(axis="y", labelcolor=color)

plt.title("Model Performance vs Ensemble Size", fontsize=14, fontweight="bold")
fig.tight_layout()
plt.savefig(os.path.join(FIGURE_DIR, "Distillation_Progression.png"), dpi=300)
plt.close()


#### Modality-specific teachers + late fusion
standard_models = []
standard_preds = []
standard_train_preds = []

modality_data = [
    (X_pt5_tr, X_pt5_te),
    (X_seq_tr, X_seq_te),
    (X_esm2_tr, X_esm2_te),
]

for i, (X_train_mod, X_test_mod) in enumerate(modality_data, 1):
    modality = MODALITY_NAMES[i - 1]
    print(f"\nTraining Teacher {i} on {modality}...")
    print(f" Input shape: {X_train_mod.shape}")

    model = build_teacher_model(X_train_mod.shape[1], wavelet_type=WAVELET_TYPE, hidden_dims=HIDDEN_DIMS)
    model = train_supervised(
        model,
        X_train_mod,
        y_tr,
        epochs=TEACHER_EPOCHS,
        lr=LEARNING_RATE,
        batch_size=BATCH_SIZE,
        verbose=False,
    )

    probs_te = predict_probs(model, X_test_mod, batch_size=256)
    probs_tr = predict_probs(model, X_train_mod, batch_size=256)

    standard_preds.append(probs_te)
    standard_train_preds.append(probs_tr)
    standard_models.append(model)

    save_torch_model(model, os.path.join(MODEL_SAVE_DIR, f"Teacher_{modality}.pt"))

    del model
    torch.cuda.empty_cache()
    gc.collect()

standard_ensemble_preds = np.mean(standard_preds, axis=0)
standard_ensemble_train_preds = np.mean(standard_train_preds, axis=0)

#### ROC + PR curves 
print("\nGenerating Figure 2: ROC and PR Curves...")
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))


plot_data = [
    ("ProtT5 Only", standard_preds[0], "#94a4a5", ":"),
    ("ProTrek Only", standard_preds[1], "#7aa0ad", ":"),
    ("ESM2 Only", standard_preds[2], "#a294b8", "--"),
    ("Teacher", y_soft_te, "#808080", "--"),
    ("Iterative Self Distillation Ensemble (Ours)", ensemble_final_test_probs, "#b55d4c", "-")
]

for name, probs, color, ls in plot_data:
    # ROC Curve 
    fpr, tpr, _ = roc_curve(y_te, probs)
    roc_auc = calc_auc(fpr, tpr)
    lw = 2.5 if "Iterative Self Distillation Ensemble (Ours)" in name else 2.0
    ax1.plot(fpr, tpr, color=color, linestyle=ls, lw=lw, label=f"{name} (AUC={roc_auc:.3f})")

    # PR Curve
    prec, rec, _ = precision_recall_curve(y_te, probs)
    pr_auc = average_precision_score(y_te, probs)
    ax2.plot(rec, prec, color=color, linestyle=ls, lw=lw, label=f"{name} (AP={pr_auc:.3f})")

# Formatting ROC
ax1.plot([0, 1], [0, 1], color="black", lw=1, linestyle="--")
ax1.set_xlim([0.0, 1.0])
ax1.set_ylim([0.0, 1.05])
ax1.set_xlabel("False Positive Rate", fontsize=14)
ax1.set_ylabel("True Positive Rate", fontsize=14)
ax1.set_title("Receiver Operating Characteristic (ROC)", fontsize=16, fontweight="bold")
ax1.legend(loc="lower right", fontsize=12)
ax1.grid(alpha=0.3)

# Formatting PR
ax2.set_xlim([0.0, 1.0])
ax2.set_ylim([0.0, 1.05])
ax2.set_xlabel("Recall", fontsize=14)
ax2.set_ylabel("Precision", fontsize=14)
ax2.set_title("Precision-Recall Curve", fontsize=16, fontweight="bold")
ax2.legend(loc="lower left", fontsize=12)
ax2.grid(alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(FIGURE_DIR, "Figure_2_Curves.png"), dpi=300)
plt.close()


# Print metrics for each individual modality-specific teacher
for i, modality in enumerate(MODALITY_NAMES):
    probs_te = standard_preds[i]
    probs_tr = standard_train_preds[i]
    print_metrics(y_te, probs_te, record_name=f"modality_teacher_{modality}", phase="test", sample_df=eval_test_df, export_partitions=True)


# Final prints 
print("\n Teacher Model (Baseline): ")
print_metrics(y_te, y_soft_te, record_name="teacher_baseline", phase="test", sample_df=eval_test_df, export_partitions=True)

print("\n Iterative Self Distillation Ensemble (Ours): ")
print_metrics(y_te, ensemble_final_test_probs, record_name="ensemble_ensemble", phase="test", sample_df=eval_test_df, export_partitions=True)

print("\n Modality-Specific Ensemble (Late Fusion): ")
print_metrics(y_te, standard_ensemble_preds, record_name="modality_ensemble", phase="test", sample_df=eval_test_df, export_partitions=True)

print("\nStudent Generations (Individual Performance):")
for gen_idx, (probs_te, probs_tr) in enumerate(zip(all_gen_test_probs, all_gen_train_probs), start=1):
    print_metrics(y_te, probs_te, record_name=f"student_generation_{gen_idx}", phase="test", sample_df=eval_test_df, export_partitions=True)


print("\nModality-Specific Teachers:")
for i, modality in enumerate(MODALITY_NAMES):
    probs_te = standard_preds[i]
    preds = (probs_te > 0.5).astype(int)
    acc = accuracy_score(y_te, preds)
    auc = roc_auc_score(y_te, probs_te)
    mcc = matthews_corrcoef(y_te, preds)
    print(f"Teacher {i+1} ({modality}): Acc={acc:.4f} | AUC={auc:.4f} | MCC={mcc:.4f}")


run_summary = {
    "teacher": compute_binary_metrics(y_te, y_soft_te),
    "iterative_self_distillation": compute_binary_metrics(y_te, ensemble_final_test_probs),
    "modality_ensemble": compute_binary_metrics(y_te, standard_ensemble_preds),
    "student_generation_aucs": [float(roc_auc_score(y_te, probs)) for probs in all_gen_test_probs],
    "modality_names": MODALITY_NAMES,
    "best_teacher_epochs": TEACHER_EPOCHS,
    "student_generations": K_GENERATIONS,
}
append_json_summary(run_summary, RUN_SUMMARY_PATH)
