import os
import gc
import random
import re
import csv
import json
from datetime import datetime
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
from sklearn.metrics import accuracy_score, matthews_corrcoef, roc_auc_score, f1_score, confusion_matrix, ConfusionMatrixDisplay
from transformers import T5Tokenizer, T5EncoderModel, EsmTokenizer, EsmModel

import sys
PROTREK_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ProTrek")
sys.path.insert(0, PROTREK_DIR)
from model.ProTrek.protrek_trimodal_model import ProTrekTrimodalModel

from config import DEVICE, PROTT5_MODEL, ESM2_MODEL, PROTREK_CONFIG, ESM2_MAX_LEN, FIGURE_DIR, METRICS_LOG_PATH

CONFUSION_MATRIX_COUNTER = 0

def set_seed(seed):
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


#### Embedding  Helpers ####

def get_combined_cache_id(pos_csv, neg_csv, prefix):
    pos_base = os.path.splitext(os.path.basename(pos_csv))[0]
    neg_base = os.path.splitext(os.path.basename(neg_csv))[0]
    return f"{prefix}_{pos_base}_{neg_base}"


def extract_prott5(df):
    tokenizer = T5Tokenizer.from_pretrained(PROTT5_MODEL, do_lower_case=False)
    model = T5EncoderModel.from_pretrained(PROTT5_MODEL).to(DEVICE).eval()
    features = np.zeros((len(df), 1024), dtype=np.float32)
    valid_mask = np.zeros(len(df), dtype=bool)
    for idx, row in tqdm(df.iterrows(), total=len(df), desc="ProtT5 Extraction"):
        try:
            seq = re.sub(r"[UZOB]", "X", str(row["sequence"]).strip())
            ids = tokenizer(" ".join(list(seq)), return_tensors="pt").to(DEVICE)
            with torch.no_grad():
                emb = model(input_ids=ids.input_ids, attention_mask=ids.attention_mask).last_hidden_state
                features[idx] = emb.mean(dim=1)[0].detach().cpu().numpy()
            valid_mask[idx] = True
        except Exception:
            continue
    del model, tokenizer
    torch.cuda.empty_cache()
    gc.collect()
    return features, valid_mask


def extract_protrek(df):
    protrek_model = ProTrekTrimodalModel(**PROTREK_CONFIG).eval().to(DEVICE)
    seq_features = np.zeros((len(df), 1024), dtype=np.float32)
    valid_mask = np.zeros(len(df), dtype=bool)
    for idx, row in tqdm(df.iterrows(), total=len(df), desc="ProTrek Extraction"):
        try:
            aa_seq = str(row["sequence"]).strip()
            if len(aa_seq) == 0:
                continue
            with torch.no_grad():
                seq_emb = protrek_model.get_protein_repr([aa_seq])
                seq_features[idx] = seq_emb[0].detach().cpu().numpy()
            valid_mask[idx] = True
        except Exception as e:
            continue
    del protrek_model
    torch.cuda.empty_cache()
    gc.collect()
    return seq_features, valid_mask


def extract_esm2_embeddings(df, model_name=None, max_len=None):
    if model_name is None:
        model_name = ESM2_MODEL
    if max_len is None:
        max_len = ESM2_MAX_LEN
    
    print(f"\n  ESM2 Extraction ({model_name})...")
    tokenizer = EsmTokenizer.from_pretrained(model_name)
    model = EsmModel.from_pretrained(model_name).to(DEVICE).eval()
    hidden_size = model.config.hidden_size
    feats = np.zeros((len(df), hidden_size), dtype=np.float32)
    mask = np.zeros(len(df), dtype=bool)
    for idx, row in tqdm(df.iterrows(), total=len(df), desc="ESM2 Extraction"):
        try:
            seq = str(row["sequence"]).strip()
            if len(seq) == 0 or len(seq) > max_len:
                continue
            inputs = tokenizer(seq, return_tensors="pt", truncation=True, max_length=max_len)
            inputs = {k: v.to(DEVICE) for k, v in inputs.items()}
            with torch.no_grad():
                out = model(**inputs).last_hidden_state
            attn = inputs["attention_mask"].unsqueeze(-1)
            pooled = (out * attn).sum(dim=1) / attn.sum(dim=1).clamp(min=1.0)
            feats[idx] = pooled[0].detach().cpu().numpy()
            mask[idx] = True
        except Exception:
            continue
    del model, tokenizer
    torch.cuda.empty_cache()
    gc.collect()
    return feats, mask


def load_or_extract(name, df, cache_feats_path, cache_mask_path, extractor_fn):  # Load cached embeddings or extract them. Returns (N,D) features and (N,) mask
    if os.path.exists(cache_feats_path) and os.path.exists(cache_mask_path):
        feats = np.load(cache_feats_path)
        mask = np.load(cache_mask_path)
        if len(feats) == len(df) and len(mask) == len(df):
            print(f"Loaded cached {name} embeddings from {cache_feats_path}")
            return feats, mask
        else:
            print(f"Cached {name} embeddings length mismatch. Re-extracting.")
    print(f"Extracting {name} embeddings...")
    feats, mask = extractor_fn(df)
    np.save(cache_feats_path, feats)
    np.save(cache_mask_path, mask)
    return feats, mask


#### Metrics  Helpers ####

def compute_binary_metrics(y_true, probs, thr=0.5):
    y_true = y_true.reshape(-1).astype(int)
    probs = probs.reshape(-1)
    preds = (probs > thr).astype(int)
    conf_m = confusion_matrix(y_true, preds)
    tn, fp, fn, tp = conf_m.ravel()
    accuracy = accuracy_score(y_true, preds)
    mcc = matthews_corrcoef(y_true, preds)
    auc = roc_auc_score(y_true, probs)
    f1 = f1_score(y_true, preds)
    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    return {
        "accuracy": float(accuracy),
        "mcc": float(mcc),
        "auc": float(auc),
        "f1": float(f1),
        "sensitivity": float(sensitivity),
        "specificity": float(specificity),
        "precision": float(precision),
    }


def append_metrics_log(record, log_path=METRICS_LOG_PATH):
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    file_exists = os.path.exists(log_path)
    fieldnames = list(record.keys())
    with open(log_path, "a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        if not file_exists:
            writer.writeheader()
        writer.writerow(record)


def append_json_summary(summary, summary_path):
    os.makedirs(os.path.dirname(summary_path), exist_ok=True)
    with open(summary_path, "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)


def export_prediction_partitions(y_true, probs, sample_df, output_dir, file_prefix, thr=0.5):
    os.makedirs(output_dir, exist_ok=True)
    y_true = y_true.reshape(-1).astype(int)
    probs = probs.reshape(-1)
    y_pred = (probs > thr).astype(int)
    if len(sample_df) != len(y_true):
        raise ValueError(
            f"sample_df length ({len(sample_df)}) != predictions length ({len(y_true)})"
        )
    out = sample_df.copy().reset_index(drop=True)
    out["true_label"] = y_true
    out["pred_label"] = y_pred
    out["pred_prob"] = probs

    tn_df = out[(out["true_label"] == 0) & (out["pred_label"] == 0)].copy()
    tp_df = out[(out["true_label"] == 1) & (out["pred_label"] == 1)].copy()
    fn_df = out[(out["true_label"] == 1) & (out["pred_label"] == 0)].copy()
    fp_df = out[(out["true_label"] == 0) & (out["pred_label"] == 1)].copy()

    tn_df.to_csv(os.path.join(output_dir, f"{file_prefix}_TN.csv"), index=False)
    tp_df.to_csv(os.path.join(output_dir, f"{file_prefix}_TP.csv"), index=False)
    fn_df.to_csv(os.path.join(output_dir, f"{file_prefix}_FN.csv"), index=False)
    fp_df.to_csv(os.path.join(output_dir, f"{file_prefix}_FP.csv"), index=False)

    return {
        "TN": int(len(tn_df)),
        "TP": int(len(tp_df)),
        "FN": int(len(fn_df)),
        "FP": int(len(fp_df)),
    }



def print_metrics(
    y_true,
    probs,
    show_confmat=True,
    record_name=None,
    phase=None,
    log_path=METRICS_LOG_PATH,
    sample_df=None,
    export_partitions=False,
    partitions_dir=None,
    thr=0.5,
):
    import matplotlib.pyplot as plt
    
    global CONFUSION_MATRIX_COUNTER

    metrics = compute_binary_metrics(y_true, probs, thr=thr)
    conf_m = confusion_matrix(y_true.reshape(-1).astype(int), (probs.reshape(-1) > thr).astype(int))

    if show_confmat:
        disp = ConfusionMatrixDisplay(confusion_matrix=conf_m, display_labels=["Non-DBP", "DBP"])
        disp.plot()
        CONFUSION_MATRIX_COUNTER += 1
        confmat_name = record_name or f"confusion_matrix_{CONFUSION_MATRIX_COUNTER:03d}"
        confmat_path = os.path.join(FIGURE_DIR, f"{confmat_name}.png")
        plt.tight_layout()
        plt.savefig(confmat_path, dpi=300)
        plt.close()

    if export_partitions:
        if sample_df is None:
            raise ValueError("sample_df is required when export_partitions=True")
        target_dir = partitions_dir or os.path.join(FIGURE_DIR, "prediction_partitions")
        prefix_name = record_name or f"confusion_matrix_{CONFUSION_MATRIX_COUNTER:03d}"
        partition_counts = export_prediction_partitions(
            y_true=y_true,
            probs=probs,
            sample_df=sample_df,
            output_dir=target_dir,
            file_prefix=prefix_name,
            thr=thr,
        )
        print(
            f"[{prefix_name}] Saved partitions to {target_dir} "
            f"(TN={partition_counts['TN']}, TP={partition_counts['TP']}, "
            f"FN={partition_counts['FN']}, FP={partition_counts['FP']})"
        )

    prefix = f"[{record_name}] " if record_name else ""
    print(f"{prefix}Accuracy: {metrics['accuracy']:.4f}")
    print(f"{prefix}MCC: {metrics['mcc']:.4f}")
    print(f"{prefix}AUC: {metrics['auc']:.4f}")
    print(f"{prefix}F1 Score: {metrics['f1']:.4f}")
    print(f"{prefix}Sensitivity (Recall): {metrics['sensitivity']:.4f}")
    print(f"{prefix}Specificity: {metrics['specificity']:.4f}")
    print(f"{prefix}Precision: {metrics['precision']:.4f}")

    record = {
        "timestamp": datetime.utcnow().isoformat(),
        "record_name": record_name or "metrics",
        "phase": phase or "unspecified",
        **metrics,
    }
    append_metrics_log(record, log_path=log_path)
    return metrics



# Training Utilities

class NumpyDataset(Dataset):
    def __init__(self, X, y, teacher_probs=None):
        self.X = torch.from_numpy(X.astype(np.float32))
        self.y = torch.from_numpy(y.astype(np.float32)).view(-1, 1)
        self.teacher_probs = None
        if teacher_probs is not None:
            self.teacher_probs = torch.from_numpy(teacher_probs.astype(np.float32)).view(-1, 1)

    def __len__(self):
        return self.X.shape[0]

    def __getitem__(self, idx):
        if self.teacher_probs is None:
            return self.X[idx], self.y[idx]
        return self.X[idx], self.y[idx], self.teacher_probs[idx]


def prob_to_logit(p, eps=1e-7):
    p = torch.clamp(p, eps, 1.0 - eps)
    return torch.log(p / (1.0 - p))


def bernoulli_kl(p_teacher, p_student, eps=1e-7):
    pt = torch.clamp(p_teacher, eps, 1.0 - eps)
    ps = torch.clamp(p_student, eps, 1.0 - eps)
    return torch.mean(pt * torch.log(pt / ps) + (1.0 - pt) * torch.log((1.0 - pt) / (1.0 - ps)))


def build_teacher_model(input_dim, wavelet_type="mexican_hat", hidden_dims=(512, 256, 64)):
    from kan import KANBinaryClassifier
    model = KANBinaryClassifier(
        input_dim=input_dim,
        hidden_dims=hidden_dims,
        wavelet_type=wavelet_type
    )
    return model


def train_supervised(model, X_tr, y_tr, epochs=8, lr=1e-4, batch_size=32, weight_decay=0.0, verbose=False):
    model = model.to(DEVICE)
    model.train()
    ds = NumpyDataset(X_tr, y_tr)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=True, drop_last=False)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    bce_logits = nn.BCEWithLogitsLoss()
    for ep in range(1, epochs + 1):
        losses = []
        for xb, yb in dl:
            xb = xb.to(DEVICE)
            yb = yb.to(DEVICE)
            opt.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = bce_logits(logits, yb)
            loss.backward()
            opt.step()
            losses.append(loss.detach().item())
        if verbose:
            print(f" epoch {ep}/{epochs} - loss={float(np.mean(losses)):.4f}")
    return model


@torch.no_grad()
def predict_probs(model, X, batch_size=256):
    model.eval()
    ds = NumpyDataset(X, np.zeros((len(X), 1), dtype=np.float32))
    dl = DataLoader(ds, batch_size=batch_size, shuffle=False, drop_last=False)
    probs_all = []
    for xb, _ in dl:
        xb = xb.to(DEVICE)
        logits = model(xb)
        probs = torch.sigmoid(logits).detach().cpu().numpy().reshape(-1)
        probs_all.append(probs)
    return np.concatenate(probs_all, axis=0)


def train_distill(student, X_tr, y_tr, teacher_probs_tr, epochs=40, lr=1e-4, batch_size=32, T=1.0, lam=0.15, weight_decay=0.0, verbose=False):
    student = student.to(DEVICE)
    student.train()
    ds = NumpyDataset(X_tr, y_tr, teacher_probs=teacher_probs_tr)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=True, drop_last=False)
    opt = torch.optim.Adam(student.parameters(), lr=lr, weight_decay=weight_decay)
    bce_logits = nn.BCEWithLogitsLoss()
    for ep in range(1, epochs + 1):
        loss_list, bce_list, kl_list = [], [], []
        for xb, yb, pt in dl:
            xb = xb.to(DEVICE)
            yb = yb.to(DEVICE)
            pt = pt.to(DEVICE)
            opt.zero_grad(set_to_none=True)
            logits_s = student(xb)
            # Hard loss
            loss_bce = bce_logits(logits_s, yb)
            # Soft (KD) loss: soften teacher probs via logit(p)/T, and soften student via logits/T
            with torch.no_grad():
                logits_t = prob_to_logit(pt)
                pT_soft = torch.sigmoid(logits_t / T)
            pS_soft = torch.sigmoid(logits_s / T)
            loss_kd = bernoulli_kl(pT_soft, pS_soft)
            loss = (1.0 - lam) * loss_bce + (lam * (T ** 2)) * loss_kd
            loss.backward()
            opt.step()
            loss_list.append(loss.detach().item())
            bce_list.append(loss_bce.detach().item())
            kl_list.append(loss_kd.detach().item())
        if verbose:
            print(
                f" epoch {ep}/{epochs} - loss={float(np.mean(loss_list)):.4f} "
                f"bce={float(np.mean(bce_list)):.4f} kdkl={float(np.mean(kl_list)):.4f}"
            )
    return student


def save_torch_model(model, path, meta=None):
    pkg = {
        "state_dict": model.state_dict(),
        "meta": meta or {},
    }
    torch.save(pkg, path)