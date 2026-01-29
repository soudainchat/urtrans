import torch
import numpy as np
import pandas as pd
import torch.nn as nn
import pyarrow.parquet as pq
import torch.nn.functional as f
from sklearn.metrics import roc_auc_score

def mlm_loss_and_acc(logits_list, labels, mask_bool):
    loss = labels.new_tensor(0., dtype=torch.float32)
    total_all = 0
    correct_all = 0
    acc_by_ch = []
    for k, logits in enumerate(logits_list):
        m = mask_bool[..., k]
        if not m.any():
            acc_by_ch.append(float('nan'))
            continue
        loss = loss + f.cross_entropy(logits[m], labels[..., k][m], reduction='mean')
        pred = logits[m].argmax(dim=-1)
        tgt = labels[..., k][m]
        correct = int((pred == tgt).sum().item())
        total = int(tgt.numel())
        correct_all += correct
        total_all += total
        acc_by_ch.append(correct / max(1, total))
    acc_overall = correct_all / max(1, total_all)
    return loss, acc_overall, acc_by_ch

def compute_pos_weight_arrow(file_path, num_labels, label_name, device="cpu"):
    parquet_file = pq.ParquetFile(file_path)
    N = 0
    P = np.zeros(num_labels, dtype=np.float64)

    for rg in range(parquet_file.num_row_groups):
        table = parquet_file.read_row_group(rg)
        labels_list = table[label_name].to_pylist()
        labels_matrix = np.array(labels_list, dtype=np.float64)
        N += labels_matrix.shape[0]
        P += np.sum(labels_matrix, axis=0)

    P = np.maximum(P, 1.0)
    pos_weight = (N - P) / P
    pos_weight = np.clip(pos_weight, 0.5, 100.0)
    pos_weight = np.power(pos_weight, 0.5)
    return torch.tensor(pos_weight, dtype=torch.float32, device=device)

def param_groups(model, weight_decay: float):
    decay_ids, no_decay_ids = set(), set()
    id_to_param = {}
    NO_DECAY_WORDS = ("bias", "seq_emb", "tab_emb", "pos", "cls")
    blacklist_weight_modules = (nn.Embedding, nn.LayerNorm)

    def mark_no_decay(p):
        pid = id(p)
        if pid in decay_ids:
            decay_ids.discard(pid)
        no_decay_ids.add(pid)
        id_to_param[pid] = p

    def mark_decay(p):
        pid = id(p)
        if pid not in no_decay_ids:
            decay_ids.add(pid)
        id_to_param[pid] = p

    for module_name, module in model.named_modules():
        for param_name, param in module.named_parameters(recurse=False):
            if not param.requires_grad:
                continue
            full = f"{module_name}.{param_name}" if module_name else param_name
            if any(k in full for k in NO_DECAY_WORDS):
                mark_no_decay(param)
                continue
            if isinstance(module, blacklist_weight_modules) and param_name.endswith(".weight"):
                mark_no_decay(param)
            else:
                mark_decay(param)

    decay, no_decay = [], []
    seen = set()
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        pid = id(param)
        if pid in seen:
            continue
        seen.add(pid)
        if pid in decay_ids:
            decay.append(param)
        else:
            no_decay.append(param)
    return [{"params": decay, "weight_decay": weight_decay},
            {"params": no_decay, "weight_decay": 0.0}]

def compute_metrics_from_predictions(pred_df, val_path, labels_list, max_examples=None, client_id_col="subs_id"):
    true_labels = []
    true_client_ids = []
    seen = 0
    parquet_file = pq.ParquetFile(val_path)
    for rg in range(parquet_file.num_row_groups):
        table = parquet_file.read_row_group(rg)
        data = table.to_pydict()
        num_rows_in_group = len(data['labels'])
        print(num_rows_in_group)
        for i in range(num_rows_in_group):
            true_labels.append(np.take(data['labels'][i], labels_list))
            true_client_ids.append(data['subs_id'][i])
            seen += 1
        if max_examples is not None and seen >= max_examples:
            break
    print(f'LEN TRUE LABELS: {len(true_labels)}')
    print(f'LEN TRUE IDS: {len(true_client_ids)}')
    true_labels = np.array(true_labels, dtype=np.float16)
    true_df = pd.DataFrame(
        true_labels,
        columns=[f"true_label_{i}" for i in labels_list],
        index=true_client_ids
    ).reset_index().rename(columns={"index": client_id_col})

    merged_df = pred_df.merge(true_df, on=client_id_col, how="inner")
    pred_cols = [f"label_{i}" for i in labels_list]
    true_cols = [f"true_label_{i}" for i in labels_list]
    P = merged_df[pred_cols].to_numpy().astype(np.int64)
    T = merged_df[true_cols].to_numpy().astype(np.float16)

    tp = (P & (T > 0.5)).sum(axis=0)
    fp = (P & (T <= 0.5)).sum(axis=0)
    fn = ((1 - P) & (T > 0.5)).sum(axis=0)
    tn = ((1 - P) & (T <= 0.5)).sum(axis=0)
    tp_d = tp.astype(np.float64)
    fp_d = fp.astype(np.float64)
    fn_d = fn.astype(np.float64)
    prec_c = tp_d / (tp_d + fp_d + 1e-8)
    rec_c = tp_d / (tp_d + fn_d + 1e-8)
    f1_c = 2 * prec_c * rec_c / (prec_c + rec_c + 1e-8)

    auc_c = []
    for i, e in enumerate(labels_list):
        labels = T[:, i]
        probs = P[:, i]
        auc_c.append(roc_auc_score(labels, probs) if len(np.unique(labels)) > 1 else np.nan)

    per_class = {
        "label_id": labels_list,
        "precision": prec_c.tolist(),
        "recall": rec_c.tolist(),
        "f1": f1_c.tolist(),
        "auc": auc_c
    }
    per_class_df = pd.DataFrame(per_class)

    TP = tp_d.sum()
    FP = fp_d.sum()
    FN = fn_d.sum()
    micro_p = TP / (TP + FP + 1e-8)
    micro_r = TP / (TP + FN + 1e-8)
    micro_f1 = 2 * micro_p * micro_r / (micro_p + micro_r + 1e-8)
    macro_p = float(prec_c.mean())
    macro_r = float(rec_c.mean())
    macro_f1 = float(f1_c.mean())
    macro_auc = float(np.nanmean(auc_c))
    micro_auc = roc_auc_score(T.ravel(), P.ravel()) if len(np.unique(T.ravel())) > 1 else np.nan

    print(f"[METRICS] Samples: {len(merged_df)}, Positive labels per class: {np.sum(T > 0.5, axis=0).tolist()}")
    print(
        f"[METRICS] micro P/R/F1 {micro_p:.3f}/{micro_r:.3f}/{micro_f1:.3f}, macro P/R/F1 {macro_p:.3f}/{macro_r:.3f}/{macro_f1:.3f}")
    print(f"[METRICS] micro AUC {micro_auc:.3f}, macro AUC {macro_auc:.3f}")

    overall_metrics = {
        "micro_precision": float(micro_p),
        "micro_recall": float(micro_r),
        "micro_f1": float(micro_f1),
        "macro_precision": macro_p,
        "macro_recall": macro_r,
        "macro_f1": macro_f1,
        "micro_auc": float(micro_auc),
        "macro_auc": macro_auc,
        "N_samples": len(merged_df)
    }

    return per_class_df, overall_metrics


def load_head_checkpoints(model, device, label_id, label_name, prefix="head_", suffix="_best_20251202_small.pt"):
    checkpoint_path = f"checkpoints/heads/{prefix}{label_name}{suffix}"
    model.binary_heads[label_id].load_state_dict(
        torch.load(checkpoint_path, map_location=device))
    print(f'Loaded checkpoint {label_id} - {label_name}')
    