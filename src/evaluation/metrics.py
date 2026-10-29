"""Shared evaluation metrics (Macro-F1 is the primary metric)."""
from __future__ import annotations

import numpy as np
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support

from src.constants import IDX_TO_NAME, NUM_CLASSES


@torch.no_grad()
def predict_logits(model: torch.nn.Module, x: np.ndarray, batch_size: int = 512,
                   device: torch.device | str = "cpu") -> np.ndarray:
    model.eval()
    out = []
    for i in range(0, len(x), batch_size):
        xb = torch.from_numpy(np.ascontiguousarray(x[i:i + batch_size])).to(device)
        out.append(model(xb).float().cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, NUM_CLASSES), np.float32)


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, detailed: bool = True) -> dict:
    labels = list(range(NUM_CLASSES))
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=labels, zero_division=0)
    present = s > 0  # macro averages over classes present in y_true
    out = {
        "n": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=np.array(labels)[present], average="macro", zero_division=0)),
        "macro_precision": float(p[present].mean()),
        "macro_recall": float(r[present].mean()),
        "n_classes_present": int(present.sum()),
    }
    if detailed:
        out["per_class"] = [{"class_idx": i, "activity": IDX_TO_NAME[i], "precision": float(p[i]),
                             "recall": float(r[i]), "f1": float(f[i]), "support": int(s[i])} for i in labels]
        out["confusion_matrix"] = confusion_matrix(y_true, y_pred, labels=labels).tolist()
    return out


def per_group_f1(y_true: np.ndarray, y_pred: np.ndarray, groups: np.ndarray) -> dict:
    vals = {}
    for g in np.unique(groups):
        m = groups == g
        vals[int(g)] = float(f1_score(y_true[m], y_pred[m], average="macro", zero_division=0))
    arr = np.array(list(vals.values())) if vals else np.array([np.nan])
    return {"per_group": vals, "mean": float(arr.mean()), "std": float(arr.std()), "worst": float(arr.min()),
            "worst_group": int(min(vals, key=vals.get)) if vals else None}
