"""逐任务的排序与概率指标；AP 使用 sklearn Average Precision。"""
import numpy as np
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score

from .data import TASKS


def compute_metrics(labels: np.ndarray, probabilities: np.ndarray) -> dict:
    if labels.shape != probabilities.shape or labels.shape[1] != len(TASKS):
        raise ValueError("标签和概率应为 [样本数, 3]，且形状相同。")
    if not np.isfinite(probabilities).all() or not ((probabilities >= 0) & (probabilities <= 1)).all():
        raise ValueError("预测概率无效。")
    result = {}
    for i, task in enumerate(TASKS):
        y = labels[:, i]
        p = probabilities[:, i].astype(np.float64)
        two_classes = len(np.unique(y)) == 2
        result[task] = {
            "roc_auc": float(roc_auc_score(y, p)) if two_classes else None,
            "average_precision": float(average_precision_score(y, p)) if two_classes else None,
            "log_loss": float(log_loss(y, p, labels=[0, 1])),
            "positive_count": int(y.sum()), "positive_rate": float(y.mean()),
            "mean_prediction": float(p.mean()), "rows": len(y),
        }
    result["mean_log_loss"] = float(np.mean([result[t]["log_loss"] for t in TASKS]))
    return result
