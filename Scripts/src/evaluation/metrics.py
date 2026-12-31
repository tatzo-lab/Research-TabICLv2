"""2クラス分類の指標。"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import accuracy_score, log_loss, roc_auc_score


def binary_scores(y_true: np.ndarray, proba: np.ndarray) -> dict[str, float]:
    positive = proba[:, 1]
    return {
        "roc_auc": float(roc_auc_score(y_true, positive)),
        "accuracy": float(accuracy_score(y_true, (positive >= 0.5).astype(int))),
        "log_loss": float(log_loss(y_true, proba)),
    }
