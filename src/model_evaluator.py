"""
模型评估模块
功能：ROC曲线、KS曲线、提升图、评分分布、PSI计算
"""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve, auc, precision_recall_curve


def compute_roc(y_true, y_proba):
    """计算 ROC 曲线数据"""
    fpr, tpr, thresholds = roc_curve(y_true, y_proba)
    roc_auc = auc(fpr, tpr)
    return {"fpr": fpr, "tpr": tpr, "thresholds": thresholds, "auc": roc_auc}


def compute_ks(y_true, y_proba):
    """计算 KS 统计量和曲线数据"""
    fpr, tpr, thresholds = roc_curve(y_true, y_proba)
    ks_values = tpr - fpr
    ks_max = ks_values.max()
    ks_max_idx = ks_values.argmax()
    ks_threshold = thresholds[ks_max_idx]
    return {
        "fpr": fpr,
        "tpr": tpr,
        "thresholds": thresholds,
        "ks_values": ks_values,
        "ks_max": round(ks_max, 4),
        "ks_threshold": round(ks_threshold, 4),
        "ks_max_idx": ks_max_idx,
    }


def compute_pr(y_true, y_proba):
    """计算 PR 曲线数据"""
    precision, recall, thresholds = precision_recall_curve(y_true, y_proba)
    pr_auc = auc(recall, precision)
    return {"precision": precision, "recall": recall, "thresholds": thresholds, "auc": pr_auc}


def compute_lift(y_true, y_proba, n_bins: int = 10):
    """计算提升图数据"""
    data = pd.DataFrame({"y_true": y_true, "y_proba": y_proba})
    data = data.sort_values("y_proba", ascending=False).reset_index(drop=True)
    data["bin"] = pd.qcut(data.index, q=n_bins, labels=False, duplicates="drop")

    grouped = data.groupby("bin").agg(
        total=("y_true", "count"),
        bad=("y_true", "sum"),
        avg_proba=("y_proba", "mean"),
    ).reset_index()
    grouped["bad_rate"] = grouped["bad"] / grouped["total"]
    overall_bad_rate = data["y_true"].mean()
    grouped["lift"] = grouped["bad_rate"] / overall_bad_rate
    grouped["cumulative_bad"] = grouped["bad"].cumsum()
    grouped["cumulative_total"] = grouped["total"].cumsum()
    grouped["cumulative_bad_rate"] = grouped["cumulative_bad"] / grouped["cumulative_total"]
    grouped["cumulative_lift"] = grouped["cumulative_bad_rate"] / overall_bad_rate
    grouped["decile"] = range(1, len(grouped) + 1)
    return grouped


def compute_psi(expected, actual, n_bins: int = 10) -> float:
    """
    计算群体稳定性指标 (PSI)
    expected: 开发样本的评分/概率
    actual: 验证样本的评分/概率
    """
    breakpoints = np.percentile(expected, np.linspace(0, 100, n_bins + 1))
    breakpoints[0] = -np.inf
    breakpoints[-1] = np.inf

    expected_counts = np.histogram(expected, bins=breakpoints)[0]
    actual_counts = np.histogram(actual, bins=breakpoints)[0]

    expected_pct = expected_counts / expected_counts.sum()
    actual_pct = actual_counts / actual_counts.sum()

    # 避免除0
    expected_pct = np.where(expected_pct == 0, 0.0001, expected_pct)
    actual_pct = np.where(actual_pct == 0, 0.0001, actual_pct)

    psi = np.sum((actual_pct - expected_pct) * np.log(actual_pct / expected_pct))
    return round(psi, 4)


def compute_score_distribution(scores: np.ndarray, y_true: np.ndarray = None,
                                n_bins: int = 20) -> pd.DataFrame:
    """计算评分分布"""
    data = pd.DataFrame({"score": scores})
    if y_true is not None:
        data["y_true"] = y_true

    data["score_bin"] = pd.cut(data["score"], bins=n_bins, duplicates="drop")
    grouped = data.groupby("score_bin", observed=False).agg(
        count=("score", "count"),
    ).reset_index()

    if y_true is not None:
        bad_grouped = data[data["y_true"] == 1].groupby("score_bin", observed=False).agg(
            bad_count=("y_true", "count"),
        ).reset_index()
        grouped = grouped.merge(bad_grouped, on="score_bin", how="left")
        grouped["bad_count"] = grouped["bad_count"].fillna(0).astype(int)
        grouped["bad_rate"] = np.where(grouped["count"] > 0,
                                        grouped["bad_count"] / grouped["count"], 0)

    grouped["percentage"] = grouped["count"] / grouped["count"].sum() * 100
    return grouped


def evaluate_model_full(y_true_train, y_proba_train, y_true_test, y_proba_test) -> dict:
    """完整模型评估"""
    roc_train = compute_roc(y_true_train, y_proba_train)
    roc_test = compute_roc(y_true_test, y_proba_test)
    ks_test = compute_ks(y_true_test, y_proba_test)
    pr_test = compute_pr(y_true_test, y_proba_test)
    lift_test = compute_lift(y_true_test, y_proba_test)
    psi = compute_psi(y_proba_train, y_proba_test)

    return {
        "roc_train": roc_train,
        "roc_test": roc_test,
        "ks_test": ks_test,
        "pr_test": pr_test,
        "lift_test": lift_test,
        "psi": psi,
        "train_auc": roc_train["auc"],
        "test_auc": roc_test["auc"],
    }
