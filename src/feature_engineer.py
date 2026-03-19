"""
特征工程模块
功能：WOE/IV 计算、特征分箱、衍生特征构造、特征筛选
"""
import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier


# ══════════════════════════════════════════════════════════════
#  特征分箱
# ══════════════════════════════════════════════════════════════

def equal_frequency_binning(series: pd.Series, n_bins: int = 5) -> pd.Series:
    """等频分箱"""
    try:
        bins = pd.qcut(series, q=n_bins, duplicates="drop")
    except ValueError:
        bins = pd.cut(series, bins=n_bins, duplicates="drop")
    return bins


def decision_tree_binning(X: pd.Series, y: pd.Series, max_bins: int = 5) -> list:
    """基于决策树的最优分箱"""
    dt = DecisionTreeClassifier(max_leaf_nodes=max_bins, min_samples_leaf=50, random_state=42)
    dt.fit(X.values.reshape(-1, 1), y.values)
    thresholds = sorted(dt.tree_.threshold[dt.tree_.threshold != -2])
    boundaries = [-np.inf] + thresholds + [np.inf]
    return boundaries


def bin_feature(series: pd.Series, y: pd.Series = None, method: str = "quantile", n_bins: int = 5) -> pd.Series:
    """对单个特征进行分箱"""
    if method == "tree" and y is not None:
        valid_mask = series.notna()
        if valid_mask.sum() < 100:
            method = "quantile"
        else:
            boundaries = decision_tree_binning(series[valid_mask], y[valid_mask], max_bins=n_bins)
            return pd.cut(series, bins=boundaries, duplicates="drop")

    return equal_frequency_binning(series, n_bins=n_bins)


# ══════════════════════════════════════════════════════════════
#  WOE / IV 计算
# ══════════════════════════════════════════════════════════════

def calculate_woe_iv(df: pd.DataFrame, feature: str, target: str = "is_default",
                     n_bins: int = 5, bin_method: str = "quantile") -> pd.DataFrame:
    """
    计算单个特征的 WOE 和 IV 值
    返回分箱明细 DataFrame
    """
    data = df[[feature, target]].copy()
    data = data.dropna()

    if data[feature].nunique() > n_bins:
        data["bin"] = bin_feature(data[feature], data[target], method=bin_method, n_bins=n_bins)
    else:
        data["bin"] = data[feature]

    grouped = data.groupby("bin", observed=False)[target].agg(["count", "sum"])
    grouped.columns = ["total", "bad"]
    grouped["good"] = grouped["total"] - grouped["bad"]

    total_bad = grouped["bad"].sum()
    total_good = grouped["good"].sum()

    if total_bad == 0 or total_good == 0:
        grouped["woe"] = 0.0
        grouped["iv"] = 0.0
        grouped["iv_total"] = 0.0
        return grouped.reset_index()

    grouped["bad_rate"] = grouped["bad"] / total_bad
    grouped["good_rate"] = grouped["good"] / total_good

    # 避免除0
    grouped["bad_rate"] = grouped["bad_rate"].replace(0, 0.0001)
    grouped["good_rate"] = grouped["good_rate"].replace(0, 0.0001)

    grouped["woe"] = np.log(grouped["good_rate"] / grouped["bad_rate"])
    grouped["iv"] = (grouped["good_rate"] - grouped["bad_rate"]) * grouped["woe"]
    grouped["iv_total"] = grouped["iv"].sum()

    return grouped.reset_index()


def calculate_all_iv(df: pd.DataFrame, features: list, target: str = "is_default",
                     n_bins: int = 5) -> pd.DataFrame:
    """计算所有特征的 IV 值并排序"""
    iv_list = []
    for feat in features:
        try:
            result = calculate_woe_iv(df, feat, target, n_bins=n_bins)
            iv_val = result["iv"].sum()
            iv_list.append({"feature": feat, "iv": round(iv_val, 4)})
        except Exception:
            iv_list.append({"feature": feat, "iv": 0.0})

    iv_df = pd.DataFrame(iv_list).sort_values("iv", ascending=False).reset_index(drop=True)

    # 添加预测力标签
    def iv_label(iv):
        if iv < 0.02:
            return "无预测力"
        elif iv < 0.1:
            return "弱预测力"
        elif iv < 0.3:
            return "中等预测力"
        elif iv < 0.5:
            return "强预测力"
        else:
            return "极强预测力(需检查)"
    iv_df["预测力"] = iv_df["iv"].apply(iv_label)
    return iv_df


def select_features_by_iv(iv_df: pd.DataFrame, min_iv: float = 0.02) -> list:
    """基于 IV 值筛选特征"""
    return iv_df[iv_df["iv"] >= min_iv]["feature"].tolist()


# ══════════════════════════════════════════════════════════════
#  衍生特征
# ══════════════════════════════════════════════════════════════

def create_derived_features(df: pd.DataFrame) -> pd.DataFrame:
    """构造衍生特征"""
    df = df.copy()

    # 贷款月供估算
    if "loan_amount" in df.columns and "loan_term" in df.columns:
        df["monthly_payment_est"] = np.where(
            df["loan_term"] > 0,
            df["loan_amount"] / df["loan_term"],
            0
        )

    # 月供收入比
    if "monthly_payment_est" in df.columns and "monthly_income" in df.columns:
        df["payment_income_ratio"] = np.where(
            df["monthly_income"] > 0,
            df["monthly_payment_est"] / df["monthly_income"],
            0
        )

    # 总逾期次数
    due_cols = [c for c in ["num_past_due_30", "num_past_due_60", "num_past_due_90"] if c in df.columns]
    if due_cols:
        df["total_past_due"] = df[due_cols].sum(axis=1)

    # 逾期严重度加权
    if all(c in df.columns for c in ["num_past_due_30", "num_past_due_60", "num_past_due_90"]):
        df["weighted_delinquency"] = (
            df["num_past_due_30"] * 1
            + df["num_past_due_60"] * 2
            + df["num_past_due_90"] * 3
        )

    # 交易金额与收入比
    if "avg_monthly_transaction_amount" in df.columns and "monthly_income" in df.columns:
        df["transaction_income_ratio"] = np.where(
            df["monthly_income"] > 0,
            df["avg_monthly_transaction_amount"] / df["monthly_income"],
            0
        )

    # 查询强度 (近6月查询 / 信用历史月数)
    if "recent_inquiry_count_6m" in df.columns and "credit_history_months" in df.columns:
        df["inquiry_intensity"] = np.where(
            df["credit_history_months"] > 0,
            df["recent_inquiry_count_6m"] / df["credit_history_months"],
            df["recent_inquiry_count_6m"]
        )

    # 账户活跃度
    if "num_open_accounts" in df.columns and "num_credit_lines" in df.columns:
        df["account_activity_ratio"] = np.where(
            df["num_credit_lines"] > 0,
            df["num_open_accounts"] / df["num_credit_lines"],
            0
        )

    # 资产贷款覆盖率
    if "total_assets" in df.columns and "loan_amount" in df.columns:
        df["asset_loan_coverage"] = np.where(
            df["loan_amount"] > 0,
            df["total_assets"] / df["loan_amount"],
            0
        )

    return df


DERIVED_FEATURE_META = {
    "monthly_payment_est": {"cn": "月供估算", "group": "衍生特征"},
    "payment_income_ratio": {"cn": "月供收入比", "group": "衍生特征"},
    "total_past_due": {"cn": "总逾期次数", "group": "衍生特征"},
    "weighted_delinquency": {"cn": "加权逾期严重度", "group": "衍生特征"},
    "transaction_income_ratio": {"cn": "交易收入比", "group": "衍生特征"},
    "inquiry_intensity": {"cn": "查询强度", "group": "衍生特征"},
    "account_activity_ratio": {"cn": "账户活跃度", "group": "衍生特征"},
    "asset_loan_coverage": {"cn": "资产贷款覆盖率", "group": "衍生特征"},
}


# ══════════════════════════════════════════════════════════════
#  WOE 编码转换
# ══════════════════════════════════════════════════════════════

def woe_encode(df: pd.DataFrame, features: list, target: str = "is_default",
               n_bins: int = 5) -> tuple:
    """
    对选中特征进行 WOE 编码
    返回: (编码后的 DataFrame, woe_mappings 字典)
    """
    df_encoded = df.copy()
    woe_mappings = {}

    for feat in features:
        try:
            woe_detail = calculate_woe_iv(df, feat, target, n_bins=n_bins)
            data = df[[feat, target]].dropna()

            if data[feat].nunique() > n_bins:
                bins_series = bin_feature(data[feat], data[target], n_bins=n_bins)
            else:
                bins_series = data[feat]

            bin_woe_map = dict(zip(woe_detail["bin"], woe_detail["woe"]))
            woe_mappings[feat] = {"detail": woe_detail, "mapping": bin_woe_map}

            valid_idx = data.index
            binned = bins_series
            woe_col = feat + "_woe"

            encoded_values = pd.Series(index=valid_idx, dtype=float)
            for bin_label, woe_val in bin_woe_map.items():
                mask = binned == bin_label
                encoded_values[mask] = woe_val

            df_encoded.loc[valid_idx, woe_col] = encoded_values
            df_encoded[woe_col] = df_encoded[woe_col].fillna(0)

        except Exception:
            df_encoded[feat + "_woe"] = 0

    return df_encoded, woe_mappings
