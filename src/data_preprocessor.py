"""
数据预处理模块
功能：缺失值处理、异常值处理、数据类型转换、标签编码
"""
import numpy as np
import pandas as pd


def describe_missing(df: pd.DataFrame) -> pd.DataFrame:
    """统计每列缺失值数量和比例"""
    missing = df.isnull().sum()
    percent = (missing / len(df) * 100).round(2)
    result = pd.DataFrame({"缺失数量": missing, "缺失比例(%)": percent})
    return result[result["缺失数量"] > 0].sort_values("缺失比例(%)", ascending=False)


def handle_missing_values(df: pd.DataFrame, strategy: str = "median") -> pd.DataFrame:
    """
    处理缺失值
    strategy: 'median' | 'mean' | 'mode' | 'drop'
    """
    df = df.copy()
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    categorical_cols = df.select_dtypes(exclude=[np.number]).columns

    if strategy == "drop":
        return df.dropna()

    for col in numeric_cols:
        if df[col].isnull().any():
            if strategy == "median":
                df[col].fillna(df[col].median(), inplace=True)
            elif strategy == "mean":
                df[col].fillna(df[col].mean(), inplace=True)
            elif strategy == "mode":
                df[col].fillna(df[col].mode().iloc[0] if not df[col].mode().empty else 0, inplace=True)

    for col in categorical_cols:
        if df[col].isnull().any():
            df[col].fillna(df[col].mode().iloc[0] if not df[col].mode().empty else "Unknown", inplace=True)

    return df


def handle_outliers(df: pd.DataFrame, cols: list = None, method: str = "clip", threshold: float = 3.0) -> pd.DataFrame:
    """
    异常值处理
    method: 'clip' (截断到 [Q1-1.5*IQR, Q3+1.5*IQR]) | 'zscore' (基于z-score截断)
    """
    df = df.copy()
    if cols is None:
        cols = df.select_dtypes(include=[np.number]).columns.tolist()
        cols = [c for c in cols if c != "is_default"]

    for col in cols:
        if col not in df.columns:
            continue
        if method == "clip":
            Q1 = df[col].quantile(0.25)
            Q3 = df[col].quantile(0.75)
            IQR = Q3 - Q1
            lower = Q1 - 1.5 * IQR
            upper = Q3 + 1.5 * IQR
            df[col] = df[col].clip(lower, upper)
        elif method == "zscore":
            mean = df[col].mean()
            std = df[col].std()
            if std > 0:
                lower = mean - threshold * std
                upper = mean + threshold * std
                df[col] = df[col].clip(lower, upper)
    return df


def preprocess_pipeline(df: pd.DataFrame,
                        missing_strategy: str = "median",
                        outlier_method: str = "clip") -> pd.DataFrame:
    """完整预处理流水线"""
    df = handle_missing_values(df, strategy=missing_strategy)
    df = handle_outliers(df, method=outlier_method)
    return df


def get_data_summary(df: pd.DataFrame) -> dict:
    """获取数据概览统计信息"""
    summary = {
        "样本总数": len(df),
        "特征数量": len(df.columns) - 1,
        "违约样本数": int(df["is_default"].sum()) if "is_default" in df.columns else 0,
        "正常样本数": int((df["is_default"] == 0).sum()) if "is_default" in df.columns else 0,
        "违约率(%)": round(df["is_default"].mean() * 100, 2) if "is_default" in df.columns else 0,
        "缺失值总数": int(df.isnull().sum().sum()),
        "数值型特征数": len(df.select_dtypes(include=[np.number]).columns),
    }
    return summary
