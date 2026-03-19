"""
数据加载与生成模块
支持：1) 生成仿真信贷行为数据  2) 从CSV加载真实数据
"""
import numpy as np
import pandas as pd
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def generate_synthetic_data(n_samples: int = 10000, random_state: int = 42) -> pd.DataFrame:
    """
    生成仿真个人信贷行为数据集，包含用户基本信息、信贷记录与行为序列特征。
    目标变量: is_default (1=违约, 0=正常)
    """
    rng = np.random.RandomState(random_state)

    # ── 基本人口统计特征 ──
    age = rng.randint(20, 65, size=n_samples)
    gender = rng.choice([0, 1], size=n_samples, p=[0.45, 0.55])  # 0=女, 1=男
    education = rng.choice([1, 2, 3, 4], size=n_samples, p=[0.15, 0.35, 0.35, 0.15])
    marital_status = rng.choice([0, 1, 2], size=n_samples, p=[0.3, 0.55, 0.15])
    dependents = rng.choice([0, 1, 2, 3, 4], size=n_samples, p=[0.25, 0.30, 0.25, 0.12, 0.08])

    # ── 财务特征 ──
    monthly_income = np.round(rng.lognormal(mean=8.8, sigma=0.6, size=n_samples), 2)
    monthly_income = np.clip(monthly_income, 2000, 200000)
    loan_amount = np.round(monthly_income * rng.uniform(3, 36, size=n_samples), 2)
    loan_term = rng.choice([6, 12, 18, 24, 36, 48, 60], size=n_samples)
    interest_rate = np.round(rng.uniform(4.5, 24.0, size=n_samples), 2)
    debt_to_income = np.round(rng.uniform(0.05, 0.85, size=n_samples), 4)
    total_assets = np.round(monthly_income * rng.uniform(6, 120, size=n_samples), 2)

    # ── 信用历史特征 ──
    credit_history_months = rng.randint(0, 360, size=n_samples)
    num_credit_lines = rng.randint(0, 20, size=n_samples)
    num_open_accounts = np.minimum(rng.randint(0, 10, size=n_samples), num_credit_lines)
    num_past_due_30 = rng.choice(range(0, 8), size=n_samples, p=[0.50, 0.20, 0.12, 0.08, 0.04, 0.03, 0.02, 0.01])
    num_past_due_60 = np.minimum(rng.choice(range(0, 5), size=n_samples, p=[0.65, 0.18, 0.10, 0.05, 0.02]), num_past_due_30)
    num_past_due_90 = np.minimum(rng.choice(range(0, 4), size=n_samples, p=[0.75, 0.14, 0.07, 0.04]), num_past_due_60)
    credit_utilization = np.round(rng.beta(2, 5, size=n_samples), 4)

    # ── 行为序列特征 (近 6 个月聚合) ──
    recent_inquiry_count_6m = rng.choice(range(0, 12), size=n_samples,
                                          p=[0.30, 0.22, 0.15, 0.10, 0.07, 0.05, 0.04, 0.03, 0.02, 0.01, 0.005, 0.005])
    recent_loan_app_count_3m = rng.choice(range(0, 8), size=n_samples,
                                           p=[0.35, 0.25, 0.15, 0.10, 0.07, 0.04, 0.02, 0.02])
    avg_monthly_transaction_count = rng.randint(5, 200, size=n_samples)
    avg_monthly_transaction_amount = np.round(monthly_income * rng.uniform(0.3, 2.5, size=n_samples), 2)
    max_single_transaction = np.round(avg_monthly_transaction_amount * rng.uniform(0.5, 5.0, size=n_samples), 2)
    night_transaction_ratio = np.round(rng.beta(1.5, 8, size=n_samples), 4)
    weekend_transaction_ratio = np.round(rng.beta(2, 5, size=n_samples), 4)
    cash_advance_count_6m = rng.choice(range(0, 10), size=n_samples,
                                        p=[0.45, 0.20, 0.12, 0.08, 0.05, 0.04, 0.03, 0.015, 0.01, 0.005])
    payment_amount_variance = np.round(rng.exponential(scale=2000, size=n_samples), 2)
    days_since_last_activity = rng.randint(0, 180, size=n_samples)

    # ── 构建违约标签 (基于风险因素的逻辑回归概率) ──
    log_odds = (
        -3.5
        + 0.8 * ((num_past_due_90 > 0).astype(float))
        + 0.5 * ((num_past_due_60 > 1).astype(float))
        + 0.3 * ((num_past_due_30 > 2).astype(float))
        + 0.6 * (debt_to_income - 0.4)
        + 0.4 * (credit_utilization - 0.3)
        + 0.3 * (recent_inquiry_count_6m / 6.0)
        + 0.2 * (recent_loan_app_count_3m / 4.0)
        + 0.15 * (cash_advance_count_6m / 5.0)
        - 0.3 * (credit_history_months / 200.0)
        - 0.2 * ((age - 35) / 20.0)
        - 0.2 * (np.log(monthly_income + 1) / 12.0)
        + 0.1 * (night_transaction_ratio - 0.1)
        + 0.05 * rng.normal(0, 1, size=n_samples)
    )
    prob_default = 1 / (1 + np.exp(-log_odds))
    is_default = (rng.uniform(size=n_samples) < prob_default).astype(int)

    df = pd.DataFrame({
        "age": age,
        "gender": gender,
        "education": education,
        "marital_status": marital_status,
        "dependents": dependents,
        "monthly_income": monthly_income,
        "loan_amount": loan_amount,
        "loan_term": loan_term,
        "interest_rate": interest_rate,
        "debt_to_income": debt_to_income,
        "total_assets": total_assets,
        "credit_history_months": credit_history_months,
        "num_credit_lines": num_credit_lines,
        "num_open_accounts": num_open_accounts,
        "num_past_due_30": num_past_due_30,
        "num_past_due_60": num_past_due_60,
        "num_past_due_90": num_past_due_90,
        "credit_utilization": credit_utilization,
        "recent_inquiry_count_6m": recent_inquiry_count_6m,
        "recent_loan_app_count_3m": recent_loan_app_count_3m,
        "avg_monthly_transaction_count": avg_monthly_transaction_count,
        "avg_monthly_transaction_amount": avg_monthly_transaction_amount,
        "max_single_transaction": max_single_transaction,
        "night_transaction_ratio": night_transaction_ratio,
        "weekend_transaction_ratio": weekend_transaction_ratio,
        "cash_advance_count_6m": cash_advance_count_6m,
        "payment_amount_variance": payment_amount_variance,
        "days_since_last_activity": days_since_last_activity,
        "is_default": is_default,
    })

    # 注入部分缺失值以模拟真实场景
    missing_cols = ["monthly_income", "debt_to_income", "credit_history_months",
                    "num_credit_lines", "total_assets", "night_transaction_ratio"]
    for col in missing_cols:
        mask = rng.random(n_samples) < 0.05
        df.loc[mask, col] = np.nan

    return df


def load_data(csv_path: str = None, n_samples: int = 10000) -> pd.DataFrame:
    """加载数据：若提供 CSV 路径则读取文件，否则生成仿真数据"""
    if csv_path and Path(csv_path).exists():
        return pd.read_csv(csv_path)
    return generate_synthetic_data(n_samples=n_samples)


def save_data(df: pd.DataFrame, filename: str = "credit_data.csv"):
    """保存数据到 data 目录"""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    filepath = DATA_DIR / filename
    df.to_csv(filepath, index=False)
    return str(filepath)


# 特征元数据 (用于可视化和解释)
FEATURE_META = {
    "age": {"cn": "年龄", "type": "numeric", "group": "人口统计"},
    "gender": {"cn": "性别", "type": "categorical", "group": "人口统计", "mapping": {0: "女", 1: "男"}},
    "education": {"cn": "学历", "type": "categorical", "group": "人口统计",
                  "mapping": {1: "高中及以下", 2: "大专", 3: "本科", 4: "硕士及以上"}},
    "marital_status": {"cn": "婚姻状况", "type": "categorical", "group": "人口统计",
                       "mapping": {0: "未婚", 1: "已婚", 2: "离异"}},
    "dependents": {"cn": "赡养人数", "type": "numeric", "group": "人口统计"},
    "monthly_income": {"cn": "月收入", "type": "numeric", "group": "财务"},
    "loan_amount": {"cn": "贷款金额", "type": "numeric", "group": "财务"},
    "loan_term": {"cn": "贷款期限(月)", "type": "numeric", "group": "财务"},
    "interest_rate": {"cn": "利率(%)", "type": "numeric", "group": "财务"},
    "debt_to_income": {"cn": "债务收入比", "type": "numeric", "group": "财务"},
    "total_assets": {"cn": "总资产", "type": "numeric", "group": "财务"},
    "credit_history_months": {"cn": "信用历史(月)", "type": "numeric", "group": "信用历史"},
    "num_credit_lines": {"cn": "信用账户数", "type": "numeric", "group": "信用历史"},
    "num_open_accounts": {"cn": "活跃账户数", "type": "numeric", "group": "信用历史"},
    "num_past_due_30": {"cn": "近期逾期30天次数", "type": "numeric", "group": "信用历史"},
    "num_past_due_60": {"cn": "近期逾期60天次数", "type": "numeric", "group": "信用历史"},
    "num_past_due_90": {"cn": "近期逾期90天次数", "type": "numeric", "group": "信用历史"},
    "credit_utilization": {"cn": "信用利用率", "type": "numeric", "group": "信用历史"},
    "recent_inquiry_count_6m": {"cn": "近6月查询次数", "type": "numeric", "group": "行为序列"},
    "recent_loan_app_count_3m": {"cn": "近3月贷款申请数", "type": "numeric", "group": "行为序列"},
    "avg_monthly_transaction_count": {"cn": "月均交易笔数", "type": "numeric", "group": "行为序列"},
    "avg_monthly_transaction_amount": {"cn": "月均交易金额", "type": "numeric", "group": "行为序列"},
    "max_single_transaction": {"cn": "最大单笔交易", "type": "numeric", "group": "行为序列"},
    "night_transaction_ratio": {"cn": "夜间交易占比", "type": "numeric", "group": "行为序列"},
    "weekend_transaction_ratio": {"cn": "周末交易占比", "type": "numeric", "group": "行为序列"},
    "cash_advance_count_6m": {"cn": "近6月预借现金次数", "type": "numeric", "group": "行为序列"},
    "payment_amount_variance": {"cn": "还款金额波动", "type": "numeric", "group": "行为序列"},
    "days_since_last_activity": {"cn": "距上次活动天数", "type": "numeric", "group": "行为序列"},
}

FEATURE_GROUPS = {
    "人口统计": ["age", "gender", "education", "marital_status", "dependents"],
    "财务": ["monthly_income", "loan_amount", "loan_term", "interest_rate", "debt_to_income", "total_assets"],
    "信用历史": ["credit_history_months", "num_credit_lines", "num_open_accounts",
               "num_past_due_30", "num_past_due_60", "num_past_due_90", "credit_utilization"],
    "行为序列": ["recent_inquiry_count_6m", "recent_loan_app_count_3m",
               "avg_monthly_transaction_count", "avg_monthly_transaction_amount",
               "max_single_transaction", "night_transaction_ratio", "weekend_transaction_ratio",
               "cash_advance_count_6m", "payment_amount_variance", "days_since_last_activity"],
}
