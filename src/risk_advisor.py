"""
风险决策建议模块
功能：基于评分和特征生成个性化风险报告与决策建议
"""
import numpy as np
import pandas as pd
from .scorecard import RISK_GRADE_DECISIONS, assign_risk_grade


def generate_risk_report(score: int, features: dict, feature_meta: dict = None) -> dict:
    """
    为单个客户生成风险评估报告
    参数:
        score: 信用评分
        features: 客户特征字典
        feature_meta: 特征元数据
    """
    grade = assign_risk_grade(np.array([score]))[0]
    grade_info = RISK_GRADE_DECISIONS.get(str(grade), RISK_GRADE_DECISIONS["D-中风险"])

    # 识别风险因素
    risk_factors = []
    positive_factors = []

    # 逾期相关
    if features.get("num_past_due_90", 0) > 0:
        risk_factors.append(f"存在 {int(features['num_past_due_90'])} 次90天以上严重逾期记录")
    if features.get("num_past_due_60", 0) > 1:
        risk_factors.append(f"存在 {int(features['num_past_due_60'])} 次60天以上逾期记录")
    if features.get("num_past_due_30", 0) > 2:
        risk_factors.append(f"近期30天逾期次数较多 ({int(features['num_past_due_30'])} 次)")

    # 负债
    dti = features.get("debt_to_income", 0)
    if dti > 0.6:
        risk_factors.append(f"债务收入比偏高 ({dti:.1%})，还款压力大")
    elif dti < 0.3:
        positive_factors.append(f"债务收入比健康 ({dti:.1%})")

    # 信用利用率
    cu = features.get("credit_utilization", 0)
    if cu > 0.7:
        risk_factors.append(f"信用利用率过高 ({cu:.1%})，接近额度上限")
    elif cu < 0.3:
        positive_factors.append(f"信用利用率合理 ({cu:.1%})")

    # 查询次数
    inq = features.get("recent_inquiry_count_6m", 0)
    if inq > 6:
        risk_factors.append(f"近6个月征信查询频繁 ({int(inq)} 次)，可能存在多头借贷")
    elif inq <= 2:
        positive_factors.append("近期征信查询次数正常")

    # 贷款申请
    app = features.get("recent_loan_app_count_3m", 0)
    if app > 3:
        risk_factors.append(f"近3个月贷款申请频繁 ({int(app)} 次)")

    # 预借现金
    cash = features.get("cash_advance_count_6m", 0)
    if cash > 3:
        risk_factors.append(f"近6个月预借现金 {int(cash)} 次，资金紧张信号")

    # 夜间交易
    night = features.get("night_transaction_ratio", 0)
    if night > 0.3:
        risk_factors.append(f"夜间交易占比异常偏高 ({night:.1%})")

    # 信用历史
    ch = features.get("credit_history_months", 0)
    if ch > 60:
        positive_factors.append(f"信用历史较长 ({int(ch)} 个月)")
    elif ch < 12:
        risk_factors.append("信用历史较短，信用记录不足")

    # 收入
    income = features.get("monthly_income", 0)
    if income > 15000:
        positive_factors.append(f"月收入较高 (¥{income:,.0f})")

    # 资产覆盖
    assets = features.get("total_assets", 0)
    loan = features.get("loan_amount", 1)
    if assets > 0 and loan > 0 and assets / loan > 5:
        positive_factors.append("资产对贷款覆盖率充足")

    report = {
        "score": score,
        "grade": str(grade),
        "decision": grade_info["decision"],
        "suggestion": grade_info["suggestion"],
        "max_amount": grade_info["max_amount"],
        "interest_adj": grade_info["interest_adj"],
        "risk_factors": risk_factors,
        "positive_factors": positive_factors,
        "risk_factor_count": len(risk_factors),
        "positive_factor_count": len(positive_factors),
    }
    return report


def batch_risk_assessment(scores: np.ndarray, df: pd.DataFrame) -> pd.DataFrame:
    """批量风险评估"""
    grades = assign_risk_grade(scores)
    result = df.copy()
    result["credit_score"] = scores
    result["risk_grade"] = grades

    decisions = []
    for grade in grades:
        info = RISK_GRADE_DECISIONS.get(str(grade), RISK_GRADE_DECISIONS["D-中风险"])
        decisions.append(info["decision"])
    result["decision"] = decisions

    return result


def compute_portfolio_stats(scores: np.ndarray, y_true: np.ndarray = None) -> dict:
    """计算组合级别风险统计"""
    grades = assign_risk_grade(scores)
    grade_dist = pd.Series(grades).value_counts().sort_index()

    stats = {
        "total_count": len(scores),
        "avg_score": round(np.mean(scores), 1),
        "median_score": round(np.median(scores), 1),
        "std_score": round(np.std(scores), 1),
        "min_score": int(np.min(scores)),
        "max_score": int(np.max(scores)),
        "grade_distribution": grade_dist.to_dict(),
    }

    if y_true is not None:
        grade_df = pd.DataFrame({"grade": grades, "default": y_true})
        grade_stats = grade_df.groupby("grade", observed=False).agg(
            count=("default", "count"),
            defaults=("default", "sum"),
        ).reset_index()
        grade_stats["default_rate"] = np.where(
            grade_stats["count"] > 0,
            (grade_stats["defaults"] / grade_stats["count"] * 100).round(2),
            0
        )
        stats["grade_default_rates"] = grade_stats

    return stats
