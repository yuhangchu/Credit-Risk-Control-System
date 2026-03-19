"""
评分卡模块
功能：将逻辑回归模型转换为标准评分卡，支持评分映射与风险等级划分
"""
import numpy as np
import pandas as pd


def build_scorecard(model, scaler, feature_cols: list, woe_mappings: dict,
                    base_score: int = 600, pdo: int = 50, base_odds: float = 20.0) -> dict:
    """
    将逻辑回归系数转换为评分卡
    参数:
        base_score: 基准分 (对应 base_odds)
        pdo: 比率翻倍时的分数变化 (Points to Double the Odds)
        base_odds: 基准好坏比
    """
    factor = pdo / np.log(2)
    offset = base_score - factor * np.log(base_odds)

    intercept = model.intercept_[0]
    coefficients = model.coef_[0]

    # 基础分
    base_points = round(offset - factor * intercept, 2)

    # 每个特征每个分箱的分值
    scorecard_details = []
    for i, feat in enumerate(feature_cols):
        coef = coefficients[i]
        # 获取缩放参数
        mean_val = scaler.mean_[i]
        std_val = scaler.scale_[i]

        raw_feat = feat.replace("_woe", "")
        if raw_feat in woe_mappings:
            detail = woe_mappings[raw_feat]["detail"]
            for _, row in detail.iterrows():
                woe_val = row["woe"]
                # 标准化后的WOE: (woe - mean) / std
                scaled_woe = (woe_val - mean_val) / std_val if std_val > 0 else woe_val
                points = round(-factor * coef * scaled_woe, 2)
                scorecard_details.append({
                    "feature": raw_feat,
                    "bin": str(row["bin"]),
                    "woe": round(woe_val, 4),
                    "coefficient": round(coef, 4),
                    "points": points,
                    "count": row["total"],
                    "bad_rate": round(row["bad"] / row["total"], 4) if row["total"] > 0 else 0,
                })

    scorecard_df = pd.DataFrame(scorecard_details)

    return {
        "base_score": base_points,
        "factor": factor,
        "offset": offset,
        "scorecard_df": scorecard_df,
        "params": {
            "base_score": base_score,
            "pdo": pdo,
            "base_odds": base_odds,
        }
    }


def calculate_scores(model, scaler, X: pd.DataFrame,
                     base_score: int = 600, pdo: int = 50, base_odds: float = 20.0) -> np.ndarray:
    """
    使用模型直接计算信用评分
    Score = offset - factor * log_odds
    """
    factor = pdo / np.log(2)
    offset = base_score - factor * np.log(base_odds)

    X_clean = X.replace([np.inf, -np.inf], np.nan).fillna(0)
    X_scaled = scaler.transform(X_clean)
    log_odds = model.decision_function(X_scaled)

    scores = offset - factor * log_odds
    scores = np.clip(scores, 300, 900)
    return np.round(scores, 0).astype(int)


def assign_risk_grade(scores: np.ndarray) -> pd.Series:
    """根据评分划分风险等级"""
    grades = pd.cut(
        scores,
        bins=[0, 450, 500, 550, 600, 650, 700, 1000],
        labels=["G-极高风险", "F-高风险", "E-中高风险", "D-中风险", "C-中低风险", "B-低风险", "A-极低风险"],
        right=True,
    )
    return grades


RISK_GRADE_COLORS = {
    "G-极高风险": "#d32f2f",
    "F-高风险": "#e64a19",
    "E-中高风险": "#f57c00",
    "D-中风险": "#fbc02d",
    "C-中低风险": "#7cb342",
    "B-低风险": "#388e3c",
    "A-极低风险": "#1b5e20",
}

RISK_GRADE_DECISIONS = {
    "G-极高风险": {
        "decision": "拒绝",
        "suggestion": "信用评分极低，建议直接拒绝贷款申请。该客户违约风险极高，存在严重逾期或多头借贷迹象。",
        "max_amount": 0,
        "interest_adj": 0,
    },
    "F-高风险": {
        "decision": "拒绝",
        "suggestion": "信用评分偏低，建议拒绝或要求额外担保。存在较多风险信号，如近期逾期、高负债率等。",
        "max_amount": 0,
        "interest_adj": 0,
    },
    "E-中高风险": {
        "decision": "人工审核",
        "suggestion": "信用评分处于风险边界，建议转人工审核。需核实收入证明、担保资产，可降低授信额度并提高利率。",
        "max_amount": 30000,
        "interest_adj": 5.0,
    },
    "D-中风险": {
        "decision": "有条件通过",
        "suggestion": "信用评分中等，可有条件批准。建议适度降低授信额度，利率上浮2-3个百分点，加强贷后监控。",
        "max_amount": 80000,
        "interest_adj": 3.0,
    },
    "C-中低风险": {
        "decision": "通过",
        "suggestion": "信用评分良好，建议正常批准。可给予标准授信额度和利率，定期进行贷后回访。",
        "max_amount": 200000,
        "interest_adj": 1.0,
    },
    "B-低风险": {
        "decision": "通过",
        "suggestion": "信用评分优秀，建议批准并可给予优惠利率。客户信用记录良好，违约风险低。",
        "max_amount": 500000,
        "interest_adj": -0.5,
    },
    "A-极低风险": {
        "decision": "优先通过",
        "suggestion": "信用评分极优，建议优先批准。可给予最高授信额度和最优利率，属于优质客户。",
        "max_amount": 1000000,
        "interest_adj": -1.5,
    },
}
