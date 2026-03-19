"""
MySQL 数据库模块
功能：数据库连接、建表、数据读写、模型结果持久化
连接信息：root / 123456
"""
import pandas as pd
import numpy as np
import json
import datetime
from sqlalchemy import create_engine, text, inspect

# ── 数据库连接配置 ──
DB_CONFIG = {
    "host": "localhost",
    "port": 3306,
    "user": "root",
    "password": "123456",
    "database": "credit_risk",
    "charset": "utf8mb4",
}

DB_URL = (
    f"mysql+pymysql://{DB_CONFIG['user']}:{DB_CONFIG['password']}"
    f"@{DB_CONFIG['host']}:{DB_CONFIG['port']}/{DB_CONFIG['database']}"
    f"?charset={DB_CONFIG['charset']}"
)

_engine = None


def get_engine():
    """获取数据库引擎（单例）"""
    global _engine
    if _engine is None:
        _engine = create_engine(DB_URL, pool_size=5, pool_recycle=3600, echo=False)
    return _engine


def init_database():
    """初始化数据库：创建数据库（如不存在）和所有表"""
    # 先用不带 database 的 URL 创建数据库
    root_url = (
        f"mysql+pymysql://{DB_CONFIG['user']}:{DB_CONFIG['password']}"
        f"@{DB_CONFIG['host']}:{DB_CONFIG['port']}"
        f"?charset={DB_CONFIG['charset']}"
    )
    root_engine = create_engine(root_url)
    with root_engine.connect() as conn:
        conn.execute(text(
            f"CREATE DATABASE IF NOT EXISTS `{DB_CONFIG['database']}` "
            f"DEFAULT CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci"
        ))
        conn.commit()
    root_engine.dispose()

    # 在目标数据库中建表
    engine = get_engine()
    with engine.connect() as conn:
        # 原始数据表
        conn.execute(text("""
            CREATE TABLE IF NOT EXISTS raw_credit_data (
                id INT AUTO_INCREMENT PRIMARY KEY,
                age INT,
                gender INT,
                education INT,
                marital_status INT,
                dependents INT,
                monthly_income DOUBLE,
                loan_amount DOUBLE,
                loan_term INT,
                interest_rate DOUBLE,
                debt_to_income DOUBLE,
                total_assets DOUBLE,
                credit_history_months INT,
                num_credit_lines INT,
                num_open_accounts INT,
                num_past_due_30 INT,
                num_past_due_60 INT,
                num_past_due_90 INT,
                credit_utilization DOUBLE,
                recent_inquiry_count_6m INT,
                recent_loan_app_count_3m INT,
                avg_monthly_transaction_count INT,
                avg_monthly_transaction_amount DOUBLE,
                max_single_transaction DOUBLE,
                night_transaction_ratio DOUBLE,
                weekend_transaction_ratio DOUBLE,
                cash_advance_count_6m INT,
                payment_amount_variance DOUBLE,
                days_since_last_activity INT,
                is_default INT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
        """))

        # 预处理后数据表
        conn.execute(text("""
            CREATE TABLE IF NOT EXISTS processed_credit_data (
                id INT AUTO_INCREMENT PRIMARY KEY,
                age DOUBLE,
                gender DOUBLE,
                education DOUBLE,
                marital_status DOUBLE,
                dependents DOUBLE,
                monthly_income DOUBLE,
                loan_amount DOUBLE,
                loan_term DOUBLE,
                interest_rate DOUBLE,
                debt_to_income DOUBLE,
                total_assets DOUBLE,
                credit_history_months DOUBLE,
                num_credit_lines DOUBLE,
                num_open_accounts DOUBLE,
                num_past_due_30 DOUBLE,
                num_past_due_60 DOUBLE,
                num_past_due_90 DOUBLE,
                credit_utilization DOUBLE,
                recent_inquiry_count_6m DOUBLE,
                recent_loan_app_count_3m DOUBLE,
                avg_monthly_transaction_count DOUBLE,
                avg_monthly_transaction_amount DOUBLE,
                max_single_transaction DOUBLE,
                night_transaction_ratio DOUBLE,
                weekend_transaction_ratio DOUBLE,
                cash_advance_count_6m DOUBLE,
                payment_amount_variance DOUBLE,
                days_since_last_activity DOUBLE,
                is_default INT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
        """))

        # 特征IV值表
        conn.execute(text("""
            CREATE TABLE IF NOT EXISTS feature_iv (
                id INT AUTO_INCREMENT PRIMARY KEY,
                feature VARCHAR(100),
                iv DOUBLE,
                predictive_power VARCHAR(50),
                run_id VARCHAR(50),
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
        """))

        # 模型训练记录表
        conn.execute(text("""
            CREATE TABLE IF NOT EXISTS model_training_log (
                id INT AUTO_INCREMENT PRIMARY KEY,
                run_id VARCHAR(50) UNIQUE,
                model_type VARCHAR(50),
                train_auc DOUBLE,
                test_auc DOUBLE,
                cv_auc_mean DOUBLE,
                cv_auc_std DOUBLE,
                ks_value DOUBLE,
                psi_value DOUBLE,
                feature_count INT,
                feature_list TEXT,
                hyperparams TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
        """))

        # 评分卡明细表
        conn.execute(text("""
            CREATE TABLE IF NOT EXISTS scorecard_detail (
                id INT AUTO_INCREMENT PRIMARY KEY,
                run_id VARCHAR(50),
                feature VARCHAR(100),
                bin_label VARCHAR(200),
                woe DOUBLE,
                coefficient DOUBLE,
                points DOUBLE,
                sample_count INT,
                bad_rate DOUBLE,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
        """))

        # 客户评分结果表
        conn.execute(text("""
            CREATE TABLE IF NOT EXISTS customer_scores (
                id INT AUTO_INCREMENT PRIMARY KEY,
                customer_index INT,
                credit_score INT,
                risk_grade VARCHAR(50),
                decision VARCHAR(50),
                is_default INT,
                run_id VARCHAR(50),
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
        """))

        # 风险评估报告表
        conn.execute(text("""
            CREATE TABLE IF NOT EXISTS risk_reports (
                id INT AUTO_INCREMENT PRIMARY KEY,
                run_id VARCHAR(50),
                score INT,
                grade VARCHAR(50),
                decision VARCHAR(50),
                suggestion TEXT,
                max_amount DOUBLE,
                interest_adj DOUBLE,
                risk_factors TEXT,
                positive_factors TEXT,
                input_features TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
        """))

        conn.commit()

    return True


# ══════════════════════════════════════════════════════════════
#  数据读写操作
# ══════════════════════════════════════════════════════════════

def save_raw_data(df: pd.DataFrame):
    """保存原始数据到 MySQL"""
    engine = get_engine()
    with engine.connect() as conn:
        conn.execute(text("TRUNCATE TABLE raw_credit_data"))
        conn.commit()
    df.to_sql("raw_credit_data", engine, if_exists="append", index=False)
    return len(df)


def load_raw_data() -> pd.DataFrame:
    """从 MySQL 读取原始数据"""
    engine = get_engine()
    df = pd.read_sql("SELECT * FROM raw_credit_data", engine)
    if "id" in df.columns:
        df = df.drop(columns=["id"])
    if "created_at" in df.columns:
        df = df.drop(columns=["created_at"])
    return df


def save_processed_data(df: pd.DataFrame):
    """保存预处理后数据到 MySQL"""
    engine = get_engine()
    with engine.connect() as conn:
        conn.execute(text("TRUNCATE TABLE processed_credit_data"))
        conn.commit()
    cols = [c for c in df.columns if c in _get_processed_columns()]
    df[cols].to_sql("processed_credit_data", engine, if_exists="append", index=False)
    return len(df)


def load_processed_data() -> pd.DataFrame:
    """从 MySQL 读取预处理后数据"""
    engine = get_engine()
    df = pd.read_sql("SELECT * FROM processed_credit_data", engine)
    drop_cols = [c for c in ["id", "created_at"] if c in df.columns]
    df = df.drop(columns=drop_cols)
    return df


def _get_processed_columns():
    return [
        "age", "gender", "education", "marital_status", "dependents",
        "monthly_income", "loan_amount", "loan_term", "interest_rate",
        "debt_to_income", "total_assets", "credit_history_months",
        "num_credit_lines", "num_open_accounts", "num_past_due_30",
        "num_past_due_60", "num_past_due_90", "credit_utilization",
        "recent_inquiry_count_6m", "recent_loan_app_count_3m",
        "avg_monthly_transaction_count", "avg_monthly_transaction_amount",
        "max_single_transaction", "night_transaction_ratio",
        "weekend_transaction_ratio", "cash_advance_count_6m",
        "payment_amount_variance", "days_since_last_activity", "is_default",
    ]


def save_feature_iv(iv_df: pd.DataFrame, run_id: str):
    """保存特征IV值"""
    engine = get_engine()
    records = iv_df.copy()
    records["run_id"] = run_id
    records = records.rename(columns={"预测力": "predictive_power"})
    cols = ["feature", "iv", "predictive_power", "run_id"]
    records[cols].to_sql("feature_iv", engine, if_exists="append", index=False)


def save_training_log(run_id: str, train_result: dict, eval_result: dict,
                      feature_list: list, hyperparams: dict):
    """保存模型训练记录（同一 run_id 先删后插，避免重复）"""
    engine = get_engine()
    with engine.connect() as conn:
        conn.execute(text("DELETE FROM model_training_log WHERE run_id = :rid"), {"rid": run_id})
        conn.commit()
    record = {
        "run_id": run_id,
        "model_type": "LogisticRegression",
        "train_auc": train_result.get("train_auc"),
        "test_auc": train_result.get("test_auc"),
        "cv_auc_mean": train_result.get("cv_auc_mean"),
        "cv_auc_std": train_result.get("cv_auc_std"),
        "ks_value": eval_result.get("ks_test", {}).get("ks_max") if eval_result else None,
        "psi_value": eval_result.get("psi") if eval_result else None,
        "feature_count": len(feature_list),
        "feature_list": json.dumps(feature_list, ensure_ascii=False),
        "hyperparams": json.dumps(hyperparams, ensure_ascii=False),
    }
    pd.DataFrame([record]).to_sql("model_training_log", engine, if_exists="append", index=False)


def save_scorecard_detail(scorecard_df: pd.DataFrame, run_id: str):
    """保存评分卡明细（同一 run_id 先删后插）"""
    engine = get_engine()
    with engine.connect() as conn:
        conn.execute(text("DELETE FROM scorecard_detail WHERE run_id = :rid"), {"rid": run_id})
        conn.commit()
    records = scorecard_df.copy()
    records["run_id"] = run_id
    records = records.rename(columns={
        "bin": "bin_label", "count": "sample_count",
    })
    cols = ["run_id", "feature", "bin_label", "woe", "coefficient", "points", "sample_count", "bad_rate"]
    valid_cols = [c for c in cols if c in records.columns]
    records[valid_cols].to_sql("scorecard_detail", engine, if_exists="append", index=False)


def save_customer_scores(scores: np.ndarray, grades, decisions, y_true: np.ndarray, run_id: str):
    """保存客户评分结果（同一 run_id 先删后插）"""
    engine = get_engine()
    with engine.connect() as conn:
        conn.execute(text("DELETE FROM customer_scores WHERE run_id = :rid"), {"rid": run_id})
        conn.commit()
    records = pd.DataFrame({
        "customer_index": range(len(scores)),
        "credit_score": scores.astype(int),
        "risk_grade": grades.astype(str),
        "decision": decisions,
        "is_default": y_true.astype(int),
        "run_id": run_id,
    })
    records.to_sql("customer_scores", engine, if_exists="append", index=False)


def save_risk_report(report: dict, run_id: str):
    """保存风险评估报告"""
    engine = get_engine()
    record = {
        "run_id": run_id,
        "score": report["score"],
        "grade": report["grade"],
        "decision": report["decision"],
        "suggestion": report["suggestion"],
        "max_amount": report["max_amount"],
        "interest_adj": report["interest_adj"],
        "risk_factors": json.dumps(report["risk_factors"], ensure_ascii=False),
        "positive_factors": json.dumps(report["positive_factors"], ensure_ascii=False),
        "input_features": json.dumps(report.get("input_features", {}), ensure_ascii=False),
    }
    pd.DataFrame([record]).to_sql("risk_reports", engine, if_exists="append", index=False)


def load_training_logs() -> pd.DataFrame:
    """查询所有训练记录"""
    engine = get_engine()
    return pd.read_sql("SELECT * FROM model_training_log ORDER BY created_at DESC", engine)


def load_customer_scores(run_id: str = None) -> pd.DataFrame:
    """查询客户评分结果"""
    engine = get_engine()
    if run_id:
        return pd.read_sql(
            "SELECT * FROM customer_scores WHERE run_id = %s", engine, params=(run_id,)
        )
    return pd.read_sql(
        "SELECT * FROM customer_scores ORDER BY created_at DESC LIMIT 50000", engine
    )


def load_risk_reports(run_id: str = None) -> pd.DataFrame:
    """查询风险评估报告"""
    engine = get_engine()
    if run_id:
        return pd.read_sql(
            "SELECT * FROM risk_reports WHERE run_id = %s", engine, params=(run_id,)
        )
    return pd.read_sql(
        "SELECT * FROM risk_reports ORDER BY created_at DESC LIMIT 1000", engine
    )


def get_table_counts() -> dict:
    """获取各表数据量"""
    engine = get_engine()
    tables = [
        "raw_credit_data", "processed_credit_data", "feature_iv",
        "model_training_log", "scorecard_detail", "customer_scores", "risk_reports",
    ]
    counts = {}
    with engine.connect() as conn:
        for t in tables:
            try:
                result = conn.execute(text(f"SELECT COUNT(*) FROM `{t}`"))
                counts[t] = result.scalar()
            except Exception:
                counts[t] = 0
    return counts


def generate_run_id() -> str:
    """生成唯一运行ID"""
    return datetime.datetime.now().strftime("RUN_%Y%m%d_%H%M%S")
