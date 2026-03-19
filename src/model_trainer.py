"""
模型训练模块
功能：逻辑回归评分卡模型训练、交叉验证、超参调优
"""
import numpy as np
import pandas as pd
import joblib
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, classification_report

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"


def prepare_train_data(df: pd.DataFrame, feature_cols: list, target: str = "is_default",
                       test_size: float = 0.3, random_state: int = 42) -> dict:
    """准备训练/测试数据集"""
    X = df[feature_cols].copy()
    y = df[target].copy()

    # 处理无穷值
    X = X.replace([np.inf, -np.inf], np.nan)
    X = X.fillna(0)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = pd.DataFrame(scaler.fit_transform(X_train), columns=feature_cols, index=X_train.index)
    X_test_scaled = pd.DataFrame(scaler.transform(X_test), columns=feature_cols, index=X_test.index)

    return {
        "X_train": X_train,
        "X_test": X_test,
        "X_train_scaled": X_train_scaled,
        "X_test_scaled": X_test_scaled,
        "y_train": y_train,
        "y_test": y_test,
        "scaler": scaler,
        "feature_cols": feature_cols,
    }


def train_logistic_regression(data: dict, C: float = 1.0, penalty: str = "l2",
                               max_iter: int = 1000) -> dict:
    """训练逻辑回归模型"""
    model = LogisticRegression(
        C=C, penalty=penalty, solver="lbfgs",
        max_iter=max_iter, random_state=42, class_weight="balanced"
    )
    model.fit(data["X_train_scaled"], data["y_train"])

    # 训练集评估
    y_train_proba = model.predict_proba(data["X_train_scaled"])[:, 1]
    train_auc = roc_auc_score(data["y_train"], y_train_proba)

    # 测试集评估
    y_test_proba = model.predict_proba(data["X_test_scaled"])[:, 1]
    test_auc = roc_auc_score(data["y_test"], y_test_proba)

    # 交叉验证
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = cross_val_score(model, data["X_train_scaled"], data["y_train"],
                                 cv=cv, scoring="roc_auc")

    # 特征系数
    coef_df = pd.DataFrame({
        "feature": data["feature_cols"],
        "coefficient": model.coef_[0],
        "abs_coefficient": np.abs(model.coef_[0]),
    }).sort_values("abs_coefficient", ascending=False).reset_index(drop=True)

    return {
        "model": model,
        "train_auc": round(train_auc, 4),
        "test_auc": round(test_auc, 4),
        "cv_auc_mean": round(cv_scores.mean(), 4),
        "cv_auc_std": round(cv_scores.std(), 4),
        "cv_scores": cv_scores,
        "y_train_proba": y_train_proba,
        "y_test_proba": y_test_proba,
        "coef_df": coef_df,
        "classification_report": classification_report(
            data["y_test"], (y_test_proba >= 0.5).astype(int), output_dict=True
        ),
    }


def save_model(model, scaler, feature_cols: list, filename: str = "scorecard_model.pkl"):
    """保存模型、缩放器和特征列表"""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    filepath = MODELS_DIR / filename
    joblib.dump({
        "model": model,
        "scaler": scaler,
        "feature_cols": feature_cols,
    }, filepath)
    return str(filepath)


def load_model(filename: str = "scorecard_model.pkl"):
    """加载已保存的模型"""
    filepath = MODELS_DIR / filename
    if filepath.exists():
        return joblib.load(filepath)
    return None
