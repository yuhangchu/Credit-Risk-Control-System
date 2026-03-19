"""
Flask API 后端
提供数据处理、模型训练、评分卡生成等 RESTful 接口
"""
import sys
import json
import traceback
from pathlib import Path
from flask import Flask, jsonify, request, send_from_directory
from flask_cors import CORS
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.data_loader import generate_synthetic_data, save_data, FEATURE_META, FEATURE_GROUPS
from src.data_preprocessor import preprocess_pipeline, describe_missing, get_data_summary
from src.feature_engineer import (
    calculate_all_iv, select_features_by_iv, create_derived_features,
    woe_encode, calculate_woe_iv,
)
from src.model_trainer import prepare_train_data, train_logistic_regression, save_model
from src.model_evaluator import evaluate_model_full, compute_score_distribution
from src.scorecard import (
    build_scorecard, calculate_scores, assign_risk_grade,
    RISK_GRADE_COLORS, RISK_GRADE_DECISIONS,
)
from src.risk_advisor import generate_risk_report, batch_risk_assessment, compute_portfolio_stats
from src.db import (
    init_database, save_raw_data, save_processed_data,
    save_feature_iv, save_training_log, save_scorecard_detail,
    save_customer_scores, save_risk_report, get_table_counts, generate_run_id,
)

app = Flask(__name__, static_folder="static", static_url_path="")
CORS(app)

# ── 全局状态 ──
STATE = {
    "run_id": None,
    "raw_df": None,
    "processed_df": None,
    "featured_df": None,
    "iv_df": None,
    "selected_features": None,
    "woe_mappings": None,
    "train_data": None,
    "train_result": None,
    "eval_result": None,
    "scorecard_info": None,
    "scores": None,
}

import pickle as _pkl
_STATE_FILE = ROOT / ".state_cache.pkl"


def _save_state():
    """将内存状态持久化到磁盘，防止服务重启丢失"""
    try:
        _STATE_FILE.parent.mkdir(exist_ok=True)
        with open(_STATE_FILE, 'wb') as f:
            _pkl.dump(STATE, f, protocol=_pkl.HIGHEST_PROTOCOL)
    except Exception:
        pass


def _load_state_if_needed():
    """从磁盘恢复状态（仅恢复当前为 None 的字段）"""
    if not _STATE_FILE.exists():
        return
    try:
        with open(_STATE_FILE, 'rb') as f:
            saved = _pkl.load(f)
        for k in STATE:
            if STATE[k] is None and saved.get(k) is not None:
                STATE[k] = saved[k]
    except Exception:
        pass


def _ensure(*keys):
    """确保所需 STATE 字段可用，必要时从磁盘加载"""
    if any(STATE.get(k) is None for k in keys):
        _load_state_if_needed()
    return all(STATE.get(k) is not None for k in keys)


from flask import Response


def _sanitize(obj):
    """递归清洗数据，将 NaN/Inf 转为 None，numpy 类型转为 Python 原生类型"""
    if isinstance(obj, dict):
        return {k: _sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize(v) for v in obj]
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        v = float(obj)
        if np.isnan(v) or np.isinf(v):
            return None
        return v
    if isinstance(obj, float):
        if np.isnan(obj) or np.isinf(obj):
            return None
        return obj
    if isinstance(obj, np.ndarray):
        return _sanitize(obj.tolist())
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, pd.Categorical):
        return _sanitize(obj.tolist())
    if isinstance(obj, (pd.Timestamp,)):
        return str(obj)
    return obj


def ok(data=None, msg="success"):
    body = json.dumps({"code": 0, "msg": msg, "data": _sanitize(data)}, ensure_ascii=False)
    return Response(body, content_type="application/json; charset=utf-8")


def err(msg, code=1):
    body = json.dumps({"code": code, "msg": msg, "data": None}, ensure_ascii=False)
    return Response(body, content_type="application/json; charset=utf-8")


# ── 静态页面 ──
@app.route("/")
def index():
    return send_from_directory("static", "index.html")


# ══════════════════════════════════════════
#  1. 数据加载
# ══════════════════════════════════════════
@app.route("/api/data/generate", methods=["POST"])
def api_generate_data():
    try:
        n = request.json.get("n_samples", 10000)
        df = generate_synthetic_data(n_samples=int(n))
        save_data(df)
        save_raw_data(df)
        STATE["raw_df"] = df
        STATE["run_id"] = generate_run_id()
        _save_state()
        summary = get_data_summary(df)
        missing = describe_missing(df)
        missing_info = missing.reset_index().rename(columns={"index": "feature"}).to_dict("records") if len(missing) > 0 else []
        return ok({
            "summary": summary,
            "missing": missing_info,
            "preview": df.head(50).to_dict("records"),
            "describe": df.describe().round(2).T.reset_index().rename(columns={"index": "feature"}).to_dict("records"),
            "columns": list(df.columns),
            "default_dist": {"normal": int((df["is_default"] == 0).sum()), "default": int(df["is_default"].sum())},
            "feature_groups": FEATURE_GROUPS,
            "n_samples": len(df),
        })
    except Exception as e:
        traceback.print_exc()
        return err(str(e))


@app.route("/api/data/distribution", methods=["POST"])
def api_distribution():
    try:
        group = request.json.get("group", "人口统计")
        if not _ensure("raw_df"):
            return err("请先加载数据")
        df = STATE["raw_df"]
        features = FEATURE_GROUPS.get(group, [])
        charts = []
        for feat in features:
            meta = FEATURE_META.get(feat, {})
            normal = df[df["is_default"] == 0][feat].dropna().tolist()
            default = df[df["is_default"] == 1][feat].dropna().tolist()
            charts.append({"feature": feat, "cn": meta.get("cn", feat), "normal": normal, "default": default})
        return ok(charts)
    except Exception as e:
        traceback.print_exc()
        return err("加载分布数据失败，请先生成数据")


# ══════════════════════════════════════════
#  2. 数据预处理
# ══════════════════════════════════════════
@app.route("/api/preprocess", methods=["POST"])
def api_preprocess():
    try:
        if not _ensure("raw_df"):
            return err("请先加载数据")
        strategy = request.json.get("missing_strategy", "median")
        outlier = request.json.get("outlier_method", "clip")
        df = STATE["raw_df"]
        before_missing = int(df.isnull().sum().sum())
        processed = preprocess_pipeline(df, strategy, outlier)
        after_missing = int(processed.isnull().sum().sum())
        save_processed_data(processed)
        STATE["processed_df"] = processed
        _save_state()
        return ok({
            "before_missing": before_missing,
            "after_missing": after_missing,
            "fixed": before_missing - after_missing,
            "summary": get_data_summary(processed),
        })
    except Exception as e:
        traceback.print_exc()
        return err("预处理失败，请检查输入参数")


# ══════════════════════════════════════════
#  3. 特征工程
# ══════════════════════════════════════════
@app.route("/api/feature/derive", methods=["POST"])
def api_derive_features():
    try:
        if not _ensure("processed_df"):
            return err("请先完成数据预处理")
        df = create_derived_features(STATE["processed_df"])
        STATE["featured_df"] = df
        _save_state()
        orig_cols = set(STATE["processed_df"].columns)
        new_feats = [c for c in df.columns if c not in orig_cols and c != "is_default"]
        desc = df[new_feats].describe().round(4).T.reset_index().rename(columns={"index": "feature"}).to_dict("records")
        return ok({"new_features": new_feats, "describe": desc})
    except Exception as e:
        traceback.print_exc()
        return err("衍生特征构造失败，请检查输入参数")


@app.route("/api/feature/iv", methods=["POST"])
def api_compute_iv():
    try:
        min_iv = request.json.get("min_iv", 0.02)
        _ensure("featured_df", "processed_df")
        df = STATE["featured_df"]
        if df is None:
            if STATE["processed_df"] is None:
                return err("请先完成数据预处理")
            df = create_derived_features(STATE["processed_df"])
            STATE["featured_df"] = df
        feature_cols = [c for c in df.columns if c != "is_default"]
        iv_df = calculate_all_iv(df, feature_cols, n_bins=5)
        selected = select_features_by_iv(iv_df, min_iv=min_iv)
        save_feature_iv(iv_df, STATE["run_id"])
        STATE["iv_df"] = iv_df
        STATE["selected_features"] = selected
        _save_state()
        return ok({
            "iv_table": iv_df.to_dict("records"),
            "selected_features": selected,
            "selected_count": len(selected),
        })
    except Exception as e:
        traceback.print_exc()
        return err("IV值计算失败，请检查输入参数")


@app.route("/api/feature/woe", methods=["POST"])
def api_woe_encode():
    try:
        if not _ensure("selected_features", "featured_df"):
            return err("请先完成IV计算")
        df_encoded, woe_maps = woe_encode(STATE["featured_df"], STATE["selected_features"], n_bins=5)
        STATE["featured_df"] = df_encoded
        STATE["woe_mappings"] = woe_maps
        _save_state()
        woe_details = {}
        for feat, info in woe_maps.items():
            detail = info["detail"]
            detail["bin"] = detail["bin"].astype(str)
            woe_details[feat] = detail.to_dict("records")
        return ok({"features": list(woe_maps.keys()), "woe_details": woe_details})
    except Exception as e:
        traceback.print_exc()
        return err("WOE编码失败，请检查输入参数")


# ══════════════════════════════════════════
#  4. 模型训练
# ══════════════════════════════════════════
@app.route("/api/model/train", methods=["POST"])
def api_train_model():
    try:
        if not _ensure("woe_mappings", "featured_df", "selected_features"):
            return err("请先完成WOE编码")
        test_size = request.json.get("test_size", 0.3)
        C_param = request.json.get("C", 1.0)
        penalty = request.json.get("penalty", "l2")

        df = STATE["featured_df"]
        woe_cols = [f + "_woe" for f in STATE["selected_features"] if f + "_woe" in df.columns]
        if not woe_cols:
            woe_cols = STATE["selected_features"]

        train_data = prepare_train_data(df, woe_cols, test_size=test_size)
        train_result = train_logistic_regression(train_data, C=C_param, penalty=penalty)
        save_model(train_result["model"], train_data["scaler"], train_data["feature_cols"])

        STATE["train_data"] = train_data
        STATE["train_result"] = train_result
        _save_state()

        coef = train_result["coef_df"].to_dict("records")
        cr = train_result["classification_report"]

        return ok({
            "train_auc": train_result["train_auc"],
            "test_auc": train_result["test_auc"],
            "cv_auc_mean": train_result["cv_auc_mean"],
            "cv_auc_std": train_result["cv_auc_std"],
            "overfit": round(train_result["train_auc"] - train_result["test_auc"], 4),
            "coefficients": coef,
            "classification_report": cr,
        })
    except Exception as e:
        traceback.print_exc()
        return err("模型训练失败，请检查输入参数")


# ══════════════════════════════════════════
#  5. 模型评估
# ══════════════════════════════════════════
@app.route("/api/model/evaluate", methods=["POST"])
def api_evaluate_model():
    try:
        if not _ensure("train_result", "train_data"):
            return err("请先训练模型")
        tr = STATE["train_result"]
        td = STATE["train_data"]

        eval_result = evaluate_model_full(
            td["y_train"].values, tr["y_train_proba"],
            td["y_test"].values, tr["y_test_proba"],
        )
        STATE["eval_result"] = eval_result
        _save_state()

        ks = eval_result["ks_test"]
        lift = eval_result["lift_test"]

        return ok({
            "train_auc": float(eval_result["train_auc"]),
            "test_auc": float(eval_result["test_auc"]),
            "roc": {
                "train_fpr": eval_result["roc_train"]["fpr"].tolist(),
                "train_tpr": eval_result["roc_train"]["tpr"].tolist(),
                "test_fpr": eval_result["roc_test"]["fpr"].tolist(),
                "test_tpr": eval_result["roc_test"]["tpr"].tolist(),
            },
            "ks": {
                "ks_max": float(ks["ks_max"]),
                "ks_threshold": float(ks["ks_threshold"]),
                "tpr": ks["tpr"].tolist(),
                "fpr": ks["fpr"].tolist(),
                "ks_values": ks["ks_values"].tolist(),
            },
            "lift": lift[["decile", "total", "bad", "bad_rate", "lift", "cumulative_lift"]].round(4).to_dict("records"),
            "psi": float(eval_result["psi"]),
            "proba_train": tr["y_train_proba"].tolist(),
            "proba_test": tr["y_test_proba"].tolist(),
        })
    except Exception as e:
        traceback.print_exc()
        return err("模型评估失败，请检查输入参数")


# ══════════════════════════════════════════
#  6. 评分卡
# ══════════════════════════════════════════
@app.route("/api/scorecard/generate", methods=["POST"])
def api_generate_scorecard():
    try:
        if not _ensure("train_result", "train_data", "woe_mappings", "featured_df"):
            return err("请先训练模型")
        tr = STATE["train_result"]
        td = STATE["train_data"]

        base_score = request.json.get("base_score", 600)
        pdo = request.json.get("pdo", 50)
        base_odds = request.json.get("base_odds", 20.0)

        sc_info = build_scorecard(tr["model"], td["scaler"], td["feature_cols"], STATE["woe_mappings"],
                                   base_score=base_score, pdo=pdo, base_odds=base_odds)

        df_full = STATE["featured_df"]
        X_all = df_full[td["feature_cols"]].replace([np.inf, -np.inf], np.nan).fillna(0)
        scores = calculate_scores(tr["model"], td["scaler"], X_all, base_score=base_score, pdo=pdo, base_odds=base_odds)

        # Save to MySQL
        save_scorecard_detail(sc_info["scorecard_df"], STATE["run_id"])
        grades = assign_risk_grade(scores)
        decisions = [RISK_GRADE_DECISIONS.get(str(g), {}).get("decision", "未知") for g in grades]
        save_customer_scores(scores, grades, decisions, df_full["is_default"].values, STATE["run_id"])

        eval_r = STATE.get("eval_result")
        save_training_log(STATE["run_id"], tr, eval_r, td["feature_cols"],
                          {"base_score": base_score, "pdo": pdo, "base_odds": base_odds})

        STATE["scorecard_info"] = sc_info
        STATE["scores"] = scores
        _save_state()

        # Stats
        stats = compute_portfolio_stats(scores, df_full["is_default"].values)
        score_dist = compute_score_distribution(scores, df_full["is_default"].values, n_bins=20)
        score_dist["score_bin"] = score_dist["score_bin"].astype(str)

        grade_counts = pd.Series(grades).value_counts().sort_index()
        grade_dist = {str(k): int(v) for k, v in grade_counts.items()}

        sc_df = sc_info["scorecard_df"].copy()
        sc_df["bin"] = sc_df["bin"].astype(str)

        gdr = stats.get("grade_default_rates")
        gdr_list = []
        if gdr is not None:
            gdr["grade"] = gdr["grade"].astype(str)
            gdr_list = gdr.to_dict("records")

        return ok({
            "base_score": float(sc_info["base_score"]),
            "scorecard_table": sc_df.to_dict("records"),
            "score_distribution": score_dist.to_dict("records"),
            "grade_distribution": grade_dist,
            "grade_default_rates": gdr_list,
            "stats": {k: v for k, v in stats.items() if k != "grade_default_rates"},
        })
    except Exception as e:
        traceback.print_exc()
        return err("评分卡生成失败，请检查输入参数")


# ══════════════════════════════════════════
#  7. 风险决策
# ══════════════════════════════════════════
@app.route("/api/risk/assess", methods=["POST"])
def api_risk_assess():
    try:
        data = request.json
        age = data.get("age", 35)
        income = data.get("monthly_income", 12000)
        loan = data.get("loan_amount", 100000)
        dti = data.get("debt_to_income", 0.35)
        cu = data.get("credit_utilization", 0.3)
        pd30 = data.get("num_past_due_30", 0)
        pd60 = data.get("num_past_due_60", 0)
        pd90 = data.get("num_past_due_90", 0)
        inq = data.get("recent_inquiry_count_6m", 2)
        edu = data.get("education", 3)
        gender = data.get("gender", 1)

        adj = 0
        adj -= pd90 * 40
        adj -= pd60 * 25
        adj -= pd30 * 15
        adj -= max(0, (dti - 0.4)) * 100
        adj -= max(0, (cu - 0.5)) * 80
        adj -= max(0, (inq - 3)) * 10
        adj += min(30, (age - 25)) * 1.5
        adj += min(50, np.log(income / 5000 + 1) * 20)
        adj += edu * 5
        score = int(np.clip(600 + adj, 300, 900))

        features_dict = {
            "age": age, "gender": gender, "education": edu,
            "monthly_income": income, "loan_amount": loan,
            "debt_to_income": dti, "credit_utilization": cu,
            "num_past_due_30": pd30, "num_past_due_60": pd60,
            "num_past_due_90": pd90, "recent_inquiry_count_6m": inq,
            "credit_history_months": data.get("credit_history_months", 60),
            "recent_loan_app_count_3m": data.get("recent_loan_app_count_3m", 1),
            "cash_advance_count_6m": data.get("cash_advance_count_6m", 0),
            "night_transaction_ratio": data.get("night_transaction_ratio", 0.1),
            "total_assets": income * 20,
        }
        report = generate_risk_report(score, features_dict)
        report["input_features"] = features_dict
        save_risk_report(report, STATE["run_id"])

        return ok(report)
    except Exception as e:
        traceback.print_exc()
        return err("风险评估失败，请检查输入参数")


@app.route("/api/risk/batch", methods=["POST"])
def api_risk_batch():
    try:
        if not _ensure("scores", "featured_df"):
            return err("请先生成评分卡")
        scores = STATE["scores"]
        df = STATE["featured_df"]
        result = batch_risk_assessment(scores, df)
        stats = compute_portfolio_stats(scores, df["is_default"].values)

        decision_dist = result["decision"].value_counts().to_dict()
        reject_rate = round((result["decision"] == "拒绝").mean() * 100, 1)

        gdr = stats.get("grade_default_rates")
        gdr_list = []
        if gdr is not None:
            gdr["grade"] = gdr["grade"].astype(str)
            gdr_list = gdr.to_dict("records")

        return ok({
            "total": int(stats["total_count"]),
            "avg_score": float(stats["avg_score"]),
            "std_score": float(stats["std_score"]),
            "reject_rate": reject_rate,
            "decision_distribution": {str(k): int(v) for k, v in decision_dist.items()},
            "grade_default_rates": gdr_list,
        })
    except Exception as e:
        traceback.print_exc()
        return err("批量评估失败，请检查输入参数")


# ══════════════════════════════════════════
#  一键全流程
# ══════════════════════════════════════════
@app.route("/api/pipeline/auto", methods=["POST"])
def api_auto_pipeline():
    try:
        STATE["run_id"] = generate_run_id()
        # 1
        df = generate_synthetic_data(n_samples=10000)
        save_data(df)
        save_raw_data(df)
        STATE["raw_df"] = df
        # 2
        processed = preprocess_pipeline(df)
        save_processed_data(processed)
        STATE["processed_df"] = processed
        # 3
        featured = create_derived_features(processed)
        feature_cols = [c for c in featured.columns if c != "is_default"]
        iv_df = calculate_all_iv(featured, feature_cols, n_bins=5)
        selected = select_features_by_iv(iv_df, min_iv=0.02)
        df_encoded, woe_maps = woe_encode(featured, selected, n_bins=5)
        save_feature_iv(iv_df, STATE["run_id"])
        STATE["featured_df"] = df_encoded
        STATE["iv_df"] = iv_df
        STATE["selected_features"] = selected
        STATE["woe_mappings"] = woe_maps
        # 4
        woe_cols = [f + "_woe" for f in selected if f + "_woe" in df_encoded.columns]
        if not woe_cols:
            woe_cols = selected
        td = prepare_train_data(df_encoded, woe_cols)
        tr = train_logistic_regression(td)
        save_model(tr["model"], td["scaler"], td["feature_cols"])
        STATE["train_data"] = td
        STATE["train_result"] = tr
        # 5
        ev = evaluate_model_full(td["y_train"].values, tr["y_train_proba"], td["y_test"].values, tr["y_test_proba"])
        STATE["eval_result"] = ev
        # 6
        sc = build_scorecard(tr["model"], td["scaler"], td["feature_cols"], woe_maps)
        X_all = df_encoded[td["feature_cols"]].replace([np.inf, -np.inf], np.nan).fillna(0)
        scores = calculate_scores(tr["model"], td["scaler"], X_all)
        STATE["scorecard_info"] = sc
        STATE["scores"] = scores

        save_scorecard_detail(sc["scorecard_df"], STATE["run_id"])
        grades = assign_risk_grade(scores)
        decisions = [RISK_GRADE_DECISIONS.get(str(g), {}).get("decision", "未知") for g in grades]
        save_customer_scores(scores, grades, decisions, df_encoded["is_default"].values, STATE["run_id"])
        save_training_log(STATE["run_id"], tr, ev, td["feature_cols"], {"auto": True})
        _save_state()

        return ok({"msg": "全流程执行完成", "run_id": STATE["run_id"],
                    "train_auc": tr["train_auc"], "test_auc": tr["test_auc"],
                    "ks": float(ev["ks_test"]["ks_max"]), "psi": float(ev["psi"])})
    except Exception as e:
        traceback.print_exc()
        return err("全流程执行失败，请检查数据库连接")


@app.route("/api/db/status", methods=["GET"])
def api_db_status():
    try:
        counts = get_table_counts()
        return ok(counts)
    except Exception as e:
        return err(str(e))


if __name__ == "__main__":
    init_database()
    _load_state_if_needed()
    print("MySQL 数据库初始化完成，服务启动中...")
    app.run(host="0.0.0.0", port=5000, debug=True)
