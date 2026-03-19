"""
基于行为序列与多维特征工程的个人信贷风控评分卡系统
主应用入口 (Streamlit Dashboard)
"""
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import sys
from pathlib import Path

# 将项目根目录加入 sys.path
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.data_loader import load_data, save_data, FEATURE_META, FEATURE_GROUPS, generate_synthetic_data
from src.data_preprocessor import preprocess_pipeline, describe_missing, get_data_summary
from src.feature_engineer import (
    calculate_all_iv, select_features_by_iv, create_derived_features,
    woe_encode, calculate_woe_iv, DERIVED_FEATURE_META,
)
from src.model_trainer import prepare_train_data, train_logistic_regression, save_model
from src.model_evaluator import evaluate_model_full, compute_score_distribution
from src.scorecard import build_scorecard, calculate_scores, assign_risk_grade, RISK_GRADE_COLORS
from src.risk_advisor import generate_risk_report, batch_risk_assessment, compute_portfolio_stats
from src.db import (
    init_database, save_raw_data, load_raw_data, save_processed_data,
    save_feature_iv, save_training_log, save_scorecard_detail,
    save_customer_scores, save_risk_report, load_training_logs,
    get_table_counts, generate_run_id,
)

# ══════════════════════════════════════════════════════════════
#  页面配置
# ══════════════════════════════════════════════════════════════
st.set_page_config(
    page_title="个人信贷风控评分卡系统",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded",
)

# 自定义样式
st.markdown("""
<style>
    .main-header {
        font-size: 2rem;
        font-weight: bold;
        color: #1a237e;
        text-align: center;
        padding: 1rem 0;
        border-bottom: 3px solid #1a237e;
        margin-bottom: 1.5rem;
    }
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        border-radius: 12px;
        padding: 1.2rem;
        color: white;
        text-align: center;
    }
    .metric-value {
        font-size: 2rem;
        font-weight: bold;
    }
    .metric-label {
        font-size: 0.9rem;
        opacity: 0.9;
    }
    .risk-high { color: #d32f2f; font-weight: bold; }
    .risk-medium { color: #f57c00; font-weight: bold; }
    .risk-low { color: #388e3c; font-weight: bold; }
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }
    .stTabs [data-baseweb="tab"] {
        padding: 10px 20px;
        border-radius: 8px 8px 0 0;
    }
</style>
""", unsafe_allow_html=True)


def init_session_state():
    """初始化 session state"""
    defaults = {
        "data_loaded": False,
        "data_preprocessed": False,
        "features_engineered": False,
        "model_trained": False,
        "scores_calculated": False,
        "db_initialized": False,
        "run_id": None,
        "raw_df": None,
        "processed_df": None,
        "featured_df": None,
        "iv_df": None,
        "selected_features": None,
        "train_data": None,
        "train_result": None,
        "eval_result": None,
        "scorecard_info": None,
        "woe_mappings": None,
        "scores": None,
        "pipeline_step": 0,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


init_session_state()

# ── 初始化 MySQL 数据库 ──
if not st.session_state.db_initialized:
    try:
        init_database()
        st.session_state.db_initialized = True
    except Exception as e:
        st.error(f"❌ MySQL 数据库连接失败: {e}")
        st.info("请确保 MySQL 服务已启动，且账号 root / 123456 可用")
        st.stop()

if not st.session_state.run_id:
    st.session_state.run_id = generate_run_id()

# ══════════════════════════════════════════════════════════════
#  侧边栏 - 流程导航
# ══════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("## 🏦 风控评分卡系统")
    st.markdown("---")

    steps = [
        "📊 数据加载与探索",
        "🔧 数据预处理",
        "⚙️ 特征工程",
        "🤖 模型训练",
        "📈 模型评估",
        "💯 评分卡生成",
        "🎯 风险决策",
    ]

    # 状态指示器
    status_icons = {
        0: "✅" if st.session_state.data_loaded else "⏳",
        1: "✅" if st.session_state.data_preprocessed else "⏳",
        2: "✅" if st.session_state.features_engineered else "⏳",
        3: "✅" if st.session_state.model_trained else "⏳",
        4: "✅" if st.session_state.get("eval_result") else "⏳",
        5: "✅" if st.session_state.scores_calculated else "⏳",
        6: "✅" if st.session_state.scores_calculated else "⏳",
    }

    page = st.radio(
        "流程步骤",
        range(len(steps)),
        format_func=lambda i: f"{status_icons[i]} {steps[i]}",
    )

    st.markdown("---")
    st.markdown("### 一键运行全流程")
    if st.button("🚀 自动执行全部步骤", use_container_width=True, type="primary"):
        st.session_state["auto_run"] = True
        st.rerun()

    st.markdown("---")
    # 数据库状态
    st.markdown("### 💾 数据库状态")
    try:
        counts = get_table_counts()
        st.caption(f"原始数据: {counts.get('raw_credit_data', 0)} 条")
        st.caption(f"训练记录: {counts.get('model_training_log', 0)} 条")
        st.caption(f"评分结果: {counts.get('customer_scores', 0)} 条")
    except Exception:
        st.caption("数据库查询中...")

    st.markdown("---")
    st.caption("基于行为序列与多维特征工程")
    st.caption("个人信贷风控评分卡系统 v1.0")
    st.caption(f"运行ID: {st.session_state.run_id}")


# ══════════════════════════════════════════════════════════════
#  自动运行全流程
# ══════════════════════════════════════════════════════════════
def auto_run_pipeline():
    """自动执行全部流程步骤"""
    with st.spinner("正在执行全流程..."):
        run_id = st.session_state.run_id
        # Step 1: 加载数据
        if not st.session_state.data_loaded:
            df = generate_synthetic_data(n_samples=10000)
            save_data(df)
            save_raw_data(df)
            st.session_state.raw_df = df
            st.session_state.data_loaded = True

        # Step 2: 预处理
        if not st.session_state.data_preprocessed:
            df = preprocess_pipeline(st.session_state.raw_df)
            save_processed_data(df)
            st.session_state.processed_df = df
            st.session_state.data_preprocessed = True

        # Step 3: 特征工程
        if not st.session_state.features_engineered:
            df = create_derived_features(st.session_state.processed_df)
            feature_cols = [c for c in df.columns if c != "is_default"]
            iv_df = calculate_all_iv(df, feature_cols, n_bins=5)
            selected = select_features_by_iv(iv_df, min_iv=0.02)
            df_encoded, woe_maps = woe_encode(df, selected, n_bins=5)
            st.session_state.featured_df = df_encoded
            save_feature_iv(iv_df, run_id)
            st.session_state.iv_df = iv_df
            st.session_state.selected_features = selected
            st.session_state.woe_mappings = woe_maps
            st.session_state.features_engineered = True

        # Step 4: 模型训练
        if not st.session_state.model_trained:
            woe_cols = [f + "_woe" for f in st.session_state.selected_features
                        if f + "_woe" in st.session_state.featured_df.columns]
            if not woe_cols:
                woe_cols = st.session_state.selected_features
            train_data = prepare_train_data(st.session_state.featured_df, woe_cols)
            train_result = train_logistic_regression(train_data)
            st.session_state.train_data = train_data
            st.session_state.train_result = train_result
            st.session_state.model_trained = True

        # Step 5: 模型评估 (先计算再保存训练日志)
        if not st.session_state.get("eval_result"):
            tr = st.session_state.train_result
            td = st.session_state.train_data
            eval_result = evaluate_model_full(
                td["y_train"].values, tr["y_train_proba"],
                td["y_test"].values, tr["y_test_proba"]
            )
            st.session_state.eval_result = eval_result

        # Step 6: 评分卡
        if not st.session_state.scores_calculated:
            tr = st.session_state.train_result
            td = st.session_state.train_data
            eval_r = st.session_state.eval_result
            # 保存训练日志到 MySQL
            save_training_log(
                run_id, tr, eval_r,
                td["feature_cols"],
                {"C": 1.0, "penalty": "l2"},
            )
            scorecard_info = build_scorecard(
                tr["model"], td["scaler"], td["feature_cols"],
                st.session_state.woe_mappings
            )
            all_woe_cols = td["feature_cols"]
            df_full = st.session_state.featured_df
            X_all = df_full[all_woe_cols].replace([np.inf, -np.inf], np.nan).fillna(0)
            scores = calculate_scores(tr["model"], td["scaler"], X_all)
            # 保存评分卡明细和客户评分到 MySQL
            save_scorecard_detail(scorecard_info["scorecard_df"], run_id)
            grades = assign_risk_grade(scores)
            from src.scorecard import RISK_GRADE_DECISIONS
            decisions = [RISK_GRADE_DECISIONS.get(str(g), {}).get("decision", "未知") for g in grades]
            save_customer_scores(scores, grades, decisions, df_full["is_default"].values, run_id)
            st.session_state.scorecard_info = scorecard_info
            st.session_state.scores = scores
            st.session_state.scores_calculated = True

    st.session_state["auto_run"] = False


if st.session_state.get("auto_run"):
    auto_run_pipeline()
    st.success("✅ 全流程执行完成！请通过左侧导航查看各步骤结果。")


# ══════════════════════════════════════════════════════════════
#  Page 0: 数据加载与探索
# ══════════════════════════════════════════════════════════════
if page == 0:
    st.markdown('<div class="main-header">📊 数据加载与探索分析</div>', unsafe_allow_html=True)

    col1, col2 = st.columns([1, 2])
    with col1:
        st.markdown("### 数据来源")
        data_source = st.radio(
            "选择数据来源",
            ["生成仿真数据", "上传CSV文件"],
            help="仿真数据模拟真实信贷行为数据，包含人口统计、财务、信用历史和行为序列特征"
        )
        if data_source == "生成仿真数据":
            n_samples = st.slider("样本数量", 1000, 50000, 10000, 1000)
            if st.button("🔄 生成数据", type="primary", use_container_width=True):
                with st.spinner("正在生成仿真数据..."):
                    df = generate_synthetic_data(n_samples=n_samples)
                    save_data(df)
                    save_raw_data(df)
                    st.session_state.raw_df = df
                    st.session_state.data_loaded = True
                st.success(f"✅ 已生成 {n_samples} 条仿真信贷数据，已存入 MySQL")
                st.rerun()
        else:
            uploaded = st.file_uploader("上传CSV文件", type=["csv"])
            if uploaded:
                df = pd.read_csv(uploaded)
                save_raw_data(df)
                st.session_state.raw_df = df
                st.session_state.data_loaded = True
                st.success(f"✅ 已加载 {len(df)} 条数据，已存入 MySQL")
                st.rerun()

    with col2:
        if st.session_state.data_loaded:
            df = st.session_state.raw_df
            summary = get_data_summary(df)

            st.markdown("### 数据概览")
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("样本总数", f"{summary['样本总数']:,}")
            m2.metric("特征数量", summary["特征数量"])
            m3.metric("违约率", f"{summary['违约率(%)']}%")
            m4.metric("缺失值", summary["缺失值总数"])

    if st.session_state.data_loaded:
        df = st.session_state.raw_df

        tab1, tab2, tab3, tab4 = st.tabs(["数据预览", "统计描述", "分布分析", "缺失值分析"])

        with tab1:
            st.dataframe(df.head(100), use_container_width=True, height=400)

        with tab2:
            st.dataframe(df.describe().round(2).T, use_container_width=True)

        with tab3:
            st.markdown("#### 特征分布")
            group_choice = st.selectbox("选择特征组", list(FEATURE_GROUPS.keys()))
            features = FEATURE_GROUPS[group_choice]
            cols_per_row = 3
            for i in range(0, len(features), cols_per_row):
                cols = st.columns(cols_per_row)
                for j, feat in enumerate(features[i:i+cols_per_row]):
                    with cols[j]:
                        meta = FEATURE_META.get(feat, {})
                        fig = px.histogram(
                            df, x=feat, color="is_default",
                            title=meta.get("cn", feat),
                            barmode="overlay", opacity=0.7,
                            color_discrete_map={0: "#4caf50", 1: "#f44336"},
                            labels={"is_default": "违约标签"},
                            height=300,
                        )
                        fig.update_layout(margin=dict(l=20, r=20, t=40, b=20), font_size=11)
                        st.plotly_chart(fig, use_container_width=True)

            # 目标变量分布
            st.markdown("#### 目标变量分布")
            default_counts = df["is_default"].value_counts()
            fig = px.pie(
                values=default_counts.values,
                names=["正常 (0)", "违约 (1)"],
                title="违约/正常样本分布",
                color_discrete_sequence=["#4caf50", "#f44336"],
                hole=0.4,
            )
            fig.update_layout(height=350)
            st.plotly_chart(fig, use_container_width=True)

        with tab4:
            missing = describe_missing(df)
            if len(missing) > 0:
                fig = px.bar(
                    missing.reset_index(),
                    x="index", y="缺失比例(%)",
                    title="各特征缺失比例",
                    color="缺失比例(%)",
                    color_continuous_scale="Reds",
                )
                fig.update_layout(xaxis_title="特征", height=400)
                st.plotly_chart(fig, use_container_width=True)
                st.dataframe(missing, use_container_width=True)
            else:
                st.info("数据无缺失值")


# ══════════════════════════════════════════════════════════════
#  Page 1: 数据预处理
# ══════════════════════════════════════════════════════════════
elif page == 1:
    st.markdown('<div class="main-header">🔧 数据预处理</div>', unsafe_allow_html=True)

    if not st.session_state.data_loaded:
        st.warning("⚠️ 请先在第一步加载数据")
    else:
        df = st.session_state.raw_df
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("### 缺失值处理策略")
            missing_strategy = st.selectbox(
                "选择策略", ["median", "mean", "mode"],
                format_func=lambda x: {"median": "中位数填充", "mean": "均值填充", "mode": "众数填充"}[x]
            )
        with col2:
            st.markdown("### 异常值处理方法")
            outlier_method = st.selectbox(
                "选择方法", ["clip", "zscore"],
                format_func=lambda x: {"clip": "IQR截断法", "zscore": "Z-Score截断法"}[x]
            )

        if st.button("▶️ 执行预处理", type="primary", use_container_width=True):
            with st.spinner("正在预处理数据..."):
                before_missing = df.isnull().sum().sum()
                processed = preprocess_pipeline(df, missing_strategy, outlier_method)
                after_missing = processed.isnull().sum().sum()
                save_processed_data(processed)
                st.session_state.processed_df = processed
                st.session_state.data_preprocessed = True

            col1, col2, col3 = st.columns(3)
            col1.metric("处理前缺失值", before_missing)
            col2.metric("处理后缺失值", after_missing)
            col3.metric("已处理", f"{before_missing - after_missing} 个")
            st.success("✅ 数据预处理完成，已存入 MySQL")
            st.rerun()

        if st.session_state.data_preprocessed:
            st.markdown("### 预处理结果对比")
            compare_feat = st.selectbox("选择特征对比", [c for c in df.columns if c != "is_default"])

            fig = make_subplots(rows=1, cols=2, subplot_titles=["预处理前", "预处理后"])
            fig.add_trace(
                go.Histogram(x=df[compare_feat], name="处理前", marker_color="#ef5350", opacity=0.7),
                row=1, col=1
            )
            fig.add_trace(
                go.Histogram(x=st.session_state.processed_df[compare_feat], name="处理后",
                            marker_color="#42a5f5", opacity=0.7),
                row=1, col=2
            )
            fig.update_layout(height=400, showlegend=True)
            st.plotly_chart(fig, use_container_width=True)


# ══════════════════════════════════════════════════════════════
#  Page 2: 特征工程
# ══════════════════════════════════════════════════════════════
elif page == 2:
    st.markdown('<div class="main-header">⚙️ 特征工程</div>', unsafe_allow_html=True)

    if not st.session_state.data_preprocessed:
        st.warning("⚠️ 请先完成数据预处理")
    else:
        tab1, tab2, tab3 = st.tabs(["衍生特征", "IV值分析", "WOE编码"])

        with tab1:
            st.markdown("### 行为序列衍生特征构造")
            st.markdown("""
            基于原始特征构造以下衍生特征：
            - **月供收入比** = 贷款月供估算 / 月收入
            - **加权逾期严重度** = 30天逾期×1 + 60天逾期×2 + 90天逾期×3
            - **交易收入比** = 月均交易金额 / 月收入
            - **查询强度** = 近6月查询次数 / 信用历史月数
            - **账户活跃度** = 活跃账户数 / 信用账户数
            - **资产贷款覆盖率** = 总资产 / 贷款金额
            """)

            if st.button("▶️ 构造衍生特征", type="primary"):
                with st.spinner("正在构造衍生特征..."):
                    df = create_derived_features(st.session_state.processed_df)
                    st.session_state.featured_df = df

                new_feats = [c for c in df.columns
                             if c not in st.session_state.processed_df.columns and c != "is_default"]
                st.success(f"✅ 新增 {len(new_feats)} 个衍生特征：{', '.join(new_feats)}")
                st.dataframe(df[new_feats].describe().round(4).T, use_container_width=True)

        with tab2:
            st.markdown("### IV (Information Value) 分析")
            min_iv = st.slider("最低IV筛选阈值", 0.0, 0.5, 0.02, 0.01)

            if st.button("▶️ 计算IV值", type="primary"):
                with st.spinner("正在计算所有特征IV值..."):
                    df = st.session_state.featured_df if st.session_state.featured_df is not None \
                        else create_derived_features(st.session_state.processed_df)
                    st.session_state.featured_df = df

                    feature_cols = [c for c in df.columns if c != "is_default"]
                    iv_df = calculate_all_iv(df, feature_cols, n_bins=5)
                    selected = select_features_by_iv(iv_df, min_iv=min_iv)
                    save_feature_iv(iv_df, st.session_state.run_id)
                    st.session_state.iv_df = iv_df
                    st.session_state.selected_features = selected

                st.success(f"✅ 筛选出 {len(selected)} 个有效特征 (IV ≥ {min_iv})，IV值已存入 MySQL")

            if st.session_state.iv_df is not None:
                iv_df = st.session_state.iv_df

                fig = px.bar(
                    iv_df.head(25), x="feature", y="iv", color="预测力",
                    title="特征IV值排序 (Top 25)",
                    color_discrete_map={
                        "无预测力": "#bdbdbd",
                        "弱预测力": "#90caf9",
                        "中等预测力": "#42a5f5",
                        "强预测力": "#1565c0",
                        "极强预测力(需检查)": "#d32f2f",
                    },
                    height=500,
                )
                fig.add_hline(y=0.02, line_dash="dash", line_color="red",
                             annotation_text="IV=0.02 筛选阈值")
                fig.update_layout(xaxis_tickangle=-45)
                st.plotly_chart(fig, use_container_width=True)

                st.dataframe(iv_df, use_container_width=True, height=400)

        with tab3:
            st.markdown("### WOE (Weight of Evidence) 编码")
            if st.session_state.selected_features:
                if st.button("▶️ 执行WOE编码", type="primary"):
                    with st.spinner("正在进行WOE编码..."):
                        df_encoded, woe_maps = woe_encode(
                            st.session_state.featured_df,
                            st.session_state.selected_features, n_bins=5
                        )
                        st.session_state.featured_df = df_encoded
                        st.session_state.woe_mappings = woe_maps
                        st.session_state.features_engineered = True

                    st.success("✅ WOE编码完成")
                    st.rerun()

                if st.session_state.woe_mappings:
                    woe_feat = st.selectbox("选择查看WOE详情的特征",
                                             st.session_state.selected_features)
                    if woe_feat in st.session_state.woe_mappings:
                        detail = st.session_state.woe_mappings[woe_feat]["detail"]
                        st.dataframe(detail, use_container_width=True)

                        fig = px.bar(
                            detail, x="bin", y="woe",
                            title=f"{woe_feat} WOE分箱",
                            color="woe",
                            color_continuous_scale="RdBu_r",
                        )
                        st.plotly_chart(fig, use_container_width=True)
            else:
                st.info("请先在IV值分析中完成特征筛选")


# ══════════════════════════════════════════════════════════════
#  Page 3: 模型训练
# ══════════════════════════════════════════════════════════════
elif page == 3:
    st.markdown('<div class="main-header">🤖 模型训练</div>', unsafe_allow_html=True)

    if not st.session_state.features_engineered:
        st.warning("⚠️ 请先完成特征工程")
    else:
        col1, col2, col3 = st.columns(3)
        with col1:
            test_size = st.slider("测试集比例", 0.1, 0.5, 0.3, 0.05)
        with col2:
            C_param = st.select_slider("正则化强度 (C)", options=[0.01, 0.1, 0.5, 1.0, 5.0, 10.0], value=1.0)
        with col3:
            penalty = st.selectbox("正则化类型", ["l2", "l1"], format_func=lambda x: f"{x.upper()} 正则化")

        if st.button("▶️ 训练模型", type="primary", use_container_width=True):
            with st.spinner("正在训练逻辑回归评分卡模型..."):
                df = st.session_state.featured_df
                woe_cols = [f + "_woe" for f in st.session_state.selected_features
                            if f + "_woe" in df.columns]
                if not woe_cols:
                    woe_cols = st.session_state.selected_features

                solver = "lbfgs" if penalty == "l2" else "liblinear"
                train_data = prepare_train_data(df, woe_cols, test_size=test_size)
                train_result = train_logistic_regression(train_data, C=C_param, penalty=penalty)

                save_model(train_result["model"], train_data["scaler"], train_data["feature_cols"])

                st.session_state.train_data = train_data
                st.session_state.train_result = train_result
                st.session_state.model_trained = True

            st.success("✅ 模型训练完成，模型已保存")
            st.rerun()

        if st.session_state.model_trained:
            result = st.session_state.train_result

            st.markdown("### 模型性能")
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("训练集 AUC", result["train_auc"])
            c2.metric("测试集 AUC", result["test_auc"])
            c3.metric("交叉验证 AUC", f"{result['cv_auc_mean']} ± {result['cv_auc_std']}")
            overfit = result["train_auc"] - result["test_auc"]
            c4.metric("过拟合差值", f"{overfit:.4f}",
                      delta=f"{'⚠️ 过拟合' if overfit > 0.05 else '✅ 正常'}",
                      delta_color="inverse" if overfit > 0.05 else "off")

            st.markdown("### 特征系数 (重要性)")
            coef_df = result["coef_df"]
            fig = px.bar(
                coef_df.head(20), x="abs_coefficient", y="feature",
                orientation="h", title="特征重要性 (|系数|) Top 20",
                color="coefficient",
                color_continuous_scale="RdBu_r",
                color_continuous_midpoint=0,
                height=600,
            )
            fig.update_layout(yaxis=dict(autorange="reversed"))
            st.plotly_chart(fig, use_container_width=True)

            st.markdown("### 分类报告")
            report_df = pd.DataFrame(result["classification_report"]).T
            st.dataframe(report_df.round(4), use_container_width=True)


# ══════════════════════════════════════════════════════════════
#  Page 4: 模型评估
# ══════════════════════════════════════════════════════════════
elif page == 4:
    st.markdown('<div class="main-header">📈 模型评估</div>', unsafe_allow_html=True)

    if not st.session_state.model_trained:
        st.warning("⚠️ 请先完成模型训练")
    else:
        # 计算评估结果
        if not st.session_state.get("eval_result"):
            tr = st.session_state.train_result
            td = st.session_state.train_data
            eval_result = evaluate_model_full(
                td["y_train"].values, tr["y_train_proba"],
                td["y_test"].values, tr["y_test_proba"]
            )
            st.session_state.eval_result = eval_result

        eval_r = st.session_state.eval_result

        tab1, tab2, tab3, tab4 = st.tabs(["ROC曲线", "KS曲线", "提升图", "稳定性分析"])

        with tab1:
            st.markdown("### ROC 曲线")
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=eval_r["roc_train"]["fpr"], y=eval_r["roc_train"]["tpr"],
                name=f'训练集 (AUC={eval_r["train_auc"]:.4f})',
                line=dict(color="#42a5f5", width=2),
            ))
            fig.add_trace(go.Scatter(
                x=eval_r["roc_test"]["fpr"], y=eval_r["roc_test"]["tpr"],
                name=f'测试集 (AUC={eval_r["test_auc"]:.4f})',
                line=dict(color="#ef5350", width=2),
            ))
            fig.add_trace(go.Scatter(
                x=[0, 1], y=[0, 1], name="随机基线",
                line=dict(color="gray", dash="dash"),
            ))
            fig.update_layout(
                xaxis_title="假正率 (FPR)", yaxis_title="真正率 (TPR)",
                height=500, legend=dict(x=0.6, y=0.2),
            )
            st.plotly_chart(fig, use_container_width=True)

        with tab2:
            st.markdown("### KS 曲线")
            ks = eval_r["ks_test"]

            c1, c2 = st.columns(2)
            c1.metric("KS 统计量", ks["ks_max"])
            c2.metric("最优阈值", ks["ks_threshold"])

            x_axis = np.linspace(0, 1, len(ks["tpr"]))
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=x_axis, y=ks["tpr"], name="TPR (坏样本累计)", line=dict(color="#ef5350")))
            fig.add_trace(go.Scatter(x=x_axis, y=ks["fpr"], name="FPR (好样本累计)", line=dict(color="#42a5f5")))
            fig.add_trace(go.Scatter(x=x_axis, y=ks["ks_values"], name="KS", line=dict(color="#66bb6a", dash="dot")))

            max_idx = ks["ks_max_idx"]
            fig.add_vline(x=x_axis[max_idx], line_dash="dash", line_color="orange",
                          annotation_text=f"KS={ks['ks_max']}")
            fig.update_layout(xaxis_title="概率阈值百分位", yaxis_title="累计比率", height=500)
            st.plotly_chart(fig, use_container_width=True)

            # KS 评价
            if ks["ks_max"] >= 0.3:
                st.success(f"✅ KS={ks['ks_max']}，模型区分能力良好")
            elif ks["ks_max"] >= 0.2:
                st.info(f"ℹ️ KS={ks['ks_max']}，模型区分能力一般")
            else:
                st.warning(f"⚠️ KS={ks['ks_max']}，模型区分能力较弱")

        with tab3:
            st.markdown("### 提升图 (Lift Chart)")
            lift = eval_r["lift_test"]

            fig = make_subplots(rows=1, cols=2,
                               subplot_titles=["各十分位坏账率", "累计提升度"])
            fig.add_trace(go.Bar(
                x=lift["decile"], y=lift["bad_rate"],
                name="坏账率", marker_color="#ef5350",
            ), row=1, col=1)
            fig.add_trace(go.Scatter(
                x=lift["decile"], y=lift["cumulative_lift"],
                name="累计提升度", mode="lines+markers",
                line=dict(color="#42a5f5", width=2),
            ), row=1, col=2)
            fig.add_hline(y=1.0, line_dash="dash", line_color="gray", row=1, col=2)
            fig.update_layout(height=450)
            st.plotly_chart(fig, use_container_width=True)

            st.dataframe(lift[["decile", "total", "bad", "bad_rate", "lift", "cumulative_lift"]].round(4),
                        use_container_width=True)

        with tab4:
            st.markdown("### 群体稳定性指标 (PSI)")
            psi = eval_r["psi"]
            st.metric("PSI 值", psi)
            if psi < 0.1:
                st.success("✅ PSI < 0.1，模型稳定性良好")
            elif psi < 0.25:
                st.warning("⚠️ 0.1 ≤ PSI < 0.25，模型有轻微偏移，需要关注")
            else:
                st.error("❌ PSI ≥ 0.25，模型不稳定，建议重新训练")

            # 训练集 vs 测试集概率分布对比
            fig = go.Figure()
            fig.add_trace(go.Histogram(
                x=st.session_state.train_result["y_train_proba"],
                name="训练集", opacity=0.7, marker_color="#42a5f5",
                nbinsx=50,
            ))
            fig.add_trace(go.Histogram(
                x=st.session_state.train_result["y_test_proba"],
                name="测试集", opacity=0.7, marker_color="#ef5350",
                nbinsx=50,
            ))
            fig.update_layout(
                title="训练集 vs 测试集 预测概率分布",
                xaxis_title="违约概率", yaxis_title="频数",
                barmode="overlay", height=400,
            )
            st.plotly_chart(fig, use_container_width=True)


# ══════════════════════════════════════════════════════════════
#  Page 5: 评分卡生成
# ══════════════════════════════════════════════════════════════
elif page == 5:
    st.markdown('<div class="main-header">💯 评分卡生成与评分分布</div>', unsafe_allow_html=True)

    if not st.session_state.model_trained:
        st.warning("⚠️ 请先完成模型训练")
    else:
        col1, col2, col3 = st.columns(3)
        with col1:
            base_score = st.number_input("基准分", 300, 800, 600)
        with col2:
            pdo = st.number_input("PDO (翻倍分数)", 10, 100, 50)
        with col3:
            base_odds = st.number_input("基准好坏比", 1.0, 50.0, 20.0)

        if st.button("▶️ 生成评分卡", type="primary", use_container_width=True):
            with st.spinner("正在生成评分卡..."):
                tr = st.session_state.train_result
                td = st.session_state.train_data

                scorecard_info = build_scorecard(
                    tr["model"], td["scaler"], td["feature_cols"],
                    st.session_state.woe_mappings,
                    base_score=base_score, pdo=pdo, base_odds=base_odds,
                )

                # 计算全量评分
                all_woe_cols = td["feature_cols"]
                df_full = st.session_state.featured_df
                X_all = df_full[all_woe_cols].replace([np.inf, -np.inf], np.nan).fillna(0)
                scores = calculate_scores(tr["model"], td["scaler"], X_all,
                                          base_score=base_score, pdo=pdo, base_odds=base_odds)

                # 保存评分卡明细和客户评分到 MySQL
                save_scorecard_detail(scorecard_info["scorecard_df"], st.session_state.run_id)
                grades = assign_risk_grade(scores)
                from src.scorecard import RISK_GRADE_DECISIONS as _RGD
                _decisions = [_RGD.get(str(g), {}).get("decision", "未知") for g in grades]
                save_customer_scores(scores, grades, _decisions, df_full["is_default"].values, st.session_state.run_id)
                # 保存训练日志
                _eval_r = st.session_state.get("eval_result")
                save_training_log(
                    st.session_state.run_id,
                    st.session_state.train_result,
                    _eval_r,
                    st.session_state.train_data["feature_cols"],
                    {"base_score": base_score, "pdo": pdo, "base_odds": base_odds},
                )

                st.session_state.scorecard_info = scorecard_info
                st.session_state.scores = scores
                st.session_state.scores_calculated = True

            st.success("✅ 评分卡生成完成，评分结果已存入 MySQL")
            st.rerun()

        if st.session_state.scores_calculated:
            sc_info = st.session_state.scorecard_info
            scores = st.session_state.scores
            df = st.session_state.featured_df

            st.markdown(f"### 评分卡基础分: **{sc_info['base_score']:.1f}**")

            # 评分卡明细
            st.markdown("### 评分卡明细表")
            sc_df = sc_info["scorecard_df"]
            st.dataframe(sc_df, use_container_width=True, height=400)

            # 评分分布
            st.markdown("### 信用评分分布")
            score_dist = compute_score_distribution(scores, df["is_default"].values, n_bins=25)

            fig = go.Figure()
            fig.add_trace(go.Bar(
                x=score_dist["score_bin"].astype(str),
                y=score_dist["count"],
                name="样本数",
                marker_color="#42a5f5",
                opacity=0.8,
            ))
            if "bad_rate" in score_dist.columns:
                fig.add_trace(go.Scatter(
                    x=score_dist["score_bin"].astype(str),
                    y=score_dist["bad_rate"],
                    name="坏账率",
                    yaxis="y2",
                    line=dict(color="#ef5350", width=2),
                    mode="lines+markers",
                ))
            fig.update_layout(
                title="信用评分分布与坏账率",
                xaxis_title="评分区间", xaxis_tickangle=-45,
                yaxis_title="样本数",
                yaxis2=dict(title="坏账率", overlaying="y", side="right", tickformat=".1%"),
                height=500, legend=dict(x=0.02, y=0.98),
            )
            st.plotly_chart(fig, use_container_width=True)

            # 风险等级分布
            st.markdown("### 风险等级分布")
            grades = assign_risk_grade(scores)
            grade_counts = pd.Series(grades).value_counts().sort_index()

            fig = px.bar(
                x=grade_counts.index.astype(str),
                y=grade_counts.values,
                color=grade_counts.index.astype(str),
                color_discrete_map=RISK_GRADE_COLORS,
                title="各风险等级人数分布",
                labels={"x": "风险等级", "y": "人数"},
            )
            fig.update_layout(height=450, showlegend=False)
            st.plotly_chart(fig, use_container_width=True)

            # 统计表
            stats = compute_portfolio_stats(scores, df["is_default"].values)
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("平均评分", stats["avg_score"])
            c2.metric("中位数评分", stats["median_score"])
            c3.metric("最低分", stats["min_score"])
            c4.metric("最高分", stats["max_score"])

            if "grade_default_rates" in stats:
                st.markdown("### 各风险等级违约率")
                gdr = stats["grade_default_rates"]
                fig = px.bar(
                    gdr, x="grade", y="default_rate",
                    color="grade",
                    color_discrete_map=RISK_GRADE_COLORS,
                    title="各风险等级实际违约率 (%)",
                    text="default_rate",
                )
                fig.update_traces(texttemplate='%{text:.2f}%', textposition='outside')
                fig.update_layout(height=450, showlegend=False, yaxis_title="违约率 (%)")
                st.plotly_chart(fig, use_container_width=True)


# ══════════════════════════════════════════════════════════════
#  Page 6: 风险决策
# ══════════════════════════════════════════════════════════════
elif page == 6:
    st.markdown('<div class="main-header">🎯 风险决策建议</div>', unsafe_allow_html=True)

    if not st.session_state.scores_calculated:
        st.warning("⚠️ 请先完成评分卡生成")
    else:
        tab1, tab2 = st.tabs(["单客户评估", "批量风险报告"])

        with tab1:
            st.markdown("### 输入客户信息进行风险评估")

            with st.form("risk_form"):
                c1, c2, c3 = st.columns(3)
                with c1:
                    st.markdown("**人口统计**")
                    age_input = st.number_input("年龄", 18, 70, 35)
                    gender_input = st.selectbox("性别", [0, 1], format_func=lambda x: "女" if x == 0 else "男")
                    education_input = st.selectbox("学历", [1, 2, 3, 4],
                                                    format_func=lambda x: {1: "高中及以下", 2: "大专", 3: "本科", 4: "硕士及以上"}[x])
                with c2:
                    st.markdown("**财务信息**")
                    income_input = st.number_input("月收入 (元)", 1000, 500000, 12000)
                    loan_input = st.number_input("贷款金额 (元)", 1000, 5000000, 100000)
                    dti_input = st.slider("债务收入比", 0.0, 1.0, 0.35)
                with c3:
                    st.markdown("**信用历史**")
                    past_due_30 = st.number_input("30天逾期次数", 0, 20, 0)
                    past_due_60 = st.number_input("60天逾期次数", 0, 20, 0)
                    past_due_90 = st.number_input("90天逾期次数", 0, 20, 0)
                    credit_util = st.slider("信用利用率", 0.0, 1.0, 0.3)
                    inquiry_count = st.number_input("近6月查询次数", 0, 30, 2)

                submitted = st.form_submit_button("🔍 评估风险", type="primary", use_container_width=True)

            if submitted:
                # 模拟评分 (简化版，基于风险因素直接映射)
                risk_score_adj = 0
                risk_score_adj -= past_due_90 * 40
                risk_score_adj -= past_due_60 * 25
                risk_score_adj -= past_due_30 * 15
                risk_score_adj -= max(0, (dti_input - 0.4)) * 100
                risk_score_adj -= max(0, (credit_util - 0.5)) * 80
                risk_score_adj -= max(0, (inquiry_count - 3)) * 10
                risk_score_adj += min(30, (age_input - 25)) * 1.5
                risk_score_adj += min(50, np.log(income_input / 5000 + 1) * 20)
                risk_score_adj += education_input * 5

                score = int(np.clip(600 + risk_score_adj, 300, 900))

                features_dict = {
                    "age": age_input, "gender": gender_input, "education": education_input,
                    "monthly_income": income_input, "loan_amount": loan_input,
                    "debt_to_income": dti_input, "credit_utilization": credit_util,
                    "num_past_due_30": past_due_30, "num_past_due_60": past_due_60,
                    "num_past_due_90": past_due_90, "recent_inquiry_count_6m": inquiry_count,
                    "credit_history_months": 60,
                    "recent_loan_app_count_3m": 1,
                    "cash_advance_count_6m": 0,
                    "night_transaction_ratio": 0.1,
                    "total_assets": income_input * 20,
                }

                report = generate_risk_report(score, features_dict)

                # 保存风险评估报告到 MySQL
                report["input_features"] = features_dict
                save_risk_report(report, st.session_state.run_id)

                # 评分仪表盘
                fig = go.Figure(go.Indicator(
                    mode="gauge+number+delta",
                    value=score,
                    title={"text": f"信用评分 — {report['grade']}"},
                    delta={"reference": 600, "increasing": {"color": "green"}, "decreasing": {"color": "red"}},
                    gauge={
                        "axis": {"range": [300, 900], "tickwidth": 1},
                        "bar": {"color": "#1a237e"},
                        "steps": [
                            {"range": [300, 450], "color": "#d32f2f"},
                            {"range": [450, 500], "color": "#e64a19"},
                            {"range": [500, 550], "color": "#f57c00"},
                            {"range": [550, 600], "color": "#fbc02d"},
                            {"range": [600, 650], "color": "#7cb342"},
                            {"range": [650, 700], "color": "#388e3c"},
                            {"range": [700, 900], "color": "#1b5e20"},
                        ],
                        "threshold": {
                            "line": {"color": "black", "width": 4},
                            "thickness": 0.75, "value": score,
                        },
                    },
                ))
                fig.update_layout(height=350)
                st.plotly_chart(fig, use_container_width=True)

                # 决策结果
                decision_color = {
                    "拒绝": "🔴", "人工审核": "🟡", "有条件通过": "🟠",
                    "通过": "🟢", "优先通过": "🟢"
                }
                icon = decision_color.get(report["decision"], "⚪")
                st.markdown(f"### {icon} 审批决策：**{report['decision']}**")
                st.info(report["suggestion"])

                if report["max_amount"] > 0:
                    st.markdown(f"**建议最高授信额度：** ¥{report['max_amount']:,.0f}")
                    st.markdown(f"**利率调整建议：** {'+' if report['interest_adj'] > 0 else ''}{report['interest_adj']}%")

                col1, col2 = st.columns(2)
                with col1:
                    st.markdown("#### ⚠️ 风险因素")
                    if report["risk_factors"]:
                        for rf in report["risk_factors"]:
                            st.markdown(f"- 🔴 {rf}")
                    else:
                        st.markdown("- ✅ 未发现明显风险因素")
                with col2:
                    st.markdown("#### ✅ 正面因素")
                    if report["positive_factors"]:
                        for pf in report["positive_factors"]:
                            st.markdown(f"- 🟢 {pf}")
                    else:
                        st.markdown("- ℹ️ 无特别突出的正面因素")

        with tab2:
            st.markdown("### 全量样本风险评估报告")
            scores = st.session_state.scores
            df = st.session_state.featured_df

            result = batch_risk_assessment(scores, df)
            stats = compute_portfolio_stats(scores, df["is_default"].values)

            # 总体指标
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("总样本数", f"{stats['total_count']:,}")
            c2.metric("平均评分", stats["avg_score"])
            c3.metric("评分标准差", stats["std_score"])
            reject_rate = (result["decision"].isin(["拒绝"])).mean() * 100
            c4.metric("拒绝率", f"{reject_rate:.1f}%")

            # 决策分布
            decision_dist = result["decision"].value_counts()
            fig = px.pie(
                values=decision_dist.values,
                names=decision_dist.index,
                title="审批决策分布",
                color_discrete_sequence=px.colors.qualitative.Set2,
                hole=0.4,
            )
            fig.update_layout(height=400)
            st.plotly_chart(fig, use_container_width=True)

            # 风险等级 vs 违约率
            if "grade_default_rates" in stats:
                gdr = stats["grade_default_rates"]
                fig = make_subplots(specs=[[{"secondary_y": True}]])
                fig.add_trace(go.Bar(
                    x=gdr["grade"].astype(str), y=gdr["count"],
                    name="人数", marker_color="#42a5f5", opacity=0.7,
                ), secondary_y=False)
                fig.add_trace(go.Scatter(
                    x=gdr["grade"].astype(str), y=gdr["default_rate"],
                    name="违约率(%)", mode="lines+markers",
                    line=dict(color="#ef5350", width=3),
                ), secondary_y=True)
                fig.update_layout(
                    title="风险等级分布与违约率",
                    height=450, xaxis_title="风险等级",
                )
                fig.update_yaxes(title_text="人数", secondary_y=False)
                fig.update_yaxes(title_text="违约率(%)", secondary_y=True)
                st.plotly_chart(fig, use_container_width=True)

            # 数据下载
            st.markdown("### 导出评估结果")
            export_cols = ["credit_score", "risk_grade", "decision"]
            export_df = result[export_cols].copy()
            csv = export_df.to_csv(index=False).encode("utf-8-sig")
            st.download_button(
                "📥 下载风险评估结果 (CSV)",
                csv, "risk_assessment_result.csv",
                "text/csv", use_container_width=True,
            )
