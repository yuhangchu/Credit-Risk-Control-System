# 信用风控评分卡项目 — 面试宝典

> 基于项目实际源代码编写，涵盖面试高频问题、回答话术、核心代码解读和关键参数说明。

---

## 目录

1. [项目整体介绍话术](#1-项目整体介绍话术)
2. [技术架构与选型](#2-技术架构与选型)
3. [数据层](#3-数据层)
4. [数据预处理](#4-数据预处理)
5. [特征工程（重点）](#5-特征工程重点)
6. [模型训练](#6-模型训练)
7. [模型评估指标（重点）](#7-模型评估指标重点)
8. [评分卡构建（核心）](#8-评分卡构建核心)
9. [风险决策](#9-风险决策)
10. [面试高频问答](#10-面试高频问答)

---

## 1. 项目整体介绍话术

### 面试官问："介绍一下你做的风控项目"

> 我做的是一套**信用风控评分卡系统**，用于个人信贷场景的贷前审批。覆盖了**数据采集→预处理→特征工程→模型训练→评估→评分卡生成→风险决策**的完整链路。
>
> **数据层**：28个原始特征，覆盖人口统计、财务、信用历史、行为序列四大维度。
>
> **特征工程**：构造8个衍生变量（查询强度、加权逾期指数等），通过**IV值**筛选（阈值0.02），对入选特征做**WOE编码**。
>
> **建模**：**逻辑回归**，因为评分卡要求高可解释性。`class_weight='balanced'`处理不平衡，5折分层交叉验证。
>
> **评分卡**：PDO方法，基准分600，PDO=50。测试集AUC约0.72-0.78，KS约0.33-0.40，PSI<0.1。
>
> **决策**：7个风险等级（A~G），对应不同审批策略和授信额度。
>
> **技术栈**：Flask + MySQL + ECharts。

---

## 2. 技术架构与选型

### 面试官问："为什么选逻辑回归？"

> 1. **系数直接对应评分**：通过PDO公式换算成分值，业务人员能看懂
> 2. **监管合规**：银保监会要求模型可解释
> 3. **WOE编码后天然兼容**：WOE是对数几率形式，与逻辑回归完美匹配
> 4. **稳定性好**：比树模型在样本漂移场景下更稳定

### 项目结构

```
server.py              # Flask主服务，API路由+全局状态
src/
├── data_loader.py     # 数据生成与加载（28个特征）
├── data_preprocessor.py # 缺失值/异常值处理
├── feature_engineer.py  # WOE/IV/衍生特征
├── model_trainer.py     # 逻辑回归训练+交叉验证
├── model_evaluator.py   # ROC/KS/PSI/Lift
├── scorecard.py         # 评分卡构建+评分计算
├── risk_advisor.py      # 风险决策+批量评估
└── db.py                # MySQL数据库（7张表）
```

---

## 3. 数据层

### 28个原始特征

| 类别 | 特征 | 含义 | 取值 |
|------|------|------|------|
| 人口统计 | age | 年龄 | 20~65 |
| | gender | 性别 | 0=女,1=男 |
| | education | 学历 | 1=高中以下~4=硕士以上 |
| | marital_status | 婚姻 | 0=未婚,1=已婚,2=离异 |
| | dependents | 赡养人数 | 0~4 |
| 财务 | monthly_income | 月收入 | 对数正态,2000~200000 |
| | loan_amount | 贷款金额 | 月收入×3~36 |
| | loan_term | 贷款期限 | 6/12/18/24/36/48/60月 |
| | interest_rate | 利率 | 4.5%~24% |
| | debt_to_income | 债务收入比DTI | 0.05~0.85 |
| | total_assets | 总资产 | 月收入×6~120 |
| 信用历史 | credit_history_months | 信用历史月数 | 0~360 |
| | num_credit_lines | 信用账户数 | 0~20 |
| | num_past_due_30/60/90 | 逾期次数 | 递减关系 |
| | credit_utilization | 信用利用率 | Beta(2,5) |
| 行为序列 | recent_inquiry_count_6m | 近6月查询次数 | 0~11 |
| | cash_advance_count_6m | 预借现金次数 | 0~9 |
| | night_transaction_ratio | 夜间交易占比 | Beta(1.5,8) |

### 违约标签生成逻辑（必问）

```python
# data_loader.py 第60~77行
log_odds = (
    -3.5                                            # 截距，控制整体违约率
    + 0.8 * (num_past_due_90 > 0)                   # 90天逾期=最强违约信号
    + 0.5 * (num_past_due_60 > 1)                   # 60天逾期
    + 0.6 * (debt_to_income - 0.4)                  # DTI越高越危险
    + 0.4 * (credit_utilization - 0.3)              # 信用利用率
    + 0.3 * (recent_inquiry_count_6m / 6.0)         # 频繁查询=多头借贷
    - 0.3 * (credit_history_months / 200.0)         # 信用历史越长越好
    - 0.2 * (np.log(monthly_income + 1) / 12.0)    # 收入越高风险越低
)
prob_default = 1 / (1 + np.exp(-log_odds))  # Sigmoid转概率
is_default = (uniform < prob_default).astype(int)
```

> 基于业务经验的逻辑回归概率生成标签，每个系数反映影响方向和强度。

---

## 4. 数据预处理

### 缺失值处理

```python
# data_preprocessor.py — 默认中位数填充
strategy = "median"  # 对异常值鲁棒，优于均值
```

> 信贷数据月收入等字段右偏分布，用均值会被极端值拉偏，中位数更稳健。

### 异常值处理

```python
# IQR截断法（默认）
Q1, Q3 = quantile(0.25), quantile(0.75)
IQR = Q3 - Q1
lower, upper = Q1 - 1.5*IQR, Q3 + 1.5*IQR
df[col] = df[col].clip(lower, upper)  # 截断而非删除
```

> 选择截断而非删除：异常值可能是高净值/高风险客户的真实表现，不应丢弃。

---

## 5. 特征工程（重点）

### 5.1 衍生特征（8个）

| 特征 | 公式 | 业务含义 |
|------|------|----------|
| monthly_payment_est | 贷款额/期限 | 月供估算 |
| payment_income_ratio | 月供/月收入 | 月供收入比，>0.5高风险 |
| total_past_due | 30天+60天+90天逾期和 | 总逾期次数 |
| weighted_delinquency | 30天×1+60天×2+90天×3 | 加权逾期指数 |
| inquiry_intensity | 查询次数/信用历史月数 | 查询强度 |
| account_activity_ratio | 活跃账户/总账户 | 账户活跃度 |
| asset_loan_coverage | 总资产/贷款额 | 资产覆盖率 |
| transaction_income_ratio | 交易额/月收入 | 交易收入比 |

### 5.2 IV值（Information Value）

```python
# feature_engineer.py 第83~84行
WOE_i = ln(好样本占比_i / 坏样本占比_i)
IV = Σ (好样本占比_i - 坏样本占比_i) × WOE_i
```

| IV范围 | 预测力 | 入模型？ |
|--------|--------|---------|
| <0.02 | 无 | ❌ |
| 0.02~0.1 | 弱 | ⚠️ |
| 0.1~0.3 | 中等 | ✅ |
| 0.3~0.5 | 强 | ✅ |
| >0.5 | 极强(需检查) | ⚠️可能数据泄露 |

> 筛选阈值 `min_iv=0.02`。IV>0.5要警惕过拟合或数据泄露。

### 5.3 WOE编码

- **WOE>0**：该箱好客户多→低风险
- **WOE<0**：该箱坏客户多→高风险
- 分箱数 `n_bins=5`：行业经验值，平衡信息保留和稳定性

> WOE三大好处：统一量纲、处理非线性、自动处理分类变量。与逻辑回归的对数几率形式完美兼容。

---

## 6. 模型训练

### 逻辑回归参数详解

```python
# model_trainer.py 第50~53行
LogisticRegression(
    C=1.0,                  # 正则化强度倒数，越小正则越强
    penalty="l2",           # L2正则(Ridge)，系数趋小但不为0
    solver="lbfgs",         # L-BFGS拟牛顿法
    max_iter=1000,          # 最大迭代次数
    class_weight="balanced" # 自动平衡类别权重
)
```

| 参数 | 值 | 面试回答 |
|------|-----|---------|
| C | 1.0 | 中等正则化。过拟合减小C，欠拟合增大C |
| penalty | l2 | L2让系数变小不为0；L1可做特征选择但已用IV筛过 |
| class_weight | balanced | 违约类权重≈6.25倍（违约率8%时），等效过采样但更简单 |

### 标准化注意点

```python
scaler.fit_transform(X_train)  # 训练集fit+transform
scaler.transform(X_test)        # 测试集只transform！
```

> **必须在训练集上fit，测试集只transform**，否则是数据泄露。

### 交叉验证

```python
StratifiedKFold(n_splits=5, shuffle=True)  # 5折分层交叉验证
```

> 分层保证每折违约率一致。5次AUC标准差<0.02说明模型稳定。过拟合度=训练AUC-测试AUC，>0.05需加强正则化。

---

## 7. 模型评估指标（重点）

### AUC

> 衡量模型全局区分能力，0.5~1。0.7~0.8良好，>0.9警惕数据泄露。不受阈值和样本不平衡影响。

### KS值

```python
# model_evaluator.py: KS = max(TPR - FPR)
```

> 最优分割点的区分能力。0.3~0.5良好。比AUC更贴合业务（只用一个阈值做审批）。

### PSI（群体稳定性指标）

```python
# PSI = Σ (actual_pct - expected_pct) × ln(actual_pct / expected_pct)
```

> <0.1稳定，0.1~0.25需关注，>0.25必须重训。生产环境每月监控。

### 提升图Lift

> 第1组（最高风险10%）Lift=4意味着坏账率是平均的4倍。拒绝这10%就能拦截40%的坏账。

---

## 8. 评分卡构建（核心）

### PDO公式（必问！）

```python
# scorecard.py 第18~19行
factor = pdo / ln(2)                           # 比例因子
offset = base_score - factor * ln(base_odds)   # 偏移量
Score  = offset - factor * log_odds             # 最终评分
```

| 参数 | 默认值 | 含义 |
|------|--------|------|
| base_score | 600 | 好坏比=base_odds时的评分 |
| pdo | 50 | 好坏比翻倍→评分+50分 |
| base_odds | 20 | 基准好坏比20:1（≈违约率4.8%） |

> **通俗理解**：好坏比20:1→600分，40:1→650分，10:1→550分。每50分风险翻倍。

### 分箱得分计算

```python
# scorecard.py 第42行
points = -factor × 系数 × 标准化WOE
```

> 负号保证"好客户得分高"。最终总分=基础分+各特征分箱得分之和。范围300~900。

### 风险等级

| 评分 | 等级 | 决策 | 最高额度 | 利率调整 |
|------|------|------|----------|----------|
| ≤450 | G-极高风险 | 拒绝 | 0 | — |
| 451~500 | F-高风险 | 拒绝 | 0 | — |
| 501~550 | E-中高风险 | 人工审核 | 3万 | +5% |
| 551~600 | D-中风险 | 有条件通过 | 8万 | +3% |
| 601~650 | C-中低风险 | 通过 | 20万 | +1% |
| 651~700 | B-低风险 | 通过 | 50万 | -0.5% |
| >700 | A-极低风险 | 优先通过 | 100万 | -1.5% |

---

## 9. 风险决策

### 风险因素自动识别

| 检查项 | 触发条件 | 示例 |
|--------|----------|------|
| 90天逾期 | >0次 | "存在2次90天严重逾期" |
| 债务收入比 | >60% | "DTI偏高(68%)，还款压力大" |
| 信用利用率 | >70% | "接近额度上限" |
| 征信查询 | >6次/6月 | "可能多头借贷" |
| 预借现金 | >3次 | "资金紧张信号" |
| 夜间交易 | >30% | "异常偏高" |
| 信用历史 | <12月 | "记录不足" |

> 审批人员不仅知道通过/拒绝，还知道"为什么"——这就是评分卡的可解释性优势。

---

## 10. 面试高频问答

### A. 项目类

**Q: 你负责什么？**
> 全链路：特征工程设计、WOE/IV计算、逻辑回归建模、评分卡转换、风险等级策略、可视化系统。

**Q: 数据量多大？**
> 开发样本1万条，28特征+8衍生。实际可扩展到百万级。

### B. 预处理类

**Q: 为什么不用SMOTE？**
> 1)生成的不是真实客户 2)class_weight已够用 3)SMOTE高维效果差

**Q: 为什么中位数而非均值填充？**
> 信贷数据右偏，均值被极端值拉偏，中位数更鲁棒。

### C. 特征类

**Q: IV和WOE什么关系？**
> WOE是分箱级别的证据权重，IV是特征级别的预测力总和。IV=Σ(好占比-坏占比)×WOE。

**Q: 为什么分5箱？**
> <3信息损失大，>10每箱样本少WOE不稳定。5是平衡点。

**Q: WOE vs 哑变量？**
> WOE降维(100个值→1维)、自带排序、与逻辑回归天然兼容。

### D. 模型类

**Q: 损失函数？**
> 交叉熵: L=-Σ[y·log(p)+(1-y)·log(1-p)]

**Q: C怎么选？**
> 默认1.0。过拟合减小C，欠拟合增大C。可GridSearchCV在[0.01,0.1,1,10]搜索。

**Q: 为什么L2不用L1？**
> 已通过IV筛选特征，不需L1做特征选择。L2处理共线性更稳定。

**Q: balanced具体怎么工作？**
> 权重=总样本/(类数×该类样本)。违约率8%时违约类权重≈6.25倍。

### E. 评估类

**Q: AUC和KS区别？**
> AUC衡量全局（所有阈值），KS衡量最优分割点。AUC≈0.75对应KS≈0.35。

**Q: PSI什么时候重训？**
> >0.25必须重训。生产环境每月监控，连续两月>0.1启动重训。

### F. 评分卡类

**Q: PDO是什么？**
> Points to Double the Odds。好坏比翻倍→评分+PDO分。保证分数与风险线性关系。

**Q: base_score/PDO/base_odds怎么定？**
> 600/50/20是行业惯例。base_odds取决于样本违约率，5%时好坏比≈19:1≈20。

**Q: 评分怎么算？**
> 总分=基础分+Σ各特征分箱得分。每个分箱得分=-factor×系数×标准化WOE。

### G. 业务类

**Q: 什么是多头借贷？**
> 同时向多家机构申请贷款，表现为征信查询和贷款申请频繁，资金链紧张信号。

**Q: 信用利用率为什么重要？**
> 利用率>70%说明接近额度上限，还款能力弱。<30%说明用信节制，风险低。

**Q: 评分卡多久更新一次？**
> 一般每季度/半年评估PSI，超标则重训。重大业务变化或经济环境变化时也需重训。

### H. 工程类

**Q: 模型怎么部署？**
> joblib序列化模型+scaler+特征列表，Flask API加载后调用predict_proba+评分公式。

**Q: 状态管理怎么做？**
> 全局STATE字典保存中间结果，每步完成后pickle持久化到磁盘，服务重启自动恢复。

**Q: 数据库设计？**
> MySQL 7张表：raw_credit_data、processed_credit_data、feature_iv、model_training_log、scorecard_detail、customer_scores、risk_reports。run_id做链路追踪。

---

## 源代码关键函数速查

| 文件 | 函数 | 作用 |
|------|------|------|
| data_loader.py | `generate_synthetic_data()` | 生成仿真数据(28特征) |
| data_preprocessor.py | `handle_missing_values()` | 缺失值填充(median/mean/mode) |
| data_preprocessor.py | `handle_outliers()` | 异常值截断(IQR/zscore) |
| feature_engineer.py | `create_derived_features()` | 构造8个衍生特征 |
| feature_engineer.py | `calculate_woe_iv()` | 计算单特征WOE和IV |
| feature_engineer.py | `calculate_all_iv()` | 批量IV计算+预测力标签 |
| feature_engineer.py | `select_features_by_iv()` | IV≥0.02筛选特征 |
| feature_engineer.py | `woe_encode()` | WOE编码转换 |
| model_trainer.py | `prepare_train_data()` | 划分训练测试集+StandardScaler |
| model_trainer.py | `train_logistic_regression()` | LR训练+交叉验证+系数表 |
| model_evaluator.py | `compute_roc/ks/psi/lift()` | 各评估指标计算 |
| scorecard.py | `build_scorecard()` | PDO方法构建评分卡 |
| scorecard.py | `calculate_scores()` | 计算信用评分(300~900) |
| scorecard.py | `assign_risk_grade()` | 评分→7级风险等级 |
| risk_advisor.py | `generate_risk_report()` | 个人风险报告+因素分析 |
| risk_advisor.py | `batch_risk_assessment()` | 批量风险评估 |
| db.py | `init_database()` | 建库建表(7张) |
| db.py | `save_*/load_*()` | 各表CRUD操作 |
