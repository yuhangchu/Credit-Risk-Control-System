/* ══════════════════════════════════════════════
   风控评分卡系统 — Premium Dashboard JS
   ══════════════════════════════════════════════ */
const API = '';
const titles = [
    '📊 数据加载与探索分析', '🔧 数据预处理', '⚙️ 特征工程',
    '🤖 模型训练', '📈 模型评估', '💯 评分卡生成', '🎯 风险决策'
];
let woeData = {};

/* ─── 特征中文名映射 ─── */
const FEAT_CN = {
    age:'年龄', gender:'性别', education:'学历', marital_status:'婚姻状况',
    dependents:'抚养人数', monthly_income:'月收入', loan_amount:'贷款金额',
    loan_term:'贷款期限', interest_rate:'利率', debt_to_income:'债务收入比',
    total_assets:'总资产', credit_history_months:'信用历史(月)',
    num_credit_lines:'信用账户数', num_open_accounts:'活跃账户数',
    num_past_due_30:'30天逾期次数', num_past_due_60:'60天逾期次数',
    num_past_due_90:'90天逾期次数', credit_utilization:'信用利用率',
    recent_inquiry_count_6m:'近6月查询次数', recent_loan_app_count_3m:'近3月贷款申请数',
    avg_monthly_transaction_count:'月均交易笔数', avg_monthly_transaction_amount:'月均交易金额',
    max_single_transaction:'最大单笔交易', night_transaction_ratio:'夜间交易占比',
    weekend_transaction_ratio:'周末交易占比', cash_advance_count_6m:'近6月预借现金次数',
    payment_amount_variance:'还款金额波动', days_since_last_activity:'距最近活动天数',
    is_default:'是否违约',
    // 衍生特征
    inquiry_intensity:'查询强度', weighted_delinquency:'加权逾期指数',
    total_past_due:'总逾期次数', income_to_loan:'收入贷款比',
    asset_to_loan:'资产贷款比', monthly_payment_ratio:'月供收入比',
    credit_line_util:'账户利用比', activity_recency:'活跃度',
    // WOE后缀
    age_woe:'年龄_WOE', gender_woe:'性别_WOE', education_woe:'学历_WOE',
    monthly_income_woe:'月收入_WOE', loan_amount_woe:'贷款金额_WOE',
    loan_term_woe:'贷款期限_WOE', interest_rate_woe:'利率_WOE',
    debt_to_income_woe:'债务收入比_WOE', total_assets_woe:'总资产_WOE',
    credit_history_months_woe:'信用历史_WOE', num_credit_lines_woe:'信用账户数_WOE',
    num_past_due_30_woe:'30天逾期_WOE', num_past_due_60_woe:'60天逾期_WOE',
    num_past_due_90_woe:'90天逾期_WOE', credit_utilization_woe:'信用利用率_WOE',
    recent_inquiry_count_6m_woe:'查询次数_WOE', recent_loan_app_count_3m_woe:'贷款申请_WOE',
    days_since_last_activity_woe:'活动天数_WOE', inquiry_intensity_woe:'查询强度_WOE',
    weighted_delinquency_woe:'加权逾期_WOE', total_past_due_woe:'总逾期_WOE',
    num_open_accounts_woe:'活跃账户_WOE', cash_advance_count_6m_woe:'预借现金_WOE',
    total_assets_woe:'总资产_WOE', income_to_loan_woe:'收入贷款比_WOE',
    asset_to_loan_woe:'资产贷款比_WOE', monthly_payment_ratio_woe:'月供收入比_WOE',
};
function cn(f){ return FEAT_CN[f] || f.replace(/_woe$/,'').replace(/_/g,' '); }

/* ─── 主题色 ─── */
const C = {
    blue: '#2b7de9', blueDark: '#1a68d1', blueDeep: '#0f4c99',
    sky: '#0ea5e9', skyDark: '#0284c7',
    red: '#ef4444', redSoft: 'rgba(239,68,68,.7)',
    green: '#10b981', greenDark: '#059669',
    orange: '#f59e0b', yellow: '#fbbf24',
    gray: '#94a3b8', grayLight: '#dde5ef',
    gradient: new echarts.graphic.LinearGradient(0, 0, 0, 1, [
        { offset: 0, color: 'rgba(43,125,233,.85)' },
        { offset: 1, color: 'rgba(26,104,209,.4)' }
    ]),
    gradientSky: new echarts.graphic.LinearGradient(0, 0, 0, 1, [
        { offset: 0, color: 'rgba(14,165,233,.8)' },
        { offset: 1, color: 'rgba(14,165,233,.35)' }
    ]),
    gradientRed: new echarts.graphic.LinearGradient(0, 0, 0, 1, [
        { offset: 0, color: 'rgba(239,68,68,.8)' },
        { offset: 1, color: 'rgba(239,68,68,.35)' }
    ]),
};

/* ─── 公共 ECharts 选项 ─── */
const baseOpt = {
    textStyle: { fontFamily: 'Inter, PingFang SC, Microsoft YaHei, sans-serif' },
    grid: { left: 55, right: 25, top: 55, bottom: 50, containLabel: true },
    tooltip: { trigger: 'axis', backgroundColor: 'rgba(255,255,255,.96)', borderColor: '#dde5ef',
        textStyle: { color: '#1a2332', fontSize: 12 }, extraCssText: 'box-shadow:0 4px 16px rgba(12,29,53,.1);border-radius:10px;' },
    title: { left: 'center', textStyle: { fontSize: 14, fontWeight: 600, color: '#1d5db8' } },
    legend: { bottom: 4, textStyle: { fontSize: 11, color: '#64748b' }, itemWidth: 14, itemHeight: 8, itemGap: 16 },
};

function merge(o) { return Object.assign({}, JSON.parse(JSON.stringify(baseOpt)), o); }

/* ─── 工具 ─── */
function show(id) { document.getElementById(id).style.display = ''; }
function hide(id) { document.getElementById(id).style.display = 'none'; }
function $(id) { return document.getElementById(id); }
let _loadStart = 0, _loadTimer = null, _loadBarVal = 0;
function showLoading(t, sub) {
    $('loadingText').textContent = t || '处理中...';
    $('loadingSub').textContent = sub || '后端正在运算，请耐心等待...';
    $('loadingBar').style.width = '0%';
    $('loadingTimer').textContent = '已用时 0 秒';
    _loadStart = Date.now(); _loadBarVal = 0;
    show('loading');
    clearInterval(_loadTimer);
    _loadTimer = setInterval(() => {
        const sec = Math.floor((Date.now() - _loadStart) / 1000);
        $('loadingTimer').textContent = '已用时 ' + sec + ' 秒';
        _loadBarVal = Math.min(_loadBarVal + (100 - _loadBarVal) * 0.06, 92);
        $('loadingBar').style.width = _loadBarVal + '%';
    }, 400);
}
function hideLoading() {
    clearInterval(_loadTimer);
    $('loadingBar').style.width = '100%';
    setTimeout(() => hide('loading'), 300);
}
function delay(ms) { return new Promise(r => setTimeout(r, ms)); }
async function withLoading(text, sub, minMs, fn) {
    showLoading(text, sub);
    const t0 = Date.now();
    const result = await fn();
    const elapsed = Date.now() - t0;
    if (elapsed < minMs) await delay(minMs - elapsed);
    hideLoading();
    return result;
}
function setStatus(i, ok) { $('s' + i).textContent = ok ? '✅' : '⏳'; }

async function post(url, data) {
    const r = await fetch(API + url, {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(data || {})
    });
    return r.json();
}

function switchPage(i) {
    document.querySelectorAll('.page').forEach(p => p.classList.remove('active'));
    document.querySelectorAll('.nav-item').forEach(n => n.classList.remove('active'));
    $('page-' + i).classList.add('active');
    document.querySelectorAll('.nav-item')[i].classList.add('active');
    $('pageTitle').textContent = titles[i];
    if (i === 4) evalModel();
    setTimeout(() => {
        document.querySelectorAll('.page.active [_echarts_instance_]').forEach(el => {
            const ec = echarts.getInstanceByDom(el); if (ec) ec.resize();
        });
    }, 100);
}

function stab(btn, cls, id) {
    btn.parentElement.querySelectorAll('.tab').forEach(t => t.classList.remove('active'));
    btn.classList.add('active');
    document.querySelectorAll('.tab-content.' + cls).forEach(c => c.classList.remove('active'));
    $(id).classList.add('active');
    setTimeout(() => {
        $(id).querySelectorAll('[_echarts_instance_]').forEach(el => {
            const ec = echarts.getInstanceByDom(el); if (ec) ec.resize();
        });
    }, 80);
}

const COL_CN = {
    feature:'特征名', iv:'IV值', '预测力':'预测力',
    bin:'分箱', woe:'WOE值', coefficient:'系数', points:'得分',
    count:'样本数', bad_rate:'坏账率', sample_count:'样本数',
    bin_label:'分箱', abs_coefficient:'|系数|',
};
function colCn(c){ return COL_CN[c] || c; }

function makeTable(el, rows, cols) {
    if (!rows || !rows.length) { el.innerHTML = '<tbody><tr><td style="padding:20px;text-align:center;color:#94a3b8">暂无数据</td></tr></tbody>'; return; }
    cols = cols || Object.keys(rows[0]);
    let h = '<thead><tr>' + cols.map(c => '<th>' + colCn(c) + '</th>').join('') + '</tr></thead><tbody>';
    rows.forEach((r, ri) => {
        h += '<tr>' + cols.map(c => {
            let v = r[c];
            if (v == null) v = '-';
            else if (c === 'feature') v = cn(v);
            else if (typeof v === 'number') v = Number.isInteger(v) ? v.toLocaleString() : v.toFixed(4);
            return '<td>' + v + '</td>';
        }).join('') + '</tr>';
    });
    h += '</tbody>';
    el.innerHTML = h;
}

/* ══════════════════════════════════
   P0 — 数据加载
   ══════════════════════════════════ */
async function generateData() {
    const res = await withLoading('正在生成仿真数据...', '模拟个人信贷行为数据，包含28个特征维度', 2000,
        () => post('/api/data/generate', { n_samples: parseInt($('nSamples').value) }));
    if (res.code !== 0) { alert(res.msg); return; }
    const d = res.data;
    $('m_total').textContent = d.summary['样本总数'].toLocaleString();
    $('m_feat').textContent = d.summary['特征数量'];
    $('m_rate').textContent = d.summary['违约率(%)'] + '%';
    $('m_miss').textContent = d.summary['缺失值总数'];
    show('dataMetrics'); show('dataCard');
    $('runId').textContent = 'RUN_' + new Date().toISOString().slice(0, 19).replace(/[-T:]/g, '');
    makeTable($('tblPreview'), d.preview);
    makeTable($('tblDesc'), d.describe);
    // target pie
    const tc = echarts.init($('chartTarget'));
    tc.setOption(merge({
        title: { text: '违约 / 正常样本分布' },
        tooltip: { trigger: 'item' },
        series: [{
            type: 'pie', radius: ['42%', '72%'], center: ['50%', '52%'],
            itemStyle: { borderRadius: 6, borderColor: '#fff', borderWidth: 3 },
            label: { formatter: '{b}\n{c} ({d}%)', fontSize: 12, lineHeight: 18 },
            emphasis: { itemStyle: { shadowBlur: 16, shadowColor: 'rgba(0,0,0,.15)' } },
            data: [
                { value: d.default_dist.normal, name: '正常', itemStyle: { color: C.blue } },
                { value: d.default_dist.default, name: '违约', itemStyle: { color: C.red } }
            ]
        }]
    }));
    // missing
    if (d.missing && d.missing.length) {
        const mc = echarts.init($('chartMissing'));
        mc.setOption(merge({
            title: { text: '缺失值分布' },
            xAxis: { type: 'category', data: d.missing.map(m => m.feature), axisLabel: { rotate: 35, fontSize: 10 } },
            yAxis: { type: 'value', name: '缺失比例(%)' },
            series: [{ type: 'bar', data: d.missing.map(m => m['缺失比例(%)']),
                itemStyle: { color: C.gradientRed, borderRadius: [4, 4, 0, 0] }, barMaxWidth: 28 }]
        }));
    }
    setStatus(0, true);
    loadDist();
}

async function loadDist() {
    const grp = $('distGrp').value;
    const res = await post('/api/data/distribution', { group: grp });
    if (res.code !== 0) return;
    const ct = $('distCharts'); ct.innerHTML = '';
    res.data.forEach((ch, i) => {
        const box = document.createElement('div');
        box.className = 'chart-box'; box.id = 'dist_' + i;
        ct.appendChild(box);
        const ec = echarts.init(box);
        const all = ch.normal.concat(ch.default);
        const mn = Math.min(...all), mx = Math.max(...all);
        const nB = 20, step = (mx - mn) / nB || 1;
        const bins = []; for (let b = 0; b < nB; b++) bins.push(+(mn + step * b).toFixed(2));
        function hist(a) { const c = new Array(nB).fill(0); a.forEach(v => { let idx = Math.min(Math.floor((v - mn) / step), nB - 1); if (idx < 0) idx = 0; c[idx]++; }); return c; }
        ec.setOption(merge({
            title: { text: ch.cn, textStyle: { fontSize: 13 } },
            legend: { data: ['正常', '违约'] },
            xAxis: { type: 'category', data: bins, axisLabel: { fontSize: 9 } },
            yAxis: { type: 'value' },
            series: [
                { name: '正常', type: 'bar', data: hist(ch.normal), itemStyle: { color: 'rgba(43,125,233,.5)', borderRadius: [2, 2, 0, 0] }, barGap: '-100%' },
                { name: '违约', type: 'bar', data: hist(ch.default), itemStyle: { color: 'rgba(239,68,68,.5)', borderRadius: [2, 2, 0, 0] } }
            ]
        }));
    });
}

/* ══════════════════════════════════
   P1 — 预处理
   ══════════════════════════════════ */
async function runPreprocess() {
    const res = await withLoading('正在预处理数据...', '执行缺失值填充与异常值截断处理', 1500,
        () => post('/api/preprocess', { missing_strategy: $('missStrategy').value, outlier_method: $('outlierMethod').value }));
    if (res.code !== 0) { alert(res.msg); return; }
    $('pm_b').textContent = res.data.before_missing;
    $('pm_a').textContent = res.data.after_missing;
    $('pm_f').textContent = res.data.fixed;
    show('prepMetrics');
    setStatus(1, true);
}

/* ══════════════════════════════════
   P2 — 特征工程
   ══════════════════════════════════ */
async function deriveFeatures() {
    const res = await withLoading('构造衍生特征...', '基于业务逻辑生成查询强度、加权逾期指数等衍生变量', 1500,
        () => post('/api/feature/derive'));
    if (res.code !== 0) { alert(res.msg); return; }
    $('fe1').classList.add('done');
    $('feResult').innerHTML = '<div class="alert alert-success">✅ 成功新增 <b>' + res.data.new_features.length + '</b> 个衍生特征：' + res.data.new_features.join('、') + '</div>';
}

async function computeIV() {
    const res = await withLoading('计算IV值...', '对每个特征进行分箱并计算信息值 (IV)', 2000,
        () => post('/api/feature/iv', { min_iv: 0.02 }));
    if (res.code !== 0) { alert(res.msg); return; }
    $('fe2').classList.add('done');
    show('ivCard');
    const iv = res.data.iv_table, top = iv.slice(0, 25);
    const ec = echarts.init($('chartIV'));
    ec.setOption(merge({
        title: { text: '特征IV值排序 (Top 25)' },
        grid: { left: 160, right: 40, top: 45, bottom: 25 },
        xAxis: { type: 'value', name: 'IV' },
        yAxis: { type: 'category', data: top.map(r => cn(r.feature)).reverse(), axisLabel: { fontSize: 11 } },
        series: [{
            type: 'bar', data: top.map(r => r.iv).reverse(), barMaxWidth: 18,
            itemStyle: {
                borderRadius: [0, 4, 4, 0],
                color: p => {
                    const v = top[top.length - 1 - p.dataIndex].iv;
                    return v >= 0.3 ? C.blueDeep : v >= 0.1 ? C.blue : v >= 0.02 ? '#93c5fd' : C.grayLight;
                }
            },
            label: { show: true, position: 'right', fontSize: 10, formatter: p => p.value.toFixed(4) }
        }]
    }));
    makeTable($('tblIV'), iv, ['feature', 'iv', '预测力']);
}

async function woeEncode() {
    const res = await withLoading('WOE编码...', '对筛选特征进行分箱并计算证据权重 (WOE)', 2000,
        () => post('/api/feature/woe'));
    if (res.code !== 0) { alert(res.msg); return; }
    $('fe3').classList.add('done');
    setStatus(2, true);
    show('woeCard');
    woeData = res.data.woe_details;
    const sel = $('woeFeatureSelect');
    sel.innerHTML = '';
    res.data.features.forEach(f => { const o = document.createElement('option'); o.value = f; o.textContent = cn(f); sel.appendChild(o); });
    if (res.data.features.length) showWOE(res.data.features[0]);
}

function showWOE(feat) {
    if (!woeData[feat]) return;
    const rows = woeData[feat];
    const ec = echarts.init($('chartWOE'));
    ec.setOption(merge({
        title: { text: cn(feat) + ' — WOE 分箱分析' },
        xAxis: { type: 'category', data: rows.map(r => r.bin), axisLabel: { rotate: 15, fontSize: 10 } },
        yAxis: { type: 'value', name: 'WOE' },
        series: [{
            type: 'bar', data: rows.map(r => r.woe), barMaxWidth: 36,
            itemStyle: { borderRadius: [4, 4, 0, 0], color: p => p.value >= 0 ? C.blue : C.red },
            label: { show: true, position: 'top', fontSize: 10, formatter: p => p.value.toFixed(3) }
        }]
    }));
}

/* ══════════════════════════════════
   P3 — 模型训练
   ══════════════════════════════════ */
async function trainModel() {
    const res = await withLoading('训练逻辑回归模型...', '拟合模型参数，执行5折交叉验证评估稳定性', 3000,
        () => post('/api/model/train', {
            test_size: parseFloat($('testSize').value),
            C: parseFloat($('cParam').value),
            penalty: $('penalty').value
        }));
    if (res.code !== 0) { alert(res.msg); return; }
    const d = res.data;
    $('tm_train').textContent = d.train_auc;
    $('tm_test').textContent = d.test_auc;
    $('tm_cv').textContent = d.cv_auc_mean + ' ± ' + d.cv_auc_std;
    $('tm_over').textContent = d.overfit;
    show('trainMetrics'); show('coefCard');
    const coefs = d.coefficients.slice(0, 20);
    const ec = echarts.init($('chartCoef'));
    ec.setOption(merge({
        title: { text: '特征重要性 — |系数| Top 20' },
        grid: { left: 190, right: 50, top: 50, bottom: 25 },
        xAxis: { type: 'value', name: '|系数|' },
        yAxis: { type: 'category', data: coefs.map(c => cn(c.feature)).reverse(), axisLabel: { fontSize: 11 } },
        series: [{
            type: 'bar', data: coefs.map(c => c.abs_coefficient).reverse(), barMaxWidth: 16,
            itemStyle: {
                borderRadius: [0, 4, 4, 0],
                color: p => { const v = coefs[coefs.length - 1 - p.dataIndex].coefficient; return v >= 0 ? C.red : C.blue; }
            },
            label: { show: true, position: 'right', fontSize: 10, formatter: p => p.value.toFixed(4) }
        }]
    }));
    setStatus(3, true);
}

/* ══════════════════════════════════
   P4 — 模型评估
   ══════════════════════════════════ */
async function evalModel() {
    const res = await withLoading('评估模型性能...', '计算ROC/KS/PSI等指标，生成评估图表', 2500,
        () => post('/api/model/evaluate'));
    if (res.code !== 0) { show('evalWarn'); hide('evalContent'); return; }
    hide('evalWarn'); show('evalContent');
    const d = res.data;
    $('ev_auc').textContent = d.test_auc.toFixed(4);
    $('ev_ks').textContent = d.ks.ks_max;
    $('ev_psi').textContent = d.psi;
    // ROC
    const roc = echarts.init($('chartROC'));
    roc.setOption(merge({
        title: { text: 'ROC 曲线' },
        xAxis: { type: 'value', name: 'FPR', min: 0, max: 1 },
        yAxis: { type: 'value', name: 'TPR', min: 0, max: 1 },
        series: [
            { name: '训练集 AUC=' + d.train_auc.toFixed(4), type: 'line', data: d.roc.train_fpr.map((v, i) => [v, d.roc.train_tpr[i]]), smooth: true, lineStyle: { color: C.blue, width: 2.5 }, showSymbol: false, itemStyle: { color: C.blue } },
            { name: '测试集 AUC=' + d.test_auc.toFixed(4), type: 'line', data: d.roc.test_fpr.map((v, i) => [v, d.roc.test_tpr[i]]), smooth: true, lineStyle: { color: C.red, width: 2.5 }, showSymbol: false, itemStyle: { color: C.red } },
            { name: '随机基线', type: 'line', data: [[0, 0], [1, 1]], lineStyle: { color: '#cbd5e1', type: 'dashed', width: 1.5 }, showSymbol: false, itemStyle: { color: '#cbd5e1' } }
        ]
    }));
    // KS
    const ksC = echarts.init($('chartKS'));
    const n = d.ks.tpr.length;
    const xArr = []; for (let i = 0; i < n; i++) xArr.push((i / (n - 1)).toFixed(3));
    ksC.setOption(merge({
        title: { text: 'KS 曲线 (KS = ' + d.ks.ks_max + ')' },
        xAxis: { type: 'category', data: xArr, axisLabel: { formatter: v => parseFloat(v).toFixed(1) } },
        yAxis: { type: 'value' },
        series: [
            { name: 'TPR', type: 'line', data: d.ks.tpr, lineStyle: { color: C.red, width: 2 }, showSymbol: false, itemStyle: { color: C.red } },
            { name: 'FPR', type: 'line', data: d.ks.fpr, lineStyle: { color: C.blue, width: 2 }, showSymbol: false, itemStyle: { color: C.blue } },
            { name: 'KS', type: 'line', data: d.ks.ks_values, lineStyle: { color: C.green, type: 'dotted', width: 2 }, showSymbol: false, areaStyle: { color: 'rgba(16,185,129,.08)' }, itemStyle: { color: C.green } }
        ]
    }));
    // Lift
    const lc = echarts.init($('chartLift'));
    lc.setOption(merge({
        title: { text: '提升图' },
        xAxis: { type: 'category', data: d.lift.map(r => '第' + r.decile + '组') },
        yAxis: [{ type: 'value', name: '坏账率' }, { type: 'value', name: '累计提升度' }],
        series: [
            { name: '坏账率', type: 'bar', data: d.lift.map(r => r.bad_rate), itemStyle: { color: C.gradientRed, borderRadius: [4, 4, 0, 0] }, barMaxWidth: 28 },
            { name: '累计提升度', type: 'line', yAxisIndex: 1, data: d.lift.map(r => r.cumulative_lift), lineStyle: { color: C.blue, width: 2.5 }, symbol: 'circle', symbolSize: 6, itemStyle: { color: C.blue },
                markLine: { data: [{ yAxis: 1, lineStyle: { color: '#cbd5e1', type: 'dashed' } }], silent: true } }
        ]
    }));
    // PSI
    const pc = echarts.init($('chartPSI'));
    function histBins(arr, nb) { const mn = Math.min(...arr), mx = Math.max(...arr), s = (mx - mn) / nb || 1; const c = new Array(nb).fill(0); arr.forEach(v => { let idx = Math.min(Math.floor((v - mn) / s), nb - 1); if (idx < 0) idx = 0; c[idx]++; }); const labels = []; for (let i = 0; i < nb; i++) labels.push((mn + s * i).toFixed(2)); return { counts: c, labels }; }
    const ht = histBins(d.proba_train, 30), he = histBins(d.proba_test, 30);
    pc.setOption(merge({
        title: { text: '预测概率分布 (PSI = ' + d.psi + ')' },
        xAxis: { type: 'category', data: ht.labels, axisLabel: { fontSize: 9 } },
        yAxis: { type: 'value' },
        series: [
            { name: '训练集', type: 'bar', data: ht.counts, itemStyle: { color: 'rgba(43,125,233,.5)', borderRadius: [3, 3, 0, 0] }, barGap: '-100%' },
            { name: '测试集', type: 'bar', data: he.counts, itemStyle: { color: 'rgba(239,68,68,.5)', borderRadius: [3, 3, 0, 0] } }
        ]
    }));
    setStatus(4, true);
}

/* ══════════════════════════════════
   P5 — 评分卡
   ══════════════════════════════════ */
async function genScorecard() {
    const res = await withLoading('生成评分卡...', '将模型系数转换为评分规则，计算全量客户评分', 3000,
        () => post('/api/scorecard/generate', {
            base_score: parseInt($('baseScore').value),
            pdo: parseInt($('pdo').value),
            base_odds: parseFloat($('baseOdds').value)
        }));
    if (res.code !== 0) { alert(res.msg); return; }
    show('scContent');
    const d = res.data;
    $('sc_base').textContent = d.base_score.toFixed(1);
    $('sc_avg').textContent = d.stats.avg_score;
    $('sc_med').textContent = d.stats.median_score;
    $('sc_min').textContent = d.stats.min_score;
    $('sc_max').textContent = d.stats.max_score;

    const sd = d.score_distribution;
    const sdc = echarts.init($('chartScoreDist'));
    sdc.setOption(merge({
        title: { text: '信用评分分布与坏账率' },
        xAxis: { type: 'category', data: sd.map(r => r.score_bin), axisLabel: { rotate: 40, fontSize: 9 } },
        yAxis: [{ type: 'value', name: '样本数' }, { type: 'value', name: '坏账率', axisLabel: { formatter: v => (v * 100).toFixed(0) + '%' } }],
        series: [
            { name: '样本数', type: 'bar', data: sd.map(r => r.count), itemStyle: { color: C.gradient, borderRadius: [4, 4, 0, 0] }, barMaxWidth: 24 },
            { name: '坏账率', type: 'line', yAxisIndex: 1, data: sd.map(r => r.bad_rate || 0), lineStyle: { color: C.red, width: 2.5 }, symbol: 'circle', symbolSize: 5, itemStyle: { color: C.red } }
        ]
    }));

    const gradeColorMap = { 'A': '#15803d', 'B': '#16a34a', 'C': '#65a30d', 'D': '#ca8a04', 'E': '#ea580c', 'F': '#dc2626', 'G': '#991b1b' };
    const gd = d.grade_distribution;
    const gc = echarts.init($('chartGrade'));
    const gKeys = Object.keys(gd).sort();
    gc.setOption(merge({
        title: { text: '风险等级分布' },
        xAxis: { type: 'category', data: gKeys, axisLabel: { rotate: 15, fontSize: 10 } },
        yAxis: { type: 'value', name: '人数' },
        series: [{
            type: 'bar', barMaxWidth: 36,
            data: gKeys.map(k => ({ value: gd[k], itemStyle: { color: gradeColorMap[k[0]] || C.blue, borderRadius: [4, 4, 0, 0] } })),
            label: { show: true, position: 'top', fontSize: 10 }
        }]
    }));

    if (d.grade_default_rates && d.grade_default_rates.length) {
        const gdr = d.grade_default_rates;
        const gdrc = echarts.init($('chartGradeDR'));
        gdrc.setOption(merge({
            title: { text: '各风险等级违约率' },
            xAxis: { type: 'category', data: gdr.map(r => r.grade), axisLabel: { rotate: 15, fontSize: 10 } },
            yAxis: [{ type: 'value', name: '人数' }, { type: 'value', name: '违约率(%)' }],
            series: [
                { name: '人数', type: 'bar', data: gdr.map(r => r.count), itemStyle: { color: C.gradient, borderRadius: [4, 4, 0, 0] }, barMaxWidth: 28 },
                { name: '违约率', type: 'line', yAxisIndex: 1, data: gdr.map(r => r.default_rate), lineStyle: { color: C.red, width: 2.5 }, symbol: 'circle', symbolSize: 6, itemStyle: { color: C.red },
                    label: { show: true, formatter: p => p.value.toFixed(1) + '%', fontSize: 10 } }
            ]
        }));
    }
    makeTable($('tblSC'), d.scorecard_table, ['feature', 'bin', 'woe', 'coefficient', 'points', 'count', 'bad_rate']);
    setStatus(5, true);
}

/* ══════════════════════════════════
   P6 — 风险决策
   ══════════════════════════════════ */
async function assessRisk() {
    const res = await withLoading('评估客户风险...', '综合计算信用评分、风险等级和审批决策', 2000,
        () => post('/api/risk/assess', {
            age: +$('r_age').value, gender: +$('r_gender').value, education: +$('r_edu').value,
            monthly_income: +$('r_income').value, loan_amount: +$('r_loan').value,
            debt_to_income: +$('r_dti').value, credit_utilization: +$('r_cu').value,
            num_past_due_30: +$('r_pd30').value, num_past_due_60: +$('r_pd60').value,
            num_past_due_90: +$('r_pd90').value, recent_inquiry_count_6m: +$('r_inq').value
        }));
    if (res.code !== 0) { alert(res.msg); return; }
    show('riskResult');
    const d = res.data;
    // gauge
    const gc = echarts.init($('chartGauge'));
    gc.setOption({
        series: [{
            type: 'gauge', min: 300, max: 900, startAngle: 210, endAngle: -30,
            axisLine: { lineStyle: { width: 22, color: [[.17, '#991b1b'], [.25, '#dc2626'], [.33, '#ea580c'], [.42, '#f59e0b'], [.50, '#ca8a04'], [.58, '#65a30d'], [.67, '#16a34a'], [1, '#15803d']] } },
            axisTick: { length: 6, lineStyle: { color: 'auto', width: 1 } },
            splitLine: { length: 14, lineStyle: { color: 'auto', width: 2 } },
            axisLabel: { fontSize: 10, color: '#64748b', distance: 18 },
            pointer: { length: '55%', width: 5, itemStyle: { color: '#1e293b' } },
            detail: { formatter: '{value}', fontSize: 32, fontWeight: 700, color: C.blueDeep, offsetCenter: [0, '68%'] },
            title: { show: true, offsetCenter: [0, '88%'], fontSize: 13, color: '#64748b', fontWeight: 500 },
            data: [{ value: d.score, name: d.grade }]
        }]
    });
    // decision
    const dec = d.decision;
    const cls = dec === '拒绝' ? 'reject' : (dec === '人工审核' || dec === '有条件通过') ? 'review' : 'pass';
    const icon = dec === '拒绝' ? '🔴' : (dec === '通过' || dec === '优先通过') ? '🟢' : '🟡';
    $('decisionBox').innerHTML = '<div class="decision-box ' + cls + '"><h2>' + icon + ' 审批决策：' + dec + '</h2><p>' + d.suggestion + '</p>' +
        (d.max_amount > 0 ? '<p style="margin-top:10px;font-weight:600"><span style="color:var(--accent)">建议最高授信：</span>¥' + d.max_amount.toLocaleString() + '&nbsp;&nbsp;|&nbsp;&nbsp;<span style="color:var(--accent)">利率调整：</span>' + (d.interest_adj > 0 ? '+' : '') + d.interest_adj + '%</p>' : '') + '</div>';
    // factors
    let rf = '<h4>⚠️ 风险因素</h4>';
    if (d.risk_factors && d.risk_factors.length) d.risk_factors.forEach(f => rf += '<div class="factor-item">🔴 ' + f + '</div>');
    else rf += '<div class="factor-item">✅ 未发现明显风险因素</div>';
    $('riskFactors').innerHTML = rf;
    let pf = '<h4>✅ 正面因素</h4>';
    if (d.positive_factors && d.positive_factors.length) d.positive_factors.forEach(f => pf += '<div class="factor-item">🟢 ' + f + '</div>');
    else pf += '<div class="factor-item">ℹ️ 无特别突出的正面因素</div>';
    $('posFactors').innerHTML = pf;
    setStatus(6, true);
}

async function batchRisk() {
    const res = await withLoading('批量风险评估...', '对全部样本执行评分、分级和决策分析', 3000,
        () => post('/api/risk/batch'));
    if (res.code !== 0) { alert(res.msg); return; }
    show('batchResult');
    const d = res.data;
    $('batchMetrics').innerHTML =
        '<div class="metric-card"><div class="metric-value">' + d.total.toLocaleString() + '</div><div class="metric-label">总样本</div></div>' +
        '<div class="metric-card"><div class="metric-value">' + d.avg_score + '</div><div class="metric-label">平均评分</div></div>' +
        '<div class="metric-card"><div class="metric-value">' + d.std_score + '</div><div class="metric-label">标准差</div></div>' +
        '<div class="metric-card accent"><div class="metric-value">' + d.reject_rate + '%</div><div class="metric-label">拒绝率</div></div>';
    // pie
    const dd = d.decision_distribution;
    const decColors = { '拒绝': '#ef4444', '人工审核': '#f59e0b', '有条件通过': '#f97316', '通过': '#2b7de9', '优先通过': '#10b981' };
    const ddc = echarts.init($('chartDecDist'));
    ddc.setOption(merge({
        title: { text: '审批决策分布' },
        tooltip: { trigger: 'item' },
        series: [{
            type: 'pie', radius: ['40%', '70%'], center: ['50%', '55%'],
            itemStyle: { borderRadius: 5, borderColor: '#fff', borderWidth: 2 },
            label: { formatter: '{b}\n{d}%', fontSize: 11 },
            data: Object.keys(dd).map(k => ({ value: dd[k], name: k, itemStyle: { color: decColors[k] || '#94a3b8' } }))
        }]
    }));
    // grade
    if (d.grade_default_rates && d.grade_default_rates.length) {
        const gdr = d.grade_default_rates;
        const gc = echarts.init($('chartBatchGrade'));
        gc.setOption(merge({
            title: { text: '各等级违约率' },
            xAxis: { type: 'category', data: gdr.map(r => r.grade), axisLabel: { rotate: 15, fontSize: 10 } },
            yAxis: [{ type: 'value', name: '人数' }, { type: 'value', name: '违约率(%)' }],
            series: [
                { name: '人数', type: 'bar', data: gdr.map(r => r.count), itemStyle: { color: C.gradient, borderRadius: [4, 4, 0, 0] }, barMaxWidth: 28 },
                { name: '违约率', type: 'line', yAxisIndex: 1, data: gdr.map(r => r.default_rate), lineStyle: { color: C.red, width: 2.5 }, symbol: 'circle', symbolSize: 6, itemStyle: { color: C.red } }
            ]
        }));
    }
}

/* ═══ 一键全流程 ═══ */
async function autoRun() {
    const res = await withLoading('正在执行全流程...', '依次执行数据生成→预处理→特征工程→模型训练→评估→评分卡→风险决策', 8000,
        () => post('/api/pipeline/auto'));
    if (res.code !== 0) { alert(res.msg); return; }
    for (let i = 0; i <= 6; i++) setStatus(i, true);
    alert('✅ 全流程执行完成！\nAUC = ' + res.data.test_auc + '  |  KS = ' + res.data.ks + '  |  PSI = ' + res.data.psi);
}

/* ═══ Resize ═══ */
window.addEventListener('resize', () => {
    document.querySelectorAll('[_echarts_instance_]').forEach(el => {
        const ec = echarts.getInstanceByDom(el); if (ec) ec.resize();
    });
});
