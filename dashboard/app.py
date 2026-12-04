"""
金融风控智能决策系统 - Streamlit 看板
================================================
两个标签页：
  1. 信用风险评分：输入借款人信息 -> 实时输出违约概率 + SHAP 理由
  2. 反洗钱监控：加载测试集，可调阈值 -> 看误报/漏报如何此消彼长

运行：
  cd D:\\fintech-risk-system
  streamlit run dashboard/app.py
浏览器自动打开 http://localhost:8501
"""

from pathlib import Path
import pandas as pd
import numpy as np
import streamlit as st
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[1]
st.set_page_config(page_title="金融风控决策系统", page_icon="🛡️", layout="wide")


@st.cache_resource
def load_credit_model():
    m = XGBClassifier()
    m.load_model(str(ROOT / "models" / "credit_model.json"))
    return m


@st.cache_data
def load_credit_cols():
    # 用训练数据的列顺序对齐输入（比依赖模型属性更稳）
    # 坑：必须去掉目标列 Default Status，否则比模型多一列 -> feature_names mismatch 报错
    cols = pd.read_csv(ROOT / "data" / "processed" / "credit_clean.csv", nrows=0).columns.tolist()
    return [c for c in cols if c != "Default Status"]


@st.cache_data
def load_aml():
    df = pd.read_csv(ROOT / "data" / "processed" / "aml_clean.csv")
    m = XGBClassifier()
    m.load_model(str(ROOT / "models" / "aml_model.json"))
    # 用同样的切分方式拿测试集（保证和训练时一致）
    from sklearn.model_selection import train_test_split
    X = df.drop(columns=["is_suspicious"])
    y = df["is_suspicious"]
    _, X_te, _, y_te = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    proba = m.predict_proba(X_te)[:, 1]
    return X_te, y_te.values, proba


st.title("金融风控智能决策系统")
st.caption("信用风险评分 · 反洗钱交易监控 · 贷前贷后一体化")

tab1, tab2 = st.tabs(["📊 信用风险评分", "🚨 反洗钱交易监控"])

# ==================== 标签页 1：信用评分 ====================
with tab1:
    st.header("信用风险评分")
    st.markdown("输入借款人信息，模型实时给出违约概率。这是**贷前**环节。")

    col1, col2 = st.columns(2)
    with col1:
        age = st.slider("年龄", 18, 70, 30)
        income = st.number_input("年收入 (元)", 5000, 2000000, 50000, step=5000)
        loan_amt = st.number_input("贷款金额 (元)", 1000, 35000, 8000, step=500)
        interest = st.slider("贷款利率 (%)", 5.0, 25.0, 10.0, 0.1)
        lti = st.slider("贷收比", 0.0, 2.0, 0.2, 0.01)
    with col2:
        home = st.selectbox("房产情况", ["RENT", "MORTGAGE", "OWN"])
        grade = st.selectbox("贷款等级", list("ABCDEFG"))
        purpose = st.selectbox("贷款用途", ["EDUCATION", "MEDICAL", "VENTURE", "PERSONAL", "DEBT_CONSOLIDATION", "HOME_IMPROVEMENT"])
        prev_default = st.selectbox("历史违约", ["No", "Yes"])
        emp_len = st.slider("工龄 (年)", 0.0, 30.0, 5.0, 0.5)

    if st.button("预测违约概率", type="primary"):
        model = load_credit_model()
        cols = load_credit_cols()
        # 构造一行输入，列顺序必须与训练一致
        row = pd.DataFrame(0, index=[0], columns=cols)
        row["Age"] = age
        row["Annual Income_log"] = np.log1p(income)
        row["Loan Amount_log"] = np.log1p(loan_amt)
        row["Interest Rate"] = interest
        row["Loan % of Income"] = lti
        row["Employment Length (Years)"] = emp_len
        row["Credit History Length (Years)"] = 5
        # one-hot 字段
        for c in cols:
            if c.startswith("Home Ownership_"):
                row[c] = 1 if c == f"Home Ownership_{home}" else 0
            elif c.startswith("Loan Grade_"):
                row[c] = 1 if c == f"Loan Grade_{grade}" else 0
            elif c.startswith("Loan Purpose_"):
                row[c] = 1 if c == f"Loan Purpose_{purpose}" else 0
            elif c.startswith("Previous Default_"):
                row[c] = 1 if c == f"Previous Default_{prev_default}" else 0

        proba = model.predict_proba(row[cols])[0][1]
        st.markdown(f"### 违约概率：**{proba:.1%}**")
        if proba >= 0.5:
            st.error("判定：高风险 → 建议拒绝或提高利率")
        elif proba >= 0.3:
            st.warning("判定：中风险 → 建议人工复核")
        else:
            st.success("判定：低风险 → 建议通过")

        # SHAP 理由（简化版：用特征重要性 + 该样本的值解释）
        st.markdown("**主要参考因素**（模型认为最关键的字段）：")
        imp = pd.Series(model.feature_importances_, index=cols).sort_values(ascending=False)
        for name, val in imp.head(5).items():
            st.write(f"- {name}: 权重 {val:.3f}")

# ==================== 标签页 2：AML 监控 ====================
with tab2:
    st.header("反洗钱交易监控")
    st.markdown("这是**贷中贷后**环节。拖动阈值滑块，观察误报与漏报如何此消彼长。")

    X_te, y_te, proba = load_aml()
    st.info(f"测试集 {len(y_te):,} 笔交易，其中可疑 {int(y_te.sum())} 笔（下采样后比例 {y_te.mean():.1%}）")

    threshold = st.slider("报警阈值", 0.1, 0.9, 0.5, 0.05,
                          help="阈值越低，越多交易被报警：抓到的可疑多，但误报也多")

    pred = (proba >= threshold).astype(int)
    tp = int(((pred == 1) & (y_te == 1)).sum())   # 抓对
    fp = int(((pred == 1) & (y_te == 0)).sum())   # 误报
    fn = int(((pred == 0) & (y_te == 1)).sum())   # 漏报
    recall = tp / (tp + fn) if tp + fn else 0
    precision = tp / (tp + fp) if tp + fp else 0

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("报警数", tp + fp)
    c2.metric("抓到可疑 (TP)", tp)
    c3.metric("误报 (FP)", fp)
    c4.metric("漏报 (FN)", fn)

    c5, c6 = st.columns(2)
    c5.metric("召回率", f"{recall:.1%}")
    c6.metric("精确率", f"{precision:.1%}")

    st.markdown("**可视化的权衡**：调低阈值 → 召回上升、误报上升；调高阈值 → 反过来。")
    chart_data = pd.DataFrame({
        "阈值": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9],
    })
    rows = []
    for t in chart_data["阈值"]:
        p = (proba >= t).astype(int)
        tp_ = int(((p == 1) & (y_te == 1)).sum())
        fp_ = int(((p == 1) & (y_te == 0)).sum())
        fn_ = int(((p == 0) & (y_te == 1)).sum())
        rows.append({"阈值": t, "召回率": tp_ / (tp_ + fn_) if tp_ + fn_ else 0,
                     "精确率": tp_ / (tp_ + fp_) if tp_ + fp_ else 0})
    st.line_chart(pd.DataFrame(rows).set_index("阈值"))

    # 展示被报警的交易明细
    st.markdown("### 高风险交易样例（模型最可疑的 10 笔）")
    top_idx = np.argsort(proba)[-10:][::-1]
    # one-hot 后原始 channel 列已不存在，选几个仍然保留的数值列展示
    show_cols = [c for c in ["amount", "hour", "dow", "balance_before",
                             "velocity_features.txn_count_24h", "velocity_features.amount_zscore"]
                 if c in X_te.columns]
    show = X_te.iloc[top_idx][show_cols].copy()
    show["可疑概率"] = proba[top_idx].round(3)
    show["真实标签"] = y_te[top_idx]
    st.dataframe(show.reset_index(drop=True))
