import streamlit as st
import pandas as pd
import joblib
import plotly.express as px
import plotly.graph_objects as go

st.set_page_config(page_title="Customer Churn Prediction", page_icon="🛒", layout="wide")

BLUE, RED, GREEN, NAVY = "#2E75B6", "#E84545", "#2BA876", "#16324F"

# ---------- สไตล์ ----------
st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Prompt:wght@300;400;500;600;700&display=swap');
html, body, [class*="css"], .stMarkdown, button, input, label {{ font-family: 'Prompt', sans-serif !important; }}
.block-container {{ padding-top: 1.5rem; max-width: 1200px; }}

.hero {{
  background: linear-gradient(120deg, {NAVY} 0%, {BLUE} 100%);
  border-radius: 20px; padding: 32px 36px; color: #fff; margin-bottom: 18px;
  box-shadow: 0 8px 24px rgba(46,117,182,.25);
}}
.hero h1 {{ margin: 0; font-size: 2rem; font-weight: 700; color:#fff; }}
.hero p  {{ margin: 6px 0 0; opacity: .9; font-weight: 300; font-size: 1rem; }}
.chip {{ display:inline-block; background:rgba(255,255,255,.18); padding:4px 12px;
        border-radius:999px; font-size:.8rem; margin: 12px 8px 0 0; }}

/* แท็บแบบแคปซูล */
.stTabs [data-baseweb="tab-list"] {{ gap: 8px; border-bottom: none; }}
.stTabs [data-baseweb="tab"] {{
  background: #EEF3F9; border-radius: 999px; padding: 8px 22px; height: auto;
  color: {NAVY}; font-weight: 500; border: none;
}}
.stTabs [aria-selected="true"] {{ background: {BLUE}; color: #fff !important; }}
.stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"] {{ display:none; }}

/* การ์ด */
.card {{ background:#fff; border-radius:16px; padding:18px 22px; color:{NAVY};
        border:1px solid #E3EAF3; box-shadow:0 2px 10px rgba(22,50,79,.06); }}
.card .label {{ font-size:.85rem; color:#6B7C93; }}
.card .value {{ font-size:1.8rem; font-weight:700; line-height:1.2; }}
.risk-high {{ border-left: 6px solid {RED}; }}
.risk-low  {{ border-left: 6px solid {GREEN}; }}
.section-title {{ color:{BLUE}; font-weight:600; margin: 4px 0 10px; }}

div.stButton > button[kind="primary"] {{
  background: linear-gradient(120deg, {BLUE}, {NAVY}); border: none; border-radius: 12px;
  padding: 10px 28px; font-weight: 600; color:#fff;
}}
.footer {{ text-align:center; color:#8896A8; font-size:.8rem; margin-top:30px; }}
</style>
""", unsafe_allow_html=True)

# ---------- โหลดโมเดล ----------
@st.cache_resource
def load():
    return joblib.load("churn_artifacts.joblib")

A = load()
model, scaler, columns = A["model"], A["scaler"], A["columns"]
num_def, cat_opt = A["num_defaults"], A["cat_options"]

def build_features(raw: dict) -> pd.DataFrame:
    d = dict(raw)
    d["OrderCount_per_Tenure"] = d["OrderCount"] / (d["Tenure"] + 1)
    d["WarehouseToHome_per_HourSpend"] = d["WarehouseToHome"] / (d["HourSpendOnApp"] + 1)
    d["poly_Tenure"] = d["Tenure"]
    d["poly_Tenure_sq"] = d["Tenure"] ** 2
    d["Tenure_Satisfaction"] = d["Tenure"] * d["SatisfactionScore"]
    d["poly_Tenure_OrderCount"] = d["Tenure"] * d["OrderCount"]
    d["poly_Tenure_SatisfactionScore"] = d["Tenure"] * d["SatisfactionScore"]
    for c in cat_opt:
        d[f"{c}_{d.pop(c)}"] = 1
    row = pd.DataFrame([d]).reindex(columns=columns, fill_value=0)
    return pd.DataFrame(scaler.transform(row), columns=columns)

def gauge(p):
    color = RED if p >= 0.5 else GREEN
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=p * 100,
        number={"suffix": "%", "font": {"size": 44, "color": NAVY}},
        gauge={"axis": {"range": [0, 100]}, "bar": {"color": color, "thickness": 0.3},
               "bgcolor": "#F2F5F9", "borderwidth": 0,
               "steps": [{"range": [0, 30], "color": "#DDF3EA"},
                         {"range": [30, 60], "color": "#FFF1D6"},
                         {"range": [60, 100], "color": "#FBE0E0"}]}))
    fig.update_layout(height=260, margin=dict(l=20, r=20, t=20, b=0), paper_bgcolor="rgba(0,0,0,0)")
    return fig

# ---------- หัวเว็บ ----------
st.markdown("""
<div class="hero">
  <h1>🛒 Customer Churn Prediction</h1>
  <p>ระบบทำนายโอกาสที่ลูกค้า E-Commerce จะเลิกใช้บริการ ด้วย Random Forest</p>
  <span class="chip">5,597 ลูกค้า</span><span class="chip">33 ตัวแปร</span><span class="chip">ROC AUC ≈ 0.996</span>
</div>
""", unsafe_allow_html=True)

tab1, tab2, tab3 = st.tabs(["🔮 ทำนายลูกค้า", "📊 เปรียบเทียบโมเดล", "🔑 ปัจจัยสำคัญ"])

# ---------- Tab 1 ----------
with tab1:
    left, right = st.columns([1.5, 1], gap="large")
    raw = {}
    with left:
        st.markdown('<div class="section-title">ข้อมูลลูกค้า</div>', unsafe_allow_html=True)
        with st.expander("🧾 พฤติกรรมการซื้อ", expanded=True):
            a, b = st.columns(2)
            raw["Tenure"] = a.number_input("Tenure (เดือน)", 0, 60, int(num_def["Tenure"]))
            raw["OrderCount"] = b.number_input("OrderCount", 0, 50, int(num_def["OrderCount"]))
            raw["DaySinceLastOrder"] = a.number_input("DaySinceLastOrder", 0, 60, int(num_def["DaySinceLastOrder"]))
            raw["CashbackAmount"] = b.number_input("CashbackAmount", 0.0, 500.0, float(num_def["CashbackAmount"]))
            raw["CouponUsed"] = a.number_input("CouponUsed", 0, 30, int(num_def["CouponUsed"]))
            raw["OrderAmountHikeFromlastYear"] = b.number_input("OrderAmountHikeFromlastYear", 0.0, 40.0, float(num_def["OrderAmountHikeFromlastYear"]))
        with st.expander("😊 ความพึงพอใจ & การใช้แอป", expanded=True):
            a, b = st.columns(2)
            raw["SatisfactionScore"] = a.slider("SatisfactionScore", 1, 5, int(num_def["SatisfactionScore"]))
            raw["Complain"] = int(b.toggle("เคยร้องเรียน (Complain)"))
            raw["HourSpendOnApp"] = a.number_input("HourSpendOnApp", 0.0, 10.0, float(num_def["HourSpendOnApp"]))
            raw["NumberOfDeviceRegistered"] = b.number_input("NumberOfDeviceRegistered", 1, 10, int(num_def["NumberOfDeviceRegistered"]))
        with st.expander("📍 ข้อมูลทั่วไป", expanded=False):
            a, b = st.columns(2)
            raw["WarehouseToHome"] = a.number_input("WarehouseToHome", 1, 150, int(num_def["WarehouseToHome"]))
            raw["NumberOfAddress"] = b.number_input("NumberOfAddress", 1, 25, int(num_def["NumberOfAddress"]))
            raw["CityTier"] = a.selectbox("CityTier", [1, 2, 3], index=0)
            for i, (c, opts) in enumerate(cat_opt.items()):
                raw[c] = (b if i % 2 == 0 else a).selectbox(c, opts)
        go_btn = st.button("🔮 ทำนายเลย", type="primary", width="stretch")

    with right:
        st.markdown('<div class="section-title">ผลการทำนาย</div>', unsafe_allow_html=True)
        if go_btn:
            p = float(model.predict_proba(build_features(raw))[0, 1])
            st.plotly_chart(gauge(p), width="stretch")
            if p >= 0.5:
                st.markdown(f'<div class="card risk-high"><div class="label">ระดับความเสี่ยง</div>'
                            f'<div class="value" style="color:{RED}">เสี่ยงสูง</div>'
                            f'<div class="label">ควรมีโปรโมชันหรือติดต่อลูกค้าเพื่อรักษาไว้</div></div>', unsafe_allow_html=True)
            else:
                st.markdown(f'<div class="card risk-low"><div class="label">ระดับความเสี่ยง</div>'
                            f'<div class="value" style="color:{GREEN}">เสี่ยงต่ำ</div>'
                            f'<div class="label">ลูกค้ากลุ่มนี้มีแนวโน้มอยู่ต่อ</div></div>', unsafe_allow_html=True)
        else:
            st.markdown('<div class="card"><div class="label">ยังไม่มีผลการทำนาย</div>'
                        '<div class="value">กรอกข้อมูลทางซ้าย<br>แล้วกด "ทำนายเลย"</div></div>', unsafe_allow_html=True)

# ---------- Tab 2 ----------
with tab2:
    res = pd.DataFrame({
        "Model": ["Logistic Regression", "Decision Tree", "Random Forest", "XGBoost", "LightGBM"],
        "Accuracy": [0.80, 0.95, 0.98, 0.99, 0.97],
        "Precision": [0.45, 0.83, 0.94, 0.97, 0.90],
        "Recall": [0.82, 0.88, 0.93, 0.97, 0.89],
        "F1": [0.58, 0.85, 0.93, 0.97, 0.90],
        "ROC AUC": [0.8941, 0.9209, 0.9961, 0.9985, 0.9942],
    })
    best = res.loc[res["ROC AUC"].idxmax()]
    k1, k2, k3, k4 = st.columns(4)
    for col, label, val in [(k1, "โมเดลที่ดีที่สุด", best["Model"]), (k2, "ROC AUC", f'{best["ROC AUC"]:.4f}'),
                            (k3, "F1-Score", f'{best["F1"]:.2f}'), (k4, "Recall", f'{best["Recall"]:.2f}')]:
        col.markdown(f'<div class="card"><div class="label">{label}</div><div class="value">{val}</div></div>', unsafe_allow_html=True)

    st.write("")
    st.markdown('<div class="section-title">เปรียบเทียบทุกเมตริก</div>', unsafe_allow_html=True)
    long = res.melt("Model", var_name="Metric", value_name="Score")
    fig = px.bar(long, x="Model", y="Score", color="Metric", barmode="group",
                 color_discrete_sequence=["#16324F", "#2E75B6", "#6BAED6", "#9ECAE1", "#E84545"])
    fig.update_layout(height=420, plot_bgcolor="rgba(0,0,0,0)", legend_title_text="",
                      yaxis_range=[0, 1.05], margin=dict(t=10))
    st.plotly_chart(fig, width="stretch")

    st.dataframe(res, hide_index=True, width="stretch", column_config={
        "ROC AUC": st.column_config.ProgressColumn("ROC AUC", min_value=0.8, max_value=1.0, format="%.4f"),
        "F1": st.column_config.ProgressColumn("F1", min_value=0, max_value=1, format="%.2f"),
    })

# ---------- Tab 3 ----------
with tab3:
    st.markdown('<div class="section-title">Top 15 ตัวแปรที่มีผลต่อการทำนาย</div>', unsafe_allow_html=True)
    imp = pd.Series(model.feature_importances_, index=columns).sort_values().tail(15)
    fig = px.bar(imp, orientation="h", color=imp.values,
                 color_continuous_scale=["#BFD9EE", BLUE, NAVY],
                 labels={"value": "Importance", "index": ""})
    fig.update_layout(height=520, coloraxis_showscale=False, plot_bgcolor="rgba(0,0,0,0)", margin=dict(t=10))
    st.plotly_chart(fig, width="stretch")
    st.caption("ยิ่งแท่งยาว ตัวแปรนั้นยิ่งมีอิทธิพลต่อการตัดสินใจของโมเดลมาก")

st.markdown('<div class="footer">Customer Churn Prediction · Random Forest · สร้างด้วย Streamlit</div>', unsafe_allow_html=True)
