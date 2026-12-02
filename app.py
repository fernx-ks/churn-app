import streamlit as st
import pandas as pd
import joblib
import plotly.express as px

st.set_page_config(page_title="Customer Churn Prediction", layout="wide")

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

tab1, tab2, tab3 = st.tabs(["🔮 ทำนายลูกค้า", "📊 เปรียบเทียบโมเดล", "🔑 ปัจจัยสำคัญ"])

with tab1:
    st.header("ทำนายโอกาส Churn รายลูกค้า")
    c1, c2, c3 = st.columns(3)
    raw = {}
    with c1:
        raw["Tenure"] = st.number_input("Tenure (เดือน)", 0, 60, int(num_def["Tenure"]))
        raw["OrderCount"] = st.number_input("OrderCount", 0, 50, int(num_def["OrderCount"]))
        raw["DaySinceLastOrder"] = st.number_input("DaySinceLastOrder", 0, 60, int(num_def["DaySinceLastOrder"]))
        raw["CashbackAmount"] = st.number_input("CashbackAmount", 0.0, 500.0, float(num_def["CashbackAmount"]))
        raw["CouponUsed"] = st.number_input("CouponUsed", 0, 30, int(num_def["CouponUsed"]))
    with c2:
        raw["SatisfactionScore"] = st.slider("SatisfactionScore", 1, 5, int(num_def["SatisfactionScore"]))
        raw["Complain"] = int(st.checkbox("เคยร้องเรียน (Complain)"))
        raw["WarehouseToHome"] = st.number_input("WarehouseToHome", 1, 150, int(num_def["WarehouseToHome"]))
        raw["HourSpendOnApp"] = st.number_input("HourSpendOnApp", 0.0, 10.0, float(num_def["HourSpendOnApp"]))
        raw["OrderAmountHikeFromlastYear"] = st.number_input("OrderAmountHikeFromlastYear", 0.0, 40.0, float(num_def["OrderAmountHikeFromlastYear"]))
    with c3:
        raw["NumberOfDeviceRegistered"] = st.number_input("NumberOfDeviceRegistered", 1, 10, int(num_def["NumberOfDeviceRegistered"]))
        raw["NumberOfAddress"] = st.number_input("NumberOfAddress", 1, 25, int(num_def["NumberOfAddress"]))
        raw["CityTier"] = st.selectbox("CityTier", [1, 2, 3], index=0)
        for c, opts in cat_opt.items():
            raw[c] = st.selectbox(c, opts)

    if st.button("ทำนาย", type="primary"):
        p = model.predict_proba(build_features(raw))[0, 1]
        st.metric("โอกาส Churn", f"{p*100:.1f}%")
        st.progress(float(p))
        if p >= 0.5:
            st.error("เสี่ยง Churn สูง")
        else:
            st.success("เสี่ยง Churn ต่ำ")

with tab2:
    st.header("เปรียบเทียบโมเดล (Test set 1,120 แถว)")
    res = pd.DataFrame({
        "Model": ["Logistic Regression","Decision Tree","Random Forest","XGBoost","LightGBM"],
        "Accuracy": [0.80,0.95,0.98,0.99,0.97],
        "Precision":[0.45,0.83,0.94,0.97,0.90],
        "Recall":   [0.82,0.88,0.93,0.97,0.89],
        "F1":       [0.58,0.85,0.93,0.97,0.90],
        "ROC AUC":  [0.8941,0.9209,0.9961,0.9985,0.9942],
    })
    st.dataframe(res, use_container_width=True)
    st.plotly_chart(px.bar(res.melt("Model"), x="Model", y="value", color="variable", barmode="group"), use_container_width=True)

with tab3:
    st.header("ความสำคัญของตัวแปร (Random Forest)")
    imp = pd.Series(model.feature_importances_, index=columns).sort_values().tail(15)
    st.plotly_chart(px.bar(imp, orientation="h", labels={"value":"importance","index":"feature"}), use_container_width=True)
