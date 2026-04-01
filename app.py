import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import random
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

# -------------------- PAGE CONFIG --------------------
st.set_page_config(page_title="SmartOps AI Monitor", layout="wide")

st.markdown("## 🚀 SmartOps AI Monitor")
st.markdown("AI-powered system for real-time anomaly detection")
st.markdown("---")

# -------------------- SESSION STATE --------------------
if "history" not in st.session_state:
    st.session_state.history = []

if "alerts" not in st.session_state:
    st.session_state.alerts = []

# -------------------- INPUT PANEL --------------------
st.markdown("### 🔧 Input Panel")

col1, col2, col3 = st.columns(3)

with col1:
    cpu = st.slider("CPU (%)", 0, 100, 30)
with col2:
    memory = st.slider("Memory (%)", 0, 100, 40)
with col3:
    requests = st.slider("Requests", 50, 600, 100)

# buttons
colA, colB = st.columns(2)

with colA:
    if st.button("➕ Add Data"):
        st.session_state.history.append({
            "cpu_usage": cpu,
            "memory_usage": memory,
            "requests": requests
        })

with colB:
    if st.button("⚡ Simulate Live Data"):
        st.session_state.history.append({
            "cpu_usage": random.randint(20, 95),
            "memory_usage": random.randint(30, 90),
            "requests": random.randint(80, 600)
        })

st.markdown("---")

# -------------------- DATA PROCESSING --------------------
df = pd.DataFrame(st.session_state.history)

if not df.empty:

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(df)

    model = IsolationForest(contamination=0.15)
    df["anomaly"] = model.fit_predict(X_scaled)

    # -------------------- SYSTEM OVERVIEW --------------------
    st.markdown("### 📊 System Overview")

    col1, col2, col3 = st.columns(3)
    col1.metric("CPU Usage", f"{df.iloc[-1]['cpu_usage']}%")
    col2.metric("Memory Usage", f"{df.iloc[-1]['memory_usage']}%")
    col3.metric("Requests", df.iloc[-1]["requests"])

    # -------------------- ALERT --------------------
    st.markdown("### 🚨 Anomaly Status")

    latest = df.iloc[-1]["anomaly"]

    if latest == -1:
        st.error("⚠️ High Risk: Anomaly Detected!")
        st.session_state.alerts.append(df.iloc[-1].to_dict())
    else:
        st.success("✅ System Operating Normally")

    # -------------------- DATA TABLE --------------------
    st.markdown("### 📄 System Data")
    st.dataframe(df)

    # -------------------- ALERT HISTORY --------------------
    st.markdown("### 🚨 Alert History")
    if st.session_state.alerts:
        st.write(pd.DataFrame(st.session_state.alerts))
    else:
        st.info("No alerts yet")

    # -------------------- GRAPHS --------------------
    st.markdown("### 📈 System Trends")

    col1, col2, col3 = st.columns(3)

    with col1:
        fig1, ax1 = plt.subplots(figsize=(4,3))
        ax1.plot(df["cpu_usage"])
        ax1.scatter(df.index, df["cpu_usage"], c=df["anomaly"])
        ax1.set_title("CPU")
        st.pyplot(fig1)

    with col2:
        fig2, ax2 = plt.subplots(figsize=(4,3))
        ax2.plot(df["memory_usage"])
        ax2.scatter(df.index, df["memory_usage"], c=df["anomaly"])
        ax2.set_title("Memory")
        st.pyplot(fig2)

    with col3:
        fig3, ax3 = plt.subplots(figsize=(4,3))
        ax3.plot(df["requests"])
        ax3.scatter(df.index, df["requests"], c=df["anomaly"])
        ax3.set_title("Requests")
        st.pyplot(fig3)

    # -------------------- EXPORT --------------------
    st.markdown("### 📥 Export Data")
    csv = df.to_csv(index=False)
    st.download_button("Download Monitoring Report", csv, "smartops_data.csv")