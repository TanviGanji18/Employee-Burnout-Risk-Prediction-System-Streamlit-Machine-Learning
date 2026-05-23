import streamlit as st
import numpy as np
import pickle
import matplotlib.pyplot as plt
import pandas as pd

# -----------------------------
# Load model and scaler
# -----------------------------
model = pickle.load(open("model.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))

# -----------------------------
# UI Config
# -----------------------------
st.set_page_config(page_title="Burnout Predictor", layout="wide")

st.title("🧠 Employee Burnout Risk Prediction System")

st.sidebar.title("Navigation")
st.sidebar.info("Predict employee burnout and analyze work patterns")

# -----------------------------
# SESSION STATE (IMPORTANT)
# -----------------------------
if "prediction_done" not in st.session_state:
    st.session_state.prediction_done = False

# -----------------------------
# 2 TABS ONLY
# -----------------------------
tab1, tab2 = st.tabs(["📥 Input", "📊 Prediction & Dashboard"])

# -----------------------------
# TAB 1 → INPUT
# -----------------------------
with tab1:

    st.header("👤 Employee Info")

    employee_name = st.text_input("Employee Name")
    employee_id = st.text_input("Employee ID")
    department = st.selectbox("Department", ["HR", "IT", "Sales", "Finance"])

    st.header("📥 Work Details")

    col1, col2 = st.columns(2)

    with col1:
        day_type_label = st.selectbox("Day Type", ["Weekday", "Weekend"])
        work_hours = st.slider("Work Hours", 1.0, 16.0, 8.0)
        meetings_count = st.slider("Meetings", 0, 20, 5)
        screen_time_hours = st.slider("Screen Time", 1.0, 16.0, 6.0)

    with col2:
        after_hours_work = st.slider("After Hours Work", 0, 6, 1)
        breaks_taken = st.slider("Breaks", 0, 10, 2)
        sleep_hours = st.slider("Sleep Hours", 1.0, 10.0, 7.0)
        task_completion_rate = st.slider("Task Completion (%)", 0.0, 100.0, 75.0)

    if st.button("🚀 Predict Burnout Risk"):

        day_type = 0 if day_type_label == "Weekday" else 1

        workload_index = (work_hours + after_hours_work) / 2
        screen_fatigue = screen_time_hours / (breaks_taken + 1)
        meeting_stress = meetings_count * work_hours
        sleep_deficit = max(0, 8 - sleep_hours)
        productivity_gap = 100 - task_completion_rate
        work_life_imbalance = after_hours_work * sleep_deficit
        high_meeting_day = 1 if meetings_count > 6 else 0

        input_data = np.array([[ 
            day_type,
            work_hours,
            screen_time_hours,
            meetings_count,
            breaks_taken,
            after_hours_work,
            sleep_hours,
            task_completion_rate,
            workload_index,
            screen_fatigue,
            meeting_stress,
            sleep_deficit,
            productivity_gap,
            work_life_imbalance,
            high_meeting_day
        ]])

        input_scaled = scaler.transform(input_data)

        # Prediction
        prediction = model.predict(input_scaled)[0]

        if hasattr(model, "predict_proba"):
            probability = model.predict_proba(input_scaled)[0][1]
        else:
            probability = prediction

        # SAVE EVERYTHING
        st.session_state.prediction_done = True
        st.session_state.probability = probability
        st.session_state.inputs = {
            "work_hours": work_hours,
            "meetings": meetings_count,
            "sleep": sleep_hours,
            "after_hours": after_hours_work,
            "screen_time": screen_time_hours,
            "task_rate": task_completion_rate,
            "department": department,
            "name": employee_name,
            "id": employee_id,
            "workload_index": workload_index,
            "meeting_stress": meeting_stress,
            "sleep_deficit": sleep_deficit,
            "imbalance": work_life_imbalance
        }

        st.success("✅ Prediction done! 👉 Open 'Prediction & Dashboard' tab")

# -----------------------------
# TAB 2 → PREDICTION + DASHBOARD
# -----------------------------
with tab2:

    if st.session_state.prediction_done:

        prob = st.session_state.probability
        data = st.session_state.inputs

        # ---------------- RESULT ----------------
        st.subheader("📊 Prediction Result")
        st.metric("Burnout Score (%)", round(prob * 100, 2))

        if prob < 0.3:
            st.success("🟢 Low Burnout Risk")
        elif prob < 0.7:
            st.warning("🟡 Medium Burnout Risk")
        else:
            st.error("🔴 High Burnout Risk")

        # ---------------- ALERT ----------------
        if prob > 0.7:
            if st.button("📧 Send Alert to HR"):
                st.success("Alert sent (simulated)")

        # ---------------- SUMMARY ----------------
        st.subheader("📌 Summary")
        st.write(f"""
        Work Hours: {data['work_hours']}  
        Meetings: {data['meetings']}  
        Sleep: {data['sleep']}  
        After Hours: {data['after_hours']}
        """)

        # ---------------- INSIGHTS ----------------
        st.subheader("🧠 Smart Insights")

        insights = []

        if data["work_hours"] > 10:
            insights.append("⚠️ Overworking")
        if data["sleep"] < 6:
            insights.append("😴 Low sleep")
        if data["meetings"] > 8:
            insights.append("📅 Too many meetings")
        if data["screen_time"] > 10:
            insights.append("💻 High screen time")
        if data["after_hours"] > 2:
            insights.append("🌙 After-hours overload")
        if data["task_rate"] < 60:
            insights.append("📉 Productivity drop")

        if insights:
            for i in insights:
                st.warning(i)
        else:
            st.success("Healthy pattern")

        # ---------------- RECOMMENDATION ----------------
        st.subheader("💡 Recommendations")

        if prob > 0.7:
            st.write("Reduce workload, improve sleep, cut meetings")
        elif prob > 0.4:
            st.write("Maintain balance, monitor stress")
        else:
            st.write("Keep it up!")

        # ---------------- REPORT ----------------
        st.subheader("📄 Employee Report")

        st.write(f"Name: {data['name']}")
        st.write(f"ID: {data['id']}")

        report = f"""
Name: {data['name']}
ID: {data['id']}
Score: {round(prob*100,2)}%
"""
        st.download_button("📥 Download Report", report)

        # ---------------- DASHBOARD ----------------
        st.subheader("📊 Analytics")

        labels = ["Workload", "Stress", "Sleep Deficit", "Imbalance"]
        values = [
            data["workload_index"],
            data["meeting_stress"],
            data["sleep_deficit"],
            data["imbalance"]
        ]

        fig, ax = plt.subplots()
        ax.bar(labels, values)
        st.pyplot(fig)

    else:
        st.info("👉 First go to INPUT tab and click Predict")