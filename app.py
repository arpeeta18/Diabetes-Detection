import streamlit as st
import pandas as pd
import numpy as np
from io import StringIO
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import matplotlib.pyplot as plt
import os

st.set_page_config(page_title="Diabetes Detection", page_icon="🩺", layout="centered")

st.title("🩺 Diabetes Detection — Streamlit App")
st.write("Predict the likelihood of diabetes using the Pima Indians Diabetes dataset.")

@st.cache_data
def load_data(path: str) -> pd.DataFrame:
    if not os.path.exists(path):
        st.stop()
    df = pd.read_csv(path)
    return df

DATA_PATH = os.path.join("data", "diabetes.csv")
df = load_data(DATA_PATH)

st.subheader("Dataset Preview")
st.dataframe(df.head())

# Prepare data
X = df.drop(columns="Outcome")
y = df["Outcome"]

# Train-test split and scaling
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y if y.nunique()==2 else None)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Train model
model = LogisticRegression(max_iter=1000)
model.fit(X_train_scaled, y_train)
y_pred = model.predict(X_test_scaled)
acc = accuracy_score(y_test, y_pred)

st.markdown(f"**Model Accuracy:** {acc*100:.2f}%")

# EDA: correlation heatmap (matplotlib only, no seaborn, single plot)
st.subheader("Correlation Heatmap")
fig, ax = plt.subplots()
corr = df.corr(numeric_only=True)
cax = ax.matshow(corr.values)
fig.colorbar(cax)
ax.set_xticks(range(len(corr.columns)))
ax.set_yticks(range(len(corr.columns)))
ax.set_xticklabels(corr.columns, rotation=90)
ax.set_yticklabels(corr.columns)
st.pyplot(fig)

st.subheader("Single Prediction")
with st.form("single_pred_form"):
    c1, c2 = st.columns(2)
    with c1:
        pregnancies = st.number_input("Pregnancies", min_value=0, max_value=20, value=1)
        glucose = st.number_input("Glucose", min_value=0, max_value=300, value=100)
        bp = st.number_input("Blood Pressure", min_value=0, max_value=200, value=70)
        skin = st.number_input("Skin Thickness", min_value=0, max_value=100, value=20)
    with c2:
        insulin = st.number_input("Insulin", min_value=0, max_value=900, value=80)
        bmi = st.number_input("BMI", min_value=0.0, max_value=70.0, value=25.0, step=0.1)
        dpf = st.number_input("Diabetes Pedigree Function", min_value=0.0, max_value=3.0, value=0.5, step=0.01)
        age = st.number_input("Age", min_value=0, max_value=120, value=30)

    submitted = st.form_submit_button("Predict")
    if submitted:
        row = np.array([[pregnancies, glucose, bp, skin, insulin, bmi, dpf, age]])
        row_scaled = scaler.transform(row)
        pred = model.predict(row_scaled)[0]
        proba = model.predict_proba(row_scaled)[0][1]
        if pred == 1:
            st.error(f"⚠️ Likely diabetic (probability {proba*100:.1f}%).")
        else:
            st.success(f"✅ Not likely diabetic (probability {proba*100:.1f}%).")

st.subheader("Batch Prediction (CSV Upload)")
st.write("Upload a CSV with the following columns: `Pregnancies,Glucose,BloodPressure,SkinThickness,Insulin,BMI,DiabetesPedigreeFunction,Age`")
uploaded = st.file_uploader("Choose CSV file", type=["csv"])
if uploaded is not None:
    try:
        udf = pd.read_csv(uploaded)
        missing = [c for c in X.columns if c not in udf.columns]
        if missing:
            st.error(f"Missing required columns: {missing}")
        else:
            udf_scaled = scaler.transform(udf[X.columns])
            preds = model.predict(udf_scaled)
            probs = model.predict_proba(udf_scaled)[:, 1]
            out = udf.copy()
            out["Prediction"] = preds
            out["Probability"] = probs
            st.success("Batch prediction completed.")
            st.dataframe(out.head())
            csv = out.to_csv(index=False).encode("utf-8")
            st.download_button("Download Predictions CSV", data=csv, file_name="batch_predictions.csv", mime="text/csv")
    except Exception as e:
        st.error(f"Failed to process file: {e}")