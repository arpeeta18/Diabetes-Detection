# Diabetes Detection — Streamlit Web App

A simple web-based app for predicting diabetes using the Pima Indians Diabetes dataset.

## Quick Start

1. **Create and activate a virtual environment (recommended):**
   ```bash
   python -m venv .venv
   # Windows
   .venv\Scripts\activate
   # macOS/Linux
   source .venv/bin/activate
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the app:**
   ```bash
   streamlit run app.py
   ```

4. **Open in your browser:**
   Usually at http://localhost:8501

## Dataset

- This project includes a *small sample* of the Pima Indians Diabetes dataset at `data/diabetes.csv` for an immediate run.
- For better performance, replace it with the full dataset (768 rows, same columns) and keep the filename as `data/diabetes.csv`.

## Features
- Interactive form inputs for single-patient prediction
- Batch prediction via CSV upload
- Basic EDA (data preview, metrics, correlation heatmap)
- Model retrains each run using Logistic Regression with feature scaling

## Notes
- If you replace the dataset, ensure the columns match exactly.
- The small sample is only for demonstration; scores will improve with the full dataset.