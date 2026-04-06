import streamlit as st
import pandas as pd
import pickle
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

# ==============================
# Page Config
# ==============================
st.set_page_config(page_title="Fraud Detection", layout="wide")

st.title("💳 Financial Fraud Detection System")

# ==============================
# Load Model ONLY (NOT scaler)
# ==============================

@st.cache_resource
def load_model():
    model = pickle.load(open("model.pkl", "rb"))
    return model

model = load_model()

# ==============================
# Upload File
# ==============================

file = st.file_uploader("📂 Upload creditcard.csv", type=["csv"])

if file is not None:

    df = pd.read_csv(file)
    st.subheader("📊 Data Preview")
    st.write(df.head())

    original_df = df.copy()

    # ==============================
    # Handle target
    # ==============================

    if "Class" in df.columns:
        y_true = df["Class"]
        df = df.drop("Class", axis=1)
    else:
        y_true = None

    # ==============================
    # ✅ CORRECT PREPROCESSING (FINAL FIX)
    # ==============================

    # Scale ONLY Amount manually (same as training)
    scaler_amount = StandardScaler()
    df['Amount_scaled'] = scaler_amount.fit_transform(df[['Amount']])

    # Drop original columns
    df = df.drop(['Time', 'Amount'], axis=1)

    # Ensure correct column order
    expected_cols = ['V' + str(i) for i in range(1, 29)] + ['Amount_scaled']
    df = df[expected_cols]

    # Convert to numpy
    X_final = df.values

    # ==============================
    # Prediction
    # ==============================

    preds = model.predict(X_final)

    original_df["Prediction"] = ["Fraud" if p == -1 else "Normal" for p in preds]

    st.subheader("🔍 Results")
    st.write(original_df.head())

    # ==============================
    # Summary
    # ==============================

    fraud = (original_df["Prediction"] == "Fraud").sum()
    normal = (original_df["Prediction"] == "Normal").sum()

    col1, col2 = st.columns(2)
    col1.metric("🚨 Fraud", fraud)
    col2.metric("✅ Normal", normal)

    # ==============================
    # PCA Visualization
    # ==============================

    st.subheader("📉 Visualization")

    pca = PCA(n_components=2)
    pca_data = pca.fit_transform(X_final)

    fig, ax = plt.subplots()
    ax.scatter(
        pca_data[:, 0],
        pca_data[:, 1],
        c=[1 if p == "Fraud" else 0 for p in original_df["Prediction"]],
        alpha=0.5
    )
    st.pyplot(fig)

    # ==============================
    # Evaluation
    # ==============================

    if y_true is not None:
        from sklearn.metrics import classification_report, confusion_matrix

        st.subheader("📊 Evaluation")

        y_pred = [1 if p == "Fraud" else 0 for p in original_df["Prediction"]]

        st.text(classification_report(y_true, y_pred))
        st.write(confusion_matrix(y_true, y_pred))

else:
    st.info("Upload creditcard.csv")