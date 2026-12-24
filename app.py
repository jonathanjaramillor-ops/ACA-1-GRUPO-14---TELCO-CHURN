import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from xgboost import XGBClassifier
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, Input

st.set_page_config(page_title="Predicción de Churn - Telco", page_icon="📊", layout="wide")

@st.cache_resource
def entrenar_modelos():
    url = "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv"
    df = pd.read_csv(url)
    df.drop(columns=["customerID"], inplace=True)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0)
    df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})

    df["AvgMonthlySpend"] = df["TotalCharges"] / (df["tenure"] + 1)
    servicios = [
        "PhoneService", "MultipleLines", "OnlineSecurity", "OnlineBackup",
        "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies"
    ]
    df["TotalServices"] = df[servicios].apply(lambda row: sum(row == "Yes"), axis=1)

    X = df.drop(columns=["Churn"])
    y = df["Churn"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    num_cols = X.select_dtypes(include=["int64", "float64"]).columns.tolist()
    cat_cols = X.select_dtypes(include=["object"]).columns.tolist()

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols)
        ]
    )

    X_train_proc = preprocessor.fit_transform(X_train)
    X_test_proc = preprocessor.transform(X_test)

    # Modelo 1: Regresión Logística
    log_model = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)
    log_model.fit(X_train_proc, y_train)

    # Modelo 2: XGBoost
    scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()
    xgb_model = XGBClassifier(
        n_estimators=150, max_depth=4, learning_rate=0.05,
        scale_pos_weight=scale_pos_weight, random_state=42, eval_metric="logloss"
    )
    xgb_model.fit(X_train_proc, y_train)

    # Modelo 3: Red Neuronal (MLP)
    tf.random.set_seed(42)
    mlp_model = Sequential([
        Input(shape=(X_train_proc.shape[1],)),
        Dense(64, activation="relu"),
        Dropout(0.3),
        Dense(32, activation="relu"),
        Dropout(0.2),
        Dense(1, activation="sigmoid")
    ])
    mlp_model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
    mlp_model.fit(X_train_proc, y_train, validation_split=0.2, epochs=25, batch_size=32, verbose=0)

    # Métricas comparativas
    def evaluar(nombre, y_true, y_prob):
        y_pred = (y_prob >= 0.5).astype(int)
        return {
            "Modelo": nombre,
            "Accuracy": round(accuracy_score(y_true, y_pred), 4),
            "Precision": round(precision_score(y_true, y_pred), 4),
            "Recall": round(recall_score(y_true, y_pred), 4),
            "F1-Score": round(f1_score(y_true, y_pred), 4),
            "ROC-AUC": round(roc_auc_score(y_true, y_prob), 4)
        }

    metricas = pd.DataFrame([
        evaluar("Regresión Logística", y_test, log_model.predict_proba(X_test_proc)[:, 1]),
        evaluar("XGBoost", y_test, xgb_model.predict_proba(X_test_proc)[:, 1]),
        evaluar("Red Neuronal (MLP)", y_test, mlp_model.predict(X_test_proc, verbose=0).ravel())
    ])

    return preprocessor, log_model, xgb_model, mlp_model, metricas

with st.spinner("Cargando y preparando los 3 modelos de Machine Learning..."):
    preprocessor, log_model, xgb_model, mlp_model, metricas = entrenar_modelos()

st.title("📊 Simulador de Fuga de Clientes (Telco Customer Churn)")
st.markdown("**ACA 1 - Aprendizaje Automático (CUN)** | Comparativa en tiempo real de 3 modelos: Regresión Logística, XGBoost y Red Neuronal (MLP).")

tab1, tab2 = st.tabs(["🔮 Simulador Interactivo", "📈 Comparativa de Modelos"])

with tab1:
    st.sidebar.header("Perfil del Cliente")

    gender = st.sidebar.selectbox("Género", ["Female", "Male"])
    senior = st.sidebar.selectbox("¿Es adulto mayor?", [0, 1], format_func=lambda x: "Sí" if x == 1 else "No")
    partner = st.sidebar.selectbox("¿Tiene pareja?", ["Yes", "No"])
    dependents = st.sidebar.selectbox("¿Tiene dependientes?", ["Yes", "No"])
    tenure = st.sidebar.slider("Antigüedad (meses)", 0, 72, 12)

    st.sidebar.subheader("Servicios Contratados")
    phone = st.sidebar.selectbox("Servicio Telefónico", ["Yes", "No"])
    multiple = st.sidebar.selectbox("Múltiples Líneas", ["No", "Yes", "No phone service"])
    internet = st.sidebar.selectbox("Tipo de Internet", ["Fiber optic", "DSL", "No"])
    security = st.sidebar.selectbox("Seguridad en Línea", ["No", "Yes", "No internet service"])
    backup = st.sidebar.selectbox("Respaldo en Línea", ["No", "Yes", "No internet service"])
    protection = st.sidebar.selectbox("Protección de Dispositivo", ["No", "Yes", "No internet service"])
    tech = st.sidebar.selectbox("Soporte Técnico", ["No", "Yes", "No internet service"])
    tv = st.sidebar.selectbox("Streaming TV", ["No", "Yes", "No internet service"])
    movies = st.sidebar.selectbox("Streaming Películas", ["No", "Yes", "No internet service"])

    st.sidebar.subheader("Facturación y Contrato")
    contract = st.sidebar.selectbox("Tipo de Contrato", ["Month-to-month", "One year", "Two year"])
    paperless = st.sidebar.selectbox("Factura Electrónica", ["Yes", "No"])
    payment = st.sidebar.selectbox(
        "Método de Pago",
        ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"]
    )
    monthly = st.sidebar.number_input("Cargo Mensual (USD)", min_value=18.0, max_value=120.0, value=70.0, step=1.0)
    total = st.sidebar.number_input("Cargos Totales Acumulados (USD)", min_value=0.0, max_value=9000.0, value=float(monthly * max(tenure, 1)), step=10.0)

    if st.button("🚀 Predecir Riesgo de Fuga", type="primary"):
        servicios = [phone, multiple, security, backup, protection, tech, tv, movies]
        total_services = sum(1 for s in servicios if s == "Yes")
        avg_monthly_spend = total / (tenure + 1)

        input_df = pd.DataFrame([{
            "gender": gender,
            "SeniorCitizen": senior,
            "Partner": partner,
            "Dependents": dependents,
            "tenure": tenure,
            "PhoneService": phone,
            "MultipleLines": multiple,
            "InternetService": internet,
            "OnlineSecurity": security,
            "OnlineBackup": backup,
            "DeviceProtection": protection,
            "TechSupport": tech,
            "StreamingTV": tv,
            "StreamingMovies": movies,
            "Contract": contract,
            "PaperlessBilling": paperless,
            "PaymentMethod": payment,
            "MonthlyCharges": monthly,
            "TotalCharges": total,
            "AvgMonthlySpend": avg_monthly_spend,
            "TotalServices": total_services
        }])

        X_proc = preprocessor.transform(input_df)

        prob_log = float(log_model.predict_proba(X_proc)[0, 1])
        prob_xgb = float(xgb_model.predict_proba(X_proc)[0, 1])
        prob_mlp = float(mlp_model.predict(X_proc, verbose=0)[0, 0])
        promedio = np.mean([prob_log, prob_xgb, prob_mlp])

        st.subheader("Resultados de Probabilidad de Fuga (Churn)")
        col1, col2, col3 = st.columns(3)
        col1.metric("Regresión Logística", f"{prob_log*100:.1f}%")
        col2.metric("XGBoost (Ensamble)", f"{prob_xgb*100:.1f}%")
        col3.metric("Red Neuronal (MLP)", f"{prob_mlp*100:.1f}%")

        st.divider()
        if promedio >= 0.5:
            st.error(f"⚠️ **RIESGO ALTO DE FUGA ({promedio*100:.1f}% promedio):** Se recomienda activar campaña de retención (descuento en tarifa o migración a contrato anual).")
        else:
            st.success(f"✅ **RIESGO BAJO DE FUGA ({promedio*100:.1f}% promedio):** Cliente estable. Oportunidad para ofrecer venta cruzada de servicios adicionales.")

with tab2:
    st.subheader("Métricas de Evaluación en Conjunto de Prueba (20%)")
    st.dataframe(metricas, use_container_width=True)
    st.info("En problemas de retención (Churn), el **Recall** y el **ROC-AUC** son las métricas más relevantes para minimizar la pérdida de clientes que realmente abandonarán el servicio.")

