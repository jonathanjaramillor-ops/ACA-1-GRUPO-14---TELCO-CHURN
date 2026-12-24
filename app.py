import streamlit as st
import pandas as pd
import numpy as np
import joblib
import tensorflow as tf

st.set_page_config(page_title="Predicción de Churn - Telco", page_icon="📊", layout="wide")

@st.cache_resource
def cargar_modelos():
    preprocessor = joblib.load("models/preprocessor.joblib")
    log_model = joblib.load("models/logistic_model.joblib")
    xgb_model = joblib.load("models/xgboost_model.joblib")
    mlp_model = tf.keras.models.load_model("models/mlp_model.keras")
    metricas = pd.read_csv("models/metricas_comparativas.csv")
    return preprocessor, log_model, xgb_model, mlp_model, metricas

preprocessor, log_model, xgb_model, mlp_model, metricas = cargar_modelos()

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
        # Ingeniería de características idéntica al Notebook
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
