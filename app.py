import streamlit as st
import pandas as pd
from modules.ml_engine import train_models,predict_one
from modules.rag_engine import answer_question
from modules.agent import run_agent

st.set_page_config(page_title="SmartSecurity AI",page_icon="🛡️",layout="wide")

@st.cache_resource
def load():
    return train_models()

df,rf,mlp,km,scaler,cluster_cols,metrics=load()
st.sidebar.title("🛡️ SmartSecurity AI")
page=st.sidebar.radio("Menú",["Inicio","Predicción de fallas","Análisis de incidentes","Asistente RAG","Agente inteligente","Evaluación del modelo","Acerca del proyecto"])

if page=="Inicio":
    st.title("SmartSecurity AI")
    st.subheader("Inteligencia artificial para mantenimiento de sistemas de seguridad electrónica")
    st.write("Prototipo académico para analizar dispositivos, estimar riesgos y consultar documentación técnica.")
    c=st.columns(4)
    c[0].metric("Registros",f"{len(df):,}"); c[1].metric("Tipos de equipo",df.device_type.nunique())
    c[2].metric("Fallas etiquetadas",int(df.failure_next_30d.sum())); c[3].metric("F1 Random Forest",f"{metrics['f1']:.2f}")
    st.info("Dataset sintético generado con fines educativos; no representa estadísticas reales.")
    st.markdown("### Dispositivos por categoría"); st.bar_chart(df.device_type.value_counts())
    st.dataframe(df.head(10),use_container_width=True)

elif page=="Predicción de fallas":
    st.title("Predicción de fallas")
    st.write("Estima la probabilidad de falla en los próximos 30 días a partir de características operativas.")
    with st.form("prediction"):
        a,b=st.columns(2)
        typ=a.selectbox("Tipo de dispositivo",sorted(df.device_type.unique()))
        age=a.slider("Antigüedad (meses)",0,120,24)
        signal=a.slider("Intensidad de señal (%)",0.0,100.0,80.0)
        incidents=a.slider("Incidentes últimos 30 días",0,30,2)
        maintenance=a.slider("Meses desde mantenimiento",0,36,6)
        temp=b.slider("Temperatura (°C)",10.0,90.0,42.0)
        uptime=b.slider("Disponibilidad (%)",0.0,100.0,96.0)
        fw=b.selectbox("Firmware actualizado",["Sí","No"])
        go=st.form_submit_button("Analizar dispositivo",type="primary")
    if go:
        payload={"device_type":typ,"age_months":age,"temperature_c":temp,"uptime_pct":uptime,
                 "signal_strength_pct":signal,"incidents_30d":incidents,
                 "months_since_maintenance":maintenance,"firmware_updated":int(fw=="Sí")}
        result=predict_one(rf,payload)
        st.metric("Probabilidad estimada",f"{result['probability']:.1%}")
        if result["probability"]>=.5: st.error("Riesgo elevado: priorice una inspección técnica.")
        else: st.success("Riesgo bajo según el modelo.")
        st.caption("Estimación orientativa; no garantiza que ocurra o no una falla.")

elif page=="Análisis de incidentes":
    st.title("Agrupación exploratoria con K-Means")
    view=df.copy(); view["cluster"]=km.labels_.astype(str)
    st.bar_chart(view.cluster.value_counts().sort_index())
    st.dataframe(view[["device_id","device_type"]+cluster_cols+["cluster"]].head(40),use_container_width=True)
    st.markdown("### Promedios por grupo")
    st.dataframe(view.groupby("cluster")[cluster_cols].mean().round(2),use_container_width=True)
    st.caption("Los grupos son patrones exploratorios, no diagnósticos definitivos.")

elif page=="Asistente RAG":
    st.title("Asistente técnico documental")
    st.write("Recuperación de fragmentos relevantes desde la documentación local mediante TF-IDF.")
    q=st.text_input("Consulta técnica",placeholder="¿Qué revisar cuando una cámara IP pierde conexión?")
    if st.button("Consultar",type="primary") and q: st.write(answer_question(q))

elif page=="Agente inteligente":
    st.title("Agente inteligente con herramientas")
    st.write("El agente enruta la consulta hacia la herramienta de predicción o la búsqueda documental.")
    q=st.text_input("Describe lo que necesitas",placeholder="¿Qué revisar si una cámara pierde señal?")
    if st.button("Ejecutar agente",type="primary") and q: st.write(run_agent(q,rf))

elif page=="Evaluación del modelo":
    st.title("Evaluación del modelo")
    c=st.columns(4)
    for col,label,key in zip(c,["Accuracy","Precision","Recall","F1-score"],["accuracy","precision","recall","f1"]):
        col.metric(label,f"{metrics[key]:.3f}")
    st.markdown("### Matriz de confusión (Random Forest)")
    st.dataframe(pd.DataFrame(metrics["confusion_matrix"],index=["Real: no falla","Real: falla"],columns=["Predicho: no falla","Predicho: falla"]))
    st.markdown("### Red neuronal artificial MLP")
    st.write("Se entrena una red neuronal multicapa con capas ocultas de 32 y 16 neuronas, evaluada sobre el mismo conjunto de prueba.")
    cols=st.columns(4)
    for col,label,key in zip(cols,["Accuracy MLP","Precision MLP","Recall MLP","F1 MLP"],["mlp_accuracy","mlp_precision","mlp_recall","mlp_f1"]):
        col.metric(label,f"{metrics[key]:.3f}")

elif page=="Acerca del proyecto":
    st.title("Acerca de SmartSecurity AI")
    st.markdown("""
**Problema:** dificultades para priorizar mantenimientos y analizar incidentes en sistemas de seguridad electrónica.

**Técnicas:** Random Forest supervisado, K-Means no supervisado, red neuronal MLP, recuperación documental TF-IDF y agente con herramientas locales.

**Alcance:** prototipo académico. No se conecta a cámaras, grabadores ni infraestructura física.

**Uso responsable:** no introducir datos personales, contraseñas ni información sensible. Toda recomendación requiere validación humana.
""")
