# SmartSecurity AI

Prototipo académico de IA para apoyar el diagnóstico y mantenimiento de sistemas de seguridad electrónica.

## Funcionalidades
- Random Forest: predicción de riesgo de falla en 30 días.
- K-Means: agrupación exploratoria de dispositivos.
- MLPClassifier: red neuronal artificial multicapa.
- RAG ligero: recuperación TF-IDF desde documentación Markdown local.
- Agente: enruta consultas a las herramientas de predicción o recuperación documental.
- Interfaz web Streamlit.

## Dataset
`data/dataset_sintetico.csv` contiene 1.200 registros simulados. Las etiquetas se generan mediante una regla probabilística artificial. No son datos reales ni representan tasas reales de fallas.

## Ejecutar localmente
Requiere Python 3.10 o superior.

```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

## Publicación
1. Crear repositorio público `SmartSecurity-AI` en GitHub.
2. Subir el contenido de esta carpeta.
3. En Streamlit Community Cloud, conectar GitHub y seleccionar `app.py`.
4. Probar la URL pública.

## Estructura
- `app.py`: interfaz.
- `modules/ml_engine.py`: modelos y métricas.
- `modules/rag_engine.py`: recuperación documental.
- `modules/agent.py`: agente con herramientas.
- `data/`: dataset.
- `documents/`: base documental.

## Sesgo, ética y limitaciones
El dataset sintético refleja supuestos definidos por quien lo generó y puede inducir sesgo de diseño. Antes de un uso real se requiere validar con datos autorizados, representativos y anonimizados; evaluar métricas por tipo de dispositivo y estudiar falsos negativos y positivos. El prototipo no reemplaza la inspección técnica ni se conecta a equipos reales. El componente RAG recupera texto y presenta contexto; no utiliza un LLM externo para generación libre. El agente ejecuta herramientas locales acotadas, sin autonomía irrestricta. No introducir datos personales, credenciales ni información sensible. Considerar la Ley 1581 de 2012 de Colombia.
