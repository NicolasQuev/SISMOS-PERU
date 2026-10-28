"""Vista de Galería Offline de Gráficos de Alta Resolución."""
from __future__ import annotations

import streamlit as st

from agente_sismico.config import CARPETA_GRAFICOS


def renderizar_vista_galeria() -> None:
    st.subheader("Galería de Reportes Gráficos Offline (`salida/graficos/`)")
    st.caption(
        "Gráficos estáticos de alta resolución exportados automáticamente con paleta apta para daltonismo "
        "(Okabe-Ito) para informes técnicos e impresión."
    )
    graficos = [
        ("01_linea_tiempo.png", "1. Evolución temporal de sismos principales vs réplicas (1960–2026)"),
        ("02_mapa_clusters.png", "2. Mapa espacial de sismicidad del Perú y megasismos históricos"),
        ("03_omori.png", "3. Decaimiento temporal de réplicas (Ley de Omori-Utsu)"),
        ("04_bath.png", "4. Distribución de ΔM (Ley de Båth desglosada por régimen de completitud)"),
        ("05_importancias.png", "5. Importancia de variables sismotectónicas en el Random Forest"),
        ("06_prediccion_vs_real.png", "6. Predicho vs Real en los tramos de prueba (2006–2026)"),
        ("07_gutenberg_richter.png", "7. Ley de Gutenberg-Richter nacional"),
        ("08_probabilidades.png", "8. Probabilidad nacional Poisson por horizonte (7, 30 y 90 días)"),
        ("09_probabilidades_regionales.png", "9. Mapa Voronoi de riesgo sísmico regional y megasismos"),
    ]
    cols = st.columns(2)
    for i, (archivo, titulo) in enumerate(graficos):
        ruta = CARPETA_GRAFICOS / archivo
        with cols[i % 2]:
            st.markdown(f"**{titulo}**")
            if ruta.exists():
                st.image(str(ruta), width="stretch")
            else:
                st.warning(f"No se encontró {archivo}")
