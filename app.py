"""Panel web modular SISMOS-PERÚ · Agente Sísmico del Perú (Streamlit).

Ejecución local:
    streamlit run app.py --server.runOnSave true
"""
from __future__ import annotations

import streamlit as st

from ui.componentes.cabecera import (
    renderizar_barra_lateral,
    renderizar_cabecera_principal,
)
from ui.datos import (
    aplicar_estilos_css,
    construir_secuencias_activas,
    leer_estado_vivo,
    obtener_cerebro,
)
from ui.vistas.galeria import renderizar_vista_galeria
from ui.vistas.modelo_ml import renderizar_vista_modelo_ml
from ui.vistas.pronostico import renderizar_vista_pronostico
from ui.vistas.resumen import renderizar_vista_resumen
from ui.vistas.secuencias import renderizar_vista_secuencias
from ui.vistas.simulador import renderizar_vista_simulador
from ui.vistas.validacion import renderizar_vista_validacion


def main() -> None:
    st.set_page_config(
        page_title="SISMOS-PERÚ · Sistema Nacional de Monitoreo y Pronóstico Sísmico",
        page_icon="🌐",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    aplicar_estilos_css()

    cerebro = obtener_cerebro()
    estado_vivo = leer_estado_vivo()
    df_activas = construir_secuencias_activas(cerebro)

    renderizar_barra_lateral(cerebro, estado_vivo)
    renderizar_cabecera_principal(cerebro, df_activas)

    tabs = st.tabs(
        [
            "📡 Situación (Resumen)",
            "📈 Pronóstico",
            "🔀 Secuencias",
            "🧠 Modelo ML",
            "⏱️ Validación",
            "🎯 Simulador",
            "📄 Informes (Galería)",
        ]
    )

    with tabs[0]:
        renderizar_vista_resumen(cerebro, df_activas)
    with tabs[1]:
        renderizar_vista_pronostico(cerebro)
    with tabs[2]:
        renderizar_vista_secuencias(cerebro, df_activas)
    with tabs[3]:
        renderizar_vista_modelo_ml(cerebro)
    with tabs[4]:
        renderizar_vista_validacion(cerebro)
    with tabs[5]:
        renderizar_vista_simulador(cerebro)
    with tabs[6]:
        renderizar_vista_galeria()


if __name__ == "__main__":
    main()
