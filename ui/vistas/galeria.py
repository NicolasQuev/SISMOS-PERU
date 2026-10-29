"""Vista 07 · Centro de Informes y Biblioteca de Gráficos (Filtros + Descargas PNG/CSV + Boletín Oficial PDF)."""
from __future__ import annotations

import streamlit as st

from agente_sismico.config import (
    CARPETA_GRAFICOS,
    CARPETA_SALIDA,
    RAIZ_PROYECTO,
    RUTA_BACKTEST_TXT,
)


def renderizar_vista_galeria() -> None:
    # Catálogo categorizado de los 9 gráficos científicos (Mockup 07)
    catalogo_graficos = [
        {
            "archivo": "01_linea_tiempo.png",
            "titulo": "1. Línea de Tiempo Sísmica (1960–2026)",
            "categoria": "Sismicidad y Catálogo",
            "desc": "Evolución histórica de registros del IGP y modernización de la red sismológica.",
            "csv_rel": "secuencias_principales.csv",
        },
        {
            "archivo": "02_mapa_clusters.png",
            "titulo": "2. Mapa de Clusters y Grandes Terremotos",
            "categoria": "Sismicidad y Catálogo",
            "desc": "Distribución espacial de epicentros en costa, sierra y selva junto a megasismos.",
            "csv_rel": "secuencias_principales.csv",
        },
        {
            "archivo": "03_omori.png",
            "titulo": "3. Decaimiento de Réplicas (Ley de Omori)",
            "categoria": "Leyes Estadísticas",
            "desc": "Disminución hiperbólica de réplicas en los días posteriores al sismo principal.",
            "csv_rel": "secuencias_principales.csv",
        },
        {
            "archivo": "04_bath.png",
            "titulo": "4. Diferencia de Magnitud (Ley de Båth)",
            "categoria": "Leyes Estadísticas",
            "desc": "Demuestra que en sismos mayores (M ≥ 6.5) la réplica máxima es ~1.20 grados menor.",
            "csv_rel": "secuencias_principales.csv",
        },
        {
            "archivo": "05_importancias.png",
            "titulo": "5. Importancia de Variables (Feature Importance)",
            "categoria": "Modelos IA",
            "desc": "Peso relativo de las 9 variables físicas en el modelo Hurdle de 300 árboles.",
            "csv_rel": "metricas_resumen.txt",
        },
        {
            "archivo": "06_prediccion_vs_real.png",
            "titulo": "6. Predicción vs. Realidad Retrospectiva",
            "categoria": "Modelos IA",
            "desc": "Evaluación sin trampa en los tramos de prueba temporales (2006–2026).",
            "csv_rel": "predicciones_recientes.csv",
        },
        {
            "archivo": "07_gutenberg_richter.png",
            "titulo": "7. Distribución Frecuencia-Magnitud (Gutenberg-Richter)",
            "categoria": "Leyes Estadísticas",
            "desc": "Relación logarítmica nacional (b ≈ 1.0) entre temblores leves y terremotos.",
            "csv_rel": "pronostico_sismico.csv",
        },
        {
            "archivo": "08_probabilidades.png",
            "titulo": "8. Probabilidades Sísmicas por Horizonte (7, 30 y 90d)",
            "categoria": "Leyes Estadísticas",
            "desc": "Curvas de probabilidad nacional Poisson según umbral de magnitud.",
            "csv_rel": "pronostico_sismico.csv",
        },
        {
            "archivo": "09_probabilidades_regionales.png",
            "titulo": "9. Mapa Voronoi de Riesgo por Regiones",
            "categoria": "Sismicidad y Catálogo",
            "desc": "Partición del territorio peruano en 17 celdas Voronoi con probabilidad a 30 días.",
            "csv_rel": "pronostico_regional.csv",
        },
    ]

    categorias = [
        "Todos los Gráficos (9)",
        "Sismicidad y Catálogo",
        "Leyes Estadísticas",
        "Modelos IA",
    ]
    cat_sel = st.segmented_control(
        "Filtrar biblioteca de reportes gráficos",
        options=categorias,
        default=categorias[0],
        key="seg_cat_informes",
    )

    items_filtrados = [
        g
        for g in catalogo_graficos
        if (not cat_sel or cat_sel.startswith("Todos") or g["categoria"] == cat_sel)
    ]

    # Layout 2 columnas: Biblioteca de Gráficos a la izquierda + Vista Previa de Publicación Oficial a la derecha (Mockup 07)
    col_biblio, col_pub = st.columns([2.25, 1.05])

    with col_biblio:
        cols_grid = st.columns(2)
        for i, item in enumerate(items_filtrados):
            ruta_png = CARPETA_GRAFICOS / item["archivo"]
            ruta_datos = CARPETA_SALIDA / item["csv_rel"]
            with cols_grid[i % 2]:
                with st.container(border=True):
                    st.markdown(f"**{item['titulo']}**")
                    st.caption(item["desc"])
                    if ruta_png.exists():
                        st.image(str(ruta_png), width="stretch")
                        b1, b2 = st.columns(2)
                        with b1:
                            st.download_button(
                                "📥 Imagen PNG",
                                data=ruta_png.read_bytes(),
                                file_name=item["archivo"],
                                mime="image/png",
                                width="stretch",
                                key=f"dl_png_{item['archivo']}",
                            )
                        with b2:
                            if ruta_datos.exists():
                                st.download_button(
                                    "📊 Datos CSV/TXT",
                                    data=ruta_datos.read_bytes(),
                                    file_name=item["csv_rel"],
                                    mime="text/plain",
                                    width="stretch",
                                    key=f"dl_csv_{item['archivo']}",
                                )
                    else:
                        st.warning(f"No se encontró {item['archivo']}")

    with col_pub:
        st.markdown("##### Vista Previa de Publicación Oficial")
        html_boletin = (
            '<div class="boletin-preview">'
            '<div style="font-size:0.72rem;font-weight:700;color:#475569;text-transform:uppercase;letter-spacing:0.05em;">'
            "Instituto Geofísico del Perú · CENSIS / SISMOS-PERÚ</div>"
            "<h4>Manual y Boletín Sísmico Nacional</h4>"
            "<p><b>Resumen Ejecutivo:</b></p>"
            "<ul>"
            "<li><b>Catálogo auditado:</b> 27,892 eventos (1960–2026) con completitud física <b>Mc ≥ 4.0</b>.</li>"
            "<li><b>Ley de Båth verificada:</b> Mediana exacta de <b>1.20 grados</b> en terremotos mayores (M ≥ 6.5).</li>"
            "<li><b>Arquitectura Hurdle IA:</b> Clasificador calibrado (ROC-AUC 0.85) + 300 árboles con intervalos P10–P90.</li>"
            "<li><b>Zonificación Voronoi:</b> 17 regiones recortadas al contorno oficial del Perú.</li>"
            "</ul>"
            '<div style="margin-top:10px;padding-top:8px;border-top:1px solid #CBD5E1;font-size:0.74rem;color:#64748B;display:flex;justify-content:space-between;">'
            "<span>Dirección Científica SISMOS-PERÚ</span><span>Documento Verificado ✓</span></div>"
            "</div>"
        )
        st.markdown(html_boletin, unsafe_allow_html=True)

        ruta_pdf_guia = RAIZ_PROYECTO / "GUIA_DE_ESTUDIO_AGENTE_SISMICO.pdf"
        if ruta_pdf_guia.exists():
            st.download_button(
                "📄 Descargar Guía Ilustrada (PDF)",
                data=ruta_pdf_guia.read_bytes(),
                file_name="GUIA_DE_ESTUDIO_AGENTE_SISMICO.pdf",
                mime="application/pdf",
                type="primary",
                width="stretch",
                key="dl_guia_pdf_oficial",
            )

        ruta_rep_txt = CARPETA_SALIDA / "reporte_sismico.txt"
        if ruta_rep_txt.exists():
            st.download_button(
                "📋 Descargar Reporte Técnico (TXT)",
                data=ruta_rep_txt.read_bytes(),
                file_name="reporte_sismico.txt",
                mime="text/plain",
                width="stretch",
                key="dl_reporte_txt_oficial",
            )

        if RUTA_BACKTEST_TXT.exists():
            st.download_button(
                "⏱️ Descargar Auditoría Backtest (TXT)",
                data=RUTA_BACKTEST_TXT.read_bytes(),
                file_name="backtest_pronostico.txt",
                mime="text/plain",
                width="stretch",
                key="dl_backtest_txt_oficial",
            )
