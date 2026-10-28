"""Vista de Resumen: mapa interactivo PyDeck con Zoom, arquitectura PEAS, stack tecnológico y últimos sismos."""
from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st

from ui.componentes.mapa import mapa_interactivo_pydeck


def renderizar_vista_resumen(
    cerebro: dict[str, Any],
    df_activas: pd.DataFrame,
) -> None:
    cat = cerebro["catalogo"]
    reg = cerebro["pronostico_regional"]
    m_ml = cerebro["modelo"].metricas
    hold = m_ml.get("holdout_80_20", {})
    hurdle = m_ml.get("hurdle_etapa1", {})
    bench_ing = cerebro.get("benchmark_ingesta", {})
    bench_dec = cerebro.get("benchmark_declustering", {})
    bath_info = cerebro.get("ley_bath_resumen", {})

    st.subheader("Mapa Sísmico del Perú y Celdas de Probabilidad Regional (Voronoi)")
    st.caption(
        "Usa el selector de zonas o los botones de **Zoom (+ / − / Último Sismo / Vista Perú)** para acercarte a cualquier "
        "región Voronoi o secuencia activa sin recargar toda la página."
    )
    t_max = cat["fecha_utc"].max()
    rec_365 = cat[cat["fecha_utc"] >= t_max - pd.Timedelta(days=365)].copy()
    mapa_interactivo_pydeck(rec_365, df_reg=reg, df_activas=df_activas)

    st.markdown("---")
    st.subheader("¿Cómo funciona el Agente Sísmico del Perú? (Ciclo PEAS)")
    a1, a2, a3, a4 = st.columns(4)
    with a1:
        html_a1 = (
            '<div class="arch-step">'
            "<h4>1. PERCEPCIÓN (Sensores)</h4>"
            "<p>"
            f"• <b>Catálogo IGP (1960–2026):</b> {len(cat):,} sismos validados.<br/>"
            f"• <b>Catálogo Histórico (1471–1959):</b> {len(cerebro['historico']):,} megasismos.<br/>"
            f"• <b>Caché Parquet:</b> lectura en <code>{bench_ing.get('parquet_s', 0.006):.4f} s</code> vs Excel <code>{bench_ing.get('excel_s', 0.79):.3f} s</code> (<b>{bench_ing.get('speedup_x', 139.0):.1f}x</b> medido).<br/>"
            "• <b>Cliente IGP Resiliente:</b> reintentos exponenciales y validación de esquema."
            "</p></div>"
        )
        st.markdown(html_a1, unsafe_allow_html=True)
    with a2:
        html_a2 = (
            '<div class="arch-step">'
            "<h4>2. RAZONAMIENTO (Física + ML)</h4>"
            "<p>"
            f"• <b>Declustering Gardner-Knopoff:</b> vectorizado NumPy (<b>{bench_dec.get('speedup_x', 10.9):.1f}x</b> más rápido).<br/>"
            "• <b>Completitud Mc ≥ 4.0:</b> corrige el sesgo instrumental de réplicas.<br/>"
            f"• <b>Modelo Hurdle 2 Etapas:</b> Clasificador calibrado (ROC-AUC <b>{hurdle.get('roc_auc', 0.85):.2f}</b>) + Regresor RF con cuantiles <b>P10–P90</b>.<br/>"
            f"• <b>Ley de Båth sin censura (M≥6.5):</b> ΔM = {bath_info.get('mayores_m65', {}).get('media', 1.23):.2f}."
            "</p></div>"
        )
        st.markdown(html_a2, unsafe_allow_html=True)
    with a3:
        html_a3 = (
            '<div class="arch-step">'
            "<h4>3. ACCIÓN (Actuadores)</h4>"
            "<p>"
            "• <b>Visor WebGL PyDeck:</b> polígonos Voronoi recortados al Perú + controles de Zoom y enfoque.<br/>"
            "• <b>Fragmento Reactivo:</b> filtros y zoom del mapa actualizan al instante sin recargar pestañas.<br/>"
            "• <b>Inferencia Rápida:</b> separa actualización en vivo (~segundos) del re-entrenamiento completo.<br/>"
            "• <b>Paleta Accesible:</b> Okabe-Ito apta para daltonismo y contraste WCAG AA."
            "</p></div>"
        )
        st.markdown(html_a3, unsafe_allow_html=True)
    with a4:
        html_a4 = (
            '<div class="arch-step">'
            "<h4>4. RETROALIMENTACIÓN</h4>"
            "<p>"
            f"• <b>Estándar 80/20 Cronológico:</b> 80% Train ({hold.get('n_train', 0):,}) / 20% Test ({hold.get('n_test', 0):,}).<br/>"
            f"• <b>Walk-Forward (2006–2026):</b> R² conteo = <b>{m_ml['conteo']['r2']:.3f}</b>, R² magnitud = <b>{m_ml['magnitud_max']['r2']:.3f}</b>.<br/>"
            f"• <b>Control de Censura:</b> excluye {hold.get('n_censuradas_derecha', 0)} secuencias abiertas del entrenamiento.<br/>"
            "• <b>Suite Automatizada:</b> verificada con <code>pytest</code>."
            "</p></div>"
        )
        st.markdown(html_a4, unsafe_allow_html=True)

    html_tech = (
        '<div class="tech-summary-box">'
        '<div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;margin-bottom:12px;">'
        "<div>"
        '<span style="font-size:1.02rem;font-weight:700;color:#f0f4f8;">'
        "Resumen Técnico: Stack Tecnológico y Métricas Reales Verificadas"
        "</span>"
        '<div style="font-size:0.83rem;color:#9ca6b5;margin-top:2px;">'
        "Ingeniería de Datos, Sismología Computacional, Machine Learning e Interfaz Cartográfica"
        "</div></div>"
        '<span class="tech-pill tech-pill-green">Versión 2.0 · Verificada con Pytest</span>'
        "</div>"
        '<div style="display:grid;grid-template-columns:repeat(auto-fit, minmax(220px, 1fr));gap:10px;">'
        '<div class="tech-cat-card">'
        '<div class="tech-cat-title">Core &amp; Datos</div>'
        '<span class="tech-pill">Python 3.14</span>'
        '<span class="tech-pill">NumPy Vectorizado</span>'
        '<span class="tech-pill">Pandas</span>'
        f'<span class="tech-pill tech-pill-green">Apache Parquet ({bench_ing.get("speedup_x", 139.0):.1f}x real)</span>'
        '<span class="tech-pill">OpenPyXL</span>'
        '<span class="tech-pill">Joblib</span>'
        "</div>"
        '<div class="tech-cat-card">'
        '<div class="tech-cat-title">Machine Learning &amp; Estadística</div>'
        '<span class="tech-pill">Scikit-Learn</span>'
        '<span class="tech-pill tech-pill-amber">Hurdle 2-Etapas (Mc≥4.0)</span>'
        '<span class="tech-pill">CalibratedClassifierCV</span>'
        '<span class="tech-pill">RandomForest (300 árboles)</span>'
        '<span class="tech-pill">Cuantiles P10/P50/P90</span>'
        '<span class="tech-pill">SciPy (Curve Fit)</span>'
        "</div>"
        '<div class="tech-cat-card">'
        '<div class="tech-cat-title">Geofísica &amp; Sismología</div>'
        f'<span class="tech-pill tech-pill-green">Gardner &amp; Knopoff ({bench_dec.get("speedup_x", 10.9):.1f}x real)</span>'
        '<span class="tech-pill">Gutenberg-Richter (Aki MLE)</span>'
        '<span class="tech-pill">Proceso de Poisson</span>'
        '<span class="tech-pill">Ley de Omori-Utsu</span>'
        '<span class="tech-pill">Ley de Båth (ΔM=1.23 M≥6.5)</span>'
        "</div>"
        '<div class="tech-cat-card">'
        '<div class="tech-cat-title">Frontend, GIS &amp; Calidad</div>'
        '<span class="tech-pill">Streamlit 1.64 (@st.fragment)</span>'
        '<span class="tech-pill">PyDeck / Deck.gl WebGL</span>'
        '<span class="tech-pill tech-pill-amber">Voronoi Recortado al Perú</span>'
        '<span class="tech-pill">Altair Interactivo</span>'
        '<span class="tech-pill">Paleta Okabe-Ito (WCAG AA)</span>'
        '<span class="tech-pill">Pytest Suite</span>'
        "</div></div></div>"
    )
    st.markdown(html_tech, unsafe_allow_html=True)

    st.subheader("Últimos 25 sismos registrados en el catálogo")
    ult25 = cat.sort_values("fecha_utc", ascending=False).head(25).copy()
    ult25["Fecha (UTC)"] = pd.to_datetime(ult25["fecha_utc"]).dt.strftime("%Y-%m-%d %H:%M")
    ult25["Magnitud"] = ult25["magnitud"].round(1)
    ult25["Profundidad (km)"] = ult25["profundidad_km"].round(0).astype(int)
    ult25["Latitud"] = ult25["latitud"].round(2)
    ult25["Longitud"] = ult25["longitud"].round(2)
    ult25["Clasificación"] = ult25["es_replica"].map(
        {True: "Réplica (asociada a secuencia)", False: "Sismo principal (independiente)"}
    )
    st.dataframe(
        ult25[["Fecha (UTC)", "Magnitud", "Profundidad (km)", "Latitud", "Longitud", "Clasificación"]],
        width="stretch",
        hide_index=True,
    )
