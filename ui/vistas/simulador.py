"""Vista 06 · Simulador de Escenarios Sísmicos en 3 Columnas (Parámetros | Mapa con Anillos | Resultados)."""
from __future__ import annotations

from typing import Any

import streamlit as st

from agente_sismico.zonas import CIUDADES_PERU
from ui.componentes.mapa import construir_deck_simulacion_anillos
from ui.datos import (
    fmt_pct,
    predecir_evento_completo,
    radio_gardner_knopoff_km,
    ventana_gardner_knopoff_dias,
)


@st.fragment
def renderizar_vista_simulador(cerebro: dict[str, Any]) -> None:
    st.markdown(
        "**Simulador de Escenarios Sísmicos:** Configura un sismo hipotético a la izquierda, "
        "observa en el **mapa central** los anillos de propagación de réplicas y consulta a la derecha "
        "los resultados calculados por la Inteligencia Artificial."
    )

    ciudades_dict = {nombre: (lat, lon) for nombre, lat, lon, _ in CIUDADES_PERU}

    # Layout en 3 Columnas exacto al Mockup 06
    col_params, col_mapa, col_res = st.columns([1.05, 1.55, 1.15])

    with col_params:
        with st.container(border=True):
            st.markdown("##### 1. Parámetros de Simulación")
            ciudad_sel = st.selectbox("Zona / Ciudad", list(ciudades_dict.keys()), index=0)
            lat_def, lon_def = ciudades_dict[ciudad_sel]

            c_lat, c_lon = st.columns(2)
            with c_lat:
                lat_sim = st.number_input(
                    "Latitud (°)",
                    value=float(lat_def),
                    min_value=-20.0,
                    max_value=0.0,
                    step=0.1,
                )
            with c_lon:
                lon_sim = st.number_input(
                    "Longitud (°)",
                    value=float(lon_def),
                    min_value=-83.0,
                    max_value=-68.0,
                    step=0.1,
                )

            mag_sim = st.slider("Magnitud de Hipótesis (M)", 4.5, 8.5, 7.2, 0.1)
            prof_sim = st.slider("Profundidad Focal (km)", 5, 650, 35, 5)
            st.caption("Tip: Menos de 60 km es superficial (se siente más fuerte en superficie).")
            act_prev = st.slider("Sismos previos (últimos 30 días)", 0, 30, 4)

    pred = predecir_evento_completo(
        modelo=cerebro["modelo"],
        magnitud=mag_sim,
        profundidad_km=prof_sim,
        latitud=lat_sim,
        longitud=lon_sim,
        actividad_previa_30d=act_prev,
    )
    T_gk = float(ventana_gardner_knopoff_dias(mag_sim))
    R_gk = float(radio_gardner_knopoff_km(mag_sim))

    with col_mapa:
        with st.container(border=True):
            st.markdown(f"##### 2. Mapa de Impacto y Anillos de Réplicas ({ciudad_sel})")
            deck_sim = construir_deck_simulacion_anillos(
                lat=lat_sim,
                lon=lon_sim,
                magnitud=mag_sim,
                profundidad_km=prof_sim,
                radio_gk_km=R_gk,
                ciudad=ciudad_sel,
            )
            st.pydeck_chart(deck_sim, width="stretch", height=420)
            st.caption(
                f"**Anillos concéntricos:** Núcleo de ruptura (**{R_gk * 0.5:.0f} km**) · "
                f"Radio crítico Gardner-Knopoff (**{R_gk:.0f} km**) · "
                f"Zona extendida 1.5x (**{R_gk * 1.5:.0f} km**)."
            )

    with col_res:
        with st.container(border=True):
            st.markdown("##### 3. Resultados del Modelo IA")
            niv = str(pred["nivel_riesgo"]).upper()
            bg_niv = (
                "rgba(217, 101, 75, 0.22)"
                if ("ALTO" in niv or "CRÍTICO" in niv or "CRITICO" in niv)
                else ("rgba(217, 164, 65, 0.20)" if "MODERADO" in niv else "rgba(63, 166, 114, 0.18)")
            )
            border_niv = (
                "#D9654B"
                if ("ALTO" in niv or "CRÍTICO" in niv or "CRITICO" in niv)
                else ("#D9A441" if "MODERADO" in niv else "#3FA672")
            )
            st.markdown(
                f'<div style="background:{bg_niv};border:1px solid {border_niv};border-radius:6px;'
                f'padding:9px 12px;margin-bottom:10px;font-weight:700;color:#E6EDF3;">'
                f"● Nivel de Atención: {pred['nivel_riesgo']} (A ~{pred.get('distancia_costa_km', 0):.0f} km de la costa)"
                f"</div>",
                unsafe_allow_html=True,
            )

            m_a, m_b = st.columns(2)
            m_a.metric(
                "Probabilidad réplicas M≥4",
                fmt_pct(pred["prob_al_menos_una_replica"]),
                "Etapa 1 Calibrada",
            )
            m_b.metric(
                "Réplica máxima estimada",
                f"M {pred['mag_max_replica_esperada']:.1f}",
                f"Rango: M {pred.get('mag_max_p10', 0):.1f}–{pred.get('mag_max_p90', 0):.1f}",
            )

            st.metric(
                "Número esperado de réplicas (M ≥ 4.0)",
                f"{pred['replicas_esperadas']:.1f} eventos",
                f"Rango probable (P10–P90): entre {pred.get('replicas_p10', 0):.0f} y {pred.get('replicas_p90', 0):.0f} réplicas",
            )
            st.metric(
                "Duración y radio crítico",
                f"{T_gk:.0f} días · {R_gk:.0f} km",
                "Ventana espacio-temporal Gardner-Knopoff",
            )

            st.info(
                f"**Resumen claro:** Un sismo **M {mag_sim:.1f}** en **{ciudad_sel}** ({prof_sim} km prof.) "
                f"tiene **{fmt_pct(pred['prob_al_menos_una_replica'])}** de probabilidad de producir réplicas $M\\ge 4.0$, "
                f"esperándose entre **{pred.get('replicas_p10', 0):.0f} y {pred.get('replicas_p90', 0):.0f} réplicas** "
                f"con una réplica mayor cercana a **M {pred['mag_max_replica_esperada']:.1f}**."
            )
