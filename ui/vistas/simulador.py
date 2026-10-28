"""Vista de Simulador de Sismo Hipotético con Modelo Hurdle e Intervalos P10-P90."""
from __future__ import annotations

from typing import Any

import streamlit as st

from agente_sismico.zonas import CIUDADES_PERU
from ui.datos import (
    fmt_pct,
    predecir_evento_completo,
    radio_gardner_knopoff_km,
    ventana_gardner_knopoff_dias,
)


def renderizar_vista_simulador(cerebro: dict[str, Any]) -> None:
    st.subheader("Simulador de Escenario Sísmico («¿Qué pasaría si ocurre un sismo hoy?»)")
    st.markdown(
        "Simula un sismo principal hipotético en cualquier zona del Perú y consulta al **Modelo Hurdle en 2 Etapas**: "
        "probabilidad calibrada de réplicas $P(\\text{réplicas} \\ge 1)$, conteo esperado con **intervalo cuantílico P10–P90**, "
        "magnitud máxima de la mayor réplica y nivel de riesgo calibrado por profundidad y exposición costera."
    )

    ciudades_dict = {nombre: (lat, lon) for nombre, lat, lon, _ in CIUDADES_PERU}
    col_a, col_b, col_c = st.columns(3)
    with col_a:
        ciudad_sel = st.selectbox("Zona de referencia", list(ciudades_dict.keys()), index=0)
        lat_def, lon_def = ciudades_dict[ciudad_sel]
        lat_sim = st.number_input("Latitud (°)", value=float(lat_def), min_value=-20.0, max_value=0.0, step=0.1)
        lon_sim = st.number_input("Longitud (°)", value=float(lon_def), min_value=-83.0, max_value=-68.0, step=0.1)
    with col_b:
        mag_sim = st.slider("Magnitud del sismo principal (M)", 4.5, 8.5, 6.5, 0.1)
        prof_sim = st.slider("Profundidad hipocentral (km)", 5, 650, 35, 5)
    with col_c:
        act_prev = st.slider("Sismos previos últimos 30 días (~55 km)", 0, 30, 3)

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

    st.divider()
    r1, r2, r3, r4, r5 = st.columns(5)
    r1.metric("Nivel de riesgo calibrado", pred["nivel_riesgo"], f"Dist. costa ~{pred.get('distancia_costa_km', 0):.0f} km")
    r2.metric("Prob. de ≥ 1 réplica (M≥4)", fmt_pct(pred["prob_al_menos_una_replica"]), "Etapa 1 Calibrada")
    r3.metric(
        "Réplicas esperadas (M≥4)",
        f"{pred['replicas_esperadas']:.1f}",
        f"P10–P90: {pred.get('replicas_p10', 0):.0f} a {pred.get('replicas_p90', 0):.0f}",
    )
    r4.metric(
        "Mag. máxima de réplica",
        f"M {pred['mag_max_replica_esperada']:.1f}",
        f"P10–P90: M {pred.get('mag_max_p10', 0):.1f}–{pred.get('mag_max_p90', 0):.1f}",
    )
    r5.metric("Ventana / Radio GK", f"{T_gk:.0f} días", f"Radio: {R_gk:.0f} km")

    st.info(
        f"**Lectura operativa para {ciudad_sel}:** Un sismo principal **M {mag_sim:.1f}** a **{prof_sim} km** de profundidad "
        f"tiene una probabilidad del **{fmt_pct(pred['prob_al_menos_una_replica'])}** de generar réplicas $M\\ge 4.0$, "
        f"con una mediana (P50) de **{pred.get('replicas_p50', 0):.1f}** y un intervalo de incertidumbre (P10–P90) entre "
        f"**{pred.get('replicas_p10', 0):.0f} y {pred.get('replicas_p90', 0):.0f} réplicas**, alcanzando una réplica mayor "
        f"alrededor de **M {pred['mag_max_replica_esperada']:.1f}** dentro de un radio de **{R_gk:.0f} km**."
    )
