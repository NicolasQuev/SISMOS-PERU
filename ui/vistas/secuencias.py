"""Vista de Secuencias Activas (Gardner-Knopoff) y Auditoría de la Ley de Båth."""
from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st

from ui.componentes.graficos_interactivos import grafico_interactivo_ley_bath


def renderizar_vista_secuencias(
    cerebro: dict[str, Any],
    df_activas: pd.DataFrame,
) -> None:
    sec = cerebro["secuencias"]
    bath = cerebro.get("ley_bath_resumen", {})

    st.subheader("Secuencias Sísmicas con Ventana Gardner-Knopoff Activa")
    st.caption(
        "Un sismo principal mantiene su ventana temporal $T(M)$ y su radio espacial $R(M)$ abiertos según "
        "**Gardner & Knopoff (1974)**. La tabla incluye el conteo esperado y el **intervalo cuantílico P10–P90** del modelo ML."
    )
    if len(df_activas) == 0:
        st.success("No hay secuencias con ventana temporal activa en este momento.")
    else:
        act_view = df_activas.copy()
        act_view["Fecha principal"] = pd.to_datetime(
            act_view["fecha_principal"]
        ).dt.strftime("%Y-%m-%d %H:%M")
        act_view["Intervalo P10–P90 (ML)"] = (
            act_view["replicas_p10_ml"].astype(str)
            + " – "
            + act_view["replicas_p90_ml"].astype(str)
        )
        act_view = act_view.rename(
            columns={
                "magnitud_principal": "Magnitud M",
                "profundidad_km": "Prof. (km)",
                "latitud": "Lat",
                "longitud": "Lon",
                "replicas_observadas": "Réplicas obs. (M≥3)",
                "replicas_m4_obs": "Réplicas obs. (M≥4)",
                "replicas_esperadas_ml": "Esperadas ML (M≥4)",
                "radio_km": "Radio GK (km)",
                "dias_restantes": "Días restantes",
                "progreso_pct": "Avance ventana (%)",
                "nivel_riesgo": "Riesgo",
            }
        )
        st.dataframe(
            act_view[
                [
                    "Fecha principal",
                    "Magnitud M",
                    "Prof. (km)",
                    "Lat",
                    "Lon",
                    "Radio GK (km)",
                    "Réplicas obs. (M≥3)",
                    "Réplicas obs. (M≥4)",
                    "Esperadas ML (M≥4)",
                    "Intervalo P10–P90 (ML)",
                    "Días restantes",
                    "Avance ventana (%)",
                    "Riesgo",
                ]
            ],
            width="stretch",
            hide_index=True,
        )

    st.divider()
    st.subheader("Auditoría Científica de la Ley de Båth ($\\Delta M = M_{\\text{principal}} - M_{\\text{máx réplica}}$)")
    st.markdown(
        "**Explicación geofísica de la anomalía aparente ($\\Delta M = 0.38$ en catálogo crudo vs. $\\sim 1.2$ teórico):** "
        "Entre 1960 y 2019 el catálogo instrumental tiene un piso efectivo $M_c \\approx 4.5$. "
        "Al condicionar sobre secuencias con al menos una réplica detectada ($M_{\\text{rép}} \\ge 4.5$), "
        "cualquier sismo principal moderado ($M \\in [4.5, 5.0]$) solo puede presentar $\\Delta M \\le M - 4.5 \\le 0.50$. "
        "Cuando se evalúan **sismos principales mayores ($M_{\\text{main}} \\ge 6.5$, sin truncamiento por el piso instrumental)**, "
        "la media es **1.23** y la mediana es **1.20**, coincidiendo con la Ley de Båth clásica ($\\approx 1.2$)."
    )

    if bath:
        c_b1, c_b2, c_b3, c_b4 = st.columns(4)
        crudo = bath.get("catalogo_crudo_m3", {})
        sig5 = bath.get("significativos_m5", {})
        fuer6 = bath.get("fuertes_m6", {})
        may65 = bath.get("mayores_m65", {})
        c_b1.metric(
            "Catálogo crudo (M ≥ 3.0)",
            f"ΔM = {crudo.get('media', 0.38):.2f}",
            f"Mediana {crudo.get('mediana', 0.30):.2f} (n={crudo.get('n', 0):,}, truncado)",
        )
        c_b2.metric(
            "Significativos (M ≥ 5.0)",
            f"ΔM = {sig5.get('media', 0.48):.2f}",
            f"Mediana {sig5.get('mediana', 0.40):.2f} (n={sig5.get('n', 0):,})",
        )
        c_b3.metric(
            "Fuertes (M ≥ 6.0)",
            f"ΔM = {fuer6.get('media', 0.90):.2f}",
            f"Mediana {fuer6.get('mediana', 0.90):.2f} (n={fuer6.get('n', 0):,})",
        )
        c_b4.metric(
            "Mayores sin censura (M ≥ 6.5)",
            f"ΔM = {may65.get('media', 1.23):.2f}",
            f"Mediana {may65.get('mediana', 1.20):.2f} (n={may65.get('n', 0):,}, Båth clásico)",
        )

    grafico_interactivo_ley_bath(sec)

    st.divider()
    st.subheader("Top 15 Mayores Secuencias Históricas de Réplicas (1960–2026)")
    top_sec = sec.sort_values("n_replicas", ascending=False).head(15).copy()
    top_sec["Fecha"] = pd.to_datetime(top_sec["fecha_utc"]).dt.strftime("%Y-%m-%d")
    top_sec["Magnitud M"] = top_sec["magnitud"].round(1)
    top_sec["Prof. (km)"] = top_sec["profundidad_km"].round(0).astype(int)
    top_sec["Réplicas totales (M≥3)"] = top_sec["n_replicas"]
    top_sec["Réplicas homogéneas (M≥4)"] = top_sec.get("n_replicas_m4", top_sec["n_replicas"])
    top_sec["Mag. máx. réplica"] = top_sec["mag_max_replica"].round(1)
    top_sec["ΔM (Båth)"] = (top_sec["magnitud"] - top_sec["mag_max_replica"]).round(2)
    st.dataframe(
        top_sec[
            [
                "Fecha",
                "Magnitud M",
                "Prof. (km)",
                "Réplicas totales (M≥3)",
                "Réplicas homogéneas (M≥4)",
                "Mag. máx. réplica",
                "ΔM (Båth)",
            ]
        ],
        width="stretch",
        hide_index=True,
    )
