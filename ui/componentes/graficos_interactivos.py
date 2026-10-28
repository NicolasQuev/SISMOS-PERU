"""Gráficos interactivos Altair con paleta accesible Okabe-Ito para el panel Streamlit."""
from __future__ import annotations

from typing import Any

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st


def _configurar_tema_oscuro(chart: alt.Chart, height: int = 330) -> alt.Chart:
    return (
        chart.properties(height=height, background="#141820")
        .configure_axis(
            labelColor="#b1bac4",
            titleColor="#e6edf3",
            gridColor="#222731",
            domainColor="#343d4d",
        )
        .configure_legend(
            labelColor="#d0dae5",
            titleColor="#e6edf3",
        )
        .configure_title(
            color="#e6edf3",
            fontSize=14,
            anchor="start",
        )
        .configure_view(strokeWidth=0)
    )


def grafico_interactivo_ranking_regional(df_reg: pd.DataFrame) -> None:
    if df_reg is None or len(df_reg) == 0:
        st.info("Sin datos regionales disponibles.")
        return
    df = df_reg.copy()
    df["prob_m50_pct"] = (df["prob_30d_m50"] * 100.0).round(1)
    df["prob_m60_pct"] = (df["prob_30d_m60"] * 100.0).round(1)

    bars = (
        alt.Chart(df)
        .mark_bar(cornerRadiusEnd=5)
        .encode(
            x=alt.X("prob_m50_pct:Q", title="Probabilidad a 30 días M ≥ 5.0 (%)"),
            y=alt.Y("region:N", sort="-x", title="Zona Voronoi / Ciudad de referencia"),
            color=alt.Color(
                "prob_m50_pct:Q",
                scale=alt.Scale(range=["#56B4E9", "#009E73", "#E69F00", "#D55E00"]),
                legend=alt.Legend(title="P(M≥5, 30d) %"),
            ),
            tooltip=[
                alt.Tooltip("region:N", title="Región Voronoi"),
                alt.Tooltip("prob_m50_pct:Q", title="Prob. M≥5.0 (30d) %"),
                alt.Tooltip("prob_m60_pct:Q", title="Prob. M≥6.0 (30d) %"),
                alt.Tooltip("n_principales_m5:Q", title="Sismos principales M≥5"),
                alt.Tooltip("b_valor:Q", title="Parámetro b (GR)", format=".2f"),
            ],
        )
        .properties(title="Probabilidad Poisson a 30 días (M ≥ 5.0) por Celda Voronoi Regional")
    )
    st.altair_chart(_configurar_tema_oscuro(bars, height=420), width="stretch")


def grafico_interactivo_gutenberg_richter(secuencias: pd.DataFrame, gr_params: dict[str, Any]) -> None:
    mags = secuencias["magnitud"].dropna().to_numpy()
    if len(mags) == 0:
        return
    umbrales = np.round(np.arange(3.5, 7.8, 0.2), 1)
    dur_anios = float(gr_params.get("duracion_anios", 66.0))
    filas = []
    for m in umbrales:
        n_obs = int((mags >= m).sum())
        if n_obs > 0:
            tasa_anual = n_obs / max(dur_anios, 1.0)
            filas.append(
                {
                    "Magnitud": float(m),
                    "Tasa_anual": tasa_anual,
                    "Log10_tasa": float(np.log10(tasa_anual)),
                    "Serie": "Observado (Catálogo IGP)",
                }
            )
    a = float(gr_params.get("a", 5.0))
    b = float(gr_params.get("b", 1.0))
    mc = float(gr_params.get("mc", 5.0))
    for m in umbrales[umbrales >= mc]:
        log_teo = a - b * float(m) - np.log10(max(dur_anios, 1.0))
        filas.append(
            {
                "Magnitud": float(m),
                "Tasa_anual": float(10.0**log_teo),
                "Log10_tasa": float(log_teo),
                "Serie": f"Ajuste Gutenberg-Richter (b={b:.2f}, Mc={mc:.1f})",
            }
        )
    df_gr = pd.DataFrame(filas)
    chart = (
        alt.Chart(df_gr)
        .mark_line(point=True, strokeWidth=2.5)
        .encode(
            x=alt.X("Magnitud:Q", title="Magnitud umbral M"),
            y=alt.Y("Log10_tasa:Q", title="log10(N ≥ M por año)"),
            color=alt.Color(
                "Serie:N",
                scale=alt.Scale(range=["#56B4E9", "#E69F00"]),
                legend=alt.Legend(orient="top"),
            ),
            tooltip=[
                alt.Tooltip("Serie:N", title="Curva"),
                alt.Tooltip("Magnitud:Q", title="Magnitud M", format=".1f"),
                alt.Tooltip("Tasa_anual:Q", title="Eventos / año", format=".3f"),
                alt.Tooltip("Log10_tasa:Q", title="log10(N/año)", format=".2f"),
            ],
        )
        .properties(title="Ley de Gutenberg-Richter Nacional (Frecuencia vs. Magnitud)")
        .interactive()
    )
    st.altair_chart(_configurar_tema_oscuro(chart, height=340), width="stretch")


def grafico_interactivo_ley_bath(secuencias: pd.DataFrame) -> None:
    con_rep = secuencias[secuencias["n_replicas"] > 0].copy()
    if len(con_rep) == 0:
        return
    con_rep["delta_m"] = (con_rep["magnitud"] - con_rep["mag_max_replica"]).round(2)
    conds = [
        con_rep["magnitud"] >= 6.5,
        con_rep["magnitud"] >= 5.0,
    ]
    con_rep["Regimen_Magnitud"] = np.select(
        conds,
        [
            "M ≥ 6.5 (Sin truncamiento Mc, media ~1.23)",
            "5.0 ≤ M < 6.5 (Truncamiento moderado)",
        ],
        default="M < 5.0 (Sesgado por piso Mc ~4.5)",
    )
    hist = (
        alt.Chart(con_rep)
        .mark_bar(opacity=0.88)
        .encode(
            x=alt.X("delta_m:Q", bin=alt.Bin(step=0.2), title="ΔM = M_principal − M_máx_réplica"),
            y=alt.Y("count():Q", title="Número de secuencias"),
            color=alt.Color(
                "Regimen_Magnitud:N",
                scale=alt.Scale(range=["#009E73", "#56B4E9", "#D55E00"]),
                legend=alt.Legend(orient="top", title="Régimen de Completitud"),
            ),
            tooltip=[
                alt.Tooltip("Regimen_Magnitud:N", title="Régimen"),
                alt.Tooltip("count():Q", title="Secuencias"),
            ],
        )
        .properties(
            title="Distribución de la Ley de Båth (ΔM) desglosada por Truncamiento Instrumental"
        )
    )
    regla = (
        alt.Chart(pd.DataFrame({"teorico": [1.2], "etiqueta": ["Båth clásico ΔM = 1.2"]}))
        .mark_rule(color="#F0E442", strokeDash=[6, 4], strokeWidth=2.5)
        .encode(x="teorico:Q", tooltip=["etiqueta:N"])
    )
    st.altair_chart(_configurar_tema_oscuro(hist + regla, height=340), width="stretch")


def grafico_interactivo_importancia_features(df_imp: pd.DataFrame) -> None:
    if df_imp is None or len(df_imp) == 0:
        return
    chart = (
        alt.Chart(df_imp)
        .mark_bar(cornerRadiusEnd=5, color="#56B4E9")
        .encode(
            x=alt.X("Importancia (%):Q", title="Importancia relativa (%)"),
            y=alt.Y("Variable:N", sort="-x", title="Variable sismotectónica"),
            tooltip=[
                alt.Tooltip("Variable:N", title="Feature"),
                alt.Tooltip("Importancia (%):Q", title="Importancia (%)"),
                alt.Tooltip("Significado:N", title="Interpretación geofísica"),
            ],
        )
        .properties(title="Importancia de Variables Sismotectónicas (Random Forest Mc ≥ 4.0)")
    )
    st.altair_chart(_configurar_tema_oscuro(chart, height=320), width="stretch")


def grafico_interactivo_backtest_decadas(df_bt: pd.DataFrame) -> None:
    if df_bt is None or len(df_bt) == 0:
        return
    df_m = df_bt.melt(
        id_vars=["Ventana de Prueba", "Umbral", "Prob. Poisson (1 año)"],
        value_vars=["Años con Sismo (Real)", "Años Esperados (Modelo)"],
        var_name="Serie",
        value_name="Anios",
    )
    chart = (
        alt.Chart(df_m)
        .mark_bar(cornerRadiusEnd=4)
        .encode(
            x=alt.X("Umbral:N", title="Umbral de magnitud"),
            y=alt.Y("Anios:Q", title="Años con ≥ 1 evento (de 10 años)"),
            xOffset="Serie:N",
            color=alt.Color(
                "Serie:N",
                scale=alt.Scale(range=["#009E73", "#E69F00"]),
                legend=alt.Legend(orient="top"),
            ),
            column=alt.Column(
                "Ventana de Prueba:N",
                header=alt.Header(labelColor="#f8fafc", titleColor="#38bdf8"),
            ),
            tooltip=[
                alt.Tooltip("Ventana de Prueba:N", title="Década"),
                alt.Tooltip("Umbral:N", title="Magnitud"),
                alt.Tooltip("Serie:N", title="Métrica"),
                alt.Tooltip("Anios:Q", title="Años (de 10)", format=".1f"),
                alt.Tooltip("Prob. Poisson (1 año):N", title="Prob. anual"),
            ],
        )
        .properties(width=180, height=260)
        .configure_axis(labelColor="#cbd5e1", titleColor="#f8fafc", gridColor="#1e293b")
        .configure_legend(labelColor="#e2e8f0", titleColor="#f8fafc")
        .configure_view(strokeWidth=0)
    )
    st.altair_chart(chart)
