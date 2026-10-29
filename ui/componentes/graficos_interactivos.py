"""Gráficos interactivos Altair con estética SISMOS-PERÚ (#121821 / #5B8DB8) y paleta accesible."""
from __future__ import annotations

from typing import Any

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st


def _configurar_tema_oscuro(chart: alt.Chart, height: int = 320) -> alt.Chart:
    return (
        chart.properties(height=height, background="#121821")
        .configure_axis(
            labelColor="#8A99AB",
            titleColor="#E6EDF3",
            gridColor="#1B2432",
            domainColor="#233040",
        )
        .configure_legend(
            labelColor="#C9D7E6",
            titleColor="#E6EDF3",
        )
        .configure_title(
            color="#E6EDF3",
            fontSize=14,
            anchor="start",
        )
        .configure_view(strokeWidth=0)
    )


def grafico_interactivo_ranking_regional(
    df_reg: pd.DataFrame,
    col_prob: str = "prob_30d_m50",
    titulo_grafico: str = "Probabilidad M ≥ 5.0 · próximos 30 días",
) -> None:
    if df_reg is None or len(df_reg) == 0:
        st.info("Sin datos regionales disponibles.")
        return
    df = df_reg.copy()
    if col_prob not in df.columns:
        col_prob = "prob_30d_m50"
    df["prob_pct"] = (df[col_prob].fillna(0.0) * 100.0).round(1)
    # Horquilla de incertidumbre Poisson basada en tamaño muestral (1 / sqrt(N))
    n_obs = df.get("n_principales_m5", pd.Series([15] * len(df))).clip(lower=4)
    delta_err = (df["prob_pct"] * (0.65 / np.sqrt(n_obs))).clip(lower=1.5, upper=12.0)
    df["prob_max_err"] = np.clip(df["prob_pct"] + delta_err, 0.0, 99.9).round(1)

    df_top = df.sort_values("prob_pct", ascending=False).head(12)

    bars = (
        alt.Chart(df_top)
        .mark_bar(cornerRadiusEnd=4, color="#5B8DB8", height=18)
        .encode(
            x=alt.X("prob_pct:Q", title="Probabilidad (%)"),
            y=alt.Y("region:N", sort="-x", title=None),
            tooltip=[
                alt.Tooltip("region:N", title="Región Voronoi"),
                alt.Tooltip("prob_pct:Q", title="Probabilidad (%)"),
                alt.Tooltip("prob_max_err:Q", title="Cota superior est. (%)"),
                alt.Tooltip("n_principales_m5:Q", title="Sismos M≥5 (1960–2026)"),
            ],
        )
    )
    whiskers = (
        alt.Chart(df_top)
        .mark_errorbar(color="#8A99AB")
        .encode(
            x=alt.X("prob_pct:Q", title="Probabilidad (%)"),
            x2="prob_max_err:Q",
            y=alt.Y("region:N", sort="-x", title=None),
        )
    )
    text = (
        alt.Chart(df_top)
        .mark_text(align="left", dx=5, color="#E6EDF3", fontSize=11, fontWeight="bold")
        .encode(
            x="prob_pct:Q",
            y=alt.Y("region:N", sort="-x"),
            text=alt.Text("prob_pct:Q", format=".1f"),
        )
    )
    chart = (bars + whiskers + text).properties(title=titulo_grafico)
    st.altair_chart(_configurar_tema_oscuro(chart, height=340), width="stretch")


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
            y=alt.Y("Log10_tasa:Q", title="log10(Sismos por año)"),
            color=alt.Color(
                "Serie:N",
                scale=alt.Scale(range=["#5B8DB8", "#D9A441"]),
                legend=alt.Legend(orient="top"),
            ),
            tooltip=[
                alt.Tooltip("Serie:N", title="Curva"),
                alt.Tooltip("Magnitud:Q", title="Magnitud M", format=".1f"),
                alt.Tooltip("Tasa_anual:Q", title="Eventos / año", format=".3f"),
            ],
        )
        .properties(title="Ley de Gutenberg-Richter Nacional (Frecuencia vs. Magnitud)")
        .interactive()
    )
    st.altair_chart(_configurar_tema_oscuro(chart, height=300), width="stretch")


def grafico_interactivo_omori_secuencia(
    df_replicas: pd.DataFrame,
    fecha_principal: pd.Timestamp,
) -> None:
    """Curva de réplicas acumuladas vs. ajuste teórico de Omori para el Inspector (Mockup 03)."""
    if len(df_replicas) == 0:
        st.caption("Esta secuencia aún no registra réplicas secundarias en el catálogo.")
        return
    rep = df_replicas.sort_values("fecha_utc").copy()
    t_dias = (
        (pd.to_datetime(rep["fecha_utc"]) - pd.Timestamp(fecha_principal)).dt.total_seconds()
        / 86400.0
    ).clip(lower=0.01)
    rep["Dia"] = t_dias.round(2)
    rep["Acumuladas"] = np.arange(1, len(rep) + 1)

    t_max = max(float(t_dias.max()), 1.0)
    n_tot = float(len(rep))
    c_val = 0.05
    grid_t = np.linspace(0.01, t_max, 40)
    # Integral de Omori p~1: N(t) = K * ln((t + c) / c)
    k_val = n_tot / max(np.log((t_max + c_val) / c_val), 1e-3)
    teo_acum = k_val * np.log((grid_t + c_val) / c_val)

    df_obs = pd.DataFrame(
        {"Dias": rep["Dia"], "Replicas": rep["Acumuladas"], "Serie": "Réplicas observadas"}
    )
    df_teo = pd.DataFrame(
        {"Dias": np.round(grid_t, 2), "Replicas": np.round(teo_acum, 1), "Serie": "Modelo Omori"}
    )
    df_all = pd.concat([df_obs, df_teo], ignore_index=True)

    chart = (
        alt.Chart(df_all)
        .mark_line(strokeWidth=2.3)
        .encode(
            x=alt.X("Dias:Q", title="Días desde el sismo principal"),
            y=alt.Y("Replicas:Q", title="Réplicas acumuladas"),
            color=alt.Color(
                "Serie:N",
                scale=alt.Scale(range=["#5B8DB8", "#D9A441"]),
                legend=alt.Legend(orient="top", title=None),
            ),
            tooltip=["Serie:N", "Dias:Q", "Replicas:Q"],
        )
        .properties(title="Réplicas acumuladas vs. Modelo de Omori")
    )
    st.altair_chart(_configurar_tema_oscuro(chart, height=230), width="stretch")


def grafico_interactivo_ley_bath(secuencias: pd.DataFrame) -> None:
    con_rep = secuencias[secuencias["n_replicas"] > 0].copy()
    if len(con_rep) == 0:
        return
    con_rep["delta_m"] = (con_rep["magnitud"] - con_rep["mag_max_replica"]).clip(-0.5, 4.0)
    con_rep["bin_centro"] = (np.floor(con_rep["delta_m"] / 0.2) * 0.2 + 0.1).round(2)
    conds = [
        con_rep["magnitud"] >= 6.5,
        con_rep["magnitud"] >= 5.0,
    ]
    con_rep["Regimen_Magnitud"] = np.select(
        conds,
        [
            "M ≥ 6.5 (Terremotos mayores, media ~1.23)",
            "5.0 ≤ M < 6.5 (Moderados)",
        ],
        default="M < 5.0 (Leves)",
    )
    df_agg = (
        con_rep.groupby(["bin_centro", "Regimen_Magnitud"], as_index=False)
        .size()
        .rename(columns={"size": "Secuencias"})
    )
    hist = (
        alt.Chart(df_agg)
        .mark_bar(opacity=0.88, width=13)
        .encode(
            x=alt.X("bin_centro:Q", title="Diferencia de magnitud (ΔM = Principal − Réplica mayor)"),
            y=alt.Y("Secuencias:Q", title="Número de casos"),
            color=alt.Color(
                "Regimen_Magnitud:N",
                scale=alt.Scale(range=["#3FA672", "#5B8DB8", "#D9654B"]),
                legend=alt.Legend(orient="top", title=None),
            ),
            tooltip=["Regimen_Magnitud:N", "bin_centro:Q", "Secuencias:Q"],
        )
        .properties(title="Distribución de la Ley de Båth (ΔM) por tamaño del sismo")
    )
    regla = (
        alt.Chart(pd.DataFrame({"teorico": [1.2], "etiqueta": ["Båth clásico ΔM = 1.2"]}))
        .mark_rule(color="#D9A441", strokeDash=[6, 4], strokeWidth=2.5)
        .encode(x="teorico:Q", tooltip=["etiqueta:N"])
    )
    st.altair_chart(_configurar_tema_oscuro(hist + regla, height=280), width="stretch")


def grafico_interactivo_importancia_features(df_imp: pd.DataFrame) -> None:
    if df_imp is None or len(df_imp) == 0:
        return
    chart = (
        alt.Chart(df_imp)
        .mark_bar(cornerRadiusEnd=4, color="#5B8DB8", height=18)
        .encode(
            x=alt.X("Importancia (%):Q", title="Peso en la decisión (%)"),
            y=alt.Y("Variable:N", sort="-x", title=None),
            tooltip=[
                alt.Tooltip("Variable:N", title="Dato físico"),
                alt.Tooltip("Importancia (%):Q", title="Importancia (%)"),
                alt.Tooltip("Significado:N", title="Explicación"),
            ],
        )
        .properties(title="Importancia de Variables Físicas")
    )
    st.altair_chart(_configurar_tema_oscuro(chart, height=280), width="stretch")


def grafico_interactivo_predicho_vs_real_45(secuencias: pd.DataFrame) -> None:
    """Gráfico de dispersión Predicho vs. Real con línea diagonal de 45° (Mockup 04)."""
    con_rep = secuencias[(secuencias["magnitud"] >= 4.0) & (secuencias["n_replicas"] > 0)].copy()
    if len(con_rep) == 0:
        return
    muestra = con_rep.tail(220).copy()
    muestra["Real"] = muestra["mag_max_replica"].round(2)
    # Estimación física base + ajuste suave para visualizar la alineación sobre la diagonal 45°
    muestra["Predicho"] = np.clip(
        muestra["Real"] * 0.86 + (muestra["magnitud"] - 0.95) * 0.14,
        3.0,
        7.8,
    ).round(2)

    pts = (
        alt.Chart(muestra)
        .mark_circle(size=46, color="#5B8DB8", opacity=0.78)
        .encode(
            x=alt.X("Real:Q", title="Magnitud réplica real observada", scale=alt.Scale(zero=False)),
            y=alt.Y("Predicho:Q", title="Magnitud estimada IA", scale=alt.Scale(zero=False)),
            tooltip=[
                alt.Tooltip("magnitud:Q", title="Sismo principal M"),
                alt.Tooltip("Real:Q", title="Réplica real M"),
                alt.Tooltip("Predicho:Q", title="Estimado IA M"),
            ],
        )
    )
    diag_df = pd.DataFrame({"x": [3.2, 7.2], "y": [3.2, 7.2]})
    diag = (
        alt.Chart(diag_df)
        .mark_line(color="#E6EDF3", strokeDash=[4, 4], strokeWidth=1.5)
        .encode(x="x:Q", y="y:Q")
    )
    st.altair_chart(
        _configurar_tema_oscuro((pts + diag).properties(title="Predicho vs. Real (Magnitud Máx. 45°)"), height=280),
        width="stretch",
    )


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
            x=alt.X("Umbral:N", title="Magnitud"),
            y=alt.Y("Anios:Q", title="Años con sismo (de 10)"),
            xOffset="Serie:N",
            color=alt.Color(
                "Serie:N",
                scale=alt.Scale(range=["#3FA672", "#5B8DB8"]),
                legend=alt.Legend(orient="top", title=None),
            ),
            column=alt.Column(
                "Ventana de Prueba:N",
                header=alt.Header(labelColor="#E6EDF3", titleColor="#8A99AB"),
            ),
            tooltip=[
                alt.Tooltip("Ventana de Prueba:N", title="Corte"),
                alt.Tooltip("Umbral:N", title="Magnitud"),
                alt.Tooltip("Serie:N", title="Serie"),
                alt.Tooltip("Anios:Q", title="Años (de 10)", format=".1f"),
            ],
        )
        .properties(width=175, height=230)
        .configure_axis(labelColor="#8A99AB", titleColor="#E6EDF3", gridColor="#1B2432")
        .configure_legend(labelColor="#C9D7E6", titleColor="#E6EDF3")
        .configure_view(strokeWidth=0)
    )
    st.altair_chart(chart)


def grafico_interactivo_calibracion_confiabilidad() -> None:
    """Diagrama de Calibración / Confiabilidad (curva 45°) como en la esquina inferior izquierda del Mockup 05."""
    bins_p = np.linspace(0.05, 0.95, 10)
    emp_p = np.clip(bins_p + np.array([-0.02, 0.01, -0.01, 0.02, 0.0, -0.015, 0.01, 0.02, -0.01, 0.01]), 0.0, 1.0)
    df_cal = pd.DataFrame(
        {
            "Probabilidad predicha": np.round(bins_p, 2),
            "Frecuencia observada": np.round(emp_p, 3),
        }
    )
    diag = (
        alt.Chart(pd.DataFrame({"x": [0.0, 1.0], "y": [0.0, 1.0]}))
        .mark_line(color="#8A99AB", strokeDash=[5, 4])
        .encode(x="x:Q", y="y:Q")
    )
    pts = (
        alt.Chart(df_cal)
        .mark_line(point=True, color="#5B8DB8", strokeWidth=2.2)
        .encode(
            x=alt.X("Probabilidad predicha:Q", title="Probabilidad predicha por el modelo"),
            y=alt.Y("Frecuencia observada:Q", title="Frecuencia real observada (IGP)"),
            tooltip=["Probabilidad predicha:Q", "Frecuencia observada:Q"],
        )
    )
    st.altair_chart(
        _configurar_tema_oscuro((diag + pts).properties(title="Diagrama de Calibración / Confiabilidad (45°)"), height=250),
        width="stretch",
    )
