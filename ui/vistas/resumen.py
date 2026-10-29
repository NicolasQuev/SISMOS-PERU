"""Vista 01 · Sala de Situación (Mapa principal + KPIs con Sparklines + Feed de Últimos Eventos)."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import streamlit as st

from ui.componentes.mapa import mapa_interactivo_pydeck
from ui.datos import ciudad_mas_cercana, fmt_pct


@st.cache_data(show_spinner=False)
def _calcular_sparklines_situacion(_n_cat: int, cat: pd.DataFrame, sec: pd.DataFrame) -> dict[str, list[int]]:
    """Genera las series históricas reales (1960–2026) para los sparklines de las 4 tarjetas KPI."""
    anios_cat = pd.to_datetime(cat["fecha_utc"]).dt.year
    anios_sec = pd.to_datetime(sec["fecha_utc"]).dt.year
    bins = list(range(1960, 2030, 5))

    s_total, _ = np.histogram(anios_cat, bins=bins)
    s_princ, _ = np.histogram(anios_sec, bins=bins)

    sec_m5 = sec[sec["magnitud"] >= 5.0]
    s_m5, _ = np.histogram(pd.to_datetime(sec_m5["fecha_utc"]).dt.year, bins=bins)

    sec_m58 = sec[sec["magnitud"] >= 5.8]
    s_m6, _ = np.histogram(pd.to_datetime(sec_m58["fecha_utc"]).dt.year, bins=bins)

    return {
        "total": [int(x) for x in s_total],
        "principales": [int(x) for x in s_princ],
        "m5": [int(x) for x in s_m5],
        "m6": [int(x) for x in s_m6],
    }


def renderizar_vista_resumen(
    cerebro: dict[str, Any],
    df_activas: pd.DataFrame,
) -> None:
    cat = cerebro["catalogo"]
    sec = cerebro["secuencias"]
    pron = cerebro["pronostico_nacional"]
    reg = cerebro["pronostico_regional"]
    m_ml = cerebro["modelo"].metricas
    bench_ing = cerebro.get("benchmark_ingesta", {})
    bench_dec = cerebro.get("benchmark_declustering", {})

    t_max = cat["fecha_utc"].max()
    df_rec = cat[cat["fecha_utc"] >= t_max - pd.Timedelta(days=365)].copy()
    sparks = _calcular_sparklines_situacion(len(cat), cat, sec)

    p30_m5 = pron[(pron["horizonte_dias"] == 30) & (pron["magnitud_umbral"] == 5.0)]
    p30_m6 = pron[(pron["horizonte_dias"] == 30) & (pron["magnitud_umbral"] == 6.0)]
    val_m5 = float(p30_m5["prob_al_menos_uno"].iloc[0]) if len(p30_m5) else None
    val_m6 = float(p30_m6["prob_al_menos_uno"].iloc[0]) if len(p30_m6) else None

    # Layout 2 columnas asimétricas estilo Sala de Situación (Mockup 01)
    col_mapa, col_telemetria = st.columns([2.75, 1.15])

    with col_mapa:
        mapa_interactivo_pydeck(df_rec, df_reg=reg, df_activas=df_activas)

    with col_telemetria:
        st.metric(
            "Sismos analizados (IGP)",
            f"{len(cat):,}",
            "Catálogo 1960–2026",
            chart_data=sparks["total"],
            chart_type="area",
        )
        st.metric(
            "Sismos principales",
            f"{len(sec):,}",
            f"+{int(cat['es_replica'].sum()):,} réplicas asociadas",
            chart_data=sparks["principales"],
            chart_type="area",
        )
        st.metric(
            "Prob. M ≥ 5.0 (30d)",
            fmt_pct(val_m5),
            "Perú (ocurre ~1 cada 10 días)",
            chart_data=sparks["m5"],
            chart_type="line",
        )
        st.metric(
            "Prob. M ≥ 6.0 (30d)",
            fmt_pct(val_m6),
            "Perú (ocurre ~1 cada 3 meses)",
            chart_data=sparks["m6"],
            chart_type="bar",
        )

        # Feed compacto de Últimos Eventos (como en la esquina inferior derecha del Mockup 01)
        ultimos_5 = df_rec.sort_values("fecha_utc", ascending=False).head(5)
        filas_html = []
        for _, ev in ultimos_5.iterrows():
            c_nom, c_dist = ciudad_mas_cercana(float(ev["latitud"]), float(ev["longitud"]))
            f_txt = pd.Timestamp(ev["fecha_utc"]).strftime("%d/%m %H:%M UTC")
            mag_v = float(ev["magnitud"])
            prof_v = float(ev["profundidad_km"])
            color_dot = "#D9654B" if prof_v < 60 else ("#5B8DB8" if prof_v < 300 else "#D9A441")
            filas_html.append(
                f'<div class="event-feed-row">'
                f"<div>"
                f'<div class="event-loc"><span style="color:{color_dot};">●</span> {c_dist:.0f} km de {c_nom}</div>'
                f'<div class="event-sub">{f_txt} · {"Réplica" if ev["es_replica"] else "Principal"}</div>'
                f"</div>"
                f"<div>"
                f'<div class="event-mag">M {mag_v:.1f}</div>'
                f'<div class="event-depth">{prof_v:.0f} km</div>'
                f"</div>"
                f"</div>"
            )
        feed_html = (
            '<div class="event-feed-card">'
            '<div class="event-feed-header"><span>Últimos eventos IGP</span><span>Mag / Prof</span></div>'
            + "".join(filas_html)
            + "</div>"
        )
        st.markdown(feed_html, unsafe_allow_html=True)

    with st.expander("📖 Guía rápida: ¿Cómo funciona el Agente Sísmico del Perú?"):
        a1, a2, a3, a4 = st.columns(4)
        with a1:
            st.markdown(
                f'<div class="arch-step"><h4>1. Percepción (Datos IGP)</h4>'
                f"<p>Descarga los sismos oficiales del IGP y los guarda en formato Parquet (<b>{bench_ing.get('speedup_x', 0):.0f}x más rápido</b> que abrir el Excel).</p></div>",
                unsafe_allow_html=True,
            )
        with a2:
            st.markdown(
                f'<div class="arch-step"><h4>2. Razonamiento (Réplicas)</h4>'
                f"<p>Separa cada sismo principal de sus réplicas con la ventana Gardner-Knopoff (<b>{bench_dec.get('speedup_x', 0):.1f}x más rápido</b>).</p></div>",
                unsafe_allow_html=True,
            )
        with a3:
            roc_auc = m_ml.get("hurdle_etapa1", {}).get("roc_auc", 0.85)
            st.markdown(
                f'<div class="arch-step"><h4>3. Memoria (IA en 2 Etapas)</h4>'
                f"<p>Predice si habrá réplicas (<b>ROC-AUC {roc_auc:.2f}</b>) y estima cuántas serán con rango P10–P90.</p></div>",
                unsafe_allow_html=True,
            )
        with a4:
            st.markdown(
                '<div class="arch-step"><h4>4. Pronóstico por Zonas</h4>'
                "<p>Divide el Perú en 17 zonas Voronoi para calcular la probabilidad de sismos a 7, 30, 90 y 365 días.</p></div>",
                unsafe_allow_html=True,
            )
