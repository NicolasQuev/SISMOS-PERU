"""Vista 02 · Pronóstico Nacional y Regional (Controles segmentados + Mapa Voronoi + Ranking con barras de error)."""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd
import pydeck as pdk
import streamlit as st

from agente_sismico.config import RUTA_CONTORNO_PERU
from agente_sismico.visualizacion import celdas_voronoi_recortadas_peru
from ui.componentes.graficos_interactivos import (
    grafico_interactivo_gutenberg_richter,
    grafico_interactivo_ranking_regional,
)
from ui.datos import cargar_contorno_peru, fmt_pct, fmt_retorno_dias


def _calcular_regiones_dinamicas(
    reg: pd.DataFrame,
    horizonte_dias: int,
    mag_umbral: float,
) -> pd.DataFrame:
    """Escala la probabilidad Poisson de cada región para el horizonte (7, 30, 90, 365d) y magnitud elegidos."""
    df = reg.copy()
    # Recuperar tasa base a 30 días de M>=5.0 y M>=6.0 y escalar con el parámetro b regional
    p30_m5 = df["prob_30d_m50"].fillna(0.05).clip(0.001, 0.999)
    lambda_30d_m5 = -np.log(1.0 - p30_m5)
    b_reg = df.get("b_valor", pd.Series([1.0] * len(df))).fillna(1.0).clip(0.65, 1.35)

    # Relación Gutenberg-Richter: lambda(M) = lambda(5.0) * 10^(-b * (M - 5.0))
    factor_mag = np.power(10.0, -b_reg * (float(mag_umbral) - 5.0))
    lambda_horiz = lambda_30d_m5 * factor_mag * (float(horizonte_dias) / 30.0)
    df["prob_dinamica"] = 1.0 - np.exp(-lambda_horiz)
    return df


def _construir_mapa_voronoi_pronostico(
    df_reg_din: pd.DataFrame,
    horizonte_dias: int,
    mag_umbral: float,
) -> pdk.Deck:
    ciudades_tuplas = [
        (str(r["region"]), float(r["lat_ref"]), float(r["lon_ref"]))
        for _, r in df_reg_din.iterrows()
    ]
    poligonos = celdas_voronoi_recortadas_peru(ciudades_tuplas, RUTA_CONTORNO_PERU)
    max_p = max(float(df_reg_din["prob_dinamica"].max()), 0.05)

    celdas = []
    etiquetas = []
    for _, r in df_reg_din.iterrows():
        nom = str(r["region"])
        poly = poligonos.get(nom)
        if not poly:
            continue
        p = float(r["prob_dinamica"])
        ratio = float(np.clip(p / max_p, 0.0, 1.0))
        # Gradiente azul acero como en el Mockup 02 (#1B2A3B -> #5B8DB8 -> #9CC4E4)
        red = int(24 + ratio * 95)
        green = int(42 + ratio * 125)
        blue = int(62 + ratio * 150)
        celdas.append(
            {
                "region": nom,
                "polygon": poly,
                "fill_color": [red, green, blue, 185],
                "line_color": [18, 24, 33, 230],
                "prob_txt": f"{p * 100:.1f}%",
                "Sub": f"Horizonte: {horizonte_dias} dias | M >= {mag_umbral:.1f}",
            }
        )
        nom_ascii = nom.encode("ascii", "ignore").decode("ascii") or nom
        etiquetas.append(
            {
                "lon": float(r["lon_ref"]),
                "lat": float(r["lat_ref"]),
                "txt": nom_ascii,
            }
        )

    capas = [
        pdk.Layer(
            "PolygonLayer",
            data=celdas,
            get_polygon="polygon",
            filled=True,
            stroked=True,
            get_fill_color="fill_color",
            get_line_color="line_color",
            line_width_min_pixels=1.5,
            pickable=True,
        ),
        pdk.Layer(
            "TextLayer",
            data=etiquetas,
            get_position="[lon, lat]",
            get_text="txt",
            get_color=[230, 237, 243, 225],
            get_size=11,
            character_set="'auto'",
            pickable=False,
        ),
    ]
    contorno = cargar_contorno_peru()
    if contorno:
        capas.append(
            pdk.Layer(
                "PathLayer",
                data=contorno,
                get_path="path",
                get_color=[160, 180, 205, 190],
                width_min_pixels=1.8,
                pickable=False,
            )
        )
    return pdk.Deck(
        map_style="https://basemaps.cartocdn.com/gl/dark-matter-gl-style/style.json",
        initial_view_state=pdk.ViewState(
            latitude=-9.6,
            longitude=-75.0,
            zoom=4.6,
            pitch=0.0,
            bearing=0.0,
        ),
        layers=capas,
        tooltip={
            "html": "<b>{region}</b><br/>Probabilidad: <b>{prob_txt}</b><br/>{Sub}",
            "style": {
                "backgroundColor": "#121821",
                "color": "#E6EDF3",
                "fontSize": "12px",
                "border": "1px solid #233040",
            },
        },
    )


def renderizar_vista_pronostico(cerebro: dict[str, Any]) -> None:
    pron = cerebro["pronostico_nacional"]
    reg = cerebro["pronostico_regional"]
    gr = cerebro["gr_nacional"]
    sec = cerebro["secuencias"]

    # Fila superior: Controles segmentados como en el Mockup 02
    ctrl_izq, ctrl_der = st.columns(2)
    mapa_h = {"7 días": 7, "30 días": 30, "90 días": 90, "1 año": 365}
    mapa_m = {"M ≥ 4.5": 4.5, "M ≥ 5.0": 5.0, "M ≥ 6.0": 6.0, "M ≥ 7.0": 7.0}

    with ctrl_izq:
        sel_h_txt = st.segmented_control(
            "Horizonte de pronóstico",
            options=list(mapa_h.keys()),
            default="30 días",
            key="seg_horizonte_pron",
        )
    with ctrl_der:
        sel_m_txt = st.segmented_control(
            "Magnitud mínima a consultar",
            options=list(mapa_m.keys()),
            default="M ≥ 5.0",
            key="seg_mag_pron",
        )

    horizonte_dias = mapa_h.get(sel_h_txt or "30 días", 30)
    mag_umbral = mapa_m.get(sel_m_txt or "M ≥ 5.0", 5.0)

    df_reg_din = _calcular_regiones_dinamicas(reg, horizonte_dias, mag_umbral)
    df_reg_ord = df_reg_din.sort_values("prob_dinamica", ascending=False).reset_index(drop=True)
    top_reg = df_reg_ord.iloc[0]

    fila_nac = pron[
        (pron["horizonte_dias"] == horizonte_dias)
        & (np.isclose(pron["magnitud_umbral"], mag_umbral))
    ]
    if len(fila_nac) > 0:
        prob_nac = float(fila_nac["prob_al_menos_uno"].iloc[0])
        t_anual = float(fila_nac["tasa_anual_observada"].iloc[0])
        dias_med = 365.25 / max(t_anual, 0.01)
    else:
        # Si se elige M>=4.5, interpolar por Gutenberg-Richter nacional
        fila_m5 = pron[(pron["horizonte_dias"] == 30) & (pron["magnitud_umbral"] == 5.0)]
        t_m5 = float(fila_m5["tasa_anual_observada"].iloc[0]) if len(fila_m5) else 35.0
        t_anual = t_m5 * (10.0 ** (-(mag_umbral - 5.0)))
        prob_nac = 1.0 - float(np.exp(-t_anual * (horizonte_dias / 365.25)))
        dias_med = 365.25 / max(t_anual, 0.01)

    # Layout 2 columnas: Mapa Coroplético Voronoi a la izquierda + Tarjetas y Barras a la derecha (Mockup 02)
    col_mapa_v, col_der_v = st.columns([1.15, 1.85])

    with col_mapa_v:
        deck_v = _construir_mapa_voronoi_pronostico(df_reg_din, horizonte_dias, mag_umbral)
        st.pydeck_chart(deck_v, width="stretch", height=510)
        st.caption(
            f"Mapa de **17 zonas Voronoi** coloreado según la probabilidad de al menos un sismo "
            f"**M ≥ {mag_umbral:.1f}** en los próximos **{horizonte_dias} días**."
        )

    with col_der_v:
        g1, g2 = st.columns(2)
        g1.metric(
            f"Probabilidad Nacional ({sel_m_txt or 'M ≥ 5.0'})",
            fmt_pct(prob_nac),
            f"Horizonte: {sel_h_txt or '30 días'} (ocurre cada {fmt_retorno_dias(dias_med)})",
        )
        g2.metric(
            f"Zona con mayor probabilidad: {top_reg['region']}",
            fmt_pct(top_reg["prob_dinamica"]),
            f"2° lugar: {df_reg_ord.iloc[1]['region']} ({fmt_pct(df_reg_ord.iloc[1]['prob_dinamica'])})",
        )

        grafico_interactivo_ranking_regional(
            df_reg_din,
            col_prob="prob_dinamica",
            titulo_grafico=f"Probabilidad {sel_m_txt or 'M ≥ 5.0'} · próximos {sel_h_txt or '30 días'} (con barra de incertidumbre)",
        )

        with st.container(border=True):
            st.markdown(
                f"**¿Cómo leer este pronóstico (Gutenberg-Richter + Poisson)?**  \n"
                f"Nadie puede predecir el día ni la hora exacta de un temblor, pero en los últimos **66 años del IGP** "
                f"un sismo **{sel_m_txt or 'M ≥ 5.0'}** ha ocurrido en el Perú en promedio cada **{fmt_retorno_dias(dias_med)}**. "
                f"Por eso, en una ventana de **{sel_h_txt or '30 días'}**, la probabilidad acumulada nacional es **{fmt_pct(prob_nac)}** "
                f"y la zona más activa es **{top_reg['region']} ({fmt_pct(top_reg['prob_dinamica'])})**."
            )

    with st.expander("📊 Ver tabla completa de las 17 regiones, megasismos históricos (desde 1471) y curva Gutenberg-Richter"):
        grafico_interactivo_gutenberg_richter(sec, gr)
        anio_actual = datetime.now(timezone.utc).year
        filas_r = []
        for _, r in df_reg_ord.iterrows():
            n_h = int(r["n_megasismos_hist"])
            T_h = r["periodo_retorno_megasismo_anios"]
            u_h = r["ultimo_megasismo_anio"]
            umbral_h = r["umbral_megasismo_usado"]
            if n_h >= 2 and not np.isnan(T_h):
                hist_str = f"Cada ~{T_h:.0f} años ({n_h} registrados, M≥{umbral_h:.1f})"
            elif n_h == 1:
                hist_str = f"1 registrado en la historia (M≥{umbral_h:.1f})"
            else:
                hist_str = "Sin registro de megasismos"
            ult_str = (
                "—"
                if (u_h is None or np.isnan(u_h))
                else f"Año {int(u_h)} (hace {anio_actual - int(u_h)} años)"
            )
            filas_r.append(
                {
                    "Región / Zona": r["region"],
                    f"Prob. ({sel_m_txt}, {sel_h_txt})": fmt_pct(r["prob_dinamica"]),
                    "Prob. M ≥ 5.0 (30d)": fmt_pct(r["prob_30d_m50"]),
                    "Prob. M ≥ 6.0 (30d)": fmt_pct(r["prob_30d_m60"]),
                    "¿Cada cuánto ocurre un M ≥ 6.0?": fmt_retorno_dias(r["periodo_retorno_m60_dias"]),
                    "Grandes terremotos (desde 1471)": hist_str,
                    "Último gran terremoto": ult_str,
                }
            )
        st.dataframe(pd.DataFrame(filas_r), width="stretch", hide_index=True)
