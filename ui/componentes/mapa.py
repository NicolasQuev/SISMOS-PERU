"""Mapas interactivos PyDeck (Sala de Situación, Inspector de Secuencias y Simulador con Anillos)."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import pydeck as pdk
import streamlit as st

from agente_sismico.config import RUTA_CONTORNO_PERU
from agente_sismico.visualizacion import celdas_voronoi_recortadas_peru
from ui.datos import (
    cargar_contorno_peru,
    ciudad_mas_cercana,
    fmt_fecha_corta,
    fmt_pct,
    fmt_retorno_dias,
)

# Trazo geofísico aproximado del eje de la Fosa Perú-Chile (Placa de Nazca) frente al litoral peruano
FOSA_PERU_CHILE_COORDS: list[list[float]] = [
    [-82.40, -3.50],
    [-82.25, -5.00],
    [-81.80, -6.50],
    [-81.20, -8.00],
    [-80.55, -9.50],
    [-79.80, -11.00],
    [-79.00, -12.50],
    [-78.05, -14.00],
    [-76.80, -15.30],
    [-75.30, -16.50],
    [-73.80, -17.50],
    [-72.30, -18.40],
    [-71.40, -19.20],
]


def _color_voronoi_prob(prob_m50: float, destacada: bool = False) -> list[int]:
    """Escala acero institucional (#121821 -> #5B8DB8 -> #D9A441)."""
    p = float(np.clip(prob_m50, 0.0, 0.36) / 0.36)
    r = int(32 + p * 125)
    g = int(68 + p * 82)
    b = int(105 + p * 80)
    alpha = 115 if destacada else int(28 + p * 52)
    return [r, g, b, alpha]


def _color_borde_voronoi(prob_m50: float, destacada: bool = False) -> list[int]:
    if destacada:
        return [217, 164, 65, 250]
    p = float(np.clip(prob_m50, 0.0, 0.36) / 0.36)
    r = int(75 + p * 85)
    g = int(118 + p * 55)
    b = int(160 + p * 35)
    return [r, g, b, 145]


@st.cache_data(show_spinner=False)
def _calcular_poligonos_voronoi_cache(
    ciudades_tuplas: tuple[tuple[str, float, float], ...],
) -> dict[str, list[list[float]]]:
    return celdas_voronoi_recortadas_peru(list(ciudades_tuplas), RUTA_CONTORNO_PERU)


def construir_deck_sismico(
    df_filtrado: pd.DataFrame,
    df_rec_total: pd.DataFrame,
    df_reg: pd.DataFrame | None = None,
    df_activas: pd.DataFrame | None = None,
    ver_voronoi: bool = True,
    ver_vigilancia: bool = True,
    ver_gps: bool = True,
    ver_columnas_3d: bool = True,
    ver_fosa: bool = True,
    view_lat: float = -9.5,
    view_lon: float = -75.2,
    view_zoom: float = 4.9,
    view_pitch: float = 34.0,
    view_bearing: float = -6.0,
    zona_destacada: str | None = None,
) -> tuple[pdk.Deck, dict[str, Any]]:
    capas: list[pdk.Layer] = []
    meta: dict[str, Any] = {
        "ultimo_sismo_visible": True,
        "ultimo_sismo_info": None,
        "n_celdas_voronoi": 0,
    }

    contorno = cargar_contorno_peru()
    if contorno:
        capas.append(
            pdk.Layer(
                "PathLayer",
                data=contorno,
                get_path="path",
                get_color=[138, 153, 171, 165],
                width_min_pixels=1.8,
                pickable=False,
            )
        )

    # Línea de la Fosa de Subducción Perú-Chile (Placa de Nazca) como en Mockup 01
    if ver_fosa:
        fosa_data = [
            {
                "path": FOSA_PERU_CHILE_COORDS,
                "fecha_str": "Fosa Peru-Chile (Subduccion)",
                "magnitud": "Convergencia: ~6.5 cm/anio",
                "profundidad_km": "Placa de Nazca bajo Sudamericana",
                "tipo_txt": "Limite geotectonico convergente",
            }
        ]
        capas.append(
            pdk.Layer(
                "PathLayer",
                data=fosa_data,
                get_path="path",
                get_color=[91, 141, 184, 195],
                width_min_pixels=2.2,
                pickable=True,
            )
        )
        etiqueta_fosa = [
            {
                "lon": -78.60,
                "lat": -13.50,
                "etiqueta_mapa": "Fosa de Subduccion (Placa de Nazca)",
            }
        ]
        capas.append(
            pdk.Layer(
                "TextLayer",
                data=etiqueta_fosa,
                get_position="[lon, lat]",
                get_text="etiqueta_mapa",
                get_color=[138, 168, 198, 215],
                get_size=11,
                get_angle=-32,
                character_set="'auto'",
                pickable=False,
            )
        )

    # 1. Capa de Polígonos Voronoi recortados al contorno del Perú
    if ver_voronoi and df_reg is not None and len(df_reg) > 0:
        ciudades_tuplas = tuple(
            (str(r["region"]), float(r["lat_ref"]), float(r["lon_ref"]))
            for _, r in df_reg.iterrows()
        )
        mapa_poligonos = _calcular_poligonos_voronoi_cache(ciudades_tuplas)
        celdas: list[dict[str, Any]] = []
        for _, r in df_reg.iterrows():
            reg_nom = str(r["region"])
            poly = mapa_poligonos.get(reg_nom)
            if not poly:
                continue
            p50 = float(r.get("prob_30d_m50", 0.0) or 0.0)
            p60 = float(r.get("prob_30d_m60", 0.0) or 0.0)
            if np.isnan(p50):
                p50 = 0.0
            if np.isnan(p60):
                p60 = 0.0
            es_dest = bool(zona_destacada and reg_nom == zona_destacada)
            reg_ascii = reg_nom.encode("ascii", "ignore").decode("ascii") or reg_nom
            celdas.append(
                {
                    "region": reg_nom,
                    "lat_ref": float(r["lat_ref"]),
                    "lon_ref": float(r["lon_ref"]),
                    "prob_30d_m50": p50,
                    "prob_30d_m60": p60,
                    "polygon": poly,
                    "fill_color": _color_voronoi_prob(p50, destacada=es_dest),
                    "line_color": _color_borde_voronoi(p50, destacada=es_dest),
                    "fecha_str": f"Region Voronoi: {reg_nom}",
                    "magnitud": f"Prob. M>=5.0 (30d): {p50 * 100:.1f}%",
                    "profundidad_km": f"Prob. M>=6.0 (30d): {p60 * 100:.1f}%",
                    "tipo_txt": "Probabilidad regional agregada (Poisson)",
                    "etiqueta_mapa": f"{reg_ascii} ({p50 * 100:.0f}%)",
                }
            )
        if celdas:
            meta["n_celdas_voronoi"] = len(celdas)
            capas.append(
                pdk.Layer(
                    "PolygonLayer",
                    data=celdas,
                    get_polygon="polygon",
                    filled=True,
                    stroked=True,
                    get_fill_color="fill_color",
                    get_line_color="line_color",
                    line_width_min_pixels=2 if zona_destacada else 1,
                    pickable=True,
                )
            )
            if zona_destacada:
                celda_sel = [c for c in celdas if c["region"] == zona_destacada]
                if celda_sel:
                    capas.append(
                        pdk.Layer(
                            "TextLayer",
                            data=celda_sel,
                            get_position="[lon_ref, lat_ref]",
                            get_text="etiqueta_mapa",
                            get_color=[240, 228, 66, 255],
                            get_size=14,
                            get_alignment_baseline="'center'",
                            background=True,
                            get_background_color=[11, 15, 20, 235],
                            background_padding=[6, 3, 6, 3],
                            character_set="'auto'",
                            pickable=False,
                        )
                    )

    # 2. Capa de Radio de Asociación Espacial Gardner-Knopoff (Secuencias Activas)
    if ver_vigilancia and df_activas is not None and len(df_activas) > 0:
        act = df_activas.head(10).copy()
        act["radio_m"] = (act["radio_km"].astype(float) * 1000.0).clip(lower=14000.0, upper=82000.0)
        act["fecha_str"] = "Secuencia activa #" + act["id_secuencia"].astype(str)
        act["magnitud"] = (
            "M "
            + act["magnitud_principal"].round(1).astype(str)
            + " (Radio GK: "
            + act["radio_km"].round(0).astype(int).astype(str)
            + " km)"
        )
        act["profundidad_km"] = (
            act["profundidad_km"].round(0).astype(int).astype(str)
            + " km | Restan "
            + act["dias_restantes"].round(1).astype(str)
            + " d"
        )
        act["tipo_txt"] = (
            "Replicas obs: "
            + act["replicas_observadas"].astype(str)
            + " | Rango IA: "
            + act.get("replicas_p10_ml", pd.Series([0.0] * len(act))).astype(str)
            + " a "
            + act.get("replicas_p90_ml", pd.Series([0.0] * len(act))).astype(str)
        )
        act_records = act.to_dict(orient="records")
        capas.append(
            pdk.Layer(
                "ScatterplotLayer",
                data=act_records,
                get_position="[longitud, latitud]",
                get_fill_color=[217, 164, 65, 32],
                get_line_color=[217, 164, 65, 205],
                get_radius="radio_m",
                stroked=True,
                filled=True,
                line_width_min_pixels=1.5,
                pickable=True,
            )
        )

    # 3. Capa de Epicentros Filtrados + Columnas 3D de Energía Sísmica
    if len(df_filtrado) > 0:
        df_pts = df_filtrado.copy()
        conds = [
            df_pts["profundidad_km"] < 60.0,
            df_pts["profundidad_km"] < 300.0,
        ]
        # Okabe-Ito accesible: Naranja/Bermellón (<60 km), Azul acero/cielo (60-300 km), Ámbar (>300 km)
        df_pts["r"] = np.select(conds, [217, 91], default=217)
        df_pts["g"] = np.select(conds, [101, 141], default=164)
        df_pts["b"] = np.select(conds, [75, 184], default=65)
        df_pts["radio_m"] = np.clip((df_pts["magnitud"] ** 2.5) * 72.0, 2000.0, 21000.0)
        df_pts["elevacion_3d"] = np.clip(((df_pts["magnitud"] - 2.8) ** 3.1) * 2500.0, 3000.0, 92000.0)
        df_pts["fecha_str"] = pd.to_datetime(df_pts["fecha_utc"]).dt.strftime("%Y-%m-%d %H:%M UTC")
        df_pts["magnitud_str"] = "M " + df_pts["magnitud"].round(1).astype(str)
        df_pts["prof_str"] = df_pts["profundidad_km"].round(0).astype(int).astype(str) + " km"
        df_pts["tipo_txt"] = np.where(df_pts["es_replica"], "Replica", "Sismo principal")
        pts_records = (
            df_pts[
                [
                    "longitud",
                    "latitud",
                    "r",
                    "g",
                    "b",
                    "radio_m",
                    "elevacion_3d",
                    "fecha_str",
                    "magnitud_str",
                    "prof_str",
                    "tipo_txt",
                ]
            ]
            .rename(columns={"magnitud_str": "magnitud", "prof_str": "profundidad_km"})
            .to_dict(orient="records")
        )
        capas.append(
            pdk.Layer(
                "ScatterplotLayer",
                data=pts_records,
                get_position="[longitud, latitud]",
                get_fill_color="[r, g, b, 205]",
                get_line_color=[255, 255, 255, 90],
                get_radius="radio_m",
                radius_min_pixels=3,
                radius_max_pixels=11,
                pickable=True,
                stroked=True,
                filled=True,
                line_width_min_pixels=1,
            )
        )
        if ver_columnas_3d and view_pitch >= 15.0:
            df_col3d = df_pts[df_pts["magnitud"] >= 4.2]
            if len(df_col3d) > 0:
                col_records = (
                    df_col3d[
                        [
                            "longitud",
                            "latitud",
                            "r",
                            "g",
                            "b",
                            "elevacion_3d",
                            "fecha_str",
                            "magnitud_str",
                            "prof_str",
                            "tipo_txt",
                        ]
                    ]
                    .rename(columns={"magnitud_str": "magnitud", "prof_str": "profundidad_km"})
                    .to_dict(orient="records")
                )
                capas.append(
                    pdk.Layer(
                        "ColumnLayer",
                        data=col_records,
                        get_position="[longitud, latitud]",
                        get_elevation="elevacion_3d",
                        elevation_scale=1.0,
                        radius=6200,
                        get_fill_color="[r, g, b, 175]",
                        extruded=True,
                        pickable=True,
                    )
                )

    # 4. Marcador GPS del último sismo registrado
    if len(df_rec_total) > 0:
        idx_ult = df_rec_total["fecha_utc"].idxmax()
        ult = df_rec_total.loc[idx_ult]
        ult_fecha = pd.Timestamp(ult["fecha_utc"])
        visible_en_filtro = bool(
            len(df_filtrado) > 0 and (df_filtrado["fecha_utc"] == ult_fecha).any()
        )
        meta["ultimo_sismo_visible"] = visible_en_filtro

        ciudad_u, dist_u = ciudad_mas_cercana(float(ult["latitud"]), float(ult["longitud"]))
        fecha_u_str = fmt_fecha_corta(ult_fecha)
        mag_u = float(ult["magnitud"])
        prof_u = float(ult["profundidad_km"])
        es_rep_u = bool(ult["es_replica"])

        meta["ultimo_sismo_info"] = {
            "fecha_str": fecha_u_str,
            "magnitud": mag_u,
            "profundidad_km": prof_u,
            "latitud": float(ult["latitud"]),
            "longitud": float(ult["longitud"]),
            "ciudad": ciudad_u,
            "dist_km": dist_u,
            "es_replica": es_rep_u,
        }

        if ver_gps:
            ciudad_ascii = (
                ciudad_u.encode("ascii", "ignore").decode("ascii") or "Peru"
            )
            etiqueta_gps = (
                f"ULTIMO SISMO: M{mag_u:.1f} ({dist_u:.0f}km de {ciudad_ascii})"
            )
            gps_df = [
                {
                    "latitud": float(ult["latitud"]),
                    "longitud": float(ult["longitud"]),
                    "halo_ext": 26000,
                    "pin_int": 7000,
                    "fecha_str": f"ULTIMO SISMO: {fecha_u_str}",
                    "magnitud": f"M {mag_u:.1f}",
                    "profundidad_km": f"{prof_u:.0f} km (a {dist_u:.0f} km de {ciudad_u})",
                    "tipo_txt": (
                        "Replica reciente" if es_rep_u else "Sismo principal reciente"
                    )
                    + ("" if visible_en_filtro else " [Fuera del filtro]"),
                    "etiqueta_mapa": etiqueta_gps,
                }
            ]
            capas.extend(
                [
                    pdk.Layer(
                        "ScatterplotLayer",
                        data=gps_df,
                        get_position="[longitud, latitud]",
                        get_fill_color=[217, 101, 75, 65],
                        get_line_color=[255, 255, 255, 225],
                        get_radius="halo_ext",
                        radius_min_pixels=11,
                        radius_max_pixels=24,
                        stroked=True,
                        filled=True,
                        line_width_min_pixels=2,
                        pickable=False,
                    ),
                    pdk.Layer(
                        "ScatterplotLayer",
                        data=gps_df,
                        get_position="[longitud, latitud]",
                        get_fill_color=[255, 255, 255, 255],
                        get_line_color=[217, 101, 75, 255],
                        get_radius="pin_int",
                        radius_min_pixels=5,
                        radius_max_pixels=10,
                        stroked=True,
                        filled=True,
                        line_width_min_pixels=3,
                        pickable=True,
                    ),
                    pdk.Layer(
                        "TextLayer",
                        data=gps_df,
                        get_position="[longitud, latitud]",
                        get_text="etiqueta_mapa",
                        get_color=[255, 255, 255, 255],
                        get_size=12,
                        get_alignment_baseline="'bottom'",
                        get_pixel_offset=[0, -14],
                        background=True,
                        get_background_color=[140, 45, 25, 235],
                        background_padding=[6, 3, 6, 3],
                        character_set="'auto'",
                        pickable=False,
                    ),
                ]
            )

    deck = pdk.Deck(
        map_style="https://basemaps.cartocdn.com/gl/dark-matter-gl-style/style.json",
        initial_view_state=pdk.ViewState(
            latitude=float(view_lat),
            longitude=float(view_lon),
            zoom=float(view_zoom),
            pitch=float(view_pitch),
            bearing=float(view_bearing),
        ),
        layers=capas,
        tooltip={
            "html": (
                "<div style='max-width:250px;white-space:normal;word-wrap:break-word;line-height:1.35;'>"
                "<b>{fecha_str}</b><br/>"
                "{magnitud}<br/>"
                "{profundidad_km}<br/>"
                "<span style='color:#8A99AB;'>{tipo_txt}</span>"
                "</div>"
            ),
            "style": {
                "backgroundColor": "#121821",
                "color": "#E6EDF3",
                "fontSize": "12px",
                "border": "1px solid #233040",
                "borderRadius": "6px",
                "maxWidth": "265px",
                "whiteSpace": "normal",
            },
        },
    )
    return deck, meta


def construir_deck_simulacion_anillos(
    lat: float,
    lon: float,
    magnitud: float,
    profundidad_km: float,
    radio_gk_km: float,
    ciudad: str,
) -> pdk.Deck:
    """Construye el mapa central del Simulador (Mockup 06) con 3 anillos concéntricos de impacto."""
    anillos = [
        {
            "lat": float(lat),
            "lon": float(lon),
            "radio_m": float(radio_gk_km * 1500.0),
            "fill": [217, 164, 65, 18],
            "line": [217, 164, 65, 130],
            "etiqueta": f"Zona extendida ({radio_gk_km * 1.5:.0f} km)",
        },
        {
            "lat": float(lat),
            "lon": float(lon),
            "radio_m": float(radio_gk_km * 1000.0),
            "fill": [217, 101, 75, 32],
            "line": [217, 164, 65, 215],
            "etiqueta": f"Radio critico Gardner-Knopoff ({radio_gk_km:.0f} km)",
        },
        {
            "lat": float(lat),
            "lon": float(lon),
            "radio_m": float(radio_gk_km * 500.0),
            "fill": [217, 101, 75, 55],
            "line": [217, 101, 75, 240],
            "etiqueta": f"Nucleo de ruptura ({radio_gk_km * 0.5:.0f} km)",
        },
    ]
    epicentro = [
        {
            "lat": float(lat),
            "lon": float(lon),
            "radio_m": 6500.0,
            "etiqueta": f"Epicentro simulado: M {magnitud:.1f} ({profundidad_km:.0f} km)",
        }
    ]
    ciudad_ascii = ciudad.encode("ascii", "ignore").decode("ascii") or "Peru"
    textos = [
        {
            "lat": float(lat) + (radio_gk_km / 111.0),
            "lon": float(lon),
            "txt": f"Radio GK: {radio_gk_km:.0f} km",
        },
        {
            "lat": float(lat) + (radio_gk_km * 1.5 / 111.0),
            "lon": float(lon),
            "txt": f"Alcance 1.5x: {radio_gk_km * 1.5:.0f} km",
        },
        {
            "lat": float(lat),
            "lon": float(lon),
            "txt": f"{ciudad_ascii} (M {magnitud:.1f})",
        },
    ]

    capas = [
        pdk.Layer(
            "ScatterplotLayer",
            data=anillos,
            get_position="[lon, lat]",
            get_radius="radio_m",
            get_fill_color="fill",
            get_line_color="line",
            stroked=True,
            filled=True,
            line_width_min_pixels=2,
            pickable=True,
        ),
        pdk.Layer(
            "ScatterplotLayer",
            data=epicentro,
            get_position="[lon, lat]",
            get_radius="radio_m",
            get_fill_color=[255, 255, 255, 255],
            get_line_color=[217, 101, 75, 255],
            radius_min_pixels=6,
            radius_max_pixels=12,
            stroked=True,
            filled=True,
            line_width_min_pixels=3,
            pickable=True,
        ),
        pdk.Layer(
            "TextLayer",
            data=textos,
            get_position="[lon, lat]",
            get_text="txt",
            get_color=[230, 237, 243, 240],
            get_size=12,
            get_pixel_offset=[0, -10],
            background=True,
            get_background_color=[11, 15, 20, 210],
            background_padding=[5, 2, 5, 2],
            character_set="'auto'",
            pickable=False,
        ),
    ]
    zoom_auto = float(np.clip(8.2 - np.log2(max(radio_gk_km, 25.0) / 30.0), 5.3, 7.6))
    return pdk.Deck(
        map_style="https://basemaps.cartocdn.com/gl/dark-matter-gl-style/style.json",
        initial_view_state=pdk.ViewState(
            latitude=float(lat),
            longitude=float(lon),
            zoom=zoom_auto,
            pitch=22.0,
            bearing=0.0,
        ),
        layers=capas,
        tooltip={
            "html": "<b>{etiqueta}</b>",
            "style": {
                "backgroundColor": "#121821",
                "color": "#E6EDF3",
                "fontSize": "12px",
                "border": "1px solid #233040",
            },
        },
    )


def construir_deck_cluster_secuencia(
    lat_main: float,
    lon_main: float,
    mag_main: float,
    radio_km: float,
    df_replicas: pd.DataFrame,
) -> pdk.Deck:
    """Construye el mini-mapa del inspector de Secuencias (Mockup 03)."""
    anillo = [
        {
            "lat": float(lat_main),
            "lon": float(lon_main),
            "radio_m": float(max(radio_km, 18.0) * 1000.0),
            "info": f"Radio Gardner-Knopoff: {radio_km:.0f} km",
        }
    ]
    main_pt = [
        {
            "lat": float(lat_main),
            "lon": float(lon_main),
            "radio_m": 6000.0,
            "info": f"Sismo Principal M {mag_main:.1f}",
        }
    ]
    capas = [
        pdk.Layer(
            "ScatterplotLayer",
            data=anillo,
            get_position="[lon, lat]",
            get_radius="radio_m",
            get_fill_color=[91, 141, 184, 28],
            get_line_color=[91, 141, 184, 190],
            stroked=True,
            filled=True,
            line_width_min_pixels=1.8,
            pickable=True,
        ),
    ]
    if len(df_replicas) > 0:
        rep = df_replicas.copy()
        rep["info"] = (
            "Replica M "
            + rep["magnitud"].round(1).astype(str)
            + " ("
            + rep["profundidad_km"].round(0).astype(int).astype(str)
            + " km)"
        )
        rep_records = rep[["longitud", "latitud", "info"]].to_dict(orient="records")
        capas.append(
            pdk.Layer(
                "ScatterplotLayer",
                data=rep_records,
                get_position="[longitud, latitud]",
                get_radius=3200,
                radius_min_pixels=3,
                radius_max_pixels=7,
                get_fill_color=[91, 141, 184, 215],
                get_line_color=[230, 237, 243, 120],
                stroked=True,
                filled=True,
                line_width_min_pixels=1,
                pickable=True,
            )
        )
    capas.append(
        pdk.Layer(
            "ScatterplotLayer",
            data=main_pt,
            get_position="[lon, lat]",
            get_radius="radio_m",
            radius_min_pixels=6,
            radius_max_pixels=11,
            get_fill_color=[217, 101, 75, 255],
            get_line_color=[255, 255, 255, 240],
            stroked=True,
            filled=True,
            line_width_min_pixels=2.5,
            pickable=True,
        )
    )
    return pdk.Deck(
        map_style="https://basemaps.cartocdn.com/gl/dark-matter-gl-style/style.json",
        initial_view_state=pdk.ViewState(
            latitude=float(lat_main),
            longitude=float(lon_main),
            zoom=7.0,
            pitch=0.0,
            bearing=0.0,
        ),
        layers=capas,
        tooltip={
            "html": "<b>{info}</b>",
            "style": {
                "backgroundColor": "#121821",
                "color": "#E6EDF3",
                "fontSize": "12px",
                "border": "1px solid #233040",
            },
        },
    )


@st.fragment
def mapa_interactivo_pydeck(
    df_rec: pd.DataFrame,
    df_reg: pd.DataFrame | None = None,
    df_activas: pd.DataFrame | None = None,
) -> None:
    if len(df_rec) == 0:
        st.info("No hay eventos en la ventana seleccionada.")
        return

    idx_ult = df_rec["fecha_utc"].idxmax()
    ult_row = df_rec.loc[idx_ult]
    lat_ult = float(ult_row["latitud"])
    lon_ult = float(ult_row["longitud"])

    if "mapa_lat" not in st.session_state:
        st.session_state["mapa_lat"] = -9.5
        st.session_state["mapa_lon"] = -75.2
        st.session_state["mapa_zoom"] = 4.9
        st.session_state["mapa_pitch"] = 34.0
        st.session_state["mapa_zona_dest"] = None

    destinos: dict[str, tuple[float, float, float, str | None]] = {
        "Vista General del Perú (Completo)": (-9.5, -75.2, 4.9, None),
        "Último Sismo Detectado (Pin GPS)": (lat_ult, lon_ult, 7.8, None),
    }
    if df_activas is not None and len(df_activas) > 0:
        act0 = df_activas.iloc[0]
        destinos[f"Secuencia Activa Mayor (M {act0['magnitud_principal']:.1f})"] = (
            float(act0["latitud"]),
            float(act0["longitud"]),
            7.4,
            None,
        )
    reg_lookup: dict[str, pd.Series] = {}
    if df_reg is not None and len(df_reg) > 0:
        for _, r in df_reg.iterrows():
            nom = str(r["region"])
            reg_lookup[nom] = r
            destinos[f"Zona Voronoi: {nom} ({r['prob_30d_m50'] * 100:.1f}% M≥5)"] = (
                float(r["lat_ref"]),
                float(r["lon_ref"]),
                6.8,
                nom,
            )

    # Fila 1: Controles de Cámara, Zoom y Vista 2D/3D
    z_col1, z_col2, z_col3, z_col4, z_col5, z_col6 = st.columns([2.3, 0.8, 0.8, 1.0, 0.9, 0.9])
    with z_col1:
        opciones_dest = list(destinos.keys())
        sel_dest = st.selectbox(
            "Enfocar o acercar a zona / evento",
            opciones_dest,
            index=0,
            key="sel_enfoque_mapa",
        )
        if st.session_state.get("_ultimo_sel_enfoque") != sel_dest:
            st.session_state["_ultimo_sel_enfoque"] = sel_dest
            d_lat, d_lon, d_zoom, d_zona = destinos[sel_dest]
            st.session_state["mapa_lat"] = d_lat
            st.session_state["mapa_lon"] = d_lon
            st.session_state["mapa_zoom"] = d_zoom
            st.session_state["mapa_zona_dest"] = d_zona

    with z_col2:
        st.write("")
        if st.button("➕ Zoom +", width="stretch", key="btn_zoom_in"):
            st.session_state["mapa_zoom"] = min(float(st.session_state["mapa_zoom"]) + 1.1, 11.5)
    with z_col3:
        st.write("")
        if st.button("➖ Zoom −", width="stretch", key="btn_zoom_out"):
            st.session_state["mapa_zoom"] = max(float(st.session_state["mapa_zoom"]) - 1.1, 3.8)
    with z_col4:
        st.write("")
        if st.button("🎯 Último Sismo", width="stretch", key="btn_focus_gps"):
            st.session_state["mapa_lat"] = lat_ult
            st.session_state["mapa_lon"] = lon_ult
            st.session_state["mapa_zoom"] = 8.0
            st.session_state["mapa_zona_dest"] = None
    with z_col5:
        st.write("")
        if st.button("🌎 Vista Perú", width="stretch", key="btn_reset_peru"):
            st.session_state["mapa_lat"] = -9.5
            st.session_state["mapa_lon"] = -75.2
            st.session_state["mapa_zoom"] = 4.9
            st.session_state["mapa_zona_dest"] = None
    with z_col6:
        st.write("")
        es_3d = float(st.session_state.get("mapa_pitch", 34.0)) > 10.0
        if st.button("📐 2D / 3D", width="stretch", key="btn_toggle_3d"):
            st.session_state["mapa_pitch"] = 0.0 if es_3d else 40.0

    # Capas rápidas
    chk1, chk2, chk3, chk4, chk5 = st.columns(5)
    ver_gps = chk1.checkbox("Pin último sismo", value=True, key="chk_gps_ult")
    ver_voronoi = chk2.checkbox("Zonas regionales", value=True, key="chk_voronoi")
    ver_vigilancia = chk3.checkbox("Círculos de réplicas", value=True, key="chk_vig_rep")
    ver_col3d = chk4.checkbox("Barras 3D (M ≥ 4.2)", value=True, key="chk_col_3d")
    ver_fosa = chk5.checkbox("Fosa de Nazca", value=True, key="chk_fosa")

    # Scrubber temporal y filtro de magnitud (como en la barra inferior del Mockup 01)
    c_f1, c_f2 = st.columns([2.2, 1.0])
    with c_f1:
        dias_ventana = st.slider(
            "⏱️ Línea de tiempo en mapa (últimos N días)",
            15,
            365,
            180,
            15,
            key="mapa_dias",
        )
    with c_f2:
        mag_min = st.slider(
            "Magnitud mínima (M)",
            3.0,
            6.5,
            3.5,
            0.1,
            key="mapa_mag",
        )

    t_max = df_rec["fecha_utc"].max()
    df_f = df_rec[
        (df_rec["fecha_utc"] >= t_max - pd.Timedelta(days=int(dias_ventana)))
        & (df_rec["magnitud"] >= float(mag_min))
    ].copy()

    zona_dest = st.session_state.get("mapa_zona_dest")
    deck, meta = construir_deck_sismico(
        df_filtrado=df_f,
        df_rec_total=df_rec,
        df_reg=df_reg,
        df_activas=df_activas,
        ver_voronoi=ver_voronoi,
        ver_vigilancia=ver_vigilancia,
        ver_gps=ver_gps,
        ver_columnas_3d=ver_col3d,
        ver_fosa=ver_fosa,
        view_lat=float(st.session_state["mapa_lat"]),
        view_lon=float(st.session_state["mapa_lon"]),
        view_zoom=float(st.session_state["mapa_zoom"]),
        view_pitch=float(st.session_state.get("mapa_pitch", 34.0)),
        zona_destacada=zona_dest,
    )

    if zona_dest and zona_dest in reg_lookup:
        zr = reg_lookup[zona_dest]
        st.info(
            f"**Zona enfocada: {zona_dest}** · "
            f"Probabilidad 30 días **M ≥ 5.0: {fmt_pct(zr['prob_30d_m50'])}** · "
            f"**M ≥ 6.0: {fmt_pct(zr['prob_30d_m60'])}** · "
            f"Tiempo medio entre sismos M ≥ 6.0: **{fmt_retorno_dias(zr['periodo_retorno_m60_dias'])}** · "
            f"Sismos principales M ≥ 5.0 desde 1960: **{int(zr['n_principales_m5'])}**"
        )

    st.pydeck_chart(deck, width="stretch", height=540)

    info_u = meta.get("ultimo_sismo_info")
    if info_u:
        nota_filtro = (
            ""
            if meta["ultimo_sismo_visible"]
            else f" · *(Pin visible aunque M {info_u['magnitud']:.1f} < filtro M {mag_min:.1f})*"
        )
        st.caption(
            f"📍 **Último sismo IGP:** **M {info_u['magnitud']:.1f}** a **{info_u['dist_km']:.0f} km de {info_u['ciudad']}** "
            f"({info_u['profundidad_km']:.0f} km prof., `{info_u['fecha_str']}`){nota_filtro} · "
            f"🟠 **Naranja** = Superficial (<60 km) · 🔵 **Azul acero** = Intermedio (60–300 km) · 🟡 **Ámbar** = Profundo (>300 km)."
        )
