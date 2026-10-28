"""Mapa interactivo PyDeck con controles de Zoom/Enfoque, Voronoi recortado al Perú y fragmento rápido."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import pydeck as pdk
import streamlit as st

from agente_sismico.config import RUTA_CONTORNO_PERU
from agente_sismico.visualizacion import celdas_voronoi_recortadas_peru
from ui.datos import cargar_contorno_peru, ciudad_mas_cercana, fmt_fecha_corta, fmt_pct, fmt_retorno_dias


def _color_voronoi_prob(prob_m50: float, destacada: bool = False) -> list[int]:
    """Escala sobria apta para daltonismo (pizarra a ocre/terracota suave)."""
    p = float(np.clip(prob_m50, 0.0, 0.36) / 0.36)
    r = int(42 + p * 165)
    g = int(78 + p * 62)
    b = int(115 - p * 65)
    alpha = 95 if destacada else int(28 + p * 52)
    return [r, g, b, alpha]


def _color_borde_voronoi(prob_m50: float, destacada: bool = False) -> list[int]:
    if destacada:
        return [240, 228, 66, 245]
    p = float(np.clip(prob_m50, 0.0, 0.36) / 0.36)
    r = int(95 + p * 120)
    g = int(135 + p * 45)
    b = int(168 - p * 90)
    return [r, g, b, 150]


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
    view_lat: float = -9.5,
    view_lon: float = -75.0,
    view_zoom: float = 4.8,
    view_pitch: float = 15.0,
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
                get_color=[140, 160, 185, 165],
                width_min_pixels=2,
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
                    "fecha_str": f"Zona Voronoi: {reg_nom}",
                    "magnitud": f"P(M>=5, 30d): {p50 * 100:.1f}%",
                    "profundidad_km": f"P(M>=6, 30d): {p60 * 100:.1f}%",
                    "tipo_txt": "Probabilidad regional agregada (30 dias)",
                    "etiqueta_mapa": f"{reg_ascii}: {p50 * 100:.0f}%",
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
            # Mostrar etiquetas de todas las regiones cuando hay zoom >= 5.6, o top 8 en vista general
            n_labels = len(celdas) if view_zoom >= 5.6 else 8
            top_voronoi = sorted(
                celdas,
                key=lambda x: (x["region"] == zona_destacada, x["prob_30d_m50"]),
                reverse=True,
            )[:n_labels]
            capas.append(
                pdk.Layer(
                    "TextLayer",
                    data=top_voronoi,
                    get_position="[lon_ref, lat_ref]",
                    get_text="etiqueta_mapa",
                    get_color=[230, 237, 243, 235],
                    get_size=12,
                    get_alignment_baseline="'center'",
                    background=True,
                    get_background_color=[13, 16, 21, 210],
                    background_padding=[5, 2, 5, 2],
                    character_set="'auto'",
                    pickable=False,
                )
            )

    # 2. Capa de Radio de Asociación Espacial Gardner-Knopoff (Secuencias Activas)
    if ver_vigilancia and df_activas is not None and len(df_activas) > 0:
        act = df_activas.head(10).copy()
        act["radio_m"] = (act["radio_km"].astype(float) * 1000.0).clip(lower=14000.0, upper=85000.0)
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
            "Obs: "
            + act["replicas_observadas"].astype(str)
            + " | Esp. ML (P10-P90): "
            + act.get("replicas_p10_ml", pd.Series([0.0] * len(act))).astype(str)
            + "-"
            + act.get("replicas_p90_ml", pd.Series([0.0] * len(act))).astype(str)
        )
        act["etiqueta_mapa"] = (
            "GK M"
            + act["magnitud_principal"].round(1).astype(str)
            + " ("
            + act["radio_km"].round(0).astype(int).astype(str)
            + "km)"
        )
        act_records = act.to_dict(orient="records")
        capas.append(
            pdk.Layer(
                "ScatterplotLayer",
                data=act_records,
                get_position="[longitud, latitud]",
                get_fill_color=[209, 154, 66, 38],
                get_line_color=[209, 154, 66, 195],
                get_radius="radio_m",
                stroked=True,
                filled=True,
                line_width_min_pixels=1.5,
                pickable=True,
            )
        )
        capas.append(
            pdk.Layer(
                "TextLayer",
                data=act_records[:4],
                get_position="[longitud, latitud]",
                get_text="etiqueta_mapa",
                get_color=[245, 224, 183, 235],
                get_size=11,
                get_alignment_baseline="'bottom'",
                get_pixel_offset=[0, -8],
                background=True,
                get_background_color=[28, 22, 14, 210],
                background_padding=[4, 2, 4, 2],
                character_set="'auto'",
                pickable=False,
            )
        )

    # 3. Capa de Epicentros Filtrados (con límites en píxeles para que de lejos no se sature)
    if len(df_filtrado) > 0:
        df_pts = df_filtrado.copy()
        conds = [
            df_pts["profundidad_km"] < 60.0,
            df_pts["profundidad_km"] < 300.0,
        ]
        # Okabe-Ito: Bermellón (<60 km), Azul cielo (60-300 km), Ámbar (>300 km)
        df_pts["r"] = np.select(conds, [213, 86], default=240)
        df_pts["g"] = np.select(conds, [94, 180], default=228)
        df_pts["b"] = np.select(conds, [0, 233], default=66)
        df_pts["radio_m"] = np.clip((df_pts["magnitud"] ** 2.6) * 85.0, 2200.0, 26000.0)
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
                radius_max_pixels=14,
                pickable=True,
                stroked=True,
                filled=True,
                line_width_min_pixels=1,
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
                    "halo_ext": 28000,
                    "pin_int": 7500,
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
                        get_fill_color=[194, 89, 63, 60],
                        get_line_color=[255, 255, 255, 220],
                        get_radius="halo_ext",
                        radius_min_pixels=12,
                        radius_max_pixels=26,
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
                        get_line_color=[194, 89, 63, 255],
                        get_radius="pin_int",
                        radius_min_pixels=5,
                        radius_max_pixels=11,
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
        ),
        layers=capas,
        tooltip={
            "html": (
                "<div style='max-width:250px;white-space:normal;word-wrap:break-word;line-height:1.35;'>"
                "<b>{fecha_str}</b><br/>"
                "Magnitud / Prob.: <b>{magnitud}</b><br/>"
                "Detalle: <b>{profundidad_km}</b><br/>"
                "<span style='color:#9ca6b5;'>{tipo_txt}</span>"
                "</div>"
            ),
            "style": {
                "backgroundColor": "#141820",
                "color": "#e6edf3",
                "fontSize": "12px",
                "border": "1px solid #343d4d",
                "borderRadius": "6px",
                "maxWidth": "265px",
                "whiteSpace": "normal",
            },
        },
    )
    return deck, meta


@st.fragment
def mapa_interactivo_pydeck(
    df_rec: pd.DataFrame,
    df_reg: pd.DataFrame | None = None,
    df_activas: pd.DataFrame | None = None,
) -> None:
    if len(df_rec) == 0:
        st.info("No hay eventos en la ventana seleccionada.")
        return

    # Coordenadas del último sismo para enfoque rápido
    idx_ult = df_rec["fecha_utc"].idxmax()
    ult_row = df_rec.loc[idx_ult]
    lat_ult = float(ult_row["latitud"])
    lon_ult = float(ult_row["longitud"])

    # Inicializar estado de cámara en session_state
    if "mapa_lat" not in st.session_state:
        st.session_state["mapa_lat"] = -9.5
        st.session_state["mapa_lon"] = -75.0
        st.session_state["mapa_zoom"] = 4.8
        st.session_state["mapa_zona_dest"] = None

    # Construir diccionario de destinos de cámara
    destinos: dict[str, tuple[float, float, float, str | None]] = {
        "Vista General del Perú (Completo)": (-9.5, -75.0, 4.8, None),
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

    # Fila 1: Controles de Cámara, Zoom y Selección de Zona
    z_col1, z_col2, z_col3, z_col4, z_col5 = st.columns([2.4, 0.85, 0.85, 1.1, 1.0])
    with z_col1:
        opciones_dest = list(destinos.keys())
        sel_dest = st.selectbox(
            "Enfocar o acercar a zona / evento",
            opciones_dest,
            index=0,
            key="sel_enfoque_mapa",
        )
        # Si cambió el selector, actualizar cámara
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
            st.session_state["mapa_lon"] = -75.0
            st.session_state["mapa_zoom"] = 4.8
            st.session_state["mapa_zona_dest"] = None

    # Fila 2: Sliders de filtro y Checkboxes con etiquetas completas sin truncamiento
    c_f1, c_f2 = st.columns(2)
    with c_f1:
        mag_min = st.slider(
            "Magnitud mínima en mapa",
            3.0,
            6.5,
            3.5,
            0.1,
            key="mapa_mag",
        )
    with c_f2:
        dias_ventana = st.slider(
            "Ventana temporal (últimos N días)",
            15,
            365,
            180,
            15,
            key="mapa_dias",
        )

    chk1, chk2, chk3 = st.columns(3)
    ver_gps = chk1.checkbox("Mostrar Pin GPS del último sismo", value=True, key="chk_gps_ult")
    ver_voronoi = chk2.checkbox("Mostrar Zonas Voronoi (Prob. 30 días)", value=True, key="chk_voronoi")
    ver_vigilancia = chk3.checkbox("Mostrar Radio Gardner-Knopoff (réplicas)", value=True, key="chk_vig_rep")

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
        view_lat=float(st.session_state["mapa_lat"]),
        view_lon=float(st.session_state["mapa_lon"]),
        view_zoom=float(st.session_state["mapa_zoom"]),
        zona_destacada=zona_dest,
    )

    # Si el usuario seleccionó una Zona Voronoi en el desplegable, mostrar su ficha completa arriba del mapa
    if zona_dest and zona_dest in reg_lookup:
        zr = reg_lookup[zona_dest]
        st.info(
            f"**Zona Voronoi enfocada: {zona_dest}** · "
            f"Probabilidad 30 días **M ≥ 5.0: {fmt_pct(zr['prob_30d_m50'])}** · "
            f"Probabilidad 30 días **M ≥ 6.0: {fmt_pct(zr['prob_30d_m60'])}** · "
            f"Retorno medio M ≥ 6.0: **{fmt_retorno_dias(zr['periodo_retorno_m60_dias'])}** · "
            f"Sismos principales M ≥ 5.0 registrados: **{int(zr['n_principales_m5'])}**"
        )

    info_u = meta.get("ultimo_sismo_info")
    if info_u:
        aviso_filtro = ""
        if not meta["ultimo_sismo_visible"]:
            aviso_filtro = (
                f'<div class="filter-warn-badge">'
                f'Nota: el último sismo (M {info_u["magnitud"]:.1f}) está fuera del filtro '
                f"actual (M ≥ {mag_min:.1f}), pero el Pin GPS permanece visible."
                f"</div>"
            )
        html_callout = (
            f'<div class="gps-callout">'
            f"<div>"
            f'<span class="gps-pin-badge">ULTIMO SISMO DETECTADO (GPS)</span>'
            f'<span class="pred-badge" style="margin-left:6px;">VORONOI: PROB. REGIONAL AGREGADA 30D</span>'
            f'<div style="margin-top:6px;font-size:0.93rem;color:#f0f4f8;">'
            f"<b>M {info_u['magnitud']:.1f}</b> a <b>{info_u['dist_km']:.0f} km de {info_u['ciudad']}</b> "
            f"· Profundidad: <b>{info_u['profundidad_km']:.0f} km</b> "
            f"· Fecha: <b>{info_u['fecha_str']}</b>"
            f"</div>"
            f"{aviso_filtro}"
            f"</div>"
            f'<div style="font-size:0.84rem;color:#c5d1de;text-align:right;">'
            f"Zoom actual: <b>{st.session_state['mapa_zoom']:.1f}x</b><br/>"
            f"Eventos en filtro: <b>{len(df_f):,}</b> · Zonas Voronoi: <b>{meta['n_celdas_voronoi']}</b>"
            f"</div>"
            f"</div>"
        )
        st.markdown(html_callout, unsafe_allow_html=True)

    st.pydeck_chart(deck, width="stretch")
    st.caption(
        "**Leyenda cartográfica (escala accesible Okabe-Ito):** "
        "Bermellón (`#D55E00`) = Superficial (<60 km) · "
        "Azul cielo (`#56B4E9`) = Intermedio (60–300 km) · "
        "Ámbar (`#F0E442`) = Profundo (>300 km) · "
        "**Polígonos Voronoi** = Probabilidad regional agregada $M\\ge 5.0$ a 30 días recortada al Perú · "
        "**Anillos ocre** = Radio de asociación espacial Gardner-Knopoff de secuencias activas. "
        "*(Usa la rueda del ratón, arrastrar o los botones superiores para acercar/alejar)*."
    )
