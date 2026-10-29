"""Vista 03 · Secuencias Activas y Réplicas (Patrón Maestro–Detalle con Inspector de Enjambre y Curva de Omori)."""
from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st

from ui.componentes.graficos_interactivos import (
    grafico_interactivo_ley_bath,
    grafico_interactivo_omori_secuencia,
)
from ui.componentes.mapa import construir_deck_cluster_secuencia
from ui.datos import ciudad_mas_cercana, radio_gardner_knopoff_km, ventana_gardner_knopoff_dias


@st.fragment
def renderizar_vista_secuencias(
    cerebro: dict[str, Any],
    df_activas: pd.DataFrame,
) -> None:
    cat = cerebro["catalogo"]
    sec = cerebro["secuencias"]
    bath = cerebro.get("ley_bath_resumen", {})

    st.markdown(
        "**¿Qué es una secuencia sísmica?** Cuando ocurre un sismo importante (*sismo principal*), "
        "la corteza sigue acomodándose durante días o semanas produciendo temblores menores (*réplicas*). "
        "Selecciona cualquier secuencia a la izquierda para inspeccionar su **mapa de réplicas** y su **curva de decaimiento de Omori** a la derecha."
    )

    # Preparar lista combinada para el Inspector: secuencias activas + top históricas con más réplicas
    candidatas: list[dict[str, Any]] = []
    if len(df_activas) > 0:
        for _, r in df_activas.iterrows():
            c_nom, c_dist = ciudad_mas_cercana(float(r["latitud"]), float(r["longitud"]))
            id_s = int(r["id_secuencia"])
            candidatas.append(
                {
                    "etiqueta": f"🟢 ACTIVA · SEQ-{id_s} · {c_nom} (M {r['magnitud_principal']:.1f}, {int(r['replicas_observadas'])} réplicas)",
                    "id_secuencia": id_s,
                    "fecha": pd.Timestamp(r["fecha_principal"]),
                    "ciudad": c_nom,
                    "dist_km": c_dist,
                    "lat": float(r["latitud"]),
                    "lon": float(r["longitud"]),
                    "prof_km": float(r["profundidad_km"]),
                    "mag": float(r["magnitud_principal"]),
                    "n_rep": int(r["replicas_observadas"]),
                    "rep_ia": float(r["replicas_esperadas_ml"]),
                    "p10": float(r["replicas_p10_ml"]),
                    "p90": float(r["replicas_p90_ml"]),
                    "radio_km": float(r["radio_km"]),
                    "ventana_d": float(r["ventana_dias"]),
                    "estado": "Activa",
                }
            )

    top_hist = sec.sort_values("n_replicas", ascending=False).head(8)
    ids_ya = {c["id_secuencia"] for c in candidatas}
    for _, s in top_hist.iterrows():
        id_s = int(s["id_secuencia"])
        if id_s in ids_ya:
            continue
        c_nom, c_dist = ciudad_mas_cercana(float(s["latitud"]), float(s["longitud"]))
        mag_m = float(s["magnitud"])
        candidatas.append(
            {
                "etiqueta": f"📁 HISTÓRICA · SEQ-{id_s} · {c_nom} ({pd.to_datetime(s['fecha_utc']).strftime('%Y-%m-%d')}, M {mag_m:.1f}, {int(s['n_replicas'])} réplicas)",
                "id_secuencia": id_s,
                "fecha": pd.Timestamp(s["fecha_utc"]),
                "ciudad": c_nom,
                "dist_km": c_dist,
                "lat": float(s["latitud"]),
                "lon": float(s["longitud"]),
                "prof_km": float(s["profundidad_km"]),
                "mag": mag_m,
                "n_rep": int(s["n_replicas"]),
                "rep_ia": float(s.get("n_replicas_m4", s["n_replicas"])),
                "p10": max(1.0, float(s.get("n_replicas_m4", 1)) * 0.6),
                "p90": float(s.get("n_replicas_m4", 1)) * 1.4,
                "radio_km": radio_gardner_knopoff_km(mag_m),
                "ventana_d": ventana_gardner_knopoff_dias(mag_m),
                "estado": "Cerrada (Histórica)",
            }
        )

    # Layout Maestro-Detalle (Mockup 03)
    col_maestro, col_detalle = st.columns([1.35, 1.65])

    with col_maestro:
        st.subheader("Secuencias en Vigilancia e Históricas")
        opciones_etq = [c["etiqueta"] for c in candidatas]
        sel_etq = st.selectbox(
            "Seleccionar secuencia para abrir en el Inspector:",
            opciones_etq,
            index=0,
            key="sel_inspector_secuencia",
        )
        sec_sel = next((c for c in candidatas if c["etiqueta"] == sel_etq), candidatas[0])

        if len(df_activas) > 0:
            filas_act = []
            for _, r in df_activas.iterrows():
                ciudad_c, dist_c = ciudad_mas_cercana(float(r["latitud"]), float(r["longitud"]))
                filas_act.append(
                    {
                        "Secuencia": f"SEQ-{int(r['id_secuencia'])} · {ciudad_c}",
                        "Magnitud": f"M {r['magnitud_principal']:.1f}",
                        "Réplicas vistas": int(r["replicas_observadas"]),
                        "Esperadas (IA)": f"{r['replicas_esperadas_ml']:.1f} ({r['replicas_p10_ml']:.0f}–{r['replicas_p90_ml']:.0f})",
                        "Días restantes": f"{r['dias_restantes']:.1f} d",
                        "Estado": f"Activa ({r['nivel_riesgo']})",
                    }
                )
            st.dataframe(pd.DataFrame(filas_act), width="stretch", hide_index=True, height=390)
        else:
            st.info("No hay secuencias activas abiertas en este instante.")

    with col_detalle:
        st.subheader(f"Inspector: Sismo Principal M {sec_sel['mag']:.1f} · {sec_sel['ciudad']}")
        st.caption(
            f"Fecha: `{sec_sel['fecha'].strftime('%Y-%m-%d %H:%M UTC')}` · "
            f"A **{sec_sel['dist_km']:.0f} km de {sec_sel['ciudad']}** · "
            f"Profundidad: **{sec_sel['prof_km']:.0f} km** · Estado: **{sec_sel['estado']}**"
        )

        df_rep_sec = cat[
            (cat["id_secuencia"] == sec_sel["id_secuencia"]) & (cat["es_replica"] == True)
        ].copy()
        mag_max_obs = (
            float(df_rep_sec["magnitud"].max()) if len(df_rep_sec) > 0 else 0.0
        )
        mag_bath_teo = max(3.0, sec_sel["mag"] - 1.2)

        d1, d2 = st.columns(2)
        d1.metric(
            "Ley de Båth (Réplica máxima)",
            f"M {mag_bath_teo:.1f} ± 0.4",
            f"Observada real: M {mag_max_obs:.1f}" if mag_max_obs > 0 else "Sin réplicas registradas aún",
        )
        d2.metric(
            "Alcance Gardner-Knopoff",
            f"Radio {sec_sel['radio_km']:.0f} km",
            f"Ventana: {sec_sel['ventana_d']:.0f} días · {len(df_rep_sec)} réplicas",
        )

        deck_cluster = construir_deck_cluster_secuencia(
            lat_main=sec_sel["lat"],
            lon_main=sec_sel["lon"],
            mag_main=sec_sel["mag"],
            radio_km=sec_sel["radio_km"],
            df_replicas=df_rep_sec,
        )
        st.pydeck_chart(deck_cluster, width="stretch", height=235)
        grafico_interactivo_omori_secuencia(df_rep_sec, sec_sel["fecha"])

    st.divider()
    with st.expander("📐 ¿Qué tan fuerte suele ser la réplica más grande en el Perú? (Ley de Båth explicada)"):
        st.markdown(
            "La **Ley de Båth** dice que **la réplica más fuerte suele ser unos `1.2 grados` menor que el sismo principal** "
            "(por ejemplo, tras un terremoto de **7.0**, la mayor réplica suele rondar **5.8**). "
            "En los terremotos grandes del Perú (**M ≥ 6.5**), el promedio real es **1.23 grados** y la mediana es **1.20**:"
        )
        if bath:
            c_b1, c_b2, c_b3, c_b4 = st.columns(4)
            crudo = bath.get("catalogo_crudo_m3", {})
            sig5 = bath.get("significativos_m5", {})
            fuer6 = bath.get("fuertes_m6", {})
            may65 = bath.get("mayores_m65", {})
            c_b1.metric("Todos (M ≥ 3.0)", f"{crudo.get('media', 0.38):.2f} grados", f"Mediana: {crudo.get('mediana', 0.30):.2f}")
            c_b2.metric("Moderados (M ≥ 5.0)", f"{sig5.get('media', 0.48):.2f} grados", f"Mediana: {sig5.get('mediana', 0.40):.2f}")
            c_b3.metric("Fuertes (M ≥ 6.0)", f"{fuer6.get('media', 0.90):.2f} grados", f"Mediana: {fuer6.get('mediana', 0.90):.2f}")
            c_b4.metric("Terremotos (M ≥ 6.5)", f"{may65.get('media', 1.23):.2f} grados", f"Mediana: {may65.get('mediana', 1.20):.2f} (Regla = 1.20)")
        grafico_interactivo_ley_bath(sec)
