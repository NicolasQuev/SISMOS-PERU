"""Barra superior institucional SISMOS-PERÚ y consola lateral de control."""
from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st

from agente_sismico.config import URL_PORTAL_CENSIS
from ui.datos import ejecutar_actualizacion_igp, fmt_fecha_corta


def renderizar_barra_lateral(cerebro: dict[str, Any], estado_vivo: dict[str, Any]) -> None:
    cat = cerebro["catalogo"]
    sec = cerebro["secuencias"]
    m_ml = cerebro["modelo"].metricas
    hold = m_ml.get("holdout_80_20", {})

    with st.sidebar:
        st.markdown("### 🌐 SISMOS-PERÚ")
        st.caption(
            "Consola Operativa · **Centro Sismológico Nacional (CENSIS / IGP)**"
        )

        if st.button(
            "🔄 Sincronizar IGP ahora",
            type="primary",
            width="stretch",
            help="Descarga nuevos sismos del portal IGP y actualiza la inferencia en pocos segundos.",
        ):
            try:
                res = ejecutar_actualizacion_igp(reentrenar=False)
                st.session_state["ultimo_resultado_vivo"] = res
                st.rerun()
            except Exception as e:
                st.error(f"No se pudo conectar al IGP: {e}")

        if st.button(
            "⚙️ Re-entrenar modelo IA",
            width="stretch",
            help="Re-entrena desde cero el modelo Hurdle de 300 árboles con todo el catálogo.",
        ):
            try:
                res = ejecutar_actualizacion_igp(reentrenar=True)
                st.session_state["ultimo_resultado_vivo"] = res
                st.rerun()
            except Exception as e:
                st.error(f"Error durante el re-entrenamiento: {e}")

        if "ultimo_resultado_vivo" in st.session_state:
            r = st.session_state["ultimo_resultado_vivo"]
            msg = r.get("mensaje")
            if r.get("reentrenado") or r.get("actualizado"):
                st.success(msg or f"Catálogo actualizado (+{r.get('eventos_nuevos', 0)} eventos).")
            else:
                st.info(msg or "Catálogo al día (0 eventos nuevos respecto al archivo local).")

        st.markdown(
            f'<a class="igp-link-btn" style="width:100%;text-align:center;margin-top:6px;" '
            f'href="{URL_PORTAL_CENSIS}" target="_blank" rel="noopener noreferrer">'
            f"Portal Oficial CENSIS / IGP ↗</a>",
            unsafe_allow_html=True,
        )

        st.divider()
        st.markdown("**Telemetría en Memoria**")
        f_min = pd.Timestamp(cat["fecha_utc"].min()).strftime("%Y-%m-%d")
        f_max = pd.Timestamp(cat["fecha_utc"].max()).strftime("%Y-%m-%d %H:%M UTC")
        st.caption(f"Ventana: `{f_min}` → `{f_max}`")
        st.caption(f"Sismos totales IGP: **{len(cat):,}**")
        st.caption(
            f"Sismos principales: **{len(sec):,}** · Réplicas: **{int(cat['es_replica'].sum()):,}**"
        )
        st.caption(
            f"Muestras IA ($M_c\\ge 4.0$): **{hold.get('n_train', 0) + hold.get('n_test', 0):,}**"
        )
        if estado_vivo:
            st.caption(f"Último chequeo: `{estado_vivo.get('ultima_consulta_utc', '—')}`")

        st.divider()
        bench_ing = cerebro.get("benchmark_ingesta", {})
        bench_dec = cerebro.get("benchmark_declustering", {})
        with st.expander("¿Cómo funciona por dentro?"):
            st.markdown(
                f"""
- **1. Percepción Parquet:** Lee el catálogo del IGP **{bench_ing.get('speedup_x', 0):.0f}x más rápido** que abrir el Excel original.
- **2. Razonamiento GK:** Separa sismos principales de réplicas (**{bench_dec.get('speedup_x', 0):.1f}x más veloz** vectorizado).
- **3. Memoria IA (Hurdle):** Calcula probabilidad de réplicas y rango esperado (P10–P90).
- **4. Pronóstico Voronoi:** Divide el Perú en 17 regiones para estimar probabilidades a 7, 30 y 90 días.
                """
            )


def renderizar_cabecera_principal(
    cerebro: dict[str, Any],
    df_activas: pd.DataFrame | None = None,
) -> None:
    cat = cerebro["catalogo"]
    f_max_ts = pd.Timestamp(cat["fecha_utc"].max())
    f_max = fmt_fecha_corta(f_max_ts)
    hora_utc = f_max_ts.strftime("%Y-%m-%d %H:%M UTC")

    n_act = len(df_activas) if df_activas is not None else 0
    max_mag_act = (
        float(df_activas["magnitud_principal"].max())
        if (df_activas is not None and n_act > 0)
        else 0.0
    )
    if max_mag_act >= 6.0:
        chip_nivel_cls = "chip-status chip-crit"
        chip_nivel_txt = f"● NIVEL NARANJA · Secuencia M {max_mag_act:.1f} activa"
    elif n_act > 0:
        chip_nivel_cls = "chip-status chip-warn"
        chip_nivel_txt = f"● NIVEL AMARILLO · {n_act} secuencias en vigilancia"
    else:
        chip_nivel_cls = "chip-status chip-online"
        chip_nivel_txt = "● NIVEL VERDE · Actividad base normal"

    html_topbar = (
        f'<div class="sismos-topbar" role="region" aria-label="Barra superior institucional SISMOS-PERÚ">'
        f'<div class="sismos-brand">'
        f'<div class="sismos-coat" aria-hidden="true">IGP</div>'
        f"<div>"
        f'<div class="sismos-title">'
        f'<span class="acronym">SISMOS-PERÚ</span> · Sistema Nacional de Monitoreo y Pronóstico Sísmico — República del Perú'
        f"</div>"
        f'<div class="sismos-subtitle">'
        f"Centro Sismológico Nacional (CENSIS / IGP) · Vigilancia espacial de réplicas y pronóstico probabilístico · Último evento: <b>{f_max}</b>"
        f"</div>"
        f"</div>"
        f"</div>"
        f'<div class="sismos-telemetry">'
        f'<span class="chip-status chip-online"><span class="dot-online"></span>EN LÍNEA · IGP sincronizado</span>'
        f'<span class="chip-status chip-utc">🕒 {hora_utc}</span>'
        f'<span class="{chip_nivel_cls}">{chip_nivel_txt}</span>'
        f"</div>"
        f"</div>"
    )
    st.markdown(html_topbar, unsafe_allow_html=True)
