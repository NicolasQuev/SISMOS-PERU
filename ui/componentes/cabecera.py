"""Cabecera de telemetría, barra lateral operativa y arquitectura PEAS."""
from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st

from agente_sismico.config import URL_PORTAL_CENSIS
from ui.datos import ejecutar_actualizacion_igp, fmt_fecha_corta, fmt_pct


def renderizar_barra_lateral(cerebro: dict[str, Any], estado_vivo: dict[str, Any]) -> None:
    cat = cerebro["catalogo"]
    sec = cerebro["secuencias"]
    m_ml = cerebro["modelo"].metricas
    hold = m_ml.get("holdout_80_20", {})

    with st.sidebar:
        st.markdown("### Centro de Control Sísmico")
        st.caption(
            "Conexión directa al catálogo del **Instituto Geofísico del Perú (CENSIS / IGP)**."
        )

        if st.button(
            "Actualizar catálogo IGP (rápido)",
            type="primary",
            width="stretch",
            help="Descarga los últimos sismos del IGP con reintentos exponenciales y ejecuta inferencia inmediata sin re-entrenar desde cero.",
        ):
            try:
                res = ejecutar_actualizacion_igp(reentrenar=False)
                st.session_state["ultimo_resultado_vivo"] = res
                st.rerun()
            except Exception as e:
                st.error(f"No se pudo conectar al IGP: {e}")

        if st.button(
            "Re-entrenar modelo ML completo",
            width="stretch",
            help="Re-ejecuta el entrenamiento completo del modelo Hurdle + Random Forest (Mc>=4.0) y regenera todos los reportes.",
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
            f"Abrir Portal Oficial IGP / CENSIS ↗</a>",
            unsafe_allow_html=True,
        )

        st.divider()
        st.markdown("**Estado Operativo de Memoria**")
        f_min = pd.Timestamp(cat["fecha_utc"].min()).strftime("%Y-%m-%d")
        f_max = pd.Timestamp(cat["fecha_utc"].max()).strftime("%Y-%m-%d %H:%M UTC")
        st.caption(f"Rango instrumental: `{f_min}` → `{f_max}`")
        st.caption(f"Eventos procesados: **{len(cat):,}**")
        st.caption(
            f"Principales: **{len(sec):,}** · Con réplicas ($M\\ge 3$): **{int((sec['n_replicas'] > 0).sum()):,}**"
        )
        st.caption(
            f"Secuencias homogéneas ($M_c\\ge 4.0$): **{hold.get('n_train', 0) + hold.get('n_test', 0):,}**"
        )
        if estado_vivo:
            st.caption(f"Última consulta IGP: `{estado_vivo.get('ultima_consulta_utc', '—')}`")

        st.divider()
        bench_ing = cerebro.get("benchmark_ingesta", {})
        bench_dec = cerebro.get("benchmark_declustering", {})
        with st.expander("Arquitectura PEAS y Benchmarks Reales"):
            st.markdown(
                f"""
- **Percepción:** Catálogo instrumental IGP + caché Parquet (**{bench_ing.get('speedup_x', 0):.1f}x** medido: `{bench_ing.get('excel_s', 0):.3f}s` → `{bench_ing.get('parquet_s', 0):.4f}s`).
- **Razonamiento:** Declustering Gardner-Knopoff vectorizado (**{bench_dec.get('speedup_x', 0):.1f}x** medido), corte de completitud $M_c \\ge 4.0$, Modelo Hurdle en 2 etapas (`CalibratedClassifierCV` + `RandomForest` con intervalos P10–P90).
- **Acción:** Polígonos Voronoi recortados al contorno del Perú, alertas operativas y gráficos accesibles (Okabe-Ito).
- **Retroalimentación:** Backtesting walk-forward + Holdout 80/20 cronológico sin fuga temporal.
                """
            )


def renderizar_cabecera_principal(cerebro: dict[str, Any]) -> None:
    cat = cerebro["catalogo"]
    sec = cerebro["secuencias"]
    pron = cerebro["pronostico_nacional"]
    f_max = fmt_fecha_corta(cat["fecha_utc"].max())

    html_banner = (
        f'<div class="censis-banner" role="region" aria-label="Cabecera del Observatorio Sísmico">'
        f"<div>"
        f'<div class="censis-title">'
        f'<span class="pulse-dot" aria-hidden="true"></span>'
        f"<span>Agente Sísmico del Perú · Monitor CENSIS / IGP</span>"
        f"</div>"
        f'<div class="censis-sub">'
        f"Vigilancia sismotectónica de la subducción Placa de Nazca – Sudamericana · "
        f"Último evento registrado: <b>{f_max}</b>"
        f"</div>"
        f"</div>"
        f"<div>"
        f'<a class="igp-link-btn" href="{URL_PORTAL_CENSIS}" target="_blank" rel="noopener noreferrer">'
        f"Portal Oficial Último Sismo IGP ↗"
        f"</a>"
        f"</div>"
        f"</div>"
    )
    st.markdown(html_banner, unsafe_allow_html=True)

    p30_m5 = pron[(pron["horizonte_dias"] == 30) & (pron["magnitud_umbral"] == 5.0)]
    p30_m6 = pron[(pron["horizonte_dias"] == 30) & (pron["magnitud_umbral"] == 6.0)]
    val_m5 = float(p30_m5["prob_al_menos_uno"].iloc[0]) if len(p30_m5) else None
    val_m6 = float(p30_m6["prob_al_menos_uno"].iloc[0]) if len(p30_m6) else None

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Eventos en catálogo", f"{len(cat):,}", f"Hasta {f_max[:10]}")
    c2.metric("Sismos principales (GK)", f"{len(sec):,}", f"{int(cat['es_replica'].sum()):,} réplicas")
    c3.metric("Prob. M ≥ 5.0 (30d Perú)", fmt_pct(val_m5), "Poisson Gutenberg-Richter")
    c4.metric("Prob. M ≥ 6.0 (30d Perú)", fmt_pct(val_m6), "Poisson Gutenberg-Richter")
