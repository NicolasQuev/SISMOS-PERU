"""Vista de Vigilancia Operativa: estado actual, secuencias activas y riesgo regional."""
from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st

from ui.datos import ciudad_mas_cercana, fmt_fecha_corta, fmt_pct, fmt_retorno_dias


def renderizar_vista_ciudadano_coe(
    cerebro: dict[str, Any],
    df_activas: pd.DataFrame,
) -> None:
    cat = cerebro["catalogo"]
    reg = cerebro["pronostico_regional"]

    ult = cat.loc[cat["fecha_utc"].idxmax()]
    mag_u = float(ult["magnitud"])
    prof_u = float(ult["profundidad_km"])
    ciudad_u, dist_u = ciudad_mas_cercana(float(ult["latitud"]), float(ult["longitud"]))
    fecha_u = fmt_fecha_corta(ult["fecha_utc"])

    max_mag_activa = (
        float(df_activas["magnitud_principal"].max()) if len(df_activas) > 0 else 0.0
    )

    if max_mag_activa >= 6.0 or (mag_u >= 5.8 and prof_u < 70.0):
        clase_sem = "coe-semaforo-rojo"
        nivel_op = "VIGILANCIA DE SECUENCIA PRINCIPAL ACTIVA (M ≥ 6.0)"
        resumen_op = (
            f"Se mantiene abierta la ventana de réplicas Gardner-Knopoff para {len(df_activas)} secuencias "
            f"(máximo principal activo: M {max_mag_activa:.1f})."
        )
    elif max_mag_activa >= 5.0 or len(df_activas) >= 5:
        clase_sem = "coe-semaforo-ambar"
        nivel_op = "ACTIVIDAD MODERADA · SECUENCIAS LOCALES EN CURSO"
        resumen_op = (
            f"Se monitorean {len(df_activas)} secuencias activas en el margen peruano. "
            f"Último evento registrado: M {mag_u:.1f} a {dist_u:.0f} km de {ciudad_u} ({fecha_u})."
        )
    else:
        clase_sem = "coe-semaforo-verde"
        nivel_op = "ACTIVIDAD SÍSMICA DE FONDO DENTRO DE PARÁMETROS HABITUALES"
        resumen_op = (
            f"No se registran secuencias mayores anómalas activas. "
            f"Último evento: M {mag_u:.1f} a {dist_u:.0f} km de {ciudad_u} ({fecha_u})."
        )

    html_semaforo = (
        f'<div class="coe-semaforo {clase_sem}" role="status" aria-live="polite">'
        f'<div style="font-size:0.78rem;font-weight:700;letter-spacing:0.05em;color:#9ca6b5;text-transform:uppercase;">'
        f"Estado Operativo de Vigilancia Sísmica (IGP / CENSIS)"
        f"</div>"
        f'<div style="font-size:1.18rem;font-weight:700;color:#f0f4f8;margin-top:4px;">{nivel_op}</div>'
        f'<div style="font-size:0.9rem;color:#c5d1de;margin-top:5px;">{resumen_op}</div>'
        f"</div>"
    )
    st.markdown(html_semaforo, unsafe_allow_html=True)

    c1, c2, c3 = st.columns(3)
    c1.metric(
        "Último sismo reportado (IGP)",
        f"M {mag_u:.1f}",
        f"A {dist_u:.0f} km de {ciudad_u} · {prof_u:.0f} km prof.",
    )
    c2.metric(
        "Secuencias en vigilancia activa",
        f"{len(df_activas)}",
        f"Máx. principal activo: M {max_mag_activa:.1f}" if len(df_activas) else "Sin secuencias activas",
    )
    top_reg = reg.iloc[0] if len(reg) > 0 else None
    c3.metric(
        "Mayor prob. regional 30d (M ≥ 5.0)",
        f"{top_reg['region']} ({fmt_pct(top_reg['prob_30d_m50'])})" if top_reg is not None else "—",
        "Pronóstico regional por celda Voronoi",
    )

    st.subheader("Secuencias Sísmicas en Vigilancia Activa (Ventana Gardner-Knopoff Abierta)")
    st.caption(
        "Sismos principales recientes cuya ventana temporal de réplicas aún continúa abierta, "
        "indicando la ciudad más cercana, réplicas detectadas y el intervalo cuantílico P10–P90 estimado por el modelo ML."
    )
    if len(df_activas) == 0:
        st.info("Actualmente no hay secuencias sísmicas con ventana de réplicas activa.")
    else:
        filas_claras = []
        for _, r in df_activas.iterrows():
            nom_c, d_c = ciudad_mas_cercana(float(r["latitud"]), float(r["longitud"]))
            filas_claras.append(
                {
                    "Zona / Ciudad cercana": f"A {d_c:.0f} km de {nom_c}",
                    "Sismo principal": f"M {r['magnitud_principal']:.1f}",
                    "Profundidad": f"{r['profundidad_km']:.0f} km",
                    "Fecha principal (UTC)": fmt_fecha_corta(r["fecha_principal"]),
                    "Radio GK": f"{r['radio_km']:.0f} km",
                    "Réplicas obs. (M≥3 / M≥4)": f"{int(r['replicas_observadas'])} / {int(r.get('replicas_m4_obs', 0))}",
                    "Esperadas ML (M≥4)": f"{r['replicas_esperadas_ml']:.1f}",
                    "Rango P10–P90 (ML)": f"{r['replicas_p10_ml']:.0f} – {r['replicas_p90_ml']:.0f}",
                    "Días restantes ventana": f"{r['dias_restantes']:.1f} d",
                    "Nivel riesgo": r["nivel_riesgo"],
                }
            )
        st.dataframe(pd.DataFrame(filas_claras), width="stretch", hide_index=True)

    st.divider()
    st.subheader("Resumen Completo de las 17 Zonas Voronoi del Perú (Probabilidad a 30 días)")
    st.caption(
        "Vista completa sin recortes de las 17 zonas regionales ordenadas por probabilidad Poisson de registrar al menos un sismo M ≥ 5.0 en los próximos 30 días."
    )
    if len(reg) > 0:
        filas_z = []
        for _, r in reg.iterrows():
            filas_z.append(
                {
                    "Zona Voronoi (Ciudad ref.)": r["region"],
                    "Prob. M ≥ 5.0 (30 días)": fmt_pct(r["prob_30d_m50"]),
                    "Prob. M ≥ 6.0 (30 días)": fmt_pct(r["prob_30d_m60"]),
                    "Periodo retorno M ≥ 6.0": fmt_retorno_dias(r["periodo_retorno_m60_dias"]),
                    "Principales M ≥ 5.0 (1960–hoy)": int(r["n_principales_m5"]),
                    "Valor b (Gutenberg-Richter)": f"{r['b_valor']:.2f}" if pd.notna(r["b_valor"]) else "—",
                }
            )
        st.dataframe(pd.DataFrame(filas_z), width="stretch", hide_index=True)
