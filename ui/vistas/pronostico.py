"""Vista de Pronóstico Estadístico Nacional y Regional (Gutenberg-Richter + Voronoi)."""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st

from ui.componentes.graficos_interactivos import (
    grafico_interactivo_gutenberg_richter,
    grafico_interactivo_ranking_regional,
)
from ui.datos import fmt_pct, fmt_retorno_dias


def renderizar_vista_pronostico(cerebro: dict[str, Any]) -> None:
    pron = cerebro["pronostico_nacional"]
    reg = cerebro["pronostico_regional"]
    gr = cerebro["gr_nacional"]
    sec = cerebro["secuencias"]

    st.subheader("Pronóstico Estadístico Nacional (Gutenberg-Richter + Proceso de Poisson)")
    st.markdown(
        f"**Metodología científica:** La sismicidad de fondo (después de remover réplicas mediante Gardner-Knopoff) "
        f"se modela como un proceso de Poisson estacionario con tasa estimada por máxima verosimilitud de Aki (1965): "
        f"$b = {gr.get('b', 1.0):.2f} \\pm {gr.get('b_err', 0.0):.2f}$ sobre $M_c = {gr.get('mc', 5.0):.1f}$. "
        f"**No predice fechas ni epicentros exactos**, sino probabilidades calibradas por ventana de tiempo."
    )

    piv = pron.pivot(
        index="magnitud_umbral",
        columns="horizonte_dias",
        values="prob_al_menos_uno",
    )
    tasas = pron.drop_duplicates("magnitud_umbral").set_index("magnitud_umbral")
    filas_p = []
    for m in sorted(piv.index):
        t_anual = float(tasas.loc[m, "tasa_anual_observada"])
        dias_med = 365.25 / t_anual if t_anual > 0 else np.nan
        filas_p.append(
            {
                "Magnitud umbral": f"M ≥ {m:.1f}",
                "Frecuencia media en el Perú": fmt_retorno_dias(dias_med),
                "Prob. próximos 7 días": fmt_pct(piv.loc[m, 7]),
                "Prob. próximos 30 días": fmt_pct(piv.loc[m, 30]),
                "Prob. próximos 90 días": fmt_pct(piv.loc[m, 90]),
                "Prob. próximo 1 año": fmt_pct(piv.loc[m, 365]),
            }
        )
    st.dataframe(pd.DataFrame(filas_p), width="stretch", hide_index=True)

    grafico_interactivo_gutenberg_richter(sec, gr)

    st.divider()
    st.subheader("Pronóstico Regional por Celdas Voronoi (17 Zonas del Perú)")
    st.caption(
        "Cada sismo principal del catálogo se asigna a la celda Voronoi de la ciudad de referencia más cercana. "
        "Las probabilidades representan **actividad regional agregada dentro de toda la celda Voronoi**."
    )

    grafico_interactivo_ranking_regional(reg)

    anio_actual = datetime.now(timezone.utc).year
    filas_r = []
    for _, r in reg.iterrows():
        n_h = int(r["n_megasismos_hist"])
        T_h = r["periodo_retorno_megasismo_anios"]
        u_h = r["ultimo_megasismo_anio"]
        umbral_h = r["umbral_megasismo_usado"]
        if n_h >= 2 and not np.isnan(T_h):
            hist_str = f"Cada ~{T_h:.0f} años (n={n_h}, M≥{umbral_h:.1f})"
        elif n_h == 1:
            hist_str = f"1 evento registrado (M≥{umbral_h:.1f})"
        else:
            hist_str = "Sin registro histórico"
        ult_str = (
            "—"
            if (u_h is None or np.isnan(u_h))
            else f"{int(u_h)} (hace {anio_actual - int(u_h)} años)"
        )
        filas_r.append(
            {
                "Región (Celda Voronoi)": r["region"],
                "Prob. M ≥ 5.0 (30d)": fmt_pct(r["prob_30d_m50"]),
                "Prob. M ≥ 6.0 (30d)": fmt_pct(r["prob_30d_m60"]),
                "Retorno medio M ≥ 6.0": fmt_retorno_dias(r["periodo_retorno_m60_dias"]),
                "Megasismos históricos (desde 1471)": hist_str,
                "Último megasismo": ult_str,
            }
        )
    st.dataframe(pd.DataFrame(filas_r), width="stretch", hide_index=True)
