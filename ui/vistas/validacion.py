"""Vista de Validación Histórica (Backtesting por Décadas e Historial de Corridas)."""
from __future__ import annotations

import json
from typing import Any

import pandas as pd
import streamlit as st

from agente_sismico.config import RUTA_BACKTEST_TXT, RUTA_CEREBRO, RUTA_HISTORIAL_METRICAS
from agente_sismico.pronostico import verificar_pronostico
from ui.componentes.graficos_interactivos import grafico_interactivo_backtest_decadas
from ui.datos import fmt_pct, obtener_cerebro


@st.cache_data(show_spinner=False)
def _calcular_tabla_backtest_estructurada(_mtime_cerebro: float) -> pd.DataFrame:
    cerebro = obtener_cerebro()
    cat = cerebro["catalogo"].copy()
    if "datetime_utc" not in cat.columns:
        cat["datetime_utc"] = pd.to_datetime(cat["fecha_utc"])
    if "rol" not in cat.columns:
        cat["rol"] = cat["es_replica"].map({True: "replica", False: "principal"})

    cortes = [
        ("2006–2026 (Corte 2006)", "2006-01-01"),
        ("2011–2026 (Corte 2011)", "2011-01-01"),
        ("2016–2026 (Corte 2016)", "2016-01-01"),
    ]
    filas = []
    for nombre_v, fecha_c in cortes:
        res = verificar_pronostico(cat, fecha_c)
        if not res:
            continue
        for r in res["resultados"]:
            m = float(r["umbral"])
            esp = float(r["esperado"])
            real = int(r["real"])
            ratio = real / esp if esp > 0 else 1.0
            consistente = (0.5 <= ratio <= 2.0) or abs(real - esp) <= 3.0
            filas.append(
                {
                    "Ventana de Prueba": nombre_v,
                    "Entrenamiento": f"1960–{fecha_c[:4]} ({res['n_pasado']:,} princ.)",
                    "Umbral": f"M ≥ {m:.1f}",
                    "Prob. Poisson (1 año)": fmt_pct(r["prob_al_menos_uno"]),
                    "Años Esperados (Modelo)": round(esp, 1),
                    "Años con Sismo (Real)": real,
                    "Total Eventos en Década": real,
                    "Veredicto": "Calibrado (Consistente)" if consistente else "Desviación",
                }
            )
    return pd.DataFrame(filas)


def renderizar_vista_validacion(cerebro: dict[str, Any]) -> None:
    del cerebro
    st.subheader("Backtest Temporal del Pronóstico Estadístico (Sin Fuga hacia el Futuro)")
    st.markdown(
        "Se oculta el período posterior a cada fecha de corte (`2006`, `2011`, `2016`), se entrena Gutenberg-Richter + Poisson "
        "**únicamente con los sismos principales previos** y se compara el número de eventos reales ocurridos contra los esperados."
    )

    mtime = RUTA_CEREBRO.stat().st_mtime if RUTA_CEREBRO.exists() else 0.0
    df_bt = _calcular_tabla_backtest_estructurada(mtime)

    grafico_interactivo_backtest_decadas(df_bt)
    st.dataframe(df_bt, width="stretch", hide_index=True)

    with st.expander("📄 Ver reporte textual completo de backtest (`salida/backtest_pronostico.txt`)"):
        if RUTA_BACKTEST_TXT.exists():
            st.text(RUTA_BACKTEST_TXT.read_text(encoding="utf-8"))
        else:
            st.info("Ejecuta `python backtest.py` para exportar el archivo de texto.")

    st.divider()
    st.subheader("Historial de Corridas y Re-entrenamientos (`historial_metricas.json`)")
    if RUTA_HISTORIAL_METRICAS.exists():
        hist_data = json.loads(RUTA_HISTORIAL_METRICAS.read_text(encoding="utf-8"))
        corridas = hist_data.get("corridas", hist_data) if isinstance(hist_data, dict) else hist_data
        filas_h = []
        for h in corridas[-15:]:
            m_c = h.get("conteo", {})
            m_m = h.get("magnitud", {})
            filas_h.append(
                {
                    "Fecha corrida": str(h.get("fecha_corrida", h.get("timestamp", "")))[:16].replace("T", " "),
                    "Eventos catálogo": h.get("eventos_catalogo", h.get("n_eventos_catalogo")),
                    "Principales": h.get("principales", h.get("n_principales")),
                    "Secuencias entren.": h.get("secuencias_entrenadas", h.get("n_secuencias_entrenadas")),
                    "MAE conteo": round(float(m_c.get("mae", h.get("conteo_mae", 0))), 3),
                    "R² conteo": round(float(m_c.get("r2", h.get("conteo_r2", 0))), 3),
                    "MAE mag. máx.": round(float(m_m.get("mae", h.get("mag_mae", 0))), 3),
                    "R² mag. máx.": round(float(m_m.get("r2", h.get("mag_r2", 0))), 3),
                }
            )
        st.dataframe(pd.DataFrame(filas_h), width="stretch", hide_index=True)
    else:
        st.info("Aún no existe historial de corridas.")
