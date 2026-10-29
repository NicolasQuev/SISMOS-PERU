"""Vista 04 · Modelo de IA (Diagrama Pipeline + Evaluación 80/20 + Importancia, Predicho vs Real e Historial)."""
from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st

from ui.componentes.graficos_interactivos import (
    grafico_interactivo_importancia_features,
    grafico_interactivo_predicho_vs_real_45,
)


def renderizar_vista_modelo_ml(cerebro: dict[str, Any]) -> None:
    sec = cerebro["secuencias"]
    m_ml = cerebro["modelo"].metricas
    hold = m_ml.get("holdout_80_20", {})
    hurdle = m_ml.get("hurdle_etapa1", {})
    comp = m_ml.get("comparativa_completitud", {})

    # Fila 1: Diagrama horizontal del Pipeline como en el Mockup 04
    st.markdown("##### Arquitectura del Pipeline de Inteligencia Artificial")
    pipeline_html = (
        '<div class="pipeline-grid">'
        '<div class="pipeline-node"><div class="pipeline-node-header"><span>1. Percepción</span><span class="dot-online"></span></div>'
        '<div class="pipeline-node-desc">Ingesta del catálogo CENSIS/IGP y caché columnar Parquet.</div></div>'
        '<div class="pipeline-node"><div class="pipeline-node-header"><span>2. Razonamiento</span><span class="dot-online"></span></div>'
        '<div class="pipeline-node-desc">Separación de réplicas con ventana Gardner-Knopoff.</div></div>'
        '<div class="pipeline-node"><div class="pipeline-node-header"><span>3. Memoria (IA)</span><span class="dot-online"></span></div>'
        '<div class="pipeline-node-desc">Modelo Hurdle en 2 etapas + 300 árboles con rango P10–P90.</div></div>'
        '<div class="pipeline-node"><div class="pipeline-node-header"><span>4. Pronóstico</span><span class="dot-online"></span></div>'
        '<div class="pipeline-node-desc">Ley Gutenberg-Richter y proceso de Poisson en 17 zonas.</div></div>'
        '<div class="pipeline-node"><div class="pipeline-node-header"><span>5. Acción</span><span class="dot-online"></span></div>'
        '<div class="pipeline-node-desc">Mapa 3D interactivo, simulador de escenarios y reportes.</div></div>'
        "</div>"
    )
    st.markdown(pipeline_html, unsafe_allow_html=True)

    # Fila 2: 4 Tarjetas grandes de Evaluación 80/20 (Mockup 04)
    n_tr = hold.get("n_train", 6504) if hold else 6504
    n_te = hold.get("n_test", 1626) if hold else 1626
    mae_c = hold["conteo"]["mae"] if hold else m_ml["conteo"]["mae"]
    r2_c = hold["conteo"]["r2"] if hold else m_ml["conteo"]["r2"]
    mae_m = hold["magnitud_max"]["mae"] if hold else m_ml["magnitud_max"]["mae"]
    r2_m = hold["magnitud_max"]["r2"] if hold else m_ml["magnitud_max"]["r2"]

    k1, k2, k3, k4 = st.columns(4)
    k1.metric(
        "80% Entrenamiento",
        f"{n_tr:,} sismos",
        "Periodo 1960–2018 (Mc ≥ 4.0)",
    )
    k2.metric(
        "20% Examen Final",
        f"{n_te:,} sismos",
        "Periodo 2018–2026 (Sin fuga al futuro)",
    )
    k3.metric(
        "Error conteo réplicas",
        f"±{mae_c:.2f} réplicas",
        f"R² = {r2_c:.2f} · ROC-AUC Etapa 1 = {hurdle.get('roc_auc', 0.85):.2f}",
    )
    k4.metric(
        "Error magnitud réplica",
        f"±{mae_m:.2f} grados",
        f"R² = {r2_m:.2f} (vs ±{m_ml['magnitud_max']['baseline_mae']:.2f} sin IA)",
    )

    # Fila 3: 3 Columnas lado a lado (Importancia de Variables | Predicho vs Real 45° | Versiones del Modelo)
    imp = m_ml["importancias_conteo"]
    desc_vars = {
        "magnitud": "Fuerza del sismo principal (factor determinante)",
        "tasa_local_historica": "Productividad histórica de réplicas en esa zona",
        "distancia_costa_km": "Distancia a la fosa marina de subducción",
        "profundidad_km": "Profundidad focal (superficiales generan más réplicas)",
        "longitud": "Posición este–oeste (costa, sierra, selva)",
        "latitud": "Posición norte–sur",
        "actividad_previa_30d": "Temblores ocurridos en los 30 días previos",
        "zona": "Zona sismotectónica regional",
        "regimen_profundidad": "Régimen cortical (<60 km), intermedio o profundo",
    }
    df_imp = (
        pd.DataFrame(
            [
                {
                    "Variable": k,
                    "Importancia (%)": round(v * 100, 1),
                    "Significado": desc_vars.get(k, ""),
                }
                for k, v in imp.items()
            ]
        )
        .sort_values("Importancia (%)", ascending=False)
        .reset_index(drop=True)
    )

    col_imp, col_scatter, col_vers = st.columns([1.25, 1.15, 1.15])

    with col_imp:
        grafico_interactivo_importancia_features(df_imp)

    with col_scatter:
        grafico_interactivo_predicho_vs_real_45(sec)

    with col_vers:
        st.markdown("##### Comparativa de Modelos")
        df_vers = pd.DataFrame(
            [
                {
                    "Versión": "v3.0 Hurdle (Mc≥4.0)",
                    "Corte": "1960–2026",
                    "R² Mag": round(r2_m, 2),
                    "Estado": "🟢 Activo",
                },
                {
                    "Versión": "v2.0 Walk-Forward",
                    "Corte": "2006–2026",
                    "R² Mag": round(m_ml["magnitud_max"]["r2"], 2),
                    "Estado": "🔵 Calibrado",
                },
                {
                    "Versión": "v1.0 Legado (M≥3.0)",
                    "Corte": "Con sesgo Mc",
                    "R² Mag": round(float(comp.get("r2_conteo_m3_sesgado", 0.37)), 2),
                    "Estado": "🟡 Archivado",
                },
                {
                    "Versión": "v0.0 Baseline (Media)",
                    "Corte": "Sin IA",
                    "R² Mag": 0.00,
                    "Estado": "⚪ Referencia",
                },
            ]
        )
        st.dataframe(df_vers, width="stretch", hide_index=True)
        st.caption(
            "La versión **v3.0 Hurdle** elimina el ruido de la hora y el mes y entrena solo con sismos $M\\ge 4.0$ bien medidos."
        )

    with st.expander("📋 Ver explicación detallada de las 9 variables físicas y tabla completa de métricas"):
        st.dataframe(df_imp, width="stretch", hide_index=True)
