"""Tests para ModeloPredictor: poda de features, completitud Mc>=4.0, Hurdle 2 etapas, intervalos P10/P50/P90 y cero data leakage."""
from __future__ import annotations

import numpy as np
import pandas as pd


def test_features_podadas_y_variables_sismotectonicas():
    from agente_sismico.razonamiento import FEATURES

    # Sin ruido ciclico sin base fisica
    for ruido in ("hora_sin", "hora_cos", "mes_sin", "mes_cos"):
        assert ruido not in FEATURES

    # Variables sismotectonicas fisicas presentes
    for fisica in (
        "magnitud",
        "profundidad_km",
        "latitud",
        "longitud",
        "distancia_costa_km",
        "regimen_profundidad",
        "tasa_local_historica",
        "actividad_previa_30d",
        "zona",
    ):
        assert fisica in FEATURES


def test_cero_fuga_temporal_en_tasas_espaciales():
    from agente_sismico.razonamiento import ModeloPredictor

    # Catalogo sintetico donde ocurren muchos sismos DESPUES del primer evento
    tiempos = pd.to_datetime(
        [
            "2020-01-01 00:00:00",
            "2020-01-05 00:00:00",
            "2020-01-10 00:00:00",
            "2020-01-15 00:00:00",
        ]
    )
    catalogo = pd.DataFrame(
        {
            "datetime_utc": tiempos,
            "latitud": [-12.0, -12.01, -12.02, -12.01],
            "longitud": [-77.0, -77.01, -77.02, -77.01],
            "profundidad_km": [40.0, 40.0, 40.0, 40.0],
            "magnitud": [5.0, 4.5, 4.6, 4.8],
        }
    )
    modelo = ModeloPredictor()
    modelo._preparar_entorno_espacial(catalogo)
    base = modelo._caracteristicas_base(catalogo)

    # El primer evento (indice 0) NO puede ver los 3 eventos futuros
    assert float(base.iloc[0]["actividad_previa_30d"]) == 0.0
    assert float(base.iloc[0]["tasa_local_historica"]) == 0.0
    # El ultimo evento (indice 3) ve exactamente los 3 eventos anteriores
    assert float(base.iloc[3]["actividad_previa_30d"]) == 3.0
    assert float(base.iloc[3]["tasa_local_historica"]) > 0.0


def test_modelo_hurdle_intervalos_y_metricas_honestas():
    import joblib
    from agente_sismico import config
    from agente_sismico.razonamiento import ModeloPredictor

    cerebro = joblib.load(config.RUTA_CEREBRO)
    secuencias = cerebro["secuencias"].tail(900).reset_index(drop=True)
    catalogo = cerebro["catalogo_etiquetado"].tail(2500).reset_index(drop=True)

    modelo = ModeloPredictor(cortes=("2022-01-01",), n_estimators=40)
    metricas = modelo.entrenar(secuencias, catalogo)

    # Verificar que holdout_80_20 calcula baseline_r2 real
    h80 = metricas["holdout_80_20"]["conteo"]
    assert "baseline_mae" in h80
    assert "baseline_r2" in h80
    assert not np.isnan(h80["baseline_r2"])

    # Verificar metricas del clasificador Hurdle y comparativa de completitud Mc>=4.0
    assert "clasificador_hurdle" in metricas
    assert "comparativa_completitud" in metricas

    # Verificar prediccion con intervalos cuantílicos P10 <= P50 <= P90
    evento = {
        "datetime_utc": pd.Timestamp("2026-08-30 12:00:00"),
        "latitud": -15.35,
        "longitud": -75.15,
        "profundidad_km": 35.0,
        "magnitud": 6.8,
    }
    pred = modelo.predecir(evento)
    assert 0.0 <= pred["prob_al_menos_una_replica"] <= 1.0
    assert pred["n_replicas_p10"] <= pred["n_replicas_p50"] <= pred["n_replicas_p90"]
    assert pred["magnitud_max_p10"] <= pred["magnitud_max_p50"] <= pred["magnitud_max_p90"]
