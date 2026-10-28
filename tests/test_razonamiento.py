"""Tests para declustering Gardner-Knopoff, censura, ley de Bath, nivel de riesgo y benchmarks."""
from __future__ import annotations

import numpy as np
import pandas as pd


def test_declustering_y_censura_derecha():
    from agente_sismico.razonamiento import (
        construir_secuencias,
        declustering_gardner_knopoff,
    )

    df = pd.DataFrame(
        {
            "datetime_utc": pd.to_datetime(
                [
                    "2026-01-01 00:00:00",  # Principal M6.0 (ventana 180 dias -> cierra 2026-06-30)
                    "2026-01-02 05:00:00",  # Replica M4.8 cerca
                    "2026-01-03 10:00:00",  # Replica M3.6 cerca (<4.0)
                    "2026-08-25 12:00:00",  # Principal reciente M5.5 (ventana 155 dias -> censurada derecha)
                    "2026-08-30 00:00:00",  # Fin del catalogo (evento lejano M4.2)
                ]
            ),
            "latitud": [-12.0, -12.05, -12.08, -16.4, -5.2],
            "longitud": [-77.0, -77.02, -77.05, -71.5, -80.6],
            "profundidad_km": [40.0, 42.0, 38.0, 55.0, 35.0],
            "magnitud": [6.0, 4.8, 3.6, 5.5, 4.2],
        }
    )
    etiquetado = declustering_gardner_knopoff(df)
    assert list(etiquetado["rol"]) == [
        "principal",
        "replica",
        "replica",
        "principal",
        "principal",
    ]

    sec = construir_secuencias(etiquetado)
    assert len(sec) == 3
    # Primer principal M6.0: tuvo 2 replicas totales (M4.8 y M3.6), pero 1 replica M>=4.0
    assert int(sec.iloc[0]["n_replicas"]) == 2
    assert int(sec.iloc[0]["n_replicas_m4"]) == 1
    assert bool(sec.iloc[0]["censurada_derecha"]) is False
    # Segundo principal M5.5 del 25 de agosto (a 5 dias del fin del catalogo): ventana 155d abierta
    assert bool(sec.iloc[1]["censurada_derecha"]) is True


def test_resumen_ley_bath_desglosa_truncamiento():
    import joblib
    from agente_sismico import config
    from agente_sismico.razonamiento import resumen_ley_bath

    cerebro = joblib.load(config.RUTA_CEREBRO)
    res = resumen_ley_bath(cerebro["secuencias"])

    assert "catalogo_crudo_m3" in res
    assert "significativos_m5" in res
    assert "fuertes_m6" in res
    assert "mayores_m65" in res

    # En sismos mayores M>=6.5 sin truncamiento por Mc=4.5, la media y mediana convergen a ~1.2
    assert 1.0 <= res["mayores_m65"]["media"] <= 1.4
    assert 1.0 <= res["mayores_m65"]["mediana"] <= 1.4
    assert res["mayores_m65"]["media"] > res["catalogo_crudo_m3"]["media"]


def test_benchmark_declustering_real():
    import joblib
    from agente_sismico import config
    from agente_sismico.razonamiento import medir_benchmark_declustering

    cerebro = joblib.load(config.RUTA_CEREBRO)
    cat = cerebro["catalogo_etiquetado"].head(800)
    bench = medir_benchmark_declustering(cat, muestra_n=800)
    assert bench["tiempo_vectorizado_s"] > 0
    assert bench["tiempo_bucle_s"] > 0
    assert bench["speedup_x"] > 1.0


def test_nivel_riesgo_calibrado_por_profundidad_y_exposicion():
    from agente_sismico.razonamiento import nivel_riesgo

    # Un M5.6 superficial costero debe tener mayor nivel de riesgo que un M5.6 profundo a 600 km en selva
    riesgo_superficial = nivel_riesgo(
        magnitud=5.6, n_esperado=4.0, profundidad_km=30.0, distancia_costa_km=25.0
    )
    riesgo_profundo = nivel_riesgo(
        magnitud=5.6, n_esperado=0.5, profundidad_km=580.0, distancia_costa_km=450.0
    )
    assert riesgo_superficial in ("MEDIO", "ALTO")
    assert riesgo_profundo == "BAJO"
