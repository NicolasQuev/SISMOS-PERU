"""Tests para el ajuste Gutenberg-Richter y proceso de Poisson en agente_sismico.pronostico."""
from __future__ import annotations

import joblib
from agente_sismico import config, pronostico


def test_gutenberg_richter_y_poisson_nacional():
    cerebro = joblib.load(config.RUTA_CEREBRO)
    etiquetado = cerebro["catalogo_etiquetado"]

    res = pronostico.calcular_pronostico(etiquetado)
    assert 0.6 <= res["b"] <= 1.4
    assert res["mc"] == 5.0

    # Monotonicidad: P(7d) < P(30d) < P(90d) y P(M>=5.0) > P(M>=6.0) > P(M>=7.0)
    probs = res["probabilidades"]
    assert probs[5.0][7] < probs[5.0][30] < probs[5.0][90]
    assert probs[5.0][30] > probs[6.0][30] > probs[7.0][30]


def test_backtest_verificar_pronostico_sin_fuga():
    cerebro = joblib.load(config.RUTA_CEREBRO)
    etiquetado = cerebro["catalogo_etiquetado"]

    bt = pronostico.verificar_pronostico(etiquetado, "2016-01-01")
    assert bt is not None
    assert bt["n_pasado"] > 100
    assert bt["anos_futuro"] > 5.0
    assert len(bt["resultados"]) == len(pronostico.UMBRALES)
