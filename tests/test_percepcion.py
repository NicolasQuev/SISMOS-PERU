"""Tests para agente_sismico.config y agente_sismico.percepcion."""
from __future__ import annotations

import io
from pathlib import Path
import pandas as pd
import pytest


def test_config_rutas_pathlib():
    from agente_sismico import config

    assert isinstance(config.RAIZ_PROYECTO, Path)
    assert isinstance(config.RUTA_INSTRUMENTAL, Path)
    assert isinstance(config.RUTA_HISTORICO, Path)
    assert isinstance(config.CARPETA_SALIDA, Path)
    assert config.RUTA_INSTRUMENTAL.exists()
    assert config.RUTA_HISTORICO.exists()

    texto_main = (config.RAIZ_PROYECTO / "main.py").read_text(encoding="utf-8")
    texto_backtest = (config.RAIZ_PROYECTO / "backtest.py").read_text(encoding="utf-8")
    assert "datos-sismicos_Instrumental" not in texto_main
    assert "datos-sismicos_Instrumental" not in texto_backtest


def test_validar_esquema_instrumental_rechaza_corrupto():
    from agente_sismico.percepcion import validar_esquema_instrumental

    df_corrupto = pd.DataFrame({"col_invalida": [1, 2, 3]})
    limpio = validar_esquema_instrumental(df_corrupto)
    assert limpio.empty
    assert "datetime_utc" in limpio.columns

    df_valido = pd.DataFrame(
        {
            "fecha_utc": ["2026-01-15", "2026-01-16"],
            "hora_utc": ["12:30:00", "14:00:00"],
            "latitud": [-12.05, 999.0],  # segunda fila fuera de rango geografico
            "longitud": [-77.04, -77.04],
            "profundidad_km": [45.0, 30.0],
            "magnitud": [4.5, 4.2],
        }
    )
    acondicionado = validar_esquema_instrumental(df_valido, magnitud_minima=3.0)
    assert len(acondicionado) == 1
    assert acondicionado.iloc[0]["magnitud"] == 4.5


def test_cache_parquet_y_benchmark_real(tmp_path: Path):
    from agente_sismico.percepcion import (
        _leer_excel_con_cache_parquet,
        medir_benchmark_ingesta,
    )

    df_muestra = pd.DataFrame(
        {
            "fecha_utc": ["2025-05-01", "2025-05-02", "2025-05-03"],
            "hora_utc": ["08:10:00", "09:15:00", "10:20:00"],
            "latitud": [-12.0, -15.2, -16.4],
            "longitud": [-77.0, -75.1, -71.5],
            "profundidad_km": [35.0, 50.0, 80.0],
            "magnitud": [4.2, 4.8, 5.1],
        }
    )
    ruta_xlsx = tmp_path / "muestra.xlsx"
    df_muestra.to_excel(ruta_xlsx, index=False)

    leido = _leer_excel_con_cache_parquet(ruta_xlsx)
    ruta_parquet = tmp_path / "muestra.parquet"
    assert ruta_parquet.exists()
    assert len(leido) == 3

    bench = medir_benchmark_ingesta()
    assert bench["tiempo_excel_s"] > 0
    assert bench["tiempo_parquet_s"] > 0
    assert bench["speedup_x"] > 1.0


def test_sensor_igp_en_vivo_reintentos_y_backoff(monkeypatch, tmp_path: Path):
    import agente_sismico.percepcion as percepcion

    intentos = {"n": 0}
    df_remoto = pd.DataFrame(
        {
            "fecha_utc": ["2026-10-20"],
            "hora_utc": ["11:22:33"],
            "latitud": [-12.1],
            "longitud": [-77.2],
            "profundidad_km": [42.0],
            "magnitud": [4.6],
        }
    )
    buffer = io.BytesIO()
    df_remoto.to_excel(buffer, index=False)
    bytes_excel = buffer.getvalue()

    def fake_descargar(url: str, timeout: float = 45.0) -> bytes:
        intentos["n"] += 1
        if intentos["n"] < 3:
            raise TimeoutError("Fallo simulado temporal de red")
        return bytes_excel

    monkeypatch.setattr(percepcion, "_descargar_bytes_url", fake_descargar)
    monkeypatch.setattr(percepcion.time, "sleep", lambda s: None)

    resultado = percepcion.sensor_igp_en_vivo(
        dias_atras=7,
        magnitud_minima=3.0,
        carpeta_respaldo=tmp_path,
        max_reintentos=3,
    )
    assert intentos["n"] == 3
    assert len(resultado) == 1
    assert float(resultado.iloc[0]["magnitud"]) == 4.6
