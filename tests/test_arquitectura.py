"""Tests de arquitectura modular: reportes.py, visualizacion.py, accion.py y modo_en_vivo."""
from __future__ import annotations

import pandas as pd


def test_modulos_reportes_y_visualizacion_separados():
    from agente_sismico import accion, reportes, visualizacion

    # Funciones de reportes
    assert hasattr(reportes, "generar_reporte_catalogo")
    assert hasattr(reportes, "generar_reporte_secuencias")
    assert hasattr(reportes, "emitir_alerta")
    assert hasattr(reportes, "emitir_aviso_replica")
    assert hasattr(reportes, "tabla_pronostico")
    assert hasattr(reportes, "tabla_pronostico_regional")
    assert hasattr(reportes, "guardar_texto")

    # Funciones de visualizacion y Voronoi recortado al contorno del Peru
    assert hasattr(visualizacion, "grafico_gutenberg_richter")
    assert hasattr(visualizacion, "grafico_probabilidades_regionales")
    assert hasattr(visualizacion, "celdas_voronoi_recortadas_peru")

    # Fachada retrocompatible en accion.py
    assert accion.emitir_alerta is reportes.emitir_alerta
    assert accion.grafico_mapa is visualizacion.grafico_mapa


def test_celdas_voronoi_recortadas_al_contorno_del_peru():
    from agente_sismico.visualizacion import celdas_voronoi_recortadas_peru
    from agente_sismico.zonas import CIUDADES_PERU

    ciudades = [(c[0], c[1], c[2]) for c in CIUDADES_PERU]
    celdas = celdas_voronoi_recortadas_peru(ciudades)
    assert len(celdas) == len(ciudades)
    for nombre, poligono in celdas.items():
        assert len(poligono) >= 3, f"Celda vacia para {nombre}"
        # Todos los vertices deben caer dentro de la caja del contorno del Peru
        lons = [p[0] for p in poligono]
        lats = [p[1] for p in poligono]
        assert min(lons) >= -82.0 and max(lons) <= -68.0
        assert min(lats) >= -19.0 and max(lats) <= 0.5


def test_modo_en_vivo_inferencia_rapida_sin_reentrenar(monkeypatch, tmp_path):
    import shutil
    from agente_sismico import config
    from agente_sismico.agente import AgenteSismico

    carpeta_modelos = tmp_path / "modelos"
    carpeta_modelos.mkdir(parents=True, exist_ok=True)
    shutil.copy2(config.RUTA_CEREBRO, carpeta_modelos / "cerebro.joblib")

    agente = AgenteSismico(
        ruta_instrumental=str(config.RUTA_INSTRUMENTAL),
        ruta_historico=str(config.RUTA_HISTORICO),
        carpeta_salida=str(tmp_path),
    )
    agente.iniciar()

    etapas = []

    def callback(mensaje: str, progreso: float):
        etapas.append((mensaje, progreso))

    reentrenado_llamado = {"valor": False}
    orig_razonar = agente.razonar

    def spy_razonar(*args, **kwargs):
        reentrenado_llamado["valor"] = True
        return orig_razonar(*args, **kwargs)

    monkeypatch.setattr(agente, "razonar", spy_razonar)
    # Simular un evento genuinamente nuevo con fecha posterior al catalogo
    df_nuevo = pd.DataFrame(
        {
            "fecha_utc": ["2027-01-15"],
            "hora_utc": ["15:00:00"],
            "latitud": [-12.10],
            "longitud": [-77.15],
            "profundidad_km": [40.0],
            "magnitud": [4.6],
            "datetime_utc": [pd.Timestamp("2027-01-15 15:00:00")],
        }
    )
    monkeypatch.setattr(
        "agente_sismico.agente.sensor_igp_en_vivo", lambda **kw: df_nuevo
    )
    monkeypatch.setattr(agente, "_mapa_vivo", lambda *a, **kw: None)
    monkeypatch.setattr(agente, "_graficos_pronostico", lambda *a, **kw: None)

    texto = agente.modo_en_vivo(reentrenar=False, progreso_callback=callback)
    assert reentrenado_llamado["valor"] is False
    assert len(etapas) >= 3
    assert "REPORTE EN VIVO" in texto
