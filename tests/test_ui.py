from pathlib import Path
from unittest.mock import patch
import pandas as pd
import pytest

from agente_sismico.config import RAIZ_PROYECTO as BASE_DIR


def test_estructura_modular_ui():
    archivos_esperados = [
        BASE_DIR / "ui" / "__init__.py",
        BASE_DIR / "ui" / "estilos.css",
        BASE_DIR / "ui" / "datos.py",
        BASE_DIR / "ui" / "componentes" / "__init__.py",
        BASE_DIR / "ui" / "componentes" / "cabecera.py",
        BASE_DIR / "ui" / "componentes" / "mapa.py",
        BASE_DIR / "ui" / "componentes" / "graficos_interactivos.py",
        BASE_DIR / "ui" / "vistas" / "__init__.py",
        BASE_DIR / "ui" / "vistas" / "resumen.py",
        BASE_DIR / "ui" / "vistas" / "pronostico.py",
        BASE_DIR / "ui" / "vistas" / "secuencias.py",
        BASE_DIR / "ui" / "vistas" / "modelo_ml.py",
        BASE_DIR / "ui" / "vistas" / "validacion.py",
        BASE_DIR / "ui" / "vistas" / "simulador.py",
        BASE_DIR / "ui" / "vistas" / "galeria.py",
    ]
    for ruta in archivos_esperados:
        assert ruta.exists(), f"Falta módulo de interfaz modular: {ruta}"

    lineas_app = (BASE_DIR / "app.py").read_text(encoding="utf-8").splitlines()
    assert len(lineas_app) <= 160, f"app.py sigue siendo monolítico ({len(lineas_app)} líneas)"


def test_sin_use_container_width_y_wcag_css():
    archivos_revisar = [BASE_DIR / "app.py"] + list((BASE_DIR / "ui").rglob("*.py"))
    for ruta in archivos_revisar:
        texto = ruta.read_text(encoding="utf-8")
        assert "use_container_width" not in texto, (
            f"Se encontró 'use_container_width' obsoleto en {ruta.name}; debe usarse width='stretch'"
        )

    css = (BASE_DIR / "ui" / "estilos.css").read_text(encoding="utf-8")
    assert ":focus-visible" in css, "ui/estilos.css debe incluir reglas :focus-visible para accesibilidad de teclado"
    assert '[data-testid="stMetricLabel"] [data-testid="stMarkdownContainer"]' in css, (
        "ui/estilos.css debe desactivar el truncamiento de stMarkdownContainer dentro de stMetricLabel"
    )
    assert '[data-testid="stMetricDelta"] [data-testid="stMarkdownContainer"]' in css, (
        "ui/estilos.css debe desactivar el truncamiento de stMarkdownContainer dentro de stMetricDelta"
    )


def test_mapa_pydeck_voronoi_zoom_y_text_layer_ascii():
    from ui.componentes.mapa import construir_deck_sismico

    df_rec = pd.DataFrame({
        "fecha_utc": pd.to_datetime(["2026-08-29 12:00:00", "2026-08-28 08:00:00"]),
        "latitud": [-12.05, -16.40],
        "longitud": [-77.05, -71.53],
        "profundidad_km": [45.0, 110.0],
        "magnitud": [5.2, 4.4],
        "es_replica": [False, True],
        "id_secuencia": [1, 1],
    })
    df_reg = pd.DataFrame({
        "region": ["Lima", "Arequipa", "Tacna"],
        "lat_ref": [-12.05, -16.40, -18.01],
        "lon_ref": [-77.05, -71.53, -70.25],
        "prob_30d_m50": [0.17, 0.10, 0.23],
        "prob_30d_m60": [0.01, 0.01, 0.02],
        "periodo_retorno_m60_dias": [1800.0, 2200.0, 1500.0],
    })
    df_activas = pd.DataFrame({
        "id_secuencia": [1],
        "fecha_principal": [pd.Timestamp("2026-08-29 12:00:00")],
        "latitud": [-12.05],
        "longitud": [-77.05],
        "profundidad_km": [45.0],
        "magnitud_principal": [5.2],
        "replicas_observadas": [1],
        "replicas_esperadas_ml": [2.4],
        "replicas_p10_ml": [1.0],
        "replicas_p90_ml": [5.0],
        "ventana_dias": [19.0],
        "dias_transcurridos": [1.5],
        "dias_restantes": [17.5],
        "progreso_pct": [7.9],
        "radio_km": [42.0],
    })

    deck, meta = construir_deck_sismico(
        df_filtrado=df_rec,
        df_rec_total=df_rec,
        df_reg=df_reg,
        df_activas=df_activas,
        ver_voronoi=True,
        ver_vigilancia=True,
        ver_gps=True,
        view_lat=-16.40,
        view_lon=-71.53,
        view_zoom=7.2,
        zona_destacada="Arequipa",
    )

    assert deck.initial_view_state.zoom == 7.2
    tipos_capas = [layer.type for layer in deck.layers]
    assert "PolygonLayer" in tipos_capas, "El mapa PyDeck debe usar PolygonLayer para celdas Voronoi regionales"

    for layer in deck.layers:
        if layer.type == "TextLayer":
            assert getattr(layer, "character_set", None) in ("auto", "'auto'", "@@=auto")
            for fila in layer.data:
                etiqueta = str(fila.get("etiqueta_mapa", ""))
                assert all(ord(c) < 128 for c in etiqueta), (
                    f"TextLayer contiene caracteres no-ASCII que fallan en WebGL: {etiqueta!r}"
                )

    assert meta["ultimo_sismo_visible"] is True

    df_filtrado_vacio = df_rec.iloc[1:].copy()
    _, meta_oculto = construir_deck_sismico(
        df_filtrado=df_filtrado_vacio,
        df_rec_total=df_rec,
        df_reg=df_reg,
        df_activas=df_activas,
        ver_voronoi=True,
        ver_vigilancia=True,
        ver_gps=True,
    )
    assert meta_oculto["ultimo_sismo_visible"] is False


def test_ejecutar_actualizacion_igp_maneja_retorno_str():
    from ui.datos import ejecutar_actualizacion_igp

    with patch("agente_sismico.agente.AgenteSismico.modo_en_vivo", return_value="REPORTE TXT OK"):
        res = ejecutar_actualizacion_igp(reentrenar=True)
        assert isinstance(res, dict)
        assert res["reentrenado"] is True
        assert "mensaje" in res


def test_streamlit_apptest_renderiza_y_zoom_funciona():
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(BASE_DIR / "app.py"), default_timeout=45)
    at.run(timeout=45)
    assert not at.exception, f"Excepción en Streamlit AppTest: {at.exception}"

    etiquetas_tabs = [t.label for t in at.tabs]
    assert "Ciudadanía y COE" not in etiquetas_tabs
    for esperado in ["Resumen", "Pronóstico", "Secuencias", "Modelo ML", "Validación", "Simulador", "Galería"]:
        assert any(esperado in et for et in etiquetas_tabs), (
            f"No se encontró la pestaña con ortografía correcta '{esperado}' en {etiquetas_tabs}"
        )

    # Verificar que no haya ningún bloque HTML roto (como '</div>' crudo) en los markdowns
    for md in at.markdown:
        assert "    </div>" not in md.value, f"HTML indentado roto detectado en markdown: {md.value[:120]}"

    # Probar que el botón de Zoom + funciona sin error
    btn_zoom_in = [b for b in at.button if b.key == "btn_zoom_in"]
    assert len(btn_zoom_in) == 1
    btn_zoom_in[0].click().run(timeout=30)
    assert not at.exception
    assert float(at.session_state["mapa_zoom"]) > 4.8
