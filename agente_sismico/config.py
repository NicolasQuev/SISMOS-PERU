"""Configuracion centralizada de rutas, constantes y parametros del Agente Sismico del Peru."""
from __future__ import annotations

from pathlib import Path

# Rutas del proyecto basadas en pathlib.Path
RAIZ_PROYECTO: Path = Path(__file__).resolve().parent.parent

RUTA_INSTRUMENTAL: Path = (
    RAIZ_PROYECTO / "datos-sismicos_Instrumental_1960-01-01_2026-08-30.xlsx"
)
RUTA_HISTORICO: Path = (
    RAIZ_PROYECTO / "datos-sismicos_Historico_1471-01-01_1959-12-31.xlsx"
)

CARPETA_SALIDA: Path = RAIZ_PROYECTO / "salida"
CARPETA_MODELOS: Path = CARPETA_SALIDA / "modelos"
CARPETA_GRAFICOS: Path = CARPETA_SALIDA / "graficos"
CARPETA_DATOS_VIVO: Path = CARPETA_SALIDA / "datos_vivo"

RUTA_CEREBRO: Path = CARPETA_MODELOS / "cerebro.joblib"
RUTA_ESTADO_VIVO: Path = CARPETA_DATOS_VIVO / "estado.json"
RUTA_CONTORNO_PERU: Path = CARPETA_DATOS_VIVO / "peru_contorno.json"
RUTA_REPORTE_VIVO: Path = CARPETA_SALIDA / "reporte_en_vivo.txt"
RUTA_METRICAS_RESUMEN: Path = CARPETA_SALIDA / "metricas_resumen.txt"
RUTA_BACKTEST_TXT: Path = CARPETA_SALIDA / "backtest_pronostico.txt"
RUTA_HISTORIAL_METRICAS: Path = CARPETA_SALIDA / "historial_metricas.json"

# Endpoints oficiales y recursos geograficos
URL_IGP_DESCARGA: str = (
    "https://ultimosismo.igp.gob.pe/api/ultimo-sismo/descargar-datos"
)
URL_PORTAL_CENSIS: str = "https://ultimosismo.igp.gob.pe/"
URL_CONTORNO_PERU: str = (
    "https://raw.githubusercontent.com/johan/world.geo.json/master/countries/PER.geo.json"
)

# Caja geografica oficial del Peru usada por CENSIS/IGP
CAJA_GEOGRAFICA_PERU: dict[str, float] = {
    "latitudNorte": -1.396,
    "latitudSur": -25.701,
    "longitudEste": -65.624,
    "longitudOeste": -87.382,
}

# Limites ampliados de validacion de coordenadas para eventos fronterizos/marinos
LATITUD_MIN_VALIDA: float = -28.0
LATITUD_MAX_VALIDA: float = 2.0
LONGITUD_MIN_VALIDA: float = -90.0
LONGITUD_MAX_VALIDA: float = -64.0
PROFUNDIDAD_MAX_VALIDA_KM: float = 950.0
MAGNITUD_MAX_VALIDA: float = 10.0

# Parametros de red y resiliencia
TIMEOUT_IGP_SEG: float = 45.0
MAX_REINTENTOS_IGP: int = 3
BACKOFF_BASE_SEG: float = 1.5

# Parametros sismologicos y de Machine Learning
MAGNITUD_MINIMA_CATALOGO: float = 3.0
MAGNITUD_MINIMA_HISTORICO: float = 6.0
MC_COMPLETITUD_ML: float = 4.0
MC_PRONOSTICO_GR: float = 5.0
MC_VENTANA_CORTA_GR: float = 4.5

UMBRAL_BATH_SIGNIFICATIVO: float = 5.0
UMBRAL_BATH_FUERTE: float = 6.0
UMBRAL_BATH_CLASICO: float = 6.5

CORTES_EVALUACION: tuple[str, ...] = ("2006-01-01", "2011-01-01", "2016-01-01")
N_ARBOLES_RF: int = 300
SEMILLA_ML: int = 42
