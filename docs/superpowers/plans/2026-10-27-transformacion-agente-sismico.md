# Transformación Integral del Agente Sísmico del Perú — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Refactorizar la arquitectura de software, corregir la completitud sísmica y el modelado ML en dos etapas con intervalos cuantílicos (P10/P50/P90), rediseñar el panel Streamlit de forma modular con celdas Voronoi recortadas al contorno del Perú y gráficos interactivos Altair, y verificar todo mediante suite `pytest` y renderizado real en navegador.

**Architecture:**
- **Backend (`agente_sismico/`)**: Configuración centralizada con `pathlib.Path` (`config.py`), ingesta con validación de esquema, reintentos con exponential backoff y benchmark real Parquet vs Excel (`percepcion.py`), separación de responsabilidades en `reportes.py` y `visualizacion.py` (manteniendo `accion.py` como fachada compatible), e inferencia rápida no bloqueante en `agente.py`.
- **Geofísica y ML (`razonamiento.py`)**: Corrección de censura a la izquierda entrenando y evaluando sobre el umbral homogéneo $M_c \ge 4.0$ (`n_replicas_m4`), auditoría y desglose de la Ley de Båth por régimen de magnitud ($M \ge 5.0$, $M \ge 6.0$, $M \ge 6.5$), reemplazo de variables cíclicas horarias/mensuales sin sustento físico por variables sismotectónicas (`distancia_costa_km`, `regimen_profundidad`, `tasa_local_historica`), modelo Hurdle en 2 etapas (`CalibratedClassifierCV` + `RandomForestRegressor`) e intervalos de incertidumbre P10/P50/P90.
- **Frontend (`ui/` + `app.py`)**: Descomposición del monolito `app.py` en `ui/estilos.css`, `ui/datos.py`, `ui/componentes/` (`cabecera.py`, `mapa.py`, `graficos_interactivos.py`) y `ui/vistas/` (`ciudadano_coe.py`, `resumen.py`, `pronostico.py`, `secuencias.py`, `modelo_ml.py`, `validacion.py`, `simulador.py`, `galeria.py`), reemplazando las burbujas azules de 80 km por polígonos Voronoi recortados al contorno del Perú y garantizando accesibilidad WCAG AA y paleta apta para daltonismo.

**Tech Stack:** Python 3.14, Pandas 3.0, NumPy 2.4, SciPy 1.17, Scikit-Learn 1.9, PyArrow 25.0, Streamlit 1.64, PyDeck 0.9.3, Altair 6.3, Matplotlib 3.11, Requests 2.34, Pytest 9.2.

**Spec:** `/home/nicolasaqs/.gemini/antigravity/brain/ba81f741-cbb5-4e4e-bb13-f24a38ca3bc2/brief_completo_para_argon.md`

## Global Constraints

- Cero rutas hardcodeadas en `main.py`, `backtest.py` y `app.py`; todo proviene de `agente_sismico/config.py` con `pathlib.Path`.
- Cero uso de `use_container_width=True` en Streamlit 1.64; usar `width="stretch"`.
- Cero emojis o caracteres no-ASCII rotos dentro de `pdk.TextLayer`; usar etiquetas ASCII limpias y `character_set="auto"`.
- Prohibido reportar métricas o speedups estimados: todo speedup (Parquet vs Excel, declustering vectorizado vs bucle) y todo $R^2$ (incluyendo `baseline_r2` en `holdout_80_20`) debe medirse en ejecución real y guardarse en `salida/metricas_resumen.txt`.
- Corrección ortográfica completa en toda la interfaz (Pronóstico, Validación, Galería, réplicas, estadística) y contraste WCAG AA sobre `#0b0f17` y `#0f172a`.

## Review Focus

- Archivo Excel descargado corrupto, vacío o con columnas faltantes en `sensor_igp_en_vivo` → debe ser rechazado limpiamente por `validar_esquema_instrumental` devolviendo un DataFrame vacío tipado sin lanzar excepción no controlada.
- Secuencias sísmicas ocurridas al final del catálogo cuya ventana Gardner-Knopoff sigue abierta (`censurada_derecha == True`) → nunca deben incluirse como ejemplos de conteo cerrado en el entrenamiento de ningún corte ni del modelo de producción.
- Cálculo de `tasa_local_historica` y `actividad_previa_30d` → solo debe contar eventos estrictamente anteriores ($t_j < t_i$) para impedir fuga de datos del futuro hacia el pasado.
- Filtro del slider de eventos en el mapa PyDeck → si el último sismo del catálogo queda oculto por un filtro o si se muestra siempre como Pin GPS, la interfaz debe indicarlo explícitamente sin confundir al usuario.
- Sismos profundos ($> 300\text{ km}$, ej. frontera Perú-Brasil en Pucallpa/Iquitos) → `nivel_riesgo` debe atenuar su nivel de alerta frente a un sismo superficial ($< 60\text{ km}$) de igual magnitud, dado su menor potencial destructivo en superficie y menor productividad de réplicas.

---

### Task 1: Configuración Centralizada (`config.py`), Resiliencia de Red (`percepcion.py`) e Higiene Git

**Files:**
- Create: `agente_sismico/config.py`
- Modify: `agente_sismico/percepcion.py`
- Modify: `main.py`
- Modify: `backtest.py`
- Modify: `.gitignore`
- Test: `tests/test_percepcion.py`

**Interfaces:**
- Produces:
  - `agente_sismico.config`: `RAIZ_PROYECTO`, `RUTA_INSTRUMENTAL`, `RUTA_HISTORICO`, `CARPETA_SALIDA`, `CARPETA_MODELOS`, `CARPETA_GRAFICOS`, `CARPETA_DATOS_VIVO`, `RUTA_CEREBRO`, `RUTA_CONTORNO_PERU`, `CORTES_EVALUACION`, `MC_COMPLETITUD_ML`, `UMBRAL_BATH_SIGNIFICATIVO`, `UMBRAL_BATH_CLASICO`
  - `agente_sismico.percepcion`: `validar_esquema_instrumental(df: pd.DataFrame) -> pd.DataFrame`, `medir_benchmark_ingesta(ruta: str | os.PathLike | None = None) -> dict`, `sensor_igp_en_vivo(dias_atras: int = 90, magnitud_minima: float = 3.0, carpeta_respaldo: str | os.PathLike | None = None, max_reintentos: int = 3, timeout: float = 45.0) -> pd.DataFrame`

- [ ] **Step 1: Write the failing test in `tests/test_percepcion.py`**
- [ ] **Step 2: Run `pytest tests/test_percepcion.py -v` to verify it fails**
- [ ] **Step 3: Create `agente_sismico/config.py` and update `agente_sismico/percepcion.py`, `main.py`, `backtest.py`, `.gitignore`**
- [ ] **Step 4: Run `pytest tests/test_percepcion.py -v` to verify it passes**

---

### Task 2: Descomposición de `accion.py` en `reportes.py` y `visualizacion.py` + Inferencia Rápida en `agente.py`

**Files:**
- Create: `agente_sismico/reportes.py`
- Create: `agente_sismico/visualizacion.py`
- Modify: `agente_sismico/accion.py`
- Modify: `agente_sismico/agente.py`
- Test: `tests/test_arquitectura.py`

**Interfaces:**
- Consumes: `agente_sismico.config`
- Produces:
  - `agente_sismico.reportes`: funciones de texto, CSV y tablas (`guardar_csv_principales`, `guardar_csv_replicas`, `guardar_csv_omori`, `generar_reporte_secuencias`, `tiempo_relativo`, `linea_evento`, `tabla_pronostico`, `tabla_pronostico_regional`, `emitir_alerta`, `emitir_aviso_replica`, `guardar_texto`)
  - `agente_sismico.visualizacion`: funciones de gráficos Matplotlib y geometría Voronoi (`grafico_gutenberg_richter`, `grafico_probabilidades`, `grafico_linea_tiempo`, `grafico_mapa`, `grafico_omori`, `grafico_bath`, `grafico_importancias`, `grafico_prediccion_vs_real`, `grafico_probabilidades_regionales`, `celdas_voronoi_recortadas_peru`)
  - `AgenteSismico.modo_en_vivo(dias_atras=90, horas_primera_vez=48, reentrenar=False, progreso_callback=None)`

- [ ] **Step 1: Write the failing test in `tests/test_arquitectura.py`**
- [ ] **Step 2: Run `pytest tests/test_arquitectura.py -v` to verify it fails**
- [ ] **Step 3: Implement `reportes.py`, `visualizacion.py`, facade `accion.py`, and non-blocking `modo_en_vivo` in `agente.py`**
- [ ] **Step 4: Run `pytest tests/test_arquitectura.py -v` to verify it passes**

---

### Task 3: Rigor Geofísico, Ley de Båth, Completitud $M_c \ge 4.0$, Modelo Hurdle en 2 Etapas e Intervalos P10/P50/P90

**Files:**
- Modify: `agente_sismico/razonamiento.py`
- Modify: `agente_sismico/memoria.py`
- Modify: `agente_sismico/agente.py`
- Test: `tests/test_razonamiento.py`
- Test: `tests/test_pronostico.py`
- Test: `tests/test_modelo_ml.py`

**Interfaces:**
- Consumes: `agente_sismico.config`, `agente_sismico.zonas.CIUDADES_PERU`
- Produces:
  - `resumen_ley_bath(secuencias: pd.DataFrame) -> dict` (desglose completo: catálogo crudo $M \ge 3.0$, secuencias significativas $M \ge 5.0$, fuertes $M \ge 6.0$ y no truncadas $M \ge 6.5$ con media y mediana)
  - `medir_benchmark_declustering(catalogo: pd.DataFrame, muestra_n: int = 2500) -> dict` (speedup real medido vectorizado vs bucle)
  - `FEATURES = ["magnitud", "profundidad_km", "latitud", "longitud", "distancia_costa_km", "regimen_profundidad", "tasa_local_historica", "actividad_previa_30d", "zona"]` (sin `hora_sin`, `hora_cos`, `mes_sin`, `mes_cos`)
  - `ModeloPredictor.predecir(evento: dict) -> dict` incluyendo `prob_al_menos_una_replica` (del clasificador calibrado Etapa 1), `n_replicas_esperadas`, `n_replicas_p10`, `n_replicas_p50`, `n_replicas_p90`, `magnitud_max_esperada`, `magnitud_max_p10`, `magnitud_max_p50`, `magnitud_max_p90`
  - `nivel_riesgo(magnitud: float, n_esperado: float, profundidad_km: float = 40.0, distancia_costa_km: float = 50.0, n_p90: float | None = None) -> str`

- [ ] **Step 1: Write failing tests in `tests/test_razonamiento.py`, `tests/test_pronostico.py`, and `tests/test_modelo_ml.py`**
- [ ] **Step 2: Run `pytest tests/test_razonamiento.py tests/test_pronostico.py tests/test_modelo_ml.py -v` to verify failure**
- [ ] **Step 3: Implement geophysical & ML improvements in `razonamiento.py`, `memoria.py`, and `agente.py`**
- [ ] **Step 4: Run `pytest -v` to verify all backend & ML tests pass**

---

### Task 4: Arquitectura Modular UI/UX (`ui/`), Mapa PyDeck con Voronoi Recortado, Vista Ciudadana/COE y Accesibilidad

**Files:**
- Create: `ui/__init__.py`
- Create: `ui/estilos.css`
- Create: `ui/datos.py`
- Create: `ui/componentes/__init__.py`
- Create: `ui/componentes/cabecera.py`
- Create: `ui/componentes/mapa.py`
- Create: `ui/componentes/graficos_interactivos.py`
- Create: `ui/vistas/__init__.py`
- Create: `ui/vistas/ciudadano_coe.py`
- Create: `ui/vistas/resumen.py`
- Create: `ui/vistas/pronostico.py`
- Create: `ui/vistas/secuencias.py`
- Create: `ui/vistas/modelo_ml.py`
- Create: `ui/vistas/validacion.py`
- Create: `ui/vistas/simulador.py`
- Create: `ui/vistas/galeria.py`
- Modify: `app.py`
- Test: `tests/test_ui.py`

**Interfaces:**
- Consumes: `agente_sismico.config`, `agente_sismico.visualizacion.celdas_voronoi_recortadas_peru`, `salida/modelos/cerebro.joblib`
- Produces: Modular `ui` package and clean `app.py` entrypoint verified by `Streamlit AppTest`.

- [ ] **Step 1: Write failing UI and accessibility tests in `tests/test_ui.py`**
- [ ] **Step 2: Run `pytest tests/test_ui.py -v` to verify it fails**
- [ ] **Step 3: Implement `ui/` modules and refactor `app.py`**
- [ ] **Step 4: Run `pytest tests/test_ui.py -v` to verify all UI tests pass**

---

### Task 5: Regeneración de Artefactos, Verificación en Vivo y Documentación Final

**Files:**
- Modify: `/home/nicolasaqs/.gemini/antigravity/brain/ba81f741-cbb5-4e4e-bb13-f24a38ca3bc2/informe_optimizacion_sismica.md`

- [ ] **Step 1: Run `main.py` and `backtest.py` to regenerate all models, reports, CSVs, and charts with real measured metrics**
- [ ] **Step 2: Run complete test suite `pytest -v`**
- [ ] **Step 3: Launch `streamlit run app.py` and verify live DOM, tabs, and zero console/deprecation errors**
- [ ] **Step 4: Update `informe_optimizacion_sismica.md` with verified numbers**
