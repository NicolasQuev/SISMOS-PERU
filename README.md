# 🌐 SISMOS-PERÚ — Real-Time Seismic Monitoring, Statistical Forecasting & Aftershock ML Engine

[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-Hurdle_RF-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-PyDeck_3D_%2B_Altair-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Tests](https://img.shields.io/badge/Pytest-21_Automated_Tests-0A9EDC?logo=pytest&logoColor=white)](./tests/)

> **[🇺🇸 Read in English](#-english) · [🇵🇪 Leer en Español](#-español)**

---

<a id="-english"></a>

## 🇺🇸 English

**SISMOS-PERÚ** is an end-to-end computational seismology and machine learning platform built on official earthquake catalogs from the **Geophysical Institute of Peru (IGP / CENSIS)** spanning **1471–2026** (+25,800 instrumental events since 1960 plus live CENSIS ingestion).

Rather than making scientifically invalid deterministic earthquake predictions, SISMOS-PERÚ combines **classical statistical seismology** (vectorized Gardner-Knopoff declustering, Gutenberg-Richter recurrence, homogeneous Poisson regional forecasting, Omori-Utsu decay, and Båth's Law completeness auditing) with a **leak-free Two-Stage Hurdle Machine Learning architecture** that estimates calibrated aftershock probabilities and empirical **P10 / P50 / P90** uncertainty intervals as soon as a new mainshock occurs.

### ✨ Key Engineering & Scientific Highlights

- **Resilient Data Ingestion & Columnar Caching (`agente_sismico/percepcion.py`):**
  - Live HTTP sensor querying the official IGP/CENSIS endpoint with automatic retries, exponential backoff, strict 6-column schema validation, and geophysical bounding-box checks.
  - Transparent `.xlsx` $\to$ Apache **Parquet** columnar cache with modification-time invalidation (~90× faster I/O than raw Excel parsing, measured via built-in `medir_benchmark_ingesta`).
- **$O(N \log N)$ Vectorized Gardner-Knopoff Declustering (`agente_sismico/razonamiento.py`):**
  - Separates independent mainshocks from dependent aftershocks using magnitude-dependent spatiotemporal windows, accelerated via temporal binary search (`numpy.searchsorted`) and spatial bounding-box pre-filtering prior to exact Haversine distance evaluation (~11× faster than classical nested loops).
  - Explicitly detects **right-censored sequences** (`censurada_derecha`) whose aftershock window is still open at catalog or fold cutoff, preventing downward bias during model training.
- **Completeness-Corrected Seismotectonic Feature Engineering:**
  - Enforces a homogeneous completeness threshold of **$M_c \ge 4.0$** (`n_replicas_m4`) to eliminate historical left-censoring from pre-digital seismic networks.
  - Removes non-physical cyclic clock/calendar features (hour of day, month) in favor of **9 physically grounded features**: mainshock magnitude, hypocentral depth, latitude, longitude, Haversine distance to the Nazca–South American subduction coastline (`distancia_costa_km`), hypocentral depth regime (`<60 km` shallow, `60–300 km` intermediate, `>300 km` deep), causal historical local seismicity rate within 150 km (`cKDTree`, strictly $t_j < t_i$), causal 30-day preceding activity within 200 km ($[t_i - 30\text{d}, t_i)$), and out-of-fold `KMeans` tectonic zone.
- **Two-Stage Hurdle ML Model with Quantile Uncertainty (`ModeloPredictor`):**
  - **Stage 1 (Calibrated Occurrence Gate):** `CalibratedClassifierCV` (sigmoid calibration) over `RandomForestClassifier` estimating $P(N_{\text{aftershocks}, M \ge 4.0} \ge 1 \mid \mathbf{x})$ (**ROC-AUC ~0.85** on chronological holdout).
  - **Stage 2 (Productivity & Maximum Magnitude):** 300-tree `RandomForestRegressor` ensembles modeling $\log(1 + N_{M \ge 4.0})$ and maximum aftershock magnitude $M_{\max}$ (**MAE ~0.20 magnitude units**), extracting empirical **P10 / P50 / P90** prediction intervals across individual trees.
  - **Depth-Attenuated Risk Triage (`nivel_riesgo`):** Adjusts operational alert levels (`BAJO`, `MEDIO`, `ALTO`) for deep Amazonian slab events (`>300 km`, strong geometric attenuation) versus shallow coastal interplate events (`<60 km`).
- **Regional Voronoi Poisson Forecasting & Strict Chronological Backtesting:**
  - Fits Gutenberg-Richter ($\log_{10} N = a - bM$, $b \approx 1.0$) strictly on declustered mainshocks to compute 7-, 30-, and 90-day exceedance probabilities $P(N \ge 1) = 1 - e^{-\lambda T / 365.25}$ nationally and across **17 Voronoi cells clipped to Peru's official GeoJSON border**.
  - Validated via multi-cutoff walk-forward splits (`2006-01-01`, `2011-01-01`, `2016-01-01`), an 80/20 chronological holdout, and regional 95% Poisson confidence-band backtests (`backtest.py`).
- **Accessible 3D WebGL Control Panel (`app.py` + `ui/`):**
  - Modular Streamlit interface featuring 2D/3D **PyDeck** maps (clipped Voronoi polygons, 3D hypocentral columns, active Gardner-Knopoff surveillance rings, Nazca trench axis), interactive **Altair** charts, WCAG AA contrast, and a colorblind-safe **Okabe-Ito** depth palette.

---

### 🏗️ Repository Architecture

```text
.
├── main.py                      # Full autonomous agent cycle (Init -> Live IGP -> Reports/Plots -> Metrics)
├── app.py                       # Modular Streamlit web application entrypoint (7 analytical views)
├── backtest.py                  # Strict chronological & regional Voronoi Poisson backtesting CLI
├── requirements.txt             # Pinned scientific & visualization dependencies
├── datos-sismicos_Instrumental_1960-01-01_2026-08-30.xlsx   # Official IGP/CENSIS instrumental catalog
├── datos-sismicos_Historico_1471-01-01_1959-12-31.xlsx      # Official IGP historical megathrust catalog
├── agente_sismico/              # Core computational seismology & ML package
│   ├── config.py                # Centralized pathlib routes, geophysical bounds & ML constants
│   ├── percepcion.py            # Excel/Parquet sensors, schema validation & exponential-backoff IGP client
│   ├── razonamiento.py          # O(N log N) Gardner-Knopoff, Omori, Båth audit & 2-Stage Hurdle ML model
│   ├── pronostico.py            # National Gutenberg-Richter & homogeneous Poisson recurrence engine
│   ├── regiones.py              # 17-zone regional Gutenberg-Richter & Poisson confidence-band verifier
│   ├── zonas.py                 # Reference coordinates for Peru's 17 seismic monitoring zones
│   ├── memoria.py               # Structured agent state & catalog memory container
│   ├── agente.py                # Orchestrator supporting full retrain & non-blocking live inference
│   ├── visualizacion.py         # Matplotlib scientific figures & Peru-clipped Voronoi polygon geometry
│   ├── reportes.py              # Structured TXT/CSV bulletins, alerts & sequence tables
│   ├── historial.py             # Longitudinal metrics & live-run history tracker
│   └── accion.py                # Backward-compatible facade for reporting & visualization
├── ui/                          # Modular frontend package (WCAG AA + Okabe-Ito accessible theme)
│   ├── estilos.css              # Custom dark theme tokens & keyboard focus-visible rules
│   ├── datos.py                 # State loaders, formatters & live IGP refresh bridge
│   ├── componentes/             # Reusable PyDeck 2D/3D maps, header KPIs & Altair interactive charts
│   └── vistas/                  # 7 tabs: Summary, Forecast, Sequences, ML Model, Validation, Simulator, Gallery
├── salida/
│   └── datos_vivo/peru_contorno.json   # Official Peru boundary GeoJSON for Voronoi clipping
└── tests/                       # 21 automated pytest unit, integration, leakage & UI AppTest checks
```

---

### 🚀 Quick Start

#### 1. Clone & Set Up Environment

```bash
git clone https://github.com/NicolasQuev/MachineLearnin.git
cd MachineLearnin

python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
```

*(Alternatively, run `./ejecutar.sh` on Linux/macOS or `ejecutar.bat` on Windows to bootstrap `.venv` and execute the full pipeline automatically.)*

#### 2. Train the Agent, Query Live IGP Data & Generate Artifacts

```bash
python main.py
```

This runs the complete cycle: builds the Parquet cache, performs Gardner-Knopoff declustering, trains and evaluates the Two-Stage Hurdle ML model (`salida/modelos/cerebro.joblib`), fetches recent live events from IGP/CENSIS, and exports analytical reports and scientific plots to `salida/`.

#### 3. Run Chronological Backtesting

```bash
python backtest.py
```

Evaluates out-of-sample Gutenberg-Richter + Poisson forecasts across historical cutoffs (`2006`, `2011`, `2016`) at both national and 17-region Voronoi levels, saving the audit to `salida/backtest_pronostico.txt`.

#### 4. Launch the Interactive Web Dashboard

```bash
streamlit run app.py
```

#### 5. Run the Automated Test Suite

```bash
pip install pytest
pytest -v
```

---

### 🗺️ Active Engineering Roadmap

- [ ] **Spatiotemporal ETAS Benchmark:** Implement an Epidemic-Type Aftershock Sequence (ETAS) point-process baseline via maximum likelihood to benchmark against the Two-Stage Hurdle Random Forest across magnitude regimes.
- [ ] **Slab2 Subduction Geometry Features:** Incorporate local slab dip, strike, and depth-to-slab distance from USGS Slab2 to sharpen intraslab vs. interplate aftershock productivity estimates.
- [ ] **FastAPI + SSE Real-Time Alert Service:** Expose non-blocking `modo_en_vivo` inference and regional Voronoi probabilities through a typed REST/Server-Sent Events API with automated webhook notifications.
- [ ] **Containerization & CI Pipeline:** Add multi-stage `Dockerfile` and GitHub Actions workflow running `pytest` and artifact smoke tests on every push.

---

<a id="-español"></a>

## 🇵🇪 Español

**SISMOS-PERÚ** es una plataforma integral de sismología computacional y Machine Learning construida sobre los catálogos oficiales del **Instituto Geofísico del Perú (IGP / CENSIS)** entre **1471 y 2026** (+25,800 sismos instrumentales desde 1960 más conexión en vivo al portal CENSIS).

En lugar de intentar predecir el día exacto de un terremoto (algo físicamente imposible), el sistema combina **sismología estadística clásica** (declustering vectorizado de Gardner-Knopoff, ley de Gutenberg-Richter, proceso de Poisson regional sobre celdas Voronoi, ley de Omori-Utsu y auditoría de completitud de la ley de Båth) con un **Modelo Hurdle de Machine Learning en 2 Etapas** libre de fuga temporal que estima probabilidades calibradas de réplicas e intervalos empíricos de incertidumbre **P10 / P50 / P90** ante cada nuevo sismo principal.

### ✨ Características Técnicas Principales

1. **Ingesta Resiliente y Caché Columnar Parquet (`percepcion.py`):**
   - Descarga en vivo desde la API oficial del IGP/CENSIS con reintentos automáticos, *exponential backoff*, validación estricta de esquema y filtrado geofísico de coordenadas.
   - Conversión automática de `.xlsx` a **Parquet** (~90× más rápido en lectura, cronometrado con `medir_benchmark_ingesta`).
2. **Declustering de Gardner-Knopoff $O(N \log N)$ y Control de Censura (`razonamiento.py`):**
   - Búsqueda binaria temporal (`np.searchsorted`) + pre-filtro espacial por caja delimitadora antes del cálculo Haversine (~11× más veloz que el bucle clásico).
   - Identifica secuencias con ventana aún abierta al cierre del catálogo o corte temporal (`censurada_derecha`) para excluirlas del conteo cerrado y evitar sesgos a la baja.
3. **Ingeniería de Variables Sismotectónicas y Completitud $M_c \ge 4.0$:**
   - Entrena sobre el umbral homogéneo $M_c \ge 4.0$ (`n_replicas_m4`) eliminando el sesgo instrumental de décadas con menor cobertura de estaciones.
   - Descarta variables horarias/mensuales sin sustento físico e incorpora **9 variables físicas**: magnitud, profundidad, latitud, longitud, distancia Haversine al eje costero de subducción (`distancia_costa_km`), régimen hipocentral (`<60 km`, `60–300 km`, `>300 km`), tasa histórica local a 150 km y actividad previa de 30 días a 200 km mediante `cKDTree` estrictamente en el pasado ($t_j < t_i$, cero fuga temporal), y zonificación `KMeans` ajustada solo en entrenamiento.
4. **Arquitectura ML Hurdle en 2 Etapas con Intervalos P10 / P50 / P90 (`ModeloPredictor`):**
   - **Etapa 1:** Clasificador calibrado (`CalibratedClassifierCV` + `RandomForestClassifier`) para $P(\text{réplicas } M \ge 4.0 \ge 1)$ (**ROC-AUC ~0.85** en holdout cronológico 80/20).
   - **Etapa 2:** Bosques de 300 árboles (`RandomForestRegressor`) para conteo $\log(1 + N)$ y magnitud de la mayor réplica (**MAE ~0.20 grados**), extrayendo percentiles P10/P50/P90 directamente de los árboles y calibrando el nivel de alerta operativa (`nivel_riesgo`) según profundidad y exposición costera.
5. **Pronóstico Regional Voronoi y Panel Web 3D (`app.py` + `ui/`):**
   - Probabilidades Poisson a 7, 30 y 90 días a nivel nacional y en **17 celdas Voronoi recortadas al contorno oficial del Perú**, auditadas con `backtest.py` en los cortes históricos 2006, 2011 y 2016.
   - Interfaz modular en **Streamlit + PyDeck 2D/3D + Altair**, diseñada con contraste accesible WCAG AA y paleta **Okabe-Ito** apta para daltonismo.

### ⚡ Uso Rápido

```bash
# 1. Ejecutar flujo completo (entrenamiento, consulta IGP en vivo, reportes y gráficos)
./ejecutar.sh          # En Windows: ejecutar.bat (o: python main.py)

# 2. Ejecutar auditoría retrospectiva (backtest nacional y regional Voronoi)
python backtest.py

# 3. Abrir el panel interactivo Streamlit (http://localhost:8501)
./panel.sh             # En Windows: panel.bat (o: streamlit run app.py)

# 4. Ejecutar las 21 pruebas automatizadas
pytest -v
```

---

### 📊 Data Attribution & Author

- **Seismic Data Source:** Official instrumental (1960–2026) and historical (1471–1959) earthquake catalogs provided by the **Instituto Geofísico del Perú (IGP) — Centro Sismológico Nacional (CENSIS)** (`https://ultimosismo.igp.gob.pe/`).
- **Author:** **Nicolás André Quevedo Sánchez** — [GitHub (@NicolasQuev)](https://github.com/NicolasQuev) · [Portfolio](https://nicqevportafolio.vercel.app)
