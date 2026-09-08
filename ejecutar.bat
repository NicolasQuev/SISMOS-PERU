@echo off
cd /d "%~dp0"
set PYTHONIOENCODING=utf-8

rem Si el entorno virtual no existe (clon nuevo), se crea e instala todo solo.
if not exist ".venv\Scripts\python.exe" (
    echo Primera vez detectada: creando entorno virtual .venv ...
    py -3.11 -m venv .venv 2>nul || python -m venv .venv
    ".venv\Scripts\python.exe" -m pip install --upgrade pip
    ".venv\Scripts\python.exe" -m pip install -r requirements.txt
)

".venv\Scripts\python.exe" main.py
echo.
echo =====================================================
echo  AGENTE SISMICO - CICLO COMPLETO TERMINADO
echo  Revisa: salida\reporte_en_vivo.txt
echo  Graficos y metricas en: salida\graficos\ y salida\
echo =====================================================
pause