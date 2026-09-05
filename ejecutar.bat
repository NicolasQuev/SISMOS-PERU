@echo off
cd /d "%~dp0"
set PYTHONIOENCODING=utf-8
".venv\Scripts\python.exe" main.py
echo.
echo =====================================================
echo  AGENTE SISMICO - CICLO COMPLETO TERMINADO
echo  Revisa: salida\reporte_en_vivo.txt
echo  Graficos y metricas en: salida\graficos\ y salida\
echo =====================================================
pause