@echo off
cd /d "%~dp0"
set PYTHONIOENCODING=utf-8

if not exist ".venv\Scripts\python.exe" (
    echo Falta el entorno virtual: ejecuta primero ejecutar.bat
    pause
    exit /b 1
)

echo Abriendo el panel web del agente...
echo Se abrira el navegador en http://localhost:8501
echo Para cerrar el panel, presiona Ctrl+C en esta ventana.
echo.
".venv\Scripts\python.exe" -m streamlit run app.py
pause
