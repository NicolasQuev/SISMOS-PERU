#!/usr/bin/env bash
# ============================================================
#  AGENTE SISMICO - ciclo completo (Linux / macOS)
#  Equivalente de ejecutar.bat
#  Al final se queda abierto para que puedas leer el resultado.
# ============================================================

# Ir al directorio donde está este script
cd "$(dirname "$0")" || exit 1

export PYTHONIOENCODING=utf-8

# Elegir el intérprete de Python disponible
if command -v python3 >/dev/null 2>&1; then
    PY=python3
elif command -v python >/dev/null 2>&1; then
    PY=python
else
    echo "ERROR: no se encontro Python 3."
    echo "Instalalo con: sudo apt install python3 python3-venv"
    read -rp "Presiona Enter para cerrar..."
    exit 1
fi

# Si el entorno virtual no existe (clon nuevo), se crea e instala todo solo.
if [ ! -x ".venv/bin/python" ]; then
    echo "Primera vez detectada: creando entorno virtual .venv ..."
    if ! "$PY" -m venv .venv; then
        echo "ERROR: no se pudo crear el entorno virtual."
        echo "Instala el modulo venv con: sudo apt install python3-venv"
        read -rp "Presiona Enter para cerrar..."
        exit 1
    fi
    echo "Instalando dependencias (esto puede tardar unos minutos)..."
    ".venv/bin/python" -m pip install --upgrade pip
    ".venv/bin/python" -m pip install -r requirements.txt
fi

echo
".venv/bin/python" main.py

echo
echo "====================================================="
echo "  AGENTE SISMICO - CICLO COMPLETO TERMINADO"
echo "  Revisa: salida/reporte_en_vivo.txt"
echo "  Graficos y metricas en: salida/graficos/ y salida/"
echo "====================================================="
read -rp "Presiona Enter para cerrar..."
