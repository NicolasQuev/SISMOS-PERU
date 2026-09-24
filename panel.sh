#!/usr/bin/env bash
# ============================================================
#  AGENTE SISMICO - panel web (Streamlit)
#  Equivalente de panel.bat
# ============================================================

# Ir al directorio donde está este script
cd "$(dirname "$0")" || exit 1

export PYTHONIOENCODING=utf-8

if [ ! -x ".venv/bin/python" ]; then
    echo "Falta el entorno virtual: ejecuta primero ./ejecutar.sh"
    read -rp "Presiona Enter para cerrar..."
    exit 1
fi

URL="http://localhost:8501"

echo "Iniciando el panel web del agente..."
echo "Se abrira el navegador en $URL"
echo "Para cerrar el panel, presiona Ctrl+C en esta ventana."
echo

# Abrir el navegador en cuanto el servidor este listo (en segundo plano)
(
    for _ in $(seq 1 30); do
        if curl -s -o /dev/null "$URL" 2>/dev/null; then
            break
        fi
        sleep 1
    done
    xdg-open "$URL" >/dev/null 2>&1 \
        || firefox "$URL" >/dev/null 2>&1 \
        || true
) &

# Ejecutar Streamlit en primer plano (Ctrl+C lo detiene)
".venv/bin/python" -m streamlit run app.py \
    --server.headless true \
    --browser.gatherUsageStats false
