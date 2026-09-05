"""Backtest del pronostico sismico: validacion contra el pasado real.

Entrena SOLO con los sismos anteriores a la fecha de corte y compara lo que
el modelo predice para el periodo posterior con lo que realmente ocurrio
segun el catalogo del IGP. Si lo predicho y lo ocurrido coinciden, el
pronostico queda validado con datos que el modelo nunca vio.

Dos partes con el mismo metodo:
1. Nacional: Gutenberg-Richter de todo el Peru, umbrales M>=4.5 a M>=7.0,
   criterio de factor (real/predicho dentro de 0.5-2.0).
2. Regional: Gutenberg-Richter por region (ciudad mas cercana, Voronoi),
   umbrales M>=5.0 y M>=6.0, criterio de banda Poisson ~95%
   (|real - esperado| <= 2*raiz(esperado + 1)), justa cuando los conteos
   por zona son chicos y el simple ratio se dispara por ruido.
"""
import sys

from agente_sismico import pronostico
from agente_sismico.accion import guardar_texto
from agente_sismico.percepcion import sensor_instrumental
from agente_sismico.razonamiento import declustering_gardner_knopoff
from agente_sismico.regiones import verificar_pronostico_regionales

CORTES = ["2006-01-01", "2011-01-01", "2016-01-01"]


def _lineas_regionales(regional: list) -> list:
    lineas = [
        "  BACKTEST REGIONAL (GR por region, Voronoi por ciudad):",
        "  Criterio por celda: |real - esperado| <= 2*raiz(esperado+1) (banda Poisson ~95%).",
        "",
        f"  {'Region':<16}{'M>=5.0 pred/real':>20}{'M>=6.0 pred/real':>20}  Resultado",
    ]
    celdas_total = 0
    celdas_ok = 0
    suma = {5.0: [0.0, 0], 6.0: [0.0, 0]}
    for region in regional:
        celdas = []
        veredictos = []
        for r in region["resultados"]:
            celdas.append(f"{r['esperado']:8.1f}/{r['real']:5d}")
            celdas_total += 1
            if r["consistente"]:
                celdas_ok += 1
                veredictos.append(1)
            else:
                veredictos.append(0)
            suma[r["umbral"]][0] += r["esperado"]
            suma[r["umbral"]][1] += r["real"]
        ok = sum(veredictos)
        if ok == len(veredictos):
            veredicto = "CONSISTENTE"
        elif ok == 0:
            veredicto = "desviada"
        else:
            veredicto = f"{ok}/2 umbrales ok"
        lineas.append(
            f"  {region['zona']:<16}{celdas[0]:>20}{celdas[1]:>20}  {veredicto}"
        )
    if regional:
        lineas.append(
            f"  {'TOTAL':<16}"
            f"{suma[5.0][0]:8.1f}/{suma[5.0][1]:5d}{'':7}"
            f"{suma[6.0][0]:8.1f}/{suma[6.0][1]:5d}"
        )
        lineas.append("")
        lineas.append(
            f"  Balance regional: {celdas_ok} de {celdas_total} celdas consistentes "
            f"({len(regional)} regiones evaluadas; el resto sin datos suficientes en el pasado)"
        )
    else:
        lineas.append("  (sin regiones con datos suficientes para este corte)")
    lineas.append("")
    return lineas


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    print("Preparando catalogo etiquetado (declustering)...")
    catalogo = sensor_instrumental(
        "datos-sismicos_Instrumental_1960-01-01_2026-08-30.xlsx"
    )
    etiquetado = declustering_gardner_knopoff(catalogo)

    lineas = [
        "BACKTEST DEL PRONOSTICO SISMICO (validacion contra el pasado real)",
        "==================================================================",
        "Metodo: se entrena Gutenberg-Richter solo con sismos anteriores al",
        "corte, se predice el periodo posterior y se compara con lo ocurrido.",
        "",
    ]
    for corte in CORTES:
        resultado = pronostico.verificar_pronostico(etiquetado, corte)
        if resultado is None:
            lineas.append(f"Corte {corte}: datos insuficientes.")
            continue
        lineas.append(
            f"Corte {corte}: entrenado con {resultado['anos_pasado']:.0f} anos "
            f"({resultado['n_pasado']} principales), predice "
            f"{resultado['anos_futuro']:.1f} anos posteriores (b = {resultado['b']:.2f})"
        )
        lineas.append(
            f"  {'Umbral':>8} | {'Predicho':>9} | {'Ocurrido':>9} | {'P(>=1)':>7} | Resultado"
        )
        aciertos = 0
        for r in resultado["resultados"]:
            dif = r["real"] / r["esperado"] if r["esperado"] > 0 else float("nan")
            dentro = 0.5 <= dif <= 2.0
            aciertos += dentro
            veredicto = "CONSISTENTE" if dentro else "desviado"
            lineas.append(
                f"  M>={r['umbral']:<5} | {r['esperado']:9.1f} | {r['real']:9d} | "
                f"{r['prob_al_menos_uno'] * 100:6.0f}% | {veredicto} "
                f"(real/predicho = {dif:.2f})"
            )
        lineas.append(
            f"  Balance del corte: {aciertos} de {len(resultado['resultados'])} "
            "umbrales consistentes (dentro del factor 0.5-2.0)"
        )
        lineas.append("")

        regional = verificar_pronostico_regionales(etiquetado, corte)
        lineas.extend(_lineas_regionales(regional))

    texto = "\n".join(lineas)
    print(texto)
    guardar_texto(texto, "salida/backtest_pronostico.txt")


if __name__ == "__main__":
    main()
