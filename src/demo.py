"""Módulo demo: Versión de main.py con ejecutable .bat. Muestra una barra de
avance, las métricas, las figuras y la lista de revisión de 10 en 10
ventanas.
"""

from pathlib import Path

import matplotlib.pyplot as plt

from datos import cargar_pacientes
from graficos import graficar_matriz_confusion, graficar_perdidas, graficar_roc
from metricas import Metricas
from modelos import ModeloRedNeuronal, ModeloUmbral

CARPETA_PROCESADA = Path.cwd() / "data" / "processed"
PACIENTES = ["chb01", "chb03", "chb04", "chb05", "chb09", "chb10"]
PACIENTE_PRUEBA = "chb10"
ANCHO_BARRA = 30
# Lista de revisión: De 10 en 10 ventanas, hasta 5 veces.
VENTANAS_POR_PAGINA = 10
PAGINAS = 5


def mostrar_avance(etapa: str, fraccion: float) -> None:
    """Dibuja una barra de avance de 0 a 100% sobre la misma línea.

    Args:
        etapa (str): Etapa en curso.
        fraccion (float): Fracción completada, entre 0 y 1.
    """
    llenos = int(ANCHO_BARRA * fraccion)
    barra = "#" * llenos + "-" * (ANCHO_BARRA - llenos)
    print(
        f"\r[{barra}] {100 * fraccion:3.0f}%  {etapa:<30}", end="", flush=True
    )


def mostrar_epoca(epoca: int, total: int) -> None:
    """Muestra el avance de la red neuronal en la barra, entre 10% y 90%.

    Args:
        epoca (int): Época terminada.
        total (int): Total de épocas.
    """
    mostrar_avance(
        f"Red neuronal: Época {epoca} de {total}", 0.1 + 0.8 * epoca / total
    )


def evaluar() -> dict:
    """Entrena ModeloUmbral y ModeloRedNeuronal, los evalúa con un paciente
    no visto y ordena sus ventanas según la RN.

    Returns:
        dict: Evaluación de cada modelo, curvas ROC, pérdidas de la red y
            lista de revisión, o None si no se pudo completar.
    """
    mostrar_avance("Cargando los pacientes", 0.0)
    pacientes_entrenamiento = []
    for paciente in PACIENTES:
        if paciente != PACIENTE_PRUEBA:
            pacientes_entrenamiento.append(paciente)
    entrenamiento = cargar_pacientes(
        CARPETA_PROCESADA, pacientes_entrenamiento
    )
    prueba = cargar_pacientes(CARPETA_PROCESADA, [PACIENTE_PRUEBA])
    if entrenamiento is None or prueba is None:
        return None

    red = ModeloRedNeuronal(validacion=prueba, avance=mostrar_epoca)
    modelos = [("Modelo umbral", ModeloUmbral()), ("Red neuronal (MLP)", red)]
    resultados = {
        "paciente": PACIENTE_PRUEBA,
        "modelos": [],
        "curvas": {},
        "revision": [],
    }
    mostrar_avance("Modelo umbral", 0.05)
    for nombre, modelo in modelos:
        if not modelo.entrenar(entrenamiento):
            return None
        metricas = Metricas(modelo, prueba)
        resumen = metricas.resumen()
        resumen["auc"] = metricas.auc()
        resultados["modelos"].append(
            {
                "nombre": nombre,
                "matriz": metricas.matriz_confusion(),
                "metricas": resumen,
            }
        )
        leyenda = f"{nombre} (AUC = {resumen['auc']:.3f})"
        resultados["curvas"][leyenda] = metricas.curva_roc()
    resultados["perdidas"] = red.obtener_perdidas()

    # Lista de revisión según la RN, solo con las ventanas que se muestran.
    mostrar_avance(f"Ordenando ventanas de {PACIENTE_PRUEBA}", 0.95)
    x = prueba.obtener_caracteristicas()
    puntajes = red.calcular_puntaje(x)
    orden = red.priorizar(x)
    for ventana in orden[: VENTANAS_POR_PAGINA * PAGINAS]:
        registro, segundo = prueba.obtener_origen(ventana)
        resultados["revision"].append((registro, segundo, puntajes[ventana]))
    mostrar_avance("Listo", 1.0)
    return resultados


def mostrar_lista(revision: list) -> None:
    """Muestra la lista de revisión de 10 en 10 ventanas, mientras el
    usuario quiera ver más.

    Args:
        revision (list): Ventanas (registro, segundo, puntaje), de mayor a
            menor puntaje.
    """
    print()
    print(
        f"Lista de revisión de {PACIENTE_PRUEBA}: Ventanas ordenadas de mayor "
        "a menor probabilidad de crisis (red neuronal)."
    )
    print("     Registro       Inicio    Probabilidad")
    for pagina in range(PAGINAS):
        inicio = pagina * VENTANAS_POR_PAGINA
        fin = min(inicio + VENTANAS_POR_PAGINA, len(revision))
        for i in range(inicio, fin):
            registro, segundo, puntaje = revision[i]
            # Inicio de la ventana en horas, minutos y segundos.
            hora = f"{segundo // 3600}:{segundo % 3600 // 60:02d}:"
            hora = hora + f"{segundo % 60:02d}"
            print(f"  {i + 1:2d}. {registro}  {hora:>8}    {puntaje:.4f}")
        if pagina < PAGINAS - 1 and fin < len(revision):
            respuesta = input("¿Ver las 10 siguientes? (s/n): ")
            while respuesta.strip().lower() not in ["s", "n"]:
                respuesta = input("(s/n): ")
            if respuesta.strip().lower() == "n":
                return


def main() -> None:
    """Muestra el avance y las métricas, abre las figuras y, al cerrarlas,
    muestra la lista de revisión.
    """
    print("Detección de crisis epilépticas en EEG (CHB-MIT)")
    print(
        f"Se entrenan un modelo umbral y una red neuronal (MLP) con "
        f"{len(PACIENTES) - 1} pacientes, y se evalúan con {PACIENTE_PRUEBA}, "
        "un paciente no visto."
    )
    input("Presione Enter para comenzar...")
    print()
    resultados = evaluar()
    print()
    if resultados is None:
        print("No se pudo completar la evaluación: Revise data/processed.")
        input("Presione Enter para salir...")
        return
    for evaluacion in resultados["modelos"]:
        print(evaluacion["nombre"])
        for metrica, valor in evaluacion["metricas"].items():
            print(f"  {metrica}: {valor:.3f}")
    print()
    archivos = ["matriz_umbral.png", "matriz_mlp.png"]
    for i in range(len(resultados["modelos"])):
        graficar_matriz_confusion(
            resultados["modelos"][i]["matriz"], archivos[i]
        )
    graficar_roc(resultados["curvas"])
    graficar_perdidas(resultados["perdidas"], PACIENTE_PRUEBA)
    print("Cierre las figuras para ver la lista de revisión.")
    plt.show()
    mostrar_lista(resultados["revision"])
    input("Presione Enter para salir...")


main()
