"""Módulo main: Script para validar el funcionamiento de las clases de
análisis EEG. Entrena los modelos con 5 pacientes y los evalúa con un
paciente nuevo (no usado para entrenamiento).

Muestra las 10 ventanas con mayor puntaje de crisis de ese paciente,
grafica la matriz de confusión y la curva ROC de ambos modelos, además de la
pérdida por época de la red neuronal.
"""

from pathlib import Path

import matplotlib.pyplot as plt

from datos import cargar_pacientes
from graficos import (
    graficar_matriz_confusion,
    graficar_perdidas,
    graficar_roc,
)
from metricas import Metricas
from modelos import ModeloRedNeuronal, ModeloUmbral

CARPETA_PROCESADA = Path.cwd() / "data" / "processed"
PACIENTES = ["chb01", "chb03", "chb04", "chb05", "chb09", "chb10"]
# Paciente que se deja fuera del entrenamiento para evaluar los modelos.
PACIENTE_PRUEBA = "chb10"


def main() -> None:
    """Entrena ModeloUmbral y ModeloRedNeuronal, y los evalúa con un paciente
    no visto. Indica las ventanas de posible crisis de ese paciente.
    """

    # Separa los pacientes en 5 de entrenamiento y 1 de prueba.
    pacientes_entrenamiento = []
    for paciente in PACIENTES:
        if paciente != PACIENTE_PRUEBA:
            pacientes_entrenamiento.append(paciente)
    entrenamiento = cargar_pacientes(
        CARPETA_PROCESADA, pacientes_entrenamiento
    )
    prueba = cargar_pacientes(CARPETA_PROCESADA, [PACIENTE_PRUEBA])

    # Comprueba que se hayan leído los .npz de todos los pacientes.
    if entrenamiento is None or prueba is None:
        print("No hay datos para entrenar o evaluar.")
        return
    n_entrenamiento = len(entrenamiento.obtener_etiquetas())
    n_prueba = len(prueba.obtener_etiquetas())
    print(
        f"Entrenamiento: {n_entrenamiento} ventanas de "
        f"{len(pacientes_entrenamiento)} pacientes"
    )
    print(f"Prueba: {n_prueba} ventanas de {PACIENTE_PRUEBA} (no visto)")

    # Modelos a comparar, con el archivo de su matriz de confusión. El
    # paciente de prueba solo registra validation loss de la red: Las 23
    # épocas se eligieron en el notebook.
    modelos = [
        ("Modelo umbral", "matriz_umbral.png", ModeloUmbral()),
        (
            "Red neuronal (MLP)",
            "matriz_mlp.png",
            ModeloRedNeuronal(validacion=prueba),
        ),
    ]

    print()
    print("== Evaluación de los modelos (requiere las crisis anotadas) ==")
    curvas_roc = {}
    matrices = {}
    for nombre, archivo, modelo in modelos:
        if not modelo.entrenar(entrenamiento):
            return

        # Inicializa un objeto de la clase Metricas para comparar las
        # predicciones del modelo entrenado contra las etiquetas reales.
        metricas = Metricas(modelo, prueba)
        print(nombre)
        print("Matriz de confusión [[VN, FP], [FN, VP]]:")
        matrices[archivo] = metricas.matriz_confusion()
        print(matrices[archivo])
        for metrica, valor in metricas.resumen().items():
            print(f"{metrica}: {valor:.3f}")

        # AUC: Probabilidad de que una ventana de crisis tenga mayor puntaje
        # que una normal, es decir, que aparezca antes en la lista de
        # revisión.
        auc = metricas.auc()
        print(f"auc: {auc:.3f}")
        curvas_roc[f"{nombre} (AUC = {auc:.3f})"] = metricas.curva_roc()

    # Lista de revisión: Ventanas del paciente de prueba ordenadas de mayor a
    # menor puntaje, según el último modelo de la lista (la RN).
    modelo = modelos[-1][2]
    orden = modelo.priorizar(prueba.obtener_caracteristicas())
    print()
    print("== Lista de revisión priorizada ==")
    print("Ventanas de posible crisis (registro, segundo):")
    for ventana in orden[:10]:
        registro, segundo = prueba.obtener_origen(ventana)
        print(f"  {registro}, segundo {segundo}")

    # Matriz de confusión y curva ROC de cada modelo en el paciente de
    # prueba, y pérdida por época de la red.
    print()
    for archivo, matriz in matrices.items():
        graficar_matriz_confusion(matriz, archivo)
    graficar_roc(curvas_roc)
    graficar_perdidas(modelo.obtener_perdidas(), PACIENTE_PRUEBA)
    plt.show()


main()
