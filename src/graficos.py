"""Módulo graficos: Contiene las funciones para graficar los resultados de
los modelos y guardar las figuras en resultados/.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator
from sklearn.metrics import ConfusionMatrixDisplay

CARPETA_RESULTADOS = Path.cwd() / "resultados"


def graficar_roc(curvas: dict) -> None:
    """Grafica la curva ROC de cada modelo.

    Args:
        curvas (dict): Curva [fpr, tpr] de cada modelo, con su leyenda como
            clave.
    """
    plt.figure(figsize=(5, 5))
    for nombre, curva in curvas.items():
        # Cada curva es [fpr, tpr].
        plt.plot(curva[0], curva[1], label=nombre)
    plt.plot([0, 1], [0, 1], color="gray", linestyle="--")
    plt.xlabel("False positive rate")
    plt.ylabel("True positive rate")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    CARPETA_RESULTADOS.mkdir(exist_ok=True)
    plt.savefig(CARPETA_RESULTADOS / "roc_prueba.png", dpi=300)
    print("Curva ROC guardada en resultados/roc_prueba.png")


def graficar_matriz_confusion(matriz: np.ndarray, archivo: str) -> None:
    """Grafica la matriz de confusión de un modelo, normalizada por clase
    real.

    Args:
        matriz (np.ndarray): Matriz de confusión [[VN, FP], [FN, VP]].
        archivo (str): Nombre de la figura.
    """
    # Divide cada fila por su total (broadcasting): La diagonal queda como la
    # proporción de aciertos de cada clase.
    proporcion = matriz / np.sum(matriz, axis=1).reshape(-1, 1)
    figura, eje = plt.subplots(figsize=(5, 4))
    ConfusionMatrixDisplay(
        confusion_matrix=proporcion, display_labels=["Normal", "Crisis"]
    ).plot(
        ax=eje,
        cmap="Blues",
        values_format=".3f",
        im_kw={"vmin": 0, "vmax": 1},
    )
    figura.tight_layout()
    CARPETA_RESULTADOS.mkdir(exist_ok=True)
    figura.savefig(CARPETA_RESULTADOS / archivo, dpi=300)
    print(f"Matriz de confusión guardada en resultados/{archivo}")


def graficar_perdidas(perdidas: dict, paciente: str) -> None:
    """Grafica train loss y validation loss del MLP por época.

    Args:
        perdidas (dict): Listas "train" y "validacion" por época.
        paciente (str): Nombre del paciente de prueba.
    """
    epocas = np.arange(1, len(perdidas["train"]) + 1)
    figura, ejes = plt.subplots(1, 2, figsize=(12, 4))
    ejes[0].plot(epocas, perdidas["train"])
    ejes[1].plot(epocas, perdidas["validacion"])
    ejes[0].set_ylabel("Train loss")
    ejes[1].set_ylabel(f"Validation loss ({paciente})")
    for eje in ejes:
        eje.set_xlabel("Epoch")
        # Eje de épocas solo con marcas enteras.
        eje.xaxis.set_major_locator(
            MaxNLocator(integer=True, steps=[1, 2, 5, 10])
        )
        eje.grid(True)
    figura.tight_layout()
    CARPETA_RESULTADOS.mkdir(exist_ok=True)
    figura.savefig(CARPETA_RESULTADOS / "perdidas_mlp.png", dpi=300)
    print("Pérdida por época guardada en resultados/perdidas_mlp.png")
