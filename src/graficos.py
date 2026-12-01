"""Módulo graficos: Contiene las funciones para graficar los resultados de
los modelos y guardar las figuras en resultados/.

La clase DisplayResultados muestra las figuras en una ventana de 3 páginas.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.ticker import MaxNLocator
from matplotlib.widgets import Button
from sklearn.metrics import ConfusionMatrixDisplay

CARPETA_RESULTADOS = Path.cwd() / "resultados"
NOMBRES_METRICAS = {
    "sensibilidad": "Sensibilidad",
    "especificidad": "Especificidad",
    "exactitud": "Exactitud",
    "precision": "Precisión",
    "f1": "F1",
    "auc": "AUC",
}


def dibujar_roc(eje: Axes, curvas: dict) -> None:
    """Dibuja la curva ROC de cada modelo.

    Args:
        eje (Axes): Eje donde se dibuja.
        curvas (dict): Curva [fpr, tpr] de cada modelo.
    """
    for nombre, curva in curvas.items():
        # Cada curva es [fpr, tpr].
        eje.plot(curva[0], curva[1], label=nombre)
    eje.plot([0, 1], [0, 1], color="gray", linestyle="--")
    eje.set_xlabel("False positive rate")
    eje.set_ylabel("True positive rate")
    eje.grid(True)
    eje.legend()


def dibujar_matriz_confusion(eje: Axes, matriz: np.ndarray) -> None:
    """Dibuja una matriz de confusión, normalizada por clase real.

    Args:
        eje (Axes): Eje donde se dibuja.
        matriz (np.ndarray): Matriz de confusión [[VN, FP], [FN, VP]].
    """
    # Divide cada fila por su total (broadcasting): La diagonal queda como la
    # proporción de aciertos de cada clase.
    proporcion = matriz / np.sum(matriz, axis=1).reshape(-1, 1)
    ConfusionMatrixDisplay(
        confusion_matrix=proporcion, display_labels=["Normal", "Crisis"]
    ).plot(
        ax=eje,
        cmap="Blues",
        values_format=".3f",
        im_kw={"vmin": 0, "vmax": 1},
    )


def dibujar_perdidas(ejes: list, perdidas: dict, paciente: str) -> None:
    """Dibuja train y validation loss del MLP por época.

    Args:
        ejes (list): Ejes donde se dibuja.
        perdidas (dict): Pérdidas registradas en el entrenamiento.
        paciente (str): Nombre del paciente de prueba.
    """
    epocas = np.arange(1, len(perdidas["train"]) + 1)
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


def dibujar_metricas(eje: Axes, modelos: list) -> None:
    """Dibuja una tabla con las métricas de cada modelo y destaca en
    negrita los mejores valores.

    Args:
        eje (Axes): Eje donde se dibuja.
        modelos (list): Nombre y métricas de cada modelo.
    """
    # Coordenadas dentro del eje, de 0 a 1.
    columnas = [0.02, 0.5, 0.8]
    arriba = 0.85
    alto = 0.1
    y = arriba - alto / 2
    eje.text(columnas[0], y, "Métrica", fontweight="bold", va="center")
    for i in range(len(modelos)):
        eje.text(
            columnas[i + 1],
            y,
            modelos[i]["nombre"],
            fontweight="bold",
            ha="center",
            va="center",
        )
    metricas = list(NOMBRES_METRICAS)
    for j in range(len(metricas)):
        y = arriba - (j + 1.5) * alto
        eje.text(columnas[0], y, NOMBRES_METRICAS[metricas[j]], va="center")
        mejor = 0.0
        for evaluacion in modelos:
            mejor = max(mejor, evaluacion["metricas"][metricas[j]])
        for i in range(len(modelos)):
            valor = modelos[i]["metricas"][metricas[j]]
            peso = "normal"
            if valor == mejor:
                peso = "bold"
            eje.text(
                columnas[i + 1],
                y,
                f"{valor:.3f}",
                fontweight=peso,
                ha="center",
                va="center",
            )
        # Línea gris entre filas.
        if j < len(metricas) - 1:
            borde = arriba - (j + 2) * alto
            eje.plot([0, 1], [borde, borde], color="lightgray", linewidth=0.8)
    abajo = arriba - (len(metricas) + 1) * alto
    eje.plot([0, 1], [arriba, arriba], color="black", linewidth=1.5)
    eje.plot(
        [0, 1], [arriba - alto, arriba - alto], color="black", linewidth=0.8
    )
    eje.plot([0, 1], [abajo, abajo], color="black", linewidth=1.5)
    eje.set_xlim(0, 1)
    eje.set_ylim(0, 1)
    eje.axis("off")


def graficar_roc(curvas: dict) -> None:
    """Grafica la curva ROC de cada modelo.

    Args:
        curvas (dict): Curva [fpr, tpr] de cada modelo.
    """
    figura, eje = plt.subplots(figsize=(5, 5))
    dibujar_roc(eje, curvas)
    guardar(figura, "roc_prueba.png")


def graficar_matriz_confusion(matriz: np.ndarray, archivo: str) -> None:
    """Grafica la matriz de confusión de un modelo, normalizada por clase
    real.

    Args:
        matriz (np.ndarray): Matriz de confusión [[VN, FP], [FN, VP]].
        archivo (str): Nombre de la figura.
    """
    figura, eje = plt.subplots(figsize=(5, 4))
    dibujar_matriz_confusion(eje, matriz)
    guardar(figura, archivo)


def graficar_perdidas(perdidas: dict, paciente: str) -> None:
    """Grafica train y validation loss del MLP por época.

    Args:
        perdidas (dict): Pérdidas registradas en el entrenamiento.
        paciente (str): Nombre del paciente de prueba.
    """
    figura, ejes = plt.subplots(1, 2, figsize=(12, 4))
    dibujar_perdidas(list(ejes), perdidas, paciente)
    guardar(figura, "perdidas_mlp.png")


def guardar(figura: plt.Figure, archivo: str) -> None:
    """Guarda una figura en resultados/.

    Args:
        figura (plt.Figure): Figura a guardar.
        archivo (str): Nombre de la figura.
    """
    figura.tight_layout()
    CARPETA_RESULTADOS.mkdir(exist_ok=True)
    figura.savefig(CARPETA_RESULTADOS / archivo, dpi=300)
    print(f"Figura guardada en resultados/{archivo}")


class DisplayResultados:
    """Ventana de resultados en 3 páginas, con botones Anterior y
    Siguiente.
    """

    def __init__(self, resultados: dict):
        """Crea la figura con sus botones y dibuja la primera página.

        Args:
            resultados (dict): Evaluación de cada modelo, curvas ROC y
                pérdidas de la red.
        """
        self.__resultados = resultados
        self.__pagina = 0
        self.__figura = plt.figure(figsize=(12, 5.5))
        self.__figura.canvas.manager.set_window_title(
            "Detección de crisis epilépticas en EEG"
        )
        self.__figura.subplots_adjust(
            left=0.07, right=0.95, top=0.86, bottom=0.2, wspace=0.3
        )
        eje_anterior = self.__figura.add_axes((0.33, 0.03, 0.1, 0.06))
        eje_siguiente = self.__figura.add_axes((0.57, 0.03, 0.1, 0.06))
        self.__ejes_botones = [eje_anterior, eje_siguiente]
        self.__anterior = Button(eje_anterior, "Anterior")
        self.__siguiente = Button(eje_siguiente, "Siguiente")
        self.__anterior.on_clicked(self.__ir_anterior)
        self.__siguiente.on_clicked(self.__ir_siguiente)
        self.__numero = self.__figura.text(
            0.5, 0.06, "", ha="center", va="center"
        )
        self.__dibujar()

    def mostrar(self) -> None:
        """Abre la ventana."""
        plt.show()

    def __ir_anterior(self, evento: object) -> None:
        """Muestra la página anterior."""
        self.__pagina = (self.__pagina - 1) % 3
        self.__dibujar()

    def __ir_siguiente(self, evento: object) -> None:
        """Muestra la página siguiente."""
        self.__pagina = (self.__pagina + 1) % 3
        self.__dibujar()

    def __dibujar(self) -> None:
        """Borra los gráficos de la página anterior y dibuja los de la
        actual.
        """
        for eje in list(self.__figura.axes):
            if eje not in self.__ejes_botones:
                eje.remove()
        paciente = self.__resultados["paciente"]
        modelos = self.__resultados["modelos"]
        if self.__pagina == 0:
            self.__figura.suptitle(f"Matrices de confusión en {paciente}")
            for i in range(len(modelos)):
                eje = self.__figura.add_subplot(1, 2, i + 1)
                dibujar_matriz_confusion(eje, modelos[i]["matriz"])
                eje.set_title(modelos[i]["nombre"])
        elif self.__pagina == 1:
            self.__figura.suptitle(f"Curva ROC y métricas en {paciente}")
            eje = self.__figura.add_subplot(1, 2, 1)
            dibujar_roc(eje, self.__resultados["curvas"])
            eje.set_aspect("equal")
            dibujar_metricas(self.__figura.add_subplot(1, 2, 2), modelos)
        else:
            self.__figura.suptitle("Pérdida por época de la red neuronal")
            ejes = [
                self.__figura.add_subplot(1, 2, 1),
                self.__figura.add_subplot(1, 2, 2),
            ]
            dibujar_perdidas(ejes, self.__resultados["perdidas"], paciente)
        self.__numero.set_text(f"{self.__pagina + 1}/3")
        self.__figura.canvas.draw_idle()
