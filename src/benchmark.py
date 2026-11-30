"""Módulo benchmark: Mide el tiempo y la RAM de los cálculos con ciclos y
vectorizados, con datos sintéticos de distintos tamaños.
"""

import time
import tracemalloc
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from datos import FRECUENCIA, N_CANALES, VENTANA_S

SEMILLA = 4203
REPETICIONES = 21
MUESTRAS = int(VENTANA_S * FRECUENCIA)
CARPETA_RESULTADOS = Path.cwd() / "resultados"

# Tamaños en ventanas: Un registro de una hora tiene unas 900.
TAMANOS_REGISTRO = [10, 100, 1000]

# Duración de cada llamada, que guarda el decorador medir_tiempo.
tiempos = []


def medir_tiempo(funcion: Callable) -> Callable:
    """Decorador que guarda en tiempos los segundos que demora cada llamada.

    Args:
        funcion (Callable): Función que se mide.

    Returns:
        Callable: La función decorada.
    """

    def envoltura(*args: Any, **kwargs: Any) -> Any:
        """Ejecuta la función y guarda su duración."""
        inicio = time.perf_counter()
        resultado = funcion(*args, **kwargs)
        tiempos.append(time.perf_counter() - inicio)
        return resultado

    return envoltura


def medir_ram(funcion: Callable, *args: Any) -> float:
    """RAM máxima que reserva una llamada a la función, medida con
    tracemalloc.

    Args:
        funcion (Callable): Función que se mide.
        *args (Any): Datos de entrada de la función.

    Returns:
        float: RAM máxima (MB).
    """
    tracemalloc.start()
    funcion(*args)
    pico = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    return pico / 1e6


@medir_tiempo
def potencia_ciclos(senal: np.ndarray) -> np.ndarray:
    """Potencia media por canal de cada ventana, con un ciclo por ventana y
    otro por canal.

    Args:
        senal (np.ndarray): Señal de canales x muestras (uV).

    Returns:
        np.ndarray: Matriz de ventanas x canales (uV^2).
    """
    n_ventanas = senal.shape[1] // MUESTRAS
    potencia = np.zeros((n_ventanas, N_CANALES))
    for i in range(n_ventanas):
        segmento = senal[:, i * MUESTRAS : (i + 1) * MUESTRAS]
        for canal in range(N_CANALES):
            potencia[i, canal] = np.mean(segmento[canal, :] ** 2)
    return potencia


@medir_tiempo
def potencia_por_ventana(senal: np.ndarray) -> np.ndarray:
    """Potencia media por canal de cada ventana, con los 23 canales a la vez
    y un ciclo por ventana.

    Args:
        senal (np.ndarray): Señal de canales x muestras (uV).

    Returns:
        np.ndarray: Matriz de ventanas x canales (uV^2).
    """
    n_ventanas = senal.shape[1] // MUESTRAS
    potencia = np.zeros((n_ventanas, N_CANALES))
    for i in range(n_ventanas):
        segmento = senal[:, i * MUESTRAS : (i + 1) * MUESTRAS]
        potencia[i] = np.mean(segmento**2, axis=1)
    return potencia


@medir_tiempo
def potencia_tensor(senal: np.ndarray) -> np.ndarray:
    """Potencia media por canal de todas las ventanas a la vez, con un
    tensor de canales x ventanas x muestras.

    Args:
        senal (np.ndarray): Señal de canales x muestras (uV).

    Returns:
        np.ndarray: Matriz de canales x ventanas (uV^2).
    """
    n_ventanas = senal.shape[1] // MUESTRAS
    segmentos = senal[:, : n_ventanas * MUESTRAS].reshape(
        N_CANALES, n_ventanas, MUESTRAS
    )
    return np.mean(segmentos**2, axis=2)


@medir_tiempo
def etiquetas_ciclos(n_ventanas: int, crisis: list) -> np.ndarray:
    """Etiqueta de cada ventana, comparándola con cada crisis.

    Args:
        n_ventanas (int): Ventanas del registro.
        crisis (list): Intervalos (inicio, fin) en segundos.

    Returns:
        np.ndarray: Vector de etiquetas.
    """
    etiquetas = np.zeros(n_ventanas, dtype=int)
    for i in range(n_ventanas):
        inicio_ventana = i * VENTANA_S
        fin_ventana = inicio_ventana + VENTANA_S
        for inicio, fin in crisis:
            if inicio_ventana < fin and fin_ventana > inicio:
                etiquetas[i] = 1
    return etiquetas


@medir_tiempo
def etiquetas_vectorizadas(n_ventanas: int, crisis: list) -> np.ndarray:
    """Etiqueta de cada ventana, comparando todas las ventanas con todas
    las crisis por broadcasting.

    Args:
        n_ventanas (int): Ventanas del registro.
        crisis (list): Intervalos (inicio, fin) en segundos.

    Returns:
        np.ndarray: Vector de etiquetas.
    """
    intervalos = np.array(crisis, dtype=float).reshape(-1, 2)
    inicios = np.arange(n_ventanas) * VENTANA_S
    coincide = (inicios.reshape(-1, 1) < intervalos[:, 1]) & (
        inicios.reshape(-1, 1) + VENTANA_S > intervalos[:, 0]
    )
    return np.any(coincide, axis=1).astype(int)


def medir(funcion: Callable, *args: Any) -> list:
    """Mide el tiempo y la RAM de una función decorada con @medir_tiempo.

    Args:
        funcion (Callable): Función que se mide.
        *args (Any): Datos de entrada de la función.

    Returns:
        list: Media (ms), desviación estándar (ms) y RAM máxima (MB).
    """
    # La RAM se mide aparte, porque tracemalloc hace más lento el código.
    ram = medir_ram(funcion, *args)
    inicio = len(tiempos)
    for _ in range(REPETICIONES):
        funcion(*args)
    milisegundos = np.array(tiempos[inicio:]) * 1000
    return [float(np.mean(milisegundos)), float(np.std(milisegundos)), ram]


def guardar_tabla(filas: list) -> None:
    """Muestra las mediciones y las guarda en resultados/benchmark.csv.

    Args:
        filas (list): Mediciones [operación, versión, n, media, desv, RAM].
    """
    encabezado = "operacion,version,ventanas,media_ms,desv_ms,ram_mb"
    texto = encabezado + "\n"
    for fila in filas:
        texto = texto + (
            f"{fila[0]},{fila[1]},{fila[2]},"
            f"{fila[3]:.4f},{fila[4]:.4f},{fila[5]:.3f}\n"
        )
        print(
            f"{fila[0]:<14}{fila[1]:<15}{fila[2]:>7} ventanas: "
            f"{fila[3]:9.3f} ± {fila[4]:7.3f} ms, {fila[5]:8.2f} MB"
        )
    CARPETA_RESULTADOS.mkdir(exist_ok=True)
    archivo = CARPETA_RESULTADOS / "benchmark.csv"
    archivo.write_text(texto, encoding="utf-8")
    print("Tabla guardada en resultados/benchmark.csv")


def main() -> None:
    """Mide cada cálculo con y sin vectorizar, y guarda la tabla en
    resultados/.
    """
    np.random.seed(SEMILLA)
    filas = []

    # Cálculos de un registro: Señal sintética de 23 canales (uV) y 3
    # crisis anotadas.
    crisis = [(100, 140), (300, 330), (2000, 2050)]
    for n in TAMANOS_REGISTRO:
        print(f"Midiendo cálculos de un registro con {n} ventanas...")
        senal = np.random.normal(0, 50, (N_CANALES, n * MUESTRAS))
        versiones = [
            ("Con ciclos", potencia_ciclos),
            ("Vectorizada", potencia_por_ventana),
            ("Todas a la vez", potencia_tensor),
        ]
        for version, funcion in versiones:
            filas.append(["Potencia", version, n] + medir(funcion, senal))
        versiones = [
            ("Con ciclos", etiquetas_ciclos),
            ("Vectorizada", etiquetas_vectorizadas),
        ]
        for version, funcion in versiones:
            filas.append(["Etiquetas", version, n] + medir(funcion, n, crisis))

    print()
    guardar_tabla(filas)


main()
