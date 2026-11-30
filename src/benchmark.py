"""Módulo benchmark: Mide el tiempo y la RAM de los cálculos con ciclos y
vectorizados, con datos sintéticos de distintos tamaños.
"""

import time
import tracemalloc
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from datos import FRECUENCIA, N_CANALES, VENTANA_S
from modelos import TAMANO_LOTE

SEMILLA = 4203
REPETICIONES = 21
MUESTRAS = int(VENTANA_S * FRECUENCIA)
CARPETA_RESULTADOS = Path.cwd() / "resultados"

# Tamaños en ventanas: Un registro de una hora tiene unas 900 y el dataset
# 352.351 en total.
TAMANOS_REGISTRO = [10, 100, 1000]
TAMANOS_DATASET = [100, 1000, 10000, 100000, 1000000]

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


@medir_tiempo
def puntaje_ciclos(x: np.ndarray) -> np.ndarray:
    """Puntaje del modelo umbral (potencia media de los canales), sumando
    canal por canal.

    Args:
        x (np.ndarray): Matriz de ventanas x canales.

    Returns:
        np.ndarray: Vector de puntajes (uV^2).
    """
    potencia = np.zeros(len(x))
    for canal in range(N_CANALES):
        potencia = potencia + x[:, canal]
    return potencia / N_CANALES


@medir_tiempo
def puntaje_vectorizado(x: np.ndarray) -> np.ndarray:
    """Puntaje del modelo umbral (potencia media de los canales), en una
    sola operación por filas.

    Args:
        x (np.ndarray): Matriz de ventanas x canales.

    Returns:
        np.ndarray: Vector de puntajes (uV^2).
    """
    return np.mean(x, axis=1, dtype=np.float64)


@medir_tiempo
def estadisticas_ciclos(x: np.ndarray) -> tuple:
    """Media y desviación de cada canal en escala logarítmica, canal por
    canal.

    Args:
        x (np.ndarray): Matriz de ventanas x canales.

    Returns:
        tuple: (media, desviacion).
    """
    x_log = np.log1p(x)
    media = np.zeros(N_CANALES)
    desviacion = np.zeros(N_CANALES)
    for canal in range(N_CANALES):
        media[canal] = np.mean(x_log[:, canal])
        desviacion[canal] = np.std(x_log[:, canal]) + 1e-8
    return media, desviacion


@medir_tiempo
def estadisticas_vectorizadas(x: np.ndarray) -> tuple:
    """Media y desviación de cada canal en escala logarítmica, en una sola
    operación por columnas.

    Args:
        x (np.ndarray): Matriz de ventanas x canales.

    Returns:
        tuple: (media, desviacion).
    """
    x_log = np.log1p(x)
    media = np.mean(x_log, axis=0, dtype=np.float64)
    desviacion = np.std(x_log, axis=0, dtype=np.float64) + 1e-8
    return media, desviacion


@medir_tiempo
def normalizar_ciclos(
    x: np.ndarray, media: np.ndarray, desviacion: np.ndarray
) -> np.ndarray:
    """Estandariza la potencia en escala logarítmica, canal por canal.

    Args:
        x (np.ndarray): Matriz de ventanas x canales.
        media (np.ndarray): Media de cada canal.
        desviacion (np.ndarray): Desviación de cada canal.

    Returns:
        np.ndarray: Matriz normalizada.
    """
    x_log = np.log1p(x)
    normalizada = np.zeros(x_log.shape)
    for canal in range(N_CANALES):
        centrada = x_log[:, canal] - media[canal]
        normalizada[:, canal] = centrada / desviacion[canal]
    return normalizada


@medir_tiempo
def normalizar_vectorizado(
    x: np.ndarray, media: np.ndarray, desviacion: np.ndarray
) -> np.ndarray:
    """Estandariza la potencia en escala logarítmica, con todos los canales
    a la vez por broadcasting.

    Args:
        x (np.ndarray): Matriz de ventanas x canales.
        media (np.ndarray): Media de cada canal.
        desviacion (np.ndarray): Desviación de cada canal.

    Returns:
        np.ndarray: Matriz normalizada.
    """
    return (np.log1p(x) - media) / desviacion


@medir_tiempo
def pares_ciclos(puntajes: np.ndarray) -> list:
    """Pares (puntaje, índice) que ordena priorizar(), uno por ventana.

    Args:
        puntajes (np.ndarray): Vector de puntajes.

    Returns:
        list: Pares (puntaje, índice).
    """
    pares = []
    for i in range(len(puntajes)):
        pares.append((puntajes[i], i))
    return pares


@medir_tiempo
def pares_vectorizados(puntajes: np.ndarray) -> list:
    """Pares (puntaje, índice) que ordena priorizar(), armados como una
    matriz de 2 columnas.

    Args:
        puntajes (np.ndarray): Vector de puntajes.

    Returns:
        list: Pares [puntaje, índice].
    """
    pares = np.zeros((len(puntajes), 2))
    pares[:, 0] = puntajes
    pares[:, 1] = np.arange(len(puntajes))
    return pares.tolist()


def crear_red(device: str) -> tuple:
    """Crea el MLP por defecto de ModeloRedNeuronal (1 capa oculta de 25
    neuronas), su función de pérdida y su optimizador.

    Args:
        device (str): "cuda" o "cpu".

    Returns:
        tuple: (red, perdida, optimizador).
    """
    red = nn.Sequential(
        nn.Linear(N_CANALES, 25), nn.ReLU(), nn.Linear(25, 1)
    ).to(device)
    perdida = nn.BCEWithLogitsLoss()
    optimizador = torch.optim.Adam(red.parameters(), lr=1e-4)
    return red, perdida, optimizador


@medir_tiempo
def epoca_ciclos(x: np.ndarray, y: np.ndarray) -> float:
    """Una época de entrenamiento del MLP, con cada lote armado ventana por
    ventana y copiado a la GPU dentro del ciclo.

    Args:
        x (np.ndarray): Matriz normalizada de ventanas x canales.
        y (np.ndarray): Vector de etiquetas.

    Returns:
        float: Train loss de la época.
    """
    torch.manual_seed(SEMILLA)
    device = "cpu"
    if torch.cuda.is_available():
        device = "cuda"
    lotes = DataLoader(
        TensorDataset(torch.tensor(x), torch.tensor(y)),
        batch_size=TAMANO_LOTE,
        shuffle=True,
    )
    red, perdida, optimizador = crear_red(device)
    suma = 0.0
    for lote_x, lote_y in lotes:
        optimizador.zero_grad()
        salida = red(lote_x.to(device)).squeeze(1)
        error = perdida(salida, lote_y.to(device))
        error.backward()
        optimizador.step()
        suma = suma + error.item() * len(lote_y)
    return suma / len(y)


@medir_tiempo
def epoca_vectorizada(x: np.ndarray, y: np.ndarray) -> float:
    """Una época de entrenamiento del MLP, con los datos copiados a la GPU
    una sola vez y cada lote tomado por sus índices.

    Args:
        x (np.ndarray): Matriz normalizada de ventanas x canales.
        y (np.ndarray): Vector de etiquetas.

    Returns:
        float: Train loss de la época.
    """
    torch.manual_seed(SEMILLA)
    device = "cpu"
    if torch.cuda.is_available():
        device = "cuda"
    entradas = torch.tensor(x).to(device)
    etiquetas = torch.tensor(y).to(device)
    lotes = DataLoader(range(len(y)), batch_size=TAMANO_LOTE, shuffle=True)
    red, perdida, optimizador = crear_red(device)
    suma = 0.0
    for indices in lotes:
        optimizador.zero_grad()
        salida = red(entradas[indices]).squeeze(1)
        error = perdida(salida, etiquetas[indices])
        error.backward()
        optimizador.step()
        suma = suma + error.item() * len(indices)
    return suma / len(y)


@medir_tiempo
def prediccion_mlp(
    red: nn.Sequential,
    x: np.ndarray,
    media: np.ndarray,
    desviacion: np.ndarray,
) -> np.ndarray:
    """Probabilidad de crisis por ventana, con el MLP en CPU.

    Args:
        red (nn.Sequential): Red en CPU.
        x (np.ndarray): Matriz de ventanas x canales.
        media (np.ndarray): Media de cada canal.
        desviacion (np.ndarray): Desviación de cada canal.

    Returns:
        np.ndarray: Vector de puntajes, entre 0 y 1.
    """
    entradas = torch.tensor(
        (np.log1p(x) - media) / desviacion, dtype=torch.float32
    )
    with torch.no_grad():
        salida = red(entradas).squeeze(1)
    return torch.sigmoid(salida).numpy()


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
    encabezado = (
        "operacion,version,ventanas,media_ms,desv_ms,ram_mb,us_por_ventana"
    )
    texto = encabezado + "\n"
    for fila in filas:
        # Tiempo medio por ventana, en microsegundos.
        por_ventana = 1000 * fila[3] / fila[2]
        texto = texto + (
            f"{fila[0]},{fila[1]},{fila[2]},{fila[3]:.4f},"
            f"{fila[4]:.4f},{fila[5]:.3f},{por_ventana:.3f}\n"
        )
        print(
            f"{fila[0]:<14}{fila[1]:<15}{fila[2]:>7} ventanas: "
            f"{fila[3]:9.3f} ± {fila[4]:7.3f} ms, {fila[5]:8.2f} MB, "
            f"{por_ventana:8.3f} us/ventana"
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

    # Cálculos de los modelos: Potencias sintéticas positivas (uV^2) en
    # float32, igual que en los .npz.
    for n in TAMANOS_DATASET:
        print(f"Midiendo cálculos de los modelos con {n} ventanas...")
        x = np.random.uniform(1, 1e4, (n, N_CANALES)).astype(np.float32)
        media, desviacion = estadisticas_ciclos(x)
        puntajes = np.random.rand(n)
        operaciones = [
            ("Puntaje", puntaje_ciclos, puntaje_vectorizado, [x]),
            (
                "Estadísticas",
                estadisticas_ciclos,
                estadisticas_vectorizadas,
                [x],
            ),
            (
                "Normalización",
                normalizar_ciclos,
                normalizar_vectorizado,
                [x, media, desviacion],
            ),
            ("Pares", pares_ciclos, pares_vectorizados, [puntajes]),
        ]
        for operacion, ciclos, vectorizada, datos in operaciones:
            filas.append([operacion, "Con ciclos", n] + medir(ciclos, *datos))
            filas.append(
                [operacion, "Vectorizada", n] + medir(vectorizada, *datos)
            )

        # Época del MLP con un 0.2% de crisis, como en el dataset. Su RAM queda
        # en nan, porque tracemalloc solo registra la memoria que reservan
        # Python y NumPy, y PyTorch reserva la de sus tensores por separado.
        normalizada = normalizar_vectorizado(x, media, desviacion)
        normalizada = normalizada.astype(np.float32)
        etiquetas = (np.random.rand(n) < 0.002).astype(np.float32)
        versiones = [
            ("Con ciclos", epoca_ciclos),
            ("Vectorizada", epoca_vectorizada),
        ]
        for version, funcion in versiones:
            medicion = medir(funcion, normalizada, etiquetas)
            medicion[2] = float("nan")
            filas.append(["Época", version, n] + medicion)

        # Predicción del MLP en CPU, con una red sin entrenar: El tiempo
        # depende del tamaño de la red. Su RAM queda en nan, como en la época.
        red = crear_red("cpu")[0]
        medicion = medir(prediccion_mlp, red, x, media, desviacion)
        medicion[2] = float("nan")
        filas.append(["Predicción", "CPU", n] + medicion)

    print()
    guardar_tabla(filas)

    # Tamaño del MLP en RAM: Cada parámetro es un float32 (4 bytes).
    parametros = 0
    for parametro in crear_red("cpu")[0].parameters():
        parametros = parametros + parametro.numel()
    print(
        f"Parámetros del MLP: {parametros} "
        f"({4 * parametros / 1024:.1f} KB en float32)"
    )


main()
