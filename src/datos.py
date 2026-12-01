"""Módulo datos: Contiene la clase Dataset para el procesamiento de señales en
registros .edf. Se procesan ventanas EEG con sus características y
etiquetas.
"""

import warnings
from pathlib import Path

import mne
import numpy as np

# El montaje de CHB-MIT repite el canal T8-P8. Al leer cada registro, MNE
# lo renombra como T8-P8-0 y T8-P8-1 y muestra un aviso, el cual se ignora
# con warnings.
warnings.filterwarnings("ignore", message="Channel names are not unique")

N_CANALES = 23
FRECUENCIA = 256.0
VENTANA_S = 4


class Dataset:
    """Guarda la potencia por canal de la señal (uV^2) y la etiqueta de cada
    ventana para entrenamiento de modelos.
    """

    def __init__(self):
        """Inicializa características, etiquetas y el origen de cada
        ventana. Crea el Dataset vacío.
        """
        self.__caracteristicas = np.zeros((0, N_CANALES), dtype=np.float32)
        self.__etiquetas = np.zeros(0, dtype=int)
        self.__registros = np.array([], dtype=str)
        self.__segundos = np.zeros(0, dtype=int)

    def agregar_registro(self, ruta: Path, crisis: list) -> int:
        """Procesa las ventanas de un .edf crudo.

        Args:
            ruta (Path): Ruta del registro .edf.
            crisis (list): Intervalos (inicio, fin) en segundos.

        Returns:
            int: Cantidad de ventanas agregadas, o 0 si el registro no es
                válido.
        """
        crudo = mne.io.read_raw_edf(ruta, preload=False, verbose=False)

        # Se exigen al menos los 23 canales de EEG y la frecuencia del
        # dataset. Algunos registros traen un canal extra al final (ECG o
        # VNS), que se descarta al leer la señal.
        if len(crudo.ch_names) < N_CANALES:
            print(f"ERROR: Se esperan al menos {N_CANALES} canales.")
            return 0
        if crudo.info["sfreq"] != FRECUENCIA:
            print(f"ERROR: Se espera frecuencia de {FRECUENCIA} Hz.")
            return 0

        # Se valida que los intervalos de crisis sean coherentes, es decir,
        # que estén dentro del registro y que el inicio ocurra antes del fin.
        duracion = crudo.n_times / FRECUENCIA
        for inicio, fin in crisis:
            if inicio < 0 or fin <= inicio or fin > duracion:
                print("ERROR: Hay un intervalo de crisis inválido.")
                return 0

        # Carga y lee la matriz real, únicamente con los 23 canales de EEG.
        senal = crudo.get_data(units="uV")[:N_CANALES, :]
        muestras = int(VENTANA_S * FRECUENCIA)
        n_ventanas = crudo.n_times // muestras

        # Segmenta el registro EEG continuo en ventanas y calcula la potencia
        # media por canal (uV^2): Los 23 canales de cada ventana se calculan
        # a la vez. Las ventanas se recorren una a una, porque calcularlas
        # todas juntas copia el registro completo en RAM sin reducir el
        # tiempo (ver src/benchmark.py).
        potencia = np.zeros((n_ventanas, N_CANALES))
        for i in range(n_ventanas):
            segmento = senal[:, i * muestras : (i + 1) * muestras]
            potencia[i] = np.mean(segmento**2, axis=1)

        # Asigna etiqueta: 1 si la ventana coincide con alguna crisis. Por
        # broadcasting se compara cada ventana (filas) con cada crisis
        # (columnas) y basta con que una coincida. Cada fila de intervalos
        # es una crisis: (inicio, fin) en segundos.
        intervalos = np.array(crisis, dtype=float).reshape(-1, 2)
        inicios = np.arange(n_ventanas) * VENTANA_S
        coincide = (inicios.reshape(-1, 1) < intervalos[:, 1]) & (
            inicios.reshape(-1, 1) + VENTANA_S > intervalos[:, 0]
        )
        etiquetas = np.any(coincide, axis=1).astype(int)

        # Agrega las ventanas del registro, con el registro y el segundo en
        # que empieza cada una.
        self.__caracteristicas = np.concatenate(
            (self.__caracteristicas, potencia)
        )
        self.__etiquetas = np.concatenate((self.__etiquetas, etiquetas))
        self.__registros = np.concatenate(
            (self.__registros, np.full(n_ventanas, Path(ruta).name))
        )
        self.__segundos = np.concatenate((self.__segundos, inicios))
        return n_ventanas

    def obtener_caracteristicas(self) -> np.ndarray:
        """Devuelve una matriz nueva: Cantidad de ventanas (filas) x canales
        (columnas), de valores la potencia media.

        Returns:
            np.ndarray: Matriz de características.
        """
        return self.__caracteristicas.copy()

    def obtener_etiquetas(self) -> np.ndarray:
        """Devuelve un vector nuevo con las etiquetas (0 normal, 1 crisis).

        Returns:
            np.ndarray: Vector de etiquetas.
        """
        return self.__etiquetas.copy()

    def obtener_origen(self, ventana: int) -> tuple:
        """Indica el registro y el segundo donde empieza una ventana.

        Args:
            ventana (int): Índice de la ventana.

        Returns:
            tuple: (registro, segundo), o None si la ventana no existe.
        """
        if ventana < 0 or ventana >= len(self.__registros):
            print("ERROR: La ventana no existe.")
            return None
        return str(self.__registros[ventana]), int(self.__segundos[ventana])

    def guardar(self, ruta: Path) -> None:
        """Guarda características, etiquetas y origen en un archivo .npz.

        Args:
            ruta (Path): Ruta del archivo .npz.
        """
        # Se escoge float32 sobre float64 porque ocupa la mitad de memoria y
        # su resolución es suficiente para la potencia usada.
        np.savez_compressed(
            ruta,
            caracteristicas=self.__caracteristicas.astype(np.float32),
            etiquetas=self.__etiquetas,
            registros=self.__registros,
            segundos=self.__segundos,
        )

    def cargar(self, ruta: Path) -> int:
        """Agrega los datos del dataset preprocesado .npz a los que ya tiene.

        Args:
            ruta (Path): Ruta del archivo .npz.

        Returns:
            int: Total de ventanas, o 0 si el archivo no es válido.
        """

        # Verifica que el archivo exista en la ruta.
        if not Path(ruta).exists():
            print(f"ERROR: No existe el archivo {ruta}.")
            return 0

        # Abre el archivo .npz y obtiene los nombres de sus matrices.
        datos = np.load(ruta)
        claves = datos.files

        # Comprueba que el archivo contenga las matrices que fueron guardadas
        # previamente.
        if (
            "caracteristicas" not in claves
            or "etiquetas" not in claves
            or "registros" not in claves
            or "segundos" not in claves
        ):
            datos.close()
            print("ERROR: El archivo no tiene el formato esperado.")
            return 0

        # Copia las matrices a la RAM y cierra el archivo.
        caracteristicas = datos["caracteristicas"]
        etiquetas = datos["etiquetas"]
        registros = datos["registros"]
        segundos = datos["segundos"]
        datos.close()

        # Se valida el formato de la matriz (ventanas x canales) y que cada
        # ventana tenga su etiqueta y su origen.
        if (
            len(caracteristicas.shape) != 2
            or caracteristicas.shape[1] != N_CANALES
            or len(caracteristicas) != len(etiquetas)
            or len(registros) != len(etiquetas)
            or len(segundos) != len(etiquetas)
        ):
            print("ERROR: El archivo no tiene el formato esperado.")
            return 0

        # Agrega las matrices a las que ya tiene, para poder juntar varios
        # pacientes. Se retorna el total de ventanas.
        self.__caracteristicas = np.concatenate(
            (self.__caracteristicas, caracteristicas)
        )
        self.__etiquetas = np.concatenate((self.__etiquetas, etiquetas))
        self.__registros = np.concatenate((self.__registros, registros))
        self.__segundos = np.concatenate((self.__segundos, segundos))
        return len(self.__etiquetas)


def cargar_pacientes(carpeta: Path, pacientes: list) -> Dataset:
    """Junta en un solo Dataset las ventanas guardadas de varios pacientes
    (carpeta/chbXX.npz).

    Args:
        carpeta (Path): Carpeta con los archivos .npz.
        pacientes (list): Nombres de los pacientes (chbXX).

    Returns:
        Dataset: Conjunto de ventanas de todos los pacientes, o None si
            alguno no se pudo cargar.
    """
    dataset = Dataset()
    for paciente in pacientes:
        if dataset.cargar(Path(carpeta) / f"{paciente}.npz") == 0:
            return None
    return dataset
