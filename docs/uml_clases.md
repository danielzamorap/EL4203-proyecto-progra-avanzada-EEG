# Diagrama de clases

```mermaid
classDiagram
    direction TB

    class Dataset {
        -caracteristicas : ndarray
        -etiquetas : ndarray
        -registros : ndarray
        -segundos : ndarray
        +agregar_registro(ruta, crisis) int
        +obtener_caracteristicas() ndarray
        +obtener_etiquetas() ndarray
        +obtener_origen(ventana) tuple
        +guardar(ruta)
        +cargar(ruta) int
    }

    class Modelo {
        -entrenado : bool
        +esta_entrenado() bool
        +entrenar(dataset) bool
        +aprender(x, y) bool
        +calcular_puntaje(x) ndarray
        +obtener_umbral() float
        +predecir(x) ndarray
        +priorizar(x) list
        -validar_entrada(x) ndarray
    }

    class ModeloUmbral {
        -umbral : float
        +obtener_umbral() float
        +aprender(x, y) bool
        +calcular_puntaje(x) ndarray
    }

    class ModeloRedNeuronal {
        -capas : list
        -tasa : float
        -epocas : int
        -red : Sequential
        -media : ndarray
        -desviacion : ndarray
        -umbral : float
        -validacion : Dataset
        -avance : Callable
        -perdidas : dict
        +obtener_parametros() dict
        +obtener_perdidas() dict
        +obtener_umbral() float
        +ajustar_parametros(capas, tasa, epocas)
        +aprender(x, y) bool
        +calcular_puntaje(x) ndarray
        -perdida_validacion(red, perdida) float
        -crear_red() Sequential
        -normalizar(x) ndarray
        -device() str
    }

    class Metricas {
        -modelo : Modelo
        -dataset : Dataset
        +matriz_confusion() ndarray
        +resumen() dict
        +auc() float
        +curva_roc() list
        -etiquetas_y_puntajes() tuple
    }

    class DisplayResultados {
        -resultados : dict
        -pagina : int
        -figura : Figure
        -ejes_botones : list
        -anterior : Button
        -siguiente : Button
        -numero : Text
        +mostrar()
        -ir_anterior(evento)
        -ir_siguiente(evento)
        -dibujar()
    }

    Modelo <|-- ModeloUmbral
    Modelo <|-- ModeloRedNeuronal
    Modelo ..> Dataset : entrena con
    ModeloRedNeuronal "*" --> "0..1" Dataset : valida con
    Metricas "*" --> "1" Modelo : evalua
    Metricas "*" --> "1" Dataset : usa
```

Leyenda: `-` atributo o método privado (`__` en Python), `+` método público, triángulo vacío = herencia, flecha punteada = dependencia, flecha continua = asociación, `*` = varias.
