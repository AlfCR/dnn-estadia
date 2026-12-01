# exp1_LSTM: LSTM para predecir la carga del motor a 3 s (Experimento 1 (original))

Modelo de regresión que, con los últimos 30 s de datos del vehículo, predice la carga del motor (%) dentro de 3 s.
Incluye una regla de alerta de carga alta relativa.

## Contenido
- `modelos/`: 5 modelos entrenados (semillas [42, 7, 123, 2026, 99]). La predicción final es el promedio de los 5.
- `config.json`: hiperparámetros, umbrales y métricas.
- `parametros_normalizacion.csv`: media y desviación de cada variable (calculadas solo con entrenamiento).
- `columnas.json`: orden de las 23 características.
- `predecir.py`: funciones `cargar_paquete()` y `predecir()`.

## Uso
```python
import sys
sys.path.append("ruta/a/exp1_LSTM")
from predecir import cargar_paquete, predecir

modelos, config = cargar_paquete()
carga_pct, alerta = predecir(X, modelos, config)   # X: (n, 30, 23), ya normalizado
```

## Entrada
Ventanas de 30 s ya preprocesadas y normalizadas con `parametros_normalizacion.csv`, en el orden de `columnas.json`
(mismo preprocesamiento del repositorio, carpeta `notebooks`).

## Resultados en el conjunto de prueba
- Error de predicción: RMSE 12.53 puntos de carga (0.8078 normalizado).
- Alerta (carga predicha ≥ 31.75 %, en ventanas en movimiento): Precision 0.37, Recall 0.516, F1 0.431.

## Cómo se define la alerta
- Evento real = carga real ≥ 40.0 % (percentil 90 de la carga en movimiento del entrenamiento).
- Alerta = carga predicha ≥ 31.75 %, umbral elegido con validación (mayor F1).
- Es una carga alta relativa, no un umbral físico de falla.

## Límites
Entrenado con datos de un número reducido de viajes (18 en total). No es un detector de fallas.
