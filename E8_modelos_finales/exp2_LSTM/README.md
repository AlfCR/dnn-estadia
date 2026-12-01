# exp2_LSTM: LSTM para predecir la carga del motor a 3 s (Experimento 2 (ampliado))

Modelo de regresión que, con los últimos 30 s de datos del vehículo, predice la carga del motor (%) dentro de 3 s.
Incluye una regla de alerta de carga alta relativa.

## Contenido
- `modelos/`: 5 modelos entrenados (semillas [42, 7, 123, 2026, 99]). La predicción final es el promedio de los 5.
- `config.json`: hiperparámetros, umbrales y métricas.
- `parametros_normalizacion.csv`: media y desviación de cada variable (calculadas solo con entrenamiento).
- `columnas.json`: orden de las 22 características.
- `predecir.py`: funciones `cargar_paquete()` y `predecir()`.

## Uso
```python
import sys
sys.path.append("ruta/a/exp2_LSTM")
from predecir import cargar_paquete, predecir

modelos, config = cargar_paquete()
carga_pct, alerta = predecir(X, modelos, config)   # X: (n, 30, 22), ya normalizado
```

## Entrada
Ventanas de 30 s ya preprocesadas y normalizadas con `parametros_normalizacion.csv`, en el orden de `columnas.json`
(mismo preprocesamiento del repositorio, carpeta `notebooks`).

## Resultados en el conjunto de prueba
- Error de predicción: RMSE 5.37 puntos de carga (0.512 normalizado).
- Alerta (carga predicha ≥ 38.0 %, en ventanas en movimiento): Precision 0.615, Recall 0.44, F1 0.513.

## Cómo se define la alerta
- Evento real = carga real ≥ 42.35 % (percentil 90 de la carga en movimiento del entrenamiento).
- Alerta = carga predicha ≥ 38.0 %, umbral elegido con validación (mayor F1).
- Es una carga alta relativa, no un umbral físico de falla.

## Límites
Entrenado con datos de un número reducido de viajes (49 en total). No es un detector de fallas.
