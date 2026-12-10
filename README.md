# Pronóstico de la carga del motor con redes neuronales (LSTM y GRU)

Este proyecto utiliza dos redes neuronales recurrentes, **LSTM** y **GRU**, para pronosticar la carga del motor tres segundos adelante, a partir de los 30 segundos anteriores de datos de sensores OBD-II de vehículos.

> Los datos no tienen etiquetas de falla, por lo que el modelo no detecta fallas mecánicas. Pronostica la carga y emite alertas cuando se prevé una **carga alta** (igual o superior al percentil 90 de la carga en movimiento).

## Fases del proyecto

| Fase | Qué se hizo | Dónde |
| :--- | :--- | :--- |
| 2. Datos | Limpieza y preparación de los datos | `src/preprocesamiento.py` |
| 3. Modelos | Diseño y entrenamiento de LSTM y GRU | `src/modelos.py` |
| 4. Validación | Ajuste, validación cruzada, métricas y alertas en dos experimentos | `notebooks/`, `E8_modelos_finales/` |

**Experimento 1:** 18 viajes y 23 variables. **Experimento 2:** 49 viajes y 22 variables.

## Resultados (conjunto de prueba)

| Experimento | Modelo | Error (puntos de carga) |
| :--- | :--- | :---: |
| 1 | GRU | 12.22 |
| 1 | LSTM | 12.53 |
| 2 | GRU | 5.36 |
| 2 | LSTM | 5.37 |

Ambos modelos superaron a las predicciones de referencia. La diferencia entre GRU y LSTM es pequeña.

## Estructura

```text
src/                     Código: modelos.py y preprocesamiento.py
notebooks/exp1_original/ Experimento 1 (cuadernos 01 a 04)
notebooks/exp2_ampliado/ Experimento 2 (cuadernos 01 a 04)
E8_modelos_finales/      Modelos entrenados listos para usar (4 paquetes)
docs/                    Reportes y manuales
requirements.txt         Dependencias
```

## Instalación

```bash
git clone https://github.com/AlfCR/dnn-estadia.git
cd dnn-estadia
python -m venv venv
venv\Scripts\activate        # Windows 
pip install -r requirements.txt
```

## Uso

Los cuadernos se ejecutan en orden numérico (01, 02, 03, 04) en Google Colab, con los datos en Google Drive. 

Los modelos finales están en `E8_modelos_finales/`; cada carpeta incluye su propio `README.md` con las instrucciones para hacer predicciones.
