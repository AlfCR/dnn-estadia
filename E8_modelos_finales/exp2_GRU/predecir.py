"""Predicción con el ensamble de 5 semillas.
Entrada: ventanas de 30 s ya normalizadas, forma (n, 30, n_caracteristicas).
Salida: carga del motor predicha a 3 s (%) y alerta de carga alta (True/False)."""
import glob
import json
import os
import numpy as np
import tensorflow as tf

AQUI = os.path.dirname(os.path.abspath(__file__))


def cargar_paquete():
    with open(os.path.join(AQUI, "config.json"), encoding="utf-8") as f:
        config = json.load(f)
    rutas = sorted(glob.glob(os.path.join(AQUI, "modelos", "modelo_semilla*.keras")))
    modelos = [tf.keras.models.load_model(r, compile=False) for r in rutas]
    return modelos, config


def predecir(X, modelos, config):
    X = np.asarray(X, dtype="float32")
    pred_n = np.mean([m.predict(X, batch_size=512, verbose=0).flatten() for m in modelos], axis=0)
    carga_pct = pred_n * config["carga_desviacion"] + config["carga_media"]
    alerta = carga_pct >= config["umbral_alerta_pct"]
    return carga_pct, alerta
