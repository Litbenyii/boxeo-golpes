# Avance 3: entrenamiento, resultados e implementación

## Notebooks finales (orden de ejecución)
| Orden | Archivo | Versión |
|---|---|---|
| 1 | `notebooks/01_extraer_keypoints.ipynb` | extracción v3 |
| 2 | `notebooks/02_preparar_secuencias.ipynb` | preparación v2 |
| 3 | `notebooks/03_entrenar_lstm.ipynb` | LSTM v2d |
| 4 | `notebooks/04_demo_video.ipynb` | demo v2 |

`notebooks/historial/` guarda las versiones anteriores (solo para ver la evolución; no se ejecutan).

## Otras carpetas
| Ruta | Contenido |
|---|---|
| `modelo/lstm_boxeo_final.pt` | Modelo final: pesos, arquitectura, columnas de features, media y desviación, clases |
| `resultados/` | Métricas, validación cruzada, ablación, matrices de confusión, curvas, resultados por toma |
| `demo/` | Videos de demostración (un golpe específico y una combinación) |

## Modelo final
- **Entrada:** ventana de 25 frames (~1,25 s a 20 fps), 26 features por frame (8 puntos normalizados + 10 biomecánicas).
- **Arquitectura:** Conv1d (k=3) → BiLSTM 1 capa (hidden 32) → atención temporal → dropout → lineal a 6 clases.
- **Entrenamiento final:** todas las tomas, 15 épocas, Adam, ruido gaussiano, pérdida con pesos por clase.
- **Rendimiento (validación cruzada por toma):** accuracy 0,687 ± 0,056, F1 macro 0,679 ± 0,065.

El modelo final ya vio todas las tomas: su acierto sobre ellas no mide rendimiento. El rendimiento es el de la validación cruzada.

Historia completa del proyecto en el [README principal](../README.md).
