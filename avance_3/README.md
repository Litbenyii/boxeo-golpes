# Avance 3: entrenamiento, resultados e implementación

Entrenamiento del clasificador, interpretación de resultados, demostración sobre video y modelo final.

## Qué contiene esta carpeta
| Ruta | Contenido |
|---|---|
| `notebooks/extraer_keypoints.ipynb` | Extracción v3: 17 keypoints COCO, 20 fps, manifest de calidad |
| `notebooks/preparar_secuencias_v2.ipynb` | Ventanas de 25 frames con 42 features (posición, velocidad, biomecánica), separadas por toma |
| `notebooks/entrenar_lstm_v2d.ipynb` | Entrenamiento, ablación, validación cruzada por toma, diagnóstico de tomas y modelo final |
| `notebooks/demo_video_v2.ipynb` | Clasificación de un video con el esqueleto y la clase predicha |
| `notebooks/historial/` | Versiones anteriores de los notebooks (preparación v1; LSTM v1, v2, v2b, v2c; demo v1) |
| `modelo/lstm_boxeo_final.pt` | Modelo final: pesos, arquitectura, columnas de features, media y desviación, clases |
| `resultados/` | Tablas (`ablacion_tabla.csv`, `cv_por_fold.csv`, `metricas.json`), matrices de confusión, curvas, resultados por toma |
| `demo/` | Videos de demostración (un golpe específico y una combinación) |

## Modelo final
- **Entrada:** ventana de 25 frames (~1,25 s a 20 fps) con 26 features por frame (8 puntos normalizados + 10 biomecánicas).
- **Arquitectura:** Conv1d (k=3, 64 canales) → BiLSTM 1 capa (hidden 32) → atención temporal → dropout 0,5 → lineal a 6 clases.
- **Entrenamiento final:** todas las tomas, 15 épocas, Adam (lr 1e-3, weight decay 1e-3), ruido gaussiano 0,1, pérdida con pesos por clase.
- **Rendimiento (validación cruzada de 5 folds por toma):** accuracy 0,687 ± 0,056, F1 macro 0,679 ± 0,065.

> El modelo final ya vio todas las tomas, por lo que su acierto sobre ellas no mide rendimiento: el rendimiento es el de la validación cruzada.

## Cómo usar el modelo sobre un video
1. Abrir `notebooks/demo_video_v2.ipynb` en Google Colab con GPU T4.
2. Dejar `lstm_boxeo_final.pt` en `salida/modelo_v2_torso_final/` y `config.json` en `salida/secuencias_v2_torso/` (en Drive).
3. Cambiar `VIDEO` (y `CLASE_REAL` si se conoce) en la celda de parámetros y ejecutar todo.

El recorrido completo del proyecto, con la historia de cada versión, está en el [README principal](../README.md).
