# Avance 2 (27 de octubre de 2026)

Revisión de código, del repositorio de referencia y de los keypoints.

## Qué se pidió
1. Código ordenado y explicado.
2. Revisión de la clasificación LSTM del repositorio de referencia ([ACM40960/Boxing](https://github.com/ACM40960/Boxing)).
3. Definir los keypoints a usar.

## Qué contiene esta carpeta
| Ruta | Contenido |
|---|---|
| `notebooks/extraer_keypoints.ipynb` | Extracción de keypoints con YOLO11-pose (versión de este avance: 8 puntos, todos los frames) |
| `scripts/extraer_frames.py` | Utilidad que saca 1 frame cada 0,5 s de cada video (usada para Roboflow) |
| `docs/` | Capturas de Roboflow del 24 y 25 de octubre (evidencia del proyecto de etiquetado); análisis del repo de referencia y esquema de los keypoints elegidos |

## Resumen de lo entregado
- **Dataset v1:** 15 tomas (3 por clase, 5 clases), 1080p a 60 fps, celular fijo a ~3 m.
- **Keypoints:** hombros, codos, muñecas y caderas (8 de los 17 COCO), 16 números por frame. Sin cara ni piernas.
- **Calidad de la extracción:** 100 % de frames con persona detectada; confianza media del torso entre 0,974 y 0,996.
- **Análisis del repo de referencia:** LSTM de 2 capas con 128 unidades sobre ventanas de 25 frames; split 80/20 que mezcla variantes de un mismo clip (posible inflado del 99,62 %); sin conjunto de prueba aparte.
- **Roboflow:** proyecto de clasificación con 462 frames extraídos y etiquetados. Finalmente no fue necesario para este proyecto.

Lo que sigue (entrenamiento, resultados y demo) está en [`../avance_3`](../avance_3). El recorrido completo del proyecto está en el [README principal](../README.md).
