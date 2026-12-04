# Clasificación de golpes de boxeo con YOLO11-pose + LSTM

Proyecto semestral · Taller de Introducción a Visión por Computadora · Universidad del Bío-Bío (Campus Concepción)
Autor: Benjamín Díaz · Profesor: Diego Salazar Jara · Proyecto individual

Clasifica el **tipo de golpe de boxeo** (jab, cross, hook, uppercut, golpe al hígado y guardia) a partir de series de tiempo de keypoints: YOLO11-pose extrae el esqueleto en cada frame y un modelo Conv1d + BiLSTM con atención clasifica ventanas de 25 frames (~1,25 s).

---

## Modelo final (lo que hay que usar)

| | |
|---|---|
| **Archivo** | [`avance_3/modelo/lstm_boxeo_final.pt`](avance_3/modelo/lstm_boxeo_final.pt) |
| **Qué es** | Conv1d + BiLSTM + atención temporal, con 26 features por frame (posiciones + biomecánicas), entrenado con las 73 tomas |
| **Rendimiento** | Accuracy 0,687 ± 0,056 · F1 macro 0,679 ± 0,065 (validación cruzada por toma) |
| **Cómo usarlo** | [`04_demo_video.ipynb`](avance_3/notebooks/04_demo_video.ipynb): clasifica un video y dibuja la predicción |
| **Cómo se entrenó** | [`03_entrenar_lstm.ipynb`](avance_3/notebooks/03_entrenar_lstm.ipynb) |

Es el único modelo del repositorio: no hay otros `.pt` ni versiones intermedias en esa carpeta.

---

## 1. Notebooks finales (los que funcionan para el proyecto)

Están en [`avance_3/notebooks/`](avance_3/notebooks) y se ejecutan **en este orden**, en Google Colab (GPU T4) con los archivos en Google Drive:

| Orden | Notebook | Qué hace | Entrada → Salida |
|---|---|---|---|
| 1 | `01_extraer_keypoints.ipynb` | Extrae 17 keypoints con YOLO11-pose a 20 fps y revisa la calidad de cada toma | `videos/<clase>/*.mov` → `salida/keypoints/*.npz` + `manifest.csv` |
| 2 | `02_preparar_secuencias.ipynb` (v2) | Normaliza, corta ventanas de 25 frames y calcula 42 features; separa por toma | keypoints → `salida/secuencias_v2_torso/secuencias.npz` |
| 3 | `03_entrenar_lstm.ipynb` (v2d) | Entrena, evalúa con validación cruzada por toma, diagnostica tomas y guarda el modelo final | secuencias → `lstm_boxeo_final.pt` + métricas |
| 4 | `04_demo_video.ipynb` (v2) | Clasifica un video y dibuja el esqueleto y la clase predicha | video + `.pt` → video con la predicción |

> Todo lo que está en [`avance_3/notebooks/historial/`](avance_3/notebooks/historial) son **versiones anteriores**, guardadas solo para mostrar la evolución del trabajo. No hace falta ejecutarlas.

El modelo final está en [`avance_3/modelo/lstm_boxeo_final.pt`](avance_3/modelo).

---

## 2. Cómo se llegó hasta aquí

| Avance | Qué se hizo |
|---|---|
| **Avance 1** | Presentación del tema. El profesor recomendó el repo [ACM40960/Boxing](https://github.com/ACM40960/Boxing) (YOLO-pose + LSTM). Se eligió el camino del LSTM sobre series de tiempo |
| **Avance 2** (27 oct) | Dataset v1 (15 tomas, 5 clases, 60 fps), extracción de 8 keypoints (hombros, codos, muñecas, caderas), análisis del repo de referencia y evidencia de Roboflow. Ver [`avance_2/`](avance_2) |
| **Avance 3** | Ver abajo. Ver [`avance_3/`](avance_3) |

**Avance 3, en pasos:**

1. **Clase nueva (livershot)** pedida por el profesor y **dataset ampliado** de 15 a **73 tomas** (se regrabaron las tomas malas).
2. **Extracción v3:** 17 keypoints, 20 fps, manifest de calidad por toma.
3. **Primer LSTM** (el del repo de referencia, 16 features) y revisión del profesor: hook se confundía con livershot.
4. **Mejoras sugeridas por el profesor:** features de velocidad y biomecánicas (alturas de muñeca, ángulos de codo, inclinación del torso), atención temporal y Conv1d + BiLSTM más pequeño.
5. **Ablación** de 7 configuraciones para ver qué mejora cada cambio, y **regularización** contra el sobreajuste.
6. **Selección de la configuración por validación cruzada por toma** (pos + bio con atención) y **modelo final** entrenado con todas las tomas.
7. **Diagnóstico** de las tomas con peor resultado y **demo sobre video** con las mismas features del entrenamiento.
8. **Prueba fuera del dataset** con videos nuevos con guantes y en otro lugar. Eso permitió detectar y corregir un error del demo: los videos de 30 fps no se llevaban a 20 fps y la ventana cubría menos tiempo que en el entrenamiento.

---

## 3. Resultados

Evaluación con **validación cruzada de 5 folds por toma** (nunca se reparte una toma entre entrenamiento y prueba):

| Métrica | Valor |
|---|---|
| Accuracy | 0,687 ± 0,056 |
| F1 macro | 0,679 ± 0,065 |
| Otra corrida con la misma configuración | 0,719 / 0,710 (la variación entre corridas es de ~3 puntos) |

Qué mejoró (ablación, F1 de validación): posiciones solas **0,58** → posiciones + biomecánicas **0,72**. Las velocidades no aportaron de forma consistente. La confusión hook vs livershot que motivó los cambios bajó a ~5 %; la confusión principal ahora es uppercut ↔ livershot.

| Clase | Precisión | Recall | F1 |
|---|---|---|---|
| guardia | 0,83 | 0,81 | 0,82 |
| jab | 0,75 | 0,83 | 0,79 |
| cross | 0,71 | 0,76 | 0,74 |
| hook | 0,68 | 0,57 | 0,62 |
| uppercut | 0,60 | 0,55 | 0,57 |
| livershot | 0,57 | 0,68 | 0,62 |

Tablas, matrices de confusión, curvas y resultados por toma están en [`avance_3/resultados/`](avance_3/resultados).

> El repo de referencia reporta 99,62 %. Su split mezcla variantes del mismo clip entre entrenamiento y validación, por lo que probablemente está inflado (es una inferencia, no una medición). No es comparable con un resultado medido por toma.

---

## 4. Demo en video y pruebas fuera del dataset

El modelo se entrenó con tomas **sin guantes, en interior y a ~3 m de la cámara**. Para ver cómo responde fuera de esas condiciones se grabaron videos nuevos **con guantes, en otro lugar (exterior) y más cerca de la cámara**. Esos videos **no forman parte del dataset ni del entrenamiento**.

El demo remuestrea cualquier video a 20 fps (la frecuencia del entrenamiento), sea cual sea su fps.

### Un golpe por video (8 videos)

| Video | Clase real | Acierto (suavizado) | Clase más predicha |
|---|---|---|---|
| cross | cross | 0,543 | cross |
| hook_der | hook | 1,000 | hook |
| hook_izq | hook | 1,000 | hook |
| jab | jab | 0,642 | jab |
| livershot_der | livershot | 0,930 | livershot |
| livershot_izq | livershot | 1,000 | livershot |
| uppercut_der | uppercut | 1,000 | uppercut |
| uppercut_izq | uppercut | 0,949 | uppercut |
| **Promedio** | | **0,883** | |

El acierto es el porcentaje de frames cuya clase predicha (suavizada con las últimas 5 predicciones) coincide con la clase del video. Detalle en [`avance_3/resultados/resultados_lote.csv`](avance_3/resultados/resultados_lote.csv).

Hook, livershot y uppercut se reconocen bien (6 de los 8 videos, con 0,93 o más). Los más débiles son **jab (0,64) y cross (0,54)**. Es una muestra pequeña (un video por tipo y por lado) y de una sola persona, así que es orientativa y no una medida de rendimiento: la medida de rendimiento es la validación cruzada de la sección 3.

### Videos incluidos en [`avance_3/demo/`](avance_3/demo)

| Archivo | Qué muestra |
|---|---|
| `demo_golpe_fijo.mp4` | `livershot_izq`: un solo tipo de golpe repetido, reconocido por el modelo (acierto 1,00). Es uno de los mejores resultados de la tabla anterior; los demás están en el CSV |
| `demo_combinacion.mp4` | Combinación de golpes: **jab-cross-livershot_izq-hook_der**. Se ve cómo cambia la clase predicha en el tiempo (`linea_tiempo_combinacion.png`) |

Sobre la combinación: el modelo se entrenó con golpes aislados con regreso a guardia, y una ventana de 1,25 s en una combinación puede contener más de un golpe. La clase predicha es más inestable y cambia con frecuencia; **cross casi no aparece** y **nunca predice guardia**, coherente con que cross fue de los golpes más débiles en las pruebas. **Reconoce los golpes como jab-livershot-hook, pero parece tener problema con cross**.

Ambos videos muestran el esqueleto de los 8 puntos y la clase predicha.

---

## 5. Estructura del repositorio

```
├── README.md
├── avance_2/        <- lo entregado el 27 de octubre
└── avance_3/
    ├── notebooks/   <- notebooks finales (01 a 04)
    │   └── historial/   <- versiones anteriores
    ├── modelo/      <- lstm_boxeo_final.pt
    ├── resultados/  <- tablas, matrices, curvas, métricas
    └── demo/        <- videos de demostración
```

Los videos del dataset (73 tomas propias) no están en el repositorio por su tamaño.

## 6. Limitaciones

- Un solo sujeto, un solo encuadre y una sola cámara: no se mide generalización a otras personas o ángulos.
- Se entrenó con golpes aislados con regreso a guardia; en combinaciones continuas puede fallar más.
- Pocas tomas por clase (10 a 15) y sobreajuste visible.
- Tres tomas del conjunto de prueba fallan casi por completo; se mantuvieron en el dataset (diagnóstico en `resultados/`).
- El modelo se entrenó sin guantes y en un solo lugar; con guantes y en otro lugar rinde peor en jab y cross (sección 4).
- El notebook de extracción (`01_`) asume videos de 60 fps (toma 1 de cada 3 frames). Si se agregan videos con otro fps al dataset, hay que remuestrear por tiempo como hace el demo.
