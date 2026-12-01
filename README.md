# Clasificación de golpes de boxeo con YOLO11-pose + LSTM

Proyecto semestral del **Taller de Introducción a Visión por Computadora** (IECI-ICINF, Universidad del Bío-Bío, Campus Concepción).
Autor: **Benjamín Díaz** · Profesor: **Diego Salazar Jara** · Proyecto individual.

El proyecto clasifica el **tipo de golpe de boxeo** (jab, cross, hook, uppercut, golpe al hígado o *livershot*, y guardia sin golpear) a partir de **series de tiempo de keypoints**: YOLO11-pose extrae los puntos del cuerpo en cada frame y un modelo Conv1d + BiLSTM con atención clasifica ventanas de 25 frames (~1,25 s).

> Este README cuenta el proyecto completo, avance por avance: qué se hizo, qué se cambió y por qué. Cada carpeta de avance tiene además su propio README con el detalle de sus archivos.

---

## 1. Contenido del repositorio

```
boxeo_proyecto/
├── README.md                  <- este archivo
├── .gitignore                 <- no se versionan videos del dataset ni salidas pesadas
├── avance_2/                  <- lo entregado el 27 de octubre
│   ├── README.md
│   ├── notebooks/             <- extracción de keypoints (versión del Avance 2)
│   ├── scripts/               <- utilidad para extraer frames
│   └── docs/                  <- capturas de Roboflow (evidencia de etiquetado), análisis del repo de referencia, keypoints elegidos
└── avance_3/                  <- entrenamiento, resultados e implementación final
    ├── README.md
    ├── notebooks/             <- extracción v3, preparación v2, LSTM v2d, demo v2
    │   └── historial/         <- versiones anteriores de los notebooks (para ver la evolución)
    ├── modelo/                <- lstm_boxeo_final.pt
    ├── resultados/            <- tablas, matrices de confusión, curvas, ablación, validación cruzada
    └── demo/                  <- videos de demostración (golpe específico y combinación)
```

Los **videos del dataset no están en el repositorio** (pesan demasiado). El dataset propio son 73 tomas grabadas por el autor; en `avance_3/resultados/` está el detalle por toma (`manifest.csv`).

---

## 2. Resultados en una mirada

| | |
|---|---|
| Dataset | 73 tomas propias, 6 clases, 22.507 frames (20 fps, ~18,8 min), 4.182 ventanas |
| Modelo final | Conv1d (k=3) → BiLSTM 1 capa (hidden 32) → atención temporal → lineal. Features: posiciones + biomecánicas (26) |
| Evaluación | Validación cruzada de 5 folds **por toma** (nunca se reparte una toma entre entrenamiento y prueba) |
| Resultado | Accuracy ≈ 0,69 y F1 macro ≈ 0,68 en la corrida del modelo final (0,72 y 0,71 en otra corrida con la misma configuración: la variación entre corridas es de ~3 puntos) |
| Mejora más clara | Features biomecánicas (F1 de validación de 0,58 a 0,72 en la ablación) |
| Confusión principal | uppercut ↔ livershot (26 % y 19 % de las ventanas de cada clase) |

Por clase (todas las ventanas de la validación cruzada juntas):

| Clase | Precisión | Recall | F1 |
|---|---|---|---|
| guardia | 0,83 | 0,81 | 0,82 |
| jab | 0,75 | 0,83 | 0,79 |
| cross | 0,71 | 0,76 | 0,74 |
| hook | 0,68 | 0,57 | 0,62 |
| uppercut | 0,60 | 0,55 | 0,57 |
| livershot | 0,57 | 0,68 | 0,62 |

**Nota sobre el repo de referencia.** El repositorio [ACM40960/Boxing](https://github.com/ACM40960/Boxing) reporta 99,62 % de precisión. Ese split mezcla variantes (original, aumentado, espejado) del mismo clip entre entrenamiento y validación, por lo que probablemente está inflado (es una inferencia, no una medición). Un resultado de ~0,7 separando por toma no es comparable con esa cifra.

---

## 3. Cómo reproducir el trabajo

Todo se ejecuta en **Google Colab (GPU T4)** con los archivos en Google Drive, con esta estructura:

```
Mi unidad/boxeo_proyecto/
├── videos/<clase>/<toma>.mov            <- el nombre de la carpeta es la etiqueta de clase
└── salida/
    ├── keypoints/<clase>/<toma>.npz     <- lo genera la extracción
    ├── manifest.csv
    ├── secuencias_v2_torso/             <- lo genera la preparación
    └── modelo_v2_torso_final/           <- lo genera el entrenamiento
```

Orden de ejecución (notebooks en `avance_3/notebooks/`):

1. `extraer_keypoints.ipynb`: videos → keypoints (.npz) + `manifest.csv` de calidad. Todas las tomas deben quedar en estado `OK`.
2. `preparar_secuencias_v2.ipynb`: keypoints → ventanas de 25 frames con 42 features, separadas por toma.
3. `entrenar_lstm_v2d.ipynb`: entrena, evalúa con validación cruzada por toma, diagnostica tomas problemáticas y guarda `lstm_boxeo_final.pt`.
4. `demo_video_v2.ipynb`: clasifica un video y genera el video con el esqueleto y la clase predicha.

Requisitos principales: `ultralytics` (YOLO11-pose, modelo `yolo11m-pose.pt`), `torch`, `numpy`, `pandas`, `scikit-learn`, `matplotlib`, `opencv-python`.

---

## 4. Historia del proyecto, avance por avance

### Avance 1: presentación del tema

- **Tema elegido:** detección y clasificación de golpes de boxeo con pose. El autor practica boxeo, por lo que puede generar su propio dataset y validar técnicamente.
- Se presentó el problema, sus aplicaciones, trabajos previos (incluyendo un ejemplo de conteo de repeticiones por pose), qué se clasificaría, los desafíos y las etapas.
- **Comentario del profesor:** proyecto interesante; recomendó el repositorio ACM40960/Boxing (YOLO-pose + LSTM). Aclaró que no era obligatorio un modelo temporal (podían usarse poses fijas con un clasificador de imagen). Se eligió el camino del **LSTM sobre series de tiempo**.

### Avance 2 (27 de octubre): código ordenado, análisis del repo y keypoints

Qué se pidió: código ordenado y explicado, revisión de la clasificación LSTM del repositorio de referencia y definición de los keypoints a usar. Qué se entregó (ver `avance_2/`):

- **Dataset v1:** 15 tomas (3 por clase, 5 clases), celular fijo en trípode a ~3 m, 1080p a 60 fps, interior, un sujeto y un encuadre. Se procesaron en Colab con YOLO11-pose (100 % de frames con persona detectada, confianza media de los keypoints del torso entre 0,974 y 0,996).
- **Extracción de keypoints:** notebook que guarda 8 puntos (hombros, codos, muñecas, caderas) y genera videos de revisión con el esqueleto.
- **Keypoints definidos (8 de los 17 COCO):** hombros, codos, muñecas y caderas, es decir, 16 números por frame. Se descartaron la cara (se ocluye y no informa del golpe) y las piernas (oclusión o fuera de cuadro).
- **Análisis del repo de referencia:** qué hace (clips de 3 s a 20 fps, LSTM de 2 capas con 128 unidades, split 80/20 aleatorio), qué se adopta y qué se cambia, y sus puntos débiles (split posiblemente inflado, sin conjunto de prueba aparte, escala por hombros que se deforma si el torso rota).
- **Roboflow:** se creó un proyecto de clasificación y se extrajeron 462 frames para etiquetar; las capturas de ese trabajo están en `avance_2/docs/`. Finalmente no fue necesario para este proyecto y quedaron como material de apoyo.

### Avance 3: entrenamiento, interpretación de resultados e implementación

Es el avance más largo. Se resume en cuatro frentes y luego en los comentarios del profesor.

#### 4.1 El dataset creció y mejoró

| Versión | Contenido | Por qué cambió |
|---|---|---|
| v1 | 15 tomas, 5 clases | Validar el pipeline |
| v2 (intermedia) | Clase **livershot** y más tomas por clase | Con 3 tomas por clase, separar por toma deja una sola para prueba: demasiado frágil. El profesor pidió agregar el golpe al hígado |
| v3 (final) | **73 tomas**, 6 clases (cross 11, guardia 10, hook 15, jab 11, livershot 12, uppercut 14) | Los errores se concentraban en pocas tomas y en la clase con menos tomas. Se regrabaron las tomas que habían quedado mal y se agregaron más con el mismo ángulo, distancia y formato |

Al renombrar las tomas, los keypoints antiguos se movieron a carpetas "viejo" y se reprocesó todo desde cero, para que no quedaran tomas fantasma mezcladas con las nuevas.

#### 4.2 Los notebooks, versión por versión

| Notebook | Versión | Qué cambió |
|---|---|---|
| Extracción de keypoints | v1 (Avance 2) | 8 keypoints, procesaba todos los frames a 60 fps |
| | v3 (vigente) | Guarda los **17 keypoints COCO** (para probar otras combinaciones sin reprocesar), muestrea a 20 fps, reprocesa solo si cambió el formato, elige a la persona de mayor caja y deja un manifest de calidad por toma |
| Preparación de secuencias | v1 | 16 features por frame (posiciones), split por toma, ventanas de 25 frames con paso 5 |
| | v2 | **42 features** en tres grupos (`pos`, `vel`, `bio`) con etiqueta de grupo, para activar o apagar grupos en la ablación sin reprocesar. Mismo split y semilla que la v1, para comparar |
| Entrenamiento del LSTM | v1 | LSTM del repo de referencia (2 capas, 128 unidades, último instante) con 16 features |
| | v2 | Features nuevas, Conv1d + BiLSTM + atención, estandarización, **ablación** de 7 configuraciones con 3 semillas y **validación cruzada por toma** |
| | v2b | Regularización contra el sobreajuste: hidden 32, weight decay 1e-3, ruido gaussiano en el entrenamiento |
| | v2c | Selección de la configuración final **por validación cruzada**, sin mirar el conjunto de prueba |
| | v2d | Diagnóstico de tomas problemáticas, opciones para omitir la ablación, y **modelo final entrenado con todas las tomas** |
| Demo sobre video | v1 | LSTM simple con 16 features |
| | v2 | Mismas features y estandarización que el entrenamiento, parámetro `CLASE_REAL`, `.pt` final |

Las versiones anteriores están en `avance_3/notebooks/historial/`.

#### 4.3 Qué se hizo con los comentarios del profesor

Tras la revisión de noviembre, el profesor observó que en prueba 21 ventanas de hook se confundían con livershot (ambos tienen trayectoria curva del brazo) y propuso mejoras:

| Sugerencia | Qué se hizo | Efecto observado |
|---|---|---|
| Velocidades (`np.diff` entre frames) | Grupo `vel` (16 features) | No aporta de forma consistente |
| Altura de muñecas respecto de hombros y caderas, ángulos de codo, inclinación y rotación del torso | Grupo `bio` (10 features) | **El aporte más claro**: F1 de validación de 0,58 a 0,72 en la ablación |
| Attention pooling (o mean + max) en vez del último instante | Implementados los dos | Atención algo mejor (F1 val 0,704 contra 0,688; prueba 0,676 contra 0,636) |
| Conv1d + BiLSTM de 1 capa con menos parámetros | Implementado (hidden 64 y luego 32) | Menos parámetros; el sobreajuste se redujo pero no desapareció |

Resultado sobre la confusión que motivó todo esto: **hook→livershot bajó a ~5 % de las ventanas de hook** en la validación cruzada. La confusión dominante pasó a ser uppercut ↔ livershot.

#### 4.4 Ablación (dataset final, split único por toma, 3 semillas)

| Configuración | F1 val | F1 test |
|---|---|---|
| 1. pos, LSTM original | 0,582 ± 0,045 | 0,563 ± 0,027 |
| 2. pos, Conv-BiLSTM + atención | 0,581 ± 0,061 | 0,611 ± 0,039 |
| 3. pos + vel | 0,621 ± 0,076 | 0,616 ± 0,056 |
| **4. pos + bio** | **0,716 ± 0,015** | **0,686 ± 0,008** |
| 5. pos + vel + bio, LSTM original | 0,626 ± 0,013 | 0,646 ± 0,015 |
| 6. pos + vel + bio, atención | 0,704 ± 0,058 | 0,676 ± 0,019 |
| 7. pos + vel + bio, mean + max | 0,688 ± 0,025 | 0,636 ± 0,009 |

La regresión logística (línea base) da F1 de 0,47 a 0,53 en validación: el LSTM la supera por ~0,2. Las candidatas 4, 6 y 7 quedaron empatadas en la validación cruzada (F1 entre 0,721 y 0,726); se eligió la 4 por ser la más simple.

#### 4.5 Evolución del resultado (validación cruzada por toma)

| Etapa | Dataset | Accuracy | F1 macro |
|---|---|---|---|
| Primera corrida con features nuevas | intermedio | 0,704 ± 0,102 | 0,664 ± 0,121 |
| + regularización | intermedio | 0,734 ± 0,080 | 0,702 ± 0,108 |
| Dataset ampliado a 73 tomas (pos+bio) | final | 0,719 ± 0,045 | 0,710 ± 0,042 |
| Reentrenamiento del modelo final (pos+bio) | final | 0,687 ± 0,056 | 0,679 ± 0,065 |

Las dos primeras filas no son comparables con las dos últimas (dataset distinto). Entre las dos últimas, la diferencia es variación entre corridas. Con más tomas, la dispersión entre folds bajó a la mitad.

#### 4.6 Tomas problemáticas

En el split de prueba, tres tomas fallan casi por completo: `cross_r9` (predicha como hook), `uppercut_r1_izq` (jab y livershot) y `livershot_r10_der` (uppercut y hook). En dos de ellas, lo más distinto del promedio de su clase son las posiciones x de las muñecas (1,4 a 2 desviaciones). Una **hipótesis** es que en esas tomas la postura u orientación respecto de la cámara es distinta y el modelo, que usa posiciones absolutas, la lee como otro golpe. No se pudo confirmar. Se mantuvieron en el dataset.

#### 4.7 Problemas técnicos encontrados

- **iCloud en Desktop** colgaba numpy y copiaba carpetas incompletas: se trabaja siempre en `~/dev`.
- **OpenCV 5.0.0.93** no abría ventanas con `cv2.imshow`: se fijó `opencv-python==4.10.0.84`.
- **Google Drive** permite carpetas duplicadas con el mismo nombre y el notebook se confundía: hay que arrastrar los archivos, no la carpeta de la clase.
- Una carpeta de pruebas dentro de `videos/` contaba como una clase más.
- La **variación entre corridas** (~3 puntos en F1) obligó a reportar un rango y no el mejor número.

---

## 5. Demostración en video

Los videos están en `avance_3/demo/`:

| Video | Qué muestra |
|---|---|
| `[COMPLETAR: nombre_del_video_golpe_especifico].mp4` | Un solo tipo de golpe repetido: el modelo lo reconoce. Acierto sobre el video: **[COMPLETAR]** |
| `[COMPLETAR: nombre_del_video_combinacion].mp4` | Combinación de golpes: se ve cómo cambia la clase predicha en el tiempo |

Cada video muestra el esqueleto de los 8 puntos y la clase predicha (suavizada con las últimas 5 predicciones). El modelo se entrenó con golpes aislados con regreso a guardia, por lo que en combinaciones continuas puede fallar más: se muestra tal cual.

**[COMPLETAR: indicar si los videos son tomas nuevas, fuera del dataset, o tomas del dataset. El modelo final se entrenó con todas las tomas, así que el acierto sobre tomas del dataset no es una medida de rendimiento.]**

---

## 6. Limitaciones y lo que no se verificó

- Un solo sujeto, un solo encuadre y una sola cámara: no se mide generalización a otras personas o ángulos.
- Datos de golpes aislados; no hay combinaciones continuas en el entrenamiento.
- La pose 2D pierde profundidad. Una hipótesis (sin comprobar) es que un hook y un cross vistos de frente se parecen en 2D.
- Cada ventana hereda la etiqueta de su toma entera: una pausa dentro de una toma de golpes queda etiquetada como golpe.
- Pocas tomas por clase (10 a 15) y sobreajuste visible (~98 % en entrenamiento contra ~73 % en validación).
- Que el 99,62 % del repo de referencia esté inflado es una inferencia a partir de cómo arma su split.
- La coincidencia del cálculo de features entre el demo y el entrenamiento se verificó con datos sintéticos (diferencia 0 en 960 ventanas), no con video real.

## 7. Trabajo futuro

Más tomas, más personas y más ángulos; aumento de datos (espejo, deformación temporal); features de la dirección del movimiento de la muñeca para separar uppercut de livershot; etiquetar inicio y fin de cada golpe; pose 3D o varias cámaras; evaluación en combinaciones y en tiempo real.

## 8. Referencias

- Repositorio de referencia: [ACM40960/Boxing](https://github.com/ACM40960/Boxing) (YOLO-pose + LSTM, licencia MIT).
- Ultralytics YOLO11-pose (17 keypoints en formato COCO).
