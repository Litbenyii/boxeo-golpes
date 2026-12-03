# Análisis del repositorio de referencia (ACM40960/Boxing) y keypoints elegidos

Material de análisis del **Avance 2** (27 de octubre de 2026). Repositorio revisado: [ACM40960/Boxing](https://github.com/ACM40960/Boxing) (licencia MIT), notebook `main/script.ipynb`. Es una lectura propia del notebook.

## 1. Qué hace el repositorio

| Aspecto | Qué hace |
|---|---|
| Captura | Clips de 3 s a 20 fps con varias cámaras IP; una tecla marca el golpe; etiqueta, postura y mano quedan en un CSV |
| Aumento de datos | 4 conjuntos: original, aumentado, espejado y espejado aumentado |
| Keypoints | `yolo11m-pose`, índices 5 a 12 (hombros, codos, muñecas, caderas) |
| Normalización | Centro en el punto medio de los hombros, escala por el ancho de hombros; descarta el frame si falta un hombro |
| Secuencia | 25 frames: se rellena con ceros o se trunca a los primeros 25; 16 features por frame |
| Modelo | LSTM de 2 capas, 128 unidades, dropout 0,5; toma el último instante y lo pasa a una capa lineal de 4 clases |
| Entrenamiento | Adam (lr 1e-3, weight decay 1e-4), entropía cruzada, 50 épocas, lote 32 |
| Evaluación | Split 80/20 estratificado; reportan 99,62 % de precisión de validación |
| Persona | Toma la primera persona detectada |

## 2. Observaciones críticas

1. **El split 80/20 se hace sobre todos los archivos mezclados** (originales, aumentados y espejados). Variantes del mismo clip pueden caer en entrenamiento y validación a la vez, por lo que el 99,62 % probablemente está inflado. Es una **inferencia** a partir de cómo arma el split, no una medición.
2. No hay un conjunto de prueba aparte.
3. La escala por ancho de hombros se deforma si el torso rota respecto de la cámara (límite de la pose 2D).
4. Truncar a los primeros 25 frames usa solo el inicio del clip.

## 3. Qué se adopta y qué se cambia

**Se adopta:** los mismos keypoints (hombros, codos, muñecas y caderas), la normalización centrada en hombros y la arquitectura base (LSTM sobre ventanas de 25 frames).

**Se cambia:**
- Tomas largas con varias repeticiones, de las que se cortan ventanas, en vez de clips cortos.
- Submuestreo de 60 a 20 fps.
- Clase extra `guardia` (y más adelante `livershot`).
- Se elige la persona de mayor caja en vez de la primera.
- **El split se hace por toma**, no por ventana.
- La augmentación, si se usa, solo en entrenamiento.

## 4. Keypoints definidos

YOLO-pose entrega 17 keypoints en formato COCO: 0 nariz, 1-2 ojos, 3-4 orejas, 5-6 hombros, 7-8 codos, 9-10 muñecas, 11-12 caderas, 13-14 rodillas y 15-16 tobillos (el izquierdo primero en cada par).

**Se usan 8:** hombros (5, 6), codos (7, 8), muñecas (9, 10) y caderas (11, 12), es decir, 16 números por frame (x, y).

| Keypoints | Para qué sirven |
|---|---|
| Hombros | Rotación del torso; centro y escala para normalizar |
| Codos | Forma de la trayectoria (recta, circular, ascendente) |
| Muñecas | Posición y velocidad del puño; qué mano golpea |
| Caderas | Rotación y transferencia de peso (jab vs cross) |

**Descartados:** la cara (0-4), porque se ocluye y no informa del golpe; y las piernas (13-16), por oclusión o salir de cuadro, y porque la cadera ya recoge lo relevante.

**Limitación:** si el torso rota respecto de la cámara, el ancho aparente de los hombros cambia y deforma la escala. Por eso, más adelante, se probó también la escala por el largo del torso.
