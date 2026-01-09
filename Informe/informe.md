# Informe de Práctica de Visión por Computador

## Parte 1A: Segmentación de Objetos con YOLOv11

### 1. Introducción
El objetivo de esta sección es implementar una solución de segmentación semántica en tiempo real para detectar objetos específicos (en este caso, **laptops**) utilizando técnicas de *Transfer Learning*. Se ha seleccionado la arquitectura **YOLOv11-seg** debido a su eficiencia y capacidad de ejecutarse en dispositivos con recursos limitados o para aplicaciones de alta velocidad.

### 2. Metodología

#### 2.1. Preparación del Dataset
Para el entrenamiento del modelo, se utilizó la plataforma **Roboflow** para gestionar, etiquetar y exportar el conjunto de datos.
*   **Proyecto:** `laptop_segmentation-58f8x`
*   **Clases:** 1 (Laptop)
*   **Preprocesamiento:** Las imágenes fueron redimensionadas y aumentadas (data augmentation) para mejorar la robustez del modelo.
*   
*   **Formato:** Dataset exportado en formato compatible con YOLOv11.

![Dataset en Roboflow](1A_dataset.png)
<br>
<br>
<br>

#### 2.2. Configuración del Entrenamiento
El entrenamiento se realizó utilizando el cuaderno `training.ipynb`. Se partió del modelo pre-entrenado `yolo11n-seg.pt` (versión Nano) para realizar transferencia de aprendizaje.

**Parámetros de Entrenamiento:**
*   **Modelo Base:** YOLOv11n-seg (Nano Segmentation)
*   **Épocas:** 100 (con `patience=50` para *early stopping*)
*   **Tamaño de Imagen:** 640x640
*   **Batch Size:** 16
*   **Dispositivo:** GPU (CUDA:0)
*   **Optimizador:** Automático (AdamW por defecto en Ultralytics)

```python
# Fragmento de código de entrenamiento
model = YOLO("yolo11n-seg.pt")
results = model.train(
    data=f'{dataset.location}/data.yaml',
    epochs=100,
    imgsz=640,
    batch=16,
    device=0,
    project='laptop_segmentation',
    name='gpu_training'
)
```

### 3. Resultados del Entrenamiento
El modelo se entrenó satisfactoriamente, guardando los mejores pesos en `laptop_segmentation/gpu_training4/weights/best.pt`.

![Resultados del Entrenamiento](../1A/laptop_segmentation/gpu_training4/results.png)
![Matriz de Confusión](../1A/laptop_segmentation/gpu_training4/confusion_matrix.png)
<br>

### 4. Implementación y Uso (Inferencia)
Para la validación en tiempo real, se desarrolló el script `usage.ipynb`. Este script carga el modelo entrenado y procesa el flujo de video de una cámara web.

**Características de la Inferencia:**
*   **Librería:** OpenCV (`cv2`) para captura y visualización.
*   **Inferencia:** Ultralytics YOLO `model.predict()`.
*   **Pipeline:**
    1.  Captura de frame (Webcam).
    2.  Preprocesamiento y transferencia a GPU.
    3.  Inferencia con precisión media (`half=True`) para mayor velocidad.
    4.  Superposición de máscaras de segmentación.
    5.  Cálculo y visualización de FPS.

#### 4.1. Pruebas de Funcionamiento
A continuación se muestran capturas del modelo funcionando en tiempo real, segmentando una laptop:

![Prueba de funcionamiento](/Informe/1A_result.png)
<br>
<br>
<br>


### 5. Análisis de Rendimiento
Se observó que el uso de la GPU con precisión media (`half=True`) permite obtener una tasa de cuadros por segundo (FPS) fluida, adecuada para aplicaciones en tiempo real.

## Parte 1B: Análisis Comparativo de Rendimiento (CPU vs GPU)

### 6. Introducción
En esta sección se evalúa el impacto de la aceleración por hardware (GPU) frente al procesamiento convencional (CPU) en dos tareas de visión por computador distintas: detección de objetos (YOLO) y mejora de calidad de imagen (Super Resolución). Se registraron métricas de FPS, uso de memoria y carga del sistema.

### 7. Análisis 1: Detección con YOLOv11
Se utilizó el modelo entrenado en la Parte 1A para realizar inferencia sobre video en tiempo real, alternando el dispositivo de procesamiento.

#### 7.1. Metodología YOLO
*   **Modelo:** YOLOv11-seg (entrenado para laptops).
*   **Script de Prueba:** Inferencia continua midiendo tiempos por frame.
*   **Configuración CPU:** `model.to('cpu')` | Precisión FP32.
*   **Configuración GPU:** `model.to('cuda')` | Precisión FP16 (Half).

#### 7.2. Resultados YOLO
| Dispositivo | FPS Promedio | Latencia (ms) | Carga CPU/GPU |
| :--- | :---: | :---: | :---: |
| **CPU** | *30fps* | *38ms* | *80%* |
| **GPU** | *150fps* | *10ms* | *10%* |

![YOLO Performance - CPU_screenshot](/Informe/YOLO_Performance_CPU_screenshot.png)

![YOLO Performance - CUDA_screenshot](/Informe/YOLO_Performance_CUDA_screenshot.png)

<br>

### 8. Análisis 2: Super Resolución de Video (SR)
Para la segunda prueba, se seleccionó el modelo **Real-ESRGAN (General x4v3)**, una arquitectura moderna (basada en GANs/Transformers) para escalado de imagen.

#### 8.1. Metodología SR
El objetivo fue comparar el rendimiento entre la ejecución en CPU y GPU utilizando un script optimizado con `spandrel` y `PyTorch`.

**Pipeline de Inferencia:**
1.  **Carga a GPU:** Transferencia inmediata de frames como tensores.
2.  **Preprocesamiento on-device:** Normalización y permutación en VRAM.
3.  **Inferencia:** Uso de `torch.amp.autocast` (precisión mixta) en GPU.
4.  **Post-procesamiento:** Escalado y conversión sin salir de la GPU.

#### 8.2. Resultados SR

**(a) Ejecución en CPU**
El procesamiento de superresolución es extremadamente costoso para una CPU convencional. Debido a la alta complejidad computacional del modelo Real-ESRGAN, la ejecución en CPU no fue viable para procesamiento en tiempo real, resultando en una latencia prohibitiva que impidió la ejecución del flujo de video.

<br>

**(b) Ejecución en GPU (NVIDIA RTX 3070 Ti)**
La paralelización masiva de la GPU permite realizar las operaciones de convolución y upsampling de manera eficiente.

![SR Performance Metric - CUDA_screenshot](/Informe/SR_Performance_Metric_CUDA_screenshot.png)

<br>

### 9. Conclusiones Generales (Parte 1B)
La comparación demuestra que:
1.  **En Detección (YOLO):** La GPU ofrece una mejora significativa, permitiendo inferencia en tiempo real (>30 FPS) incluso con modelos de segmentación, mientras que la CPU puede sufrir para mantener la fluidez.
2.  **En Super Resolución (SR):** La diferencia es crítica. La SR es inviable en tiempo real sobre CPU para resoluciones estándar, mientras que la GPU la hace posible.
3.  **Eficiencia:** El uso de precisión media (FP16) en GPU reduce la carga de memoria y acelera el cálculo sin pérdida perceptible de calidad visual.

## Parte 1C: Preprocesamiento de Imágenes en C++ (CPU vs GPU)

### 10. Introducción
El objetivo de esta sección fue implementar y comparar pipelines de procesamiento de imágenes utilizando C++ y la biblioteca OpenCV con soporte CUDA. Se evaluó el desempeño de realizar operaciones clásicas de visión por computador en la CPU frente a una implementación optimizada en el uso de memoria de la GPU ("GPU-only Pipeline").

### 11. Metodología
Se desarrolló el archivo `main.cpp` en C++, el cual captura video de la cámara web y aplica secuencialmente los siguientes filtros:

1.  **Conversión a Escala de Grises**: `cv::cvtColor` (CPU) vs `cv::cuda::cvtColor` (GPU).
2.  **Ecualización de Histograma**: `cv::equalizeHist` (CPU) vs `cv::cuda::equalizeHist` (GPU).
3.  **Suavizado Gaussiano**: Kernel 5x5, sigma 1.5.
4.  **Morfología Matemática**: Erosión seguida de Dilatación (Opening) con Kernel 3x3.
5.  **Detección de Bordes (Canny)**: Umbrales 50 y 150.

#### 11.1. Estrategias de Procesamiento
*   **Pipeline CPU:** Procesamiento secuencial tradicional utilizando matrices `cv::Mat`.
*   **Pipeline GPU (GPU-only):** Se implementó un flujo eficiente donde la imagen se carga a la VRAM al inicio (`upload`) y todos los filtros (`cv::cuda::Filter`) permanecen en el dispositivo. No se realizan descargas a la memoria del host (CPU) hasta que el procesamiento finaliza (`download`), minimizando el cuello de botella del bus PCIe.

```cpp
// Fragmento del Pipeline GPU "GPU-only" implementado en main.cpp
d_frame.upload(frame);
cv::cuda::cvtColor(d_frame, d_gray, cv::COLOR_BGR2GRAY);
cv::cuda::equalizeHist(d_gray, d_equalized);
// Aplicación de filtros optimizados
gaussianFilter->apply(d_equalized, d_blurred);
erodeFilter->apply(d_blurred, d_morph_temp);
dilateFilter->apply(d_morph_temp, d_morph);
cannyDetector->detect(d_morph, d_edges);
d_edges.download(gpu_edge_result_downloaded);
```

### 12. Resultados

#### 12.1. Comparación Visual
Los resultados visuales entre ambas implementaciones son computacionalmente equivalentes. En la siguiente captura se observa la salida de ambos pipelines funcionando simultáneamente con las métricas superpuestas.

![Resultado de CPU](/Informe/CPU_C.png)
![Resultado de GPU](/Informe/GPU_C.png)



#### 12.2. Rendimiento (Tiempos de Ejecución)
Las métricas obtenidas durante la ejecución muestran una diferencia notable en el tiempo de procesamiento por frame a favor de la GPU.

| Pipeline | Tiempo Promedio (ms) | FPS Estimados |
| :--- | :---: | :---: |
| **CPU Pipeline** | *1.25* | *796* |
| **GPU Pipeline** | *0.88* | *1125* |

### 13. Reflexión y Análisis

**¿Cuál es la diferencia entre pipeline CPU ↔ GPU y Pipeline GPU-only?**
*   **Pipeline CPU ↔ GPU (Ingenuo):** Implica copiar la imagen de la CPU a la GPU y viceversa para cada operación individual (ej. Upload → Gaussian → Download → Upload → Canny → Download). Esto es ineficiente porque el tiempo de transferencia de datos suele ser mayor que el tiempo ahorrado en el cálculo.
*   **Pipeline GPU-only:** Como se implementó en esta práctica, los datos se suben una única vez (`upload`) y se encadenan múltiples operaciones dentro de la memoria de la GPU, descargando solo el resultado final (`download`). Esto maximiza el throughput y reduce drásticamente la latencia.

**¿Cuándo vale la pena usar la GPU?**
El uso de la GPU se justifica principalmente cuando:
1.  **Complejidad del Pipeline:** Se encadenan múltiples operaciones consecutivas, amortizando el costo de transferencia inicial.
2.  **Carga Computacional:** Las operaciones son intensivas (ej. convoluciones grandes, filtrado complejo, deep learning).
3.  **Alta Resolución:** Se procesan imágenes grandes (HD, 4K) donde el paralelismo masivo de los CUDA cores supera a la CPU.
Para operaciones triviales en imágenes pequeñas, la sobrecarga de la API de CUDA y la transferencia de memoria pueden hacer que la GPU sea más lenta que la CPU.

### 14. Conclusiones Finales
La práctica demuestra que la aceleración por hardware es crítica para aplicaciones modernas de visión artificial. Se verificó que un pipeline GPU-only correctamente implementado ofrece un rendimiento superior para tareas de preprocesamiento compuesto, mientras que la CPU sigue siendo viabilidad para tareas simples o de bajo volumen de datos.
