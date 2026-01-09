PARTE 1C (individual)
• Debe realizar un código en OpenCV C++ para preprocesamiento de imágenes en CPU vs GPU. Para ello, deberá 
realizar las siguientes operaciones de cualquier ejemplo que desee (aplicación de imágenes médicas, detección de 
bordes, etc.):
◦ Suavizado (Filtro Gaussiano)
◦ Operaciones morfológicas (Erosión / Dilatación)
◦ Detección de bordes (Canny)
◦ Ecualización del histograma
• Por ejemplo, para ejecutar estas operaciones (como se indicó en clase), OpenCV implementa una librería para que el 
código corra sobre GPU (Tabla 1):
Tabla 1: Aplicación del filtro Gaussiano en CPU vs GPU.
CPU:
cv::Mat blurred_cpu;
cv::GaussianBlur(frame, blurred_cpu, cv::Size(5, 5), 1.5);
GPU:
cv::cuda::GpuMat d_frame, d_blurred;
d_frame.upload(frame);
auto gaussian = cv::cuda::createGaussianFilter(d_frame.type(), 
d_frame.type(), cv::Size(5, 5), 1.5);
gaussian->apply(d_frame, d_blurred);
• Deberá realizar un análisis de resultados, considerando lo siguiente:
◦ Comparación cualitativa de los resultados visuales.
◦ Comparación cuantitativa (tiempo de procesamiento por frame).
◦ Reflexión: ¿cuál es la diferencia entre pipeline CPU ↔ GPU y Pipeline GPU-only? y ¿cuándo 
vale la pena usar la GPU?
Resolución CS N° 076-04-2016-04-20
• Considerar que debe usar Pipeline GPU-only para realizar esta tarea y debe incluir en el informe 
capturas de pantalla.
Tabla 2: Ejemplo de uso de pipeline GPU-only (eficiente)
cv::cuda::GpuMat d_frame, d_gray, d_blur, d_edges;
cap.read(frame);                  // CPU
d_frame.upload(frame);            // CPU → GPU
cv::cuda::cvtColor(d_frame, d_gray, cv::COLOR_BGR2GRAY); // GPU
auto gauss = cv::cuda::createGaussianFilter(d_gray.type(), d_gray.type(), cv::Size(5,5), 1.5);
gauss->apply(d_gray, d_blur);                             // GPU
auto canny = cv::cuda::createCannyEdgeDetector(50, 150);
canny->detect(d_blur, d_edges);                           // GPU
cv::Mat result;
d_edges.download(result);        // Solo al final
cv::imshow("GPU Result", result);
