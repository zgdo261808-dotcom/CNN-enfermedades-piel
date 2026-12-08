# Clasificación de enfermedades de la piel con una CNN

Proyecto de la Evidencia Integradora de Sistemas Inteligentes (AE1.CD3.I1).

**Integrantes:** Evelyn Yovana Barrios Espinoza, Yenifer Silva Villanueva, Diego Zagal Garcia

## Descripción
Red neuronal convolucional (CNN) en Keras/TensorFlow, **entrenada completamente desde cero** (sin pesos preentrenados), que clasifica imágenes de piel en 5 clases: piel normal, sarampión, varicela, viruela del mono y vitíligo. Si la confianza no alcanza el umbral optimizado, el sistema responde «No reconocido». Es una herramienta educativa y de apoyo: no sustituye un diagnóstico médico.

## Instalación
```
pip install -r requirements.txt
```

## Ejecución
Abrir `01_exploracion_datos.ipynb` (está en la raíz del repositorio) con Jupyter Notebook o VS Code y ejecutar las celdas en orden. Las rutas son relativas a la raíz del repositorio.

| Celda | Qué hace |
|---|---|
| 1 | Versión de TensorFlow |
| 2 | Exploración de `data/raw` |
| 3 | Limpieza y reparto 56 / 12 / 12 por clase en `CNN_Imagenes/` (borra y vuelve a llenar las carpetas; si se quiere conservar el reparto actual, saltarla) |
| 4 | Carga de los conjuntos y ejemplo por clase |
| 5 | CNN desde cero: definición y entrenamiento → `CNN_Imagenes/Modelo/cnn_piel_base.keras` |
| 6 | Curvas de entrenamiento |
| 7 | Evaluación en prueba: reporte de clasificación y matriz de confusión |
| 8 | Imágenes fuera de clase y optimización del umbral → `CNN_Imagenes/Modelo/umbral.json` |
| 9 | Cámara en vivo (Q/Esc salir, +/− ajustar umbral) |

## Resultados (conjunto de prueba, 60 imágenes)
- Exactitud: 53.3 % (32/60); F1 macro: 0.52.
- Umbral optimizado: 0.76. Se elige con validación + imágenes «otros», buscando solo entre 0.75 y 0.80.
- Con el umbral: rechaza 3 de 12 objetos que no son piel y conserva 25 de 60 aciertos. La exactitud balanceada pasa de 26.7 % (sin umbral) a 33.3 %.
- Limitación: la red da mucha confianza a imágenes que no son piel (89.7 % en promedio).

Los cambios respecto a la versión con MobileNetV2 están en `CAMBIOS_CODIGO.md`.
