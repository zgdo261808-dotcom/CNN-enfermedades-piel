# Cambios al código (`01_exploracion_datos.ipynb`)

Objetivo: entrenar **solo desde cero** (sin pesos preentrenados) y **optimizar el umbral** de decisión, cambiando lo mínimo. La arquitectura de la CNN propia no se modificó.

## Resumen

| Celda original | Celda nueva | Cambio |
|---|---|---|
| 1 | 1 | Sin cambios |
| 2 · `import hashlib` | — (eliminada) | Primera versión del reparto de datos, duplicada por la celda siguiente y con la ruta de vitiligo equivocada (`data\raw\vitiligo` no existe): fallaba al ejecutar el notebook en orden. |
| 3 | 2 | Solo la ruta: de `Z:\Proyectos\...` a una ruta relativa al repositorio. |
| 4 | 3 | Solo las rutas: de `Z:\Proyectos\...` a rutas relativas. La lógica de limpieza y reparto no cambia. |
| 5 | 4 | Ruta relativa y semilla global (`tf.keras.utils.set_random_seed`) para que el entrenamiento sea repetible. |
| 6 | 5 | Misma arquitectura. Cambian solo los parámetros del entrenamiento: más épocas, EarlyStopping vigila `val_accuracy` con más paciencia y ReduceLROnPlateau espera más antes de bajar la tasa de aprendizaje. |
| 7 | 6 | Sin cambios |
| 8 · `import os` | — (eliminada) | Modelo MobileNetV2 con pesos de ImageNet (transfer learning y fine-tuning). Se quita porque usa pesos preentrenados. |
| 9 · `import matplotlib.pyplot as plt` | — (eliminada) | Gráfica del entrenamiento de MobileNetV2. Se quita junto con ese modelo. |
| 10 | 7 | Ruta relativa y se evalúa el modelo entrenado desde cero (`cnn_piel_base.keras`) en lugar de `cnn_piel_mobilenetv2.keras`. |
| 11 | 8 | Se reemplaza el barrido manual por la optimización automática del umbral (con validar + otros), la comparativa en prueba, la gráfica de selección y el guardado en `umbral.json`. |
| 12 | 9 | Ruta relativa, carga `cnn_piel_base.keras` y toma el umbral de `umbral.json` (0.65 si no existe). |

Además, en el repositorio:

- Se elimina `CNN_Imagenes/Modelo/cnn_piel_mobilenetv2.keras` (modelo preentrenado) y se agregan `cnn_piel_base.keras` y `umbral.json`.
- `matriz_confusion_prueba.png` se regenera con el modelo desde cero.
- `README.md` actualizado (no existe carpeta `notebooks/`; el notebook está en la raíz).

## Diff por celda

Líneas con `-` se quitaron y con `+` se agregaron.

### Celda 2 (eliminada completa, 86 líneas)

Primera versión del reparto de datos, duplicada por la celda siguiente y con la ruta de vitiligo equivocada (`data\raw\vitiligo` no existe): fallaba al ejecutar el notebook en orden.

### Celda 3 → 2: Solo la ruta: de `Z:\Proyectos\...` a una ruta relativa al repositorio.

```diff
@@ -1,5 +1,5 @@
 import os
 
-base = r"Z:\Proyectos\CNN_Piel\data\raw"
+base = os.path.join("data", "raw")
 for raiz, carpetas, archivos in os.walk(base):
     if archivos:
```

### Celda 4 → 3: Solo las rutas: de `Z:\Proyectos\...` a rutas relativas. La lógica de limpieza y reparto no cambia.

```diff
@@ -6,13 +6,15 @@
 
 # Todas las rutas apuntando dentro de Dataset_2
+# Rutas relativas a la carpeta del repositorio (abrir el notebook desde la raíz del repo)
+RAW_DIR = os.path.join("data", "raw", "archive (1)", "Dataset_2")
 ORIGENES = {
-    "piel_normal":      r"Z:\Proyectos\CNN_Piel\data\raw\archive (1)\Dataset_2\Normal",
-    "sarampion":        r"Z:\Proyectos\CNN_Piel\data\raw\archive (1)\Dataset_2\Measles",
-    "varicela":         r"Z:\Proyectos\CNN_Piel\data\raw\archive (1)\Dataset_2\Chickenpox",
-    "viruela_del_mono": r"Z:\Proyectos\CNN_Piel\data\raw\archive (1)\Dataset_2\Monkeypox",
-    "vitiligo":         r"Z:\Proyectos\CNN_Piel\data\raw\archive (1)\Dataset_2\vitiligo"
+    "piel_normal":      os.path.join(RAW_DIR, "Normal"),
+    "sarampion":        os.path.join(RAW_DIR, "Measles"),
+    "varicela":         os.path.join(RAW_DIR, "Chickenpox"),
+    "viruela_del_mono": os.path.join(RAW_DIR, "Monkeypox"),
+    "vitiligo":         os.path.join(RAW_DIR, "vitiligo")
 }
 
-DESTINO_BASE = r"Z:\Proyectos\CNN_Piel\CNN_Imagenes"
+DESTINO_BASE = "CNN_Imagenes"
 MAX_POR_CLASE = 80   # 56 entrenar / 12 validar / 12 prueba por clase
 EXT_VALIDAS = (".jpg", ".jpeg", ".png", ".bmp")
```

### Celda 5 → 4: Ruta relativa y semilla global (`tf.keras.utils.set_random_seed`) para que el entrenamiento sea repetible.

```diff
@@ -4,8 +4,9 @@
 import tensorflow as tf
 
-BASE_DIR = r"Z:\Proyectos\CNN_Piel\CNN_Imagenes"
+BASE_DIR = "CNN_Imagenes"
 IMG_SIZE = (160, 160)   # Buen equilibrio entre detalle de lesiones y velocidad en CPU
 BATCH_SIZE = 16
 SEED = 42
+tf.keras.utils.set_random_seed(SEED)   # resultados repetibles
 
 train_ds = tf.keras.utils.image_dataset_from_directory(
```

### Celda 6 → 5: Misma arquitectura. Cambian solo los parámetros del entrenamiento: más épocas, EarlyStopping vigila `val_accuracy` con más paciencia y ReduceLROnPlateau espera más antes de bajar la tasa de aprendizaje.

```diff
@@ -23,5 +23,5 @@
 ], name="data_augmentation")
 
-# 4. Arquitectura CNN desde cero
+# 4. Arquitectura CNN desde cero (sin pesos preentrenados)
 modelo_base = models.Sequential([
     layers.Input(shape=(IMG_SIZE[0], IMG_SIZE[1], 3)),
@@ -80,11 +80,13 @@
         monitor="val_loss",
         factor=0.5,
-        patience=4,
+        patience=25,
         min_lr=1e-5,
         verbose=1
     ),
+    # Desde cero la validación tarda varias épocas en despegar (BatchNorm con pocos datos):
+    # se vigila val_accuracy con más paciencia para no cortar el entrenamiento demasiado pronto
     callbacks.EarlyStopping(
-        monitor="val_loss",
-        patience=8,
+        monitor="val_accuracy",
+        patience=40,
         restore_best_weights=True,
         verbose=1
@@ -93,5 +95,5 @@
 
 # 6. Entrenamiento
-EPOCHS = 35
+EPOCHS = 150
 historial_base = modelo_base.fit(
     train_ds_opt,
```

### Celda 8 (eliminada completa, 116 líneas)

Modelo MobileNetV2 con pesos de ImageNet (transfer learning y fine-tuning). Se quita porque usa pesos preentrenados.

### Celda 9 (eliminada completa, 36 líneas)

Gráfica del entrenamiento de MobileNetV2. Se quita junto con ese modelo.

### Celda 10 → 7: Ruta relativa y se evalúa el modelo entrenado desde cero (`cnn_piel_base.keras`) en lugar de `cnn_piel_mobilenetv2.keras`.

```diff
@@ -6,5 +6,5 @@
 from sklearn.metrics import classification_report, confusion_matrix
 
-BASE_DIR = r"Z:\Proyectos\CNN_Piel\CNN_Imagenes"
+BASE_DIR = "CNN_Imagenes"
 MODELO_DIR = os.path.join(BASE_DIR, "Modelo")
 IMG_SIZE = (160, 160)
@@ -15,5 +15,5 @@
     class_names = json.load(f)
 
-ruta_modelo = os.path.join(MODELO_DIR, "cnn_piel_mobilenetv2.keras")
+ruta_modelo = os.path.join(MODELO_DIR, "cnn_piel_base.keras")   # modelo entrenado desde cero
 modelo = tf.keras.models.load_model(ruta_modelo)
 
```

### Celda 11 → 8: Se reemplaza el barrido manual por la optimización automática del umbral (con validar + otros), la comparativa en prueba, la gráfica de selección y el guardado en `umbral.json`.

```diff
@@ -22,20 +22,70 @@
 print(f"Confianza promedio en prueba/otros:      {conf_otros.mean()*100:.1f}%\n")
 
-# 2. Comparar distintos umbrales para elegir el mejor equilibrio
-print("=== Barrido de umbrales ===")
-print(f"{'Umbral':<8} | {'Rechazo en otros':<20} | {'Aceptadas en prueba':<22} | {'Exactitud efectiva en prueba'}")
-print("-" * 82)
-for u in [0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85]:
-    rechazadas_otros = np.sum(conf_otros < u)
-    aceptadas_test = np.sum(conf_test >= u)
-    aciertos_efectivos = np.sum((conf_test >= u) & (y_pred == y_test))
-    print(
-        f"{u:<8.2f} | "
-        f"{rechazadas_otros:>2}/{len(conf_otros)} ({rechazadas_otros/len(conf_otros)*100:5.1f}%)      | "
-        f"{aceptadas_test:>2}/{len(conf_test)} ({aceptadas_test/len(conf_test)*100:5.1f}%)        | "
-        f"{aciertos_efectivos:>2}/{len(conf_test)} ({aciertos_efectivos/len(conf_test)*100:5.1f}%)"
-    )
+# 2. Optimizar el umbral de decisión
+# El umbral se ELIGE con el conjunto de validación (no con prueba) y con las imágenes 'otros'.
+# Criterio: exactitud balanceada del sistema =
+#   0.5 * (aciertos aceptados en validar / total validar) + 0.5 * (otros rechazados / total otros)
+# Así pesan igual "acertar la enfermedad" y "decir No reconocido cuando no es piel".
+X_val, y_val = [], []
+for idx, clase in enumerate(class_names):
+    carpeta = os.path.join(BASE_DIR, "validar", clase)
+    for archivo in sorted(os.listdir(carpeta)):
+        if archivo.lower().endswith(EXT_VALIDAS):
+            img = tf.keras.utils.load_img(os.path.join(carpeta, archivo), target_size=IMG_SIZE)
+            X_val.append(tf.keras.utils.img_to_array(img))
+            y_val.append(idx)
 
-# 3. Gráfica comparativa de confianzas
+X_val = np.array(X_val, dtype="float32")
+y_val = np.array(y_val)
+probs_val = modelo.predict(X_val, verbose=0)
+pred_val = np.argmax(probs_val, axis=1)
+conf_val = np.max(probs_val, axis=1)
+
+def evaluar_umbral(u, conf, pred, y, conf_o):
+    aciertos = np.sum((conf >= u) & (pred == y)) / len(y)   # aceptadas y bien clasificadas
+    aceptadas = np.sum(conf >= u) / len(y)
+    rechazo_otros = np.sum(conf_o < u) / len(conf_o)
+    return aciertos, aceptadas, rechazo_otros, 0.5 * aciertos + 0.5 * rechazo_otros
+
+umbrales = np.round(np.arange(0.30, 0.96, 0.01), 2)
+puntajes = np.array([evaluar_umbral(u, conf_val, pred_val, y_val, conf_otros)[3] for u in umbrales])
+# El umbral se busca solo entre 0.75 y 0.80 (máximo 80 %): más alto rechazaría demasiadas fotos de piel
+rango = (umbrales >= 0.75) & (umbrales <= 0.80)
+mejor_puntaje = puntajes[rango].max()
+empatados = umbrales[rango][np.isclose(puntajes[rango], mejor_puntaje)]
+UMBRAL_OPTIMO = float(empatados[len(empatados) // 2])   # si hay empate, el del centro (más estable)
+
+print("=== Barrido de umbrales (selección con validar + otros) ===")
+print(f"{'Umbral':<8} | {'Aciertos aceptados val':<23} | {'Rechazo en otros':<17} | {'Exactitud balanceada'}")
+print("-" * 76)
+for u in [0.40, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90]:
+    a, _, r, p = evaluar_umbral(u, conf_val, pred_val, y_val, conf_otros)
+    print(f"{u:<8.2f} | {a*100:>6.1f}%                 | {r*100:>6.1f}%           | {p*100:6.1f}%")
+print(f"\nUmbral óptimo elegido: {UMBRAL_OPTIMO:.2f} (exactitud balanceada en validar+otros: {mejor_puntaje*100:.1f}%)")
+
+with open(os.path.join(MODELO_DIR, "umbral.json"), "w", encoding="utf-8") as f:
+    json.dump({"umbral": UMBRAL_OPTIMO, "criterio": "exactitud balanceada validar+otros"}, f, indent=2)
+
+# 3. Comparativa en el conjunto de PRUEBA (imágenes que el modelo nunca usó para decidir)
+print("\n=== Comparativa en prueba (60 imágenes de piel + 12 'otros') ===")
+print(f"{'Caso':<22} | {'Umbral':<6} | {'Aceptadas':<9} | {'Aciertos aceptados':<18} | {'Rechazo otros':<13} | {'Exactitud balanceada'}")
+print("-" * 100)
+for nombre_caso, u in [("Sin umbral", 0.0), ("Umbral anterior fijo", 0.65), ("Umbral optimizado", UMBRAL_OPTIMO)]:
+    a, ac, r, p = evaluar_umbral(u, conf_test, y_pred, y_test, conf_otros)
+    print(f"{nombre_caso:<22} | {u:<6.2f} | {ac*100:>7.1f}% | {a*100:>16.1f}% | {r*100:>11.1f}% | {p*100:6.1f}%")
+
+plt.figure(figsize=(8, 4))
+plt.plot(umbrales, puntajes * 100, label="Exactitud balanceada (validar + otros)")
+plt.axvspan(0.75, 0.80, color="orange", alpha=0.15, label="Rango permitido (0.75 - 0.80)")
+plt.axvline(UMBRAL_OPTIMO, color="gray", linestyle="--", label=f"Umbral óptimo = {UMBRAL_OPTIMO:.2f}")
+plt.xlabel("Umbral de confianza")
+plt.ylabel("Porcentaje")
+plt.title("Selección del umbral de decisión")
+plt.legend()
+plt.grid(True, alpha=0.3)
+plt.tight_layout()
+plt.show()
+
+# 4. Gráfica comparativa de confianzas
 plt.figure(figsize=(8, 4))
 plt.hist(conf_test, bins=10, range=(0, 1), alpha=0.65, label="Prueba (5 clases de piel)")
```

### Celda 12 → 9: Ruta relativa, carga `cnn_piel_base.keras` y toma el umbral de `umbral.json` (0.65 si no existe).

```diff
@@ -7,13 +7,20 @@
 import tensorflow as tf
 
-BASE_DIR = r"Z:\Proyectos\CNN_Piel\CNN_Imagenes"
+BASE_DIR = "CNN_Imagenes"
 MODELO_DIR = os.path.join(BASE_DIR, "Modelo")
 IMG_SIZE = (160, 160)
-UMBRAL_INICIAL = 0.65
 
 with open(os.path.join(MODELO_DIR, "clases.json"), "r", encoding="utf-8") as f:
     class_names = json.load(f)
 
-modelo = tf.keras.models.load_model(os.path.join(MODELO_DIR, "cnn_piel_mobilenetv2.keras"))
+modelo = tf.keras.models.load_model(os.path.join(MODELO_DIR, "cnn_piel_base.keras"))   # entrenado desde cero
+
+# Umbral optimizado en la celda anterior (si no existe todavía, se usa 0.65)
+ruta_umbral = os.path.join(MODELO_DIR, "umbral.json")
+if os.path.exists(ruta_umbral):
+    with open(ruta_umbral, "r", encoding="utf-8") as f:
+        UMBRAL_INICIAL = json.load(f)["umbral"]
+else:
+    UMBRAL_INICIAL = 0.65
 
 # Variables compartidas entre el hilo de cámara y el hilo de IA
```

