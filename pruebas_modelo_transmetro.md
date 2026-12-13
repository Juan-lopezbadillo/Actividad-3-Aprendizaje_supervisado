# Documento de Pruebas Realizadas — Modelo de Árbol de Decisión (Transmetro Barranquilla)

## 1. Objetivo de las Pruebas
Verificar el correcto funcionamiento del componente desarrollado en **`transmetro_arbol_decision.py`** sobre el conjunto de datos **`datos_transmetro_barranquilla.csv`**, validando:
1. La carga y validación de estructura del archivo CSV.
2. El entrenamiento y la capacidad de generalización del modelo de **Árbol de Decisión** (`criterion="entropy"`, `max_depth=4`, `min_samples_leaf=5`, `random_state=42`) en el conjunto de prueba (`25%` estratificado).
3. La interpretabilidad de las reglas `IF-THEN` inducidas (alineadas con el Capítulo 17 de Palma Méndez).
4. El comportamiento de la función `predict` y `predict_proba` ante escenarios operativos nuevos en Barranquilla.

---

## 2. Configuración Experimental
* **Fuente de datos:** `datos_transmetro_barranquilla.csv` (`300` registros en total).
* **Partición de datos:** `225` registros (`75%`) para entrenamiento y `75` registros (`25%`) para prueba (`train_test_split` con `stratify=y` y `random_state=42`).
* **Preprocesamiento:** `OneHotEncoder(handle_unknown="ignore")` para variables categóricas (`estacion_origen`, `estacion_destino`, `linea`, `franja_horaria`, `dia_semana`, `clima`) y paso directo (`passthrough`) para variables numéricas (`requiere_transbordo`, `afluencia_pct`, `tiempo_base_min`).

---

## 3. Resultados de Evaluación en el Conjunto de Prueba (75 Registros)

### 3.1 Exactitud Global
* **Exactitud (`Accuracy`):** **89.33%** (`67` predicciones correctas de `75` casos de prueba).

### 3.2 Matriz de Confusión

| Real \ Predicción | `Pred_Normal` | `Pred_Retrasado` | Total Real |
| :--- | :---: | :---: | :---: |
| **`Real_Normal`** | `54` | `2` | `56` |
| **`Real_Retrasado`** | `6` | `13` | `19` |
| **Total Predicho** | `60` | `15` | `75` |

### 3.3 Métricas por Clase

| Clase | Precisión (`Precision`) | Exhaustividad (`Recall`) | Puntaje F1 (`F1-Score`) | Soporte (`Support`) |
| :--- | :---: | :---: | :---: | :---: |
| **`Normal`** | `0.9000` (`90.00%`) | `0.9643` (`96.43%`) | `0.9310` | `56` |
| **`Retrasado`** | `0.8667` (`86.67%`) | `0.6842` (`68.42%`) | `0.7647` | `19` |
| **Promedio Macro** | `0.8833` | `0.8242` | `0.8479` | `75` |
| **Promedio Ponderado** | `0.8916` | `0.8933` | `0.8889` | `75` |

---

## 4. Reglas de Decisión Inducidas por el Árbol
A partir del criterio de entropía (`entropy`), el modelo extrae reglas legibles sobre las condiciones que favorecen o no el retraso:
* Cuando **`clima == Arroyo_Alerta`** (`cat__clima_Arroyo_Alerta > 0.50`), el árbol clasifica los trayectos como **`Retrasado`**.
* Cuando **no hay alerta de arroyo** (`<= 0.50`) y la **afluencia es moderada/baja** (`afluencia_pct <= 72.50`), los trayectos con `tiempo_base_min <= 27.00` tienden a **`Normal`** (salvo tramos muy largos con afluencia alta).
* Cuando **no hay alerta de arroyo** pero la **afluencia supera `72.50%`**, el riesgo aumenta si hay **transbordo** (`requiere_transbordo > 0.50`) o si el clima **no está despejado** (`cat__clima_Despejado <= 0.50`, p. ej., `Lluvia_Moderada`).

---

## 5. Pruebas en Nuevos Escenarios Operativos (`ejecutar_pruebas_casos_uso`)

| Caso | Tramo (`Origen -> Destino`) | Franja / Día | Transbordo | Afluencia | Clima | Tiempo Base | Predicción | Prob. Retraso |
| :---: | :--- | :--- | :---: | :---: | :--- | :---: | :---: | :---: |
| **1** | `Joe Arroyo -> La Catedral` | `Valle` / `Laboral` | `0` | `40%` | `Despejado` | `7 min` | **`Normal`** | `0.0%` |
| **2** | `Joe Arroyo -> La Union` | `Pico_Tarde` / `Laboral` | `1` | `88%` | `Arroyo_Alerta` | `35 min` | **`Retrasado`** | `100.0%` |
| **3** | `Hospital -> La Union` | `Pico_Manana` / `Laboral` | `1` | `78%` | `Lluvia_Moderada` | `19 min` | **`Retrasado`** | `100.0%` |
| **4** | `Chiquinquira -> Joaquin Barrios Polo` | `Pico_Manana` / `Laboral` | `0` | `79%` | `Lluvia_Moderada` | `6 min` | **`Retrasado`** | `90.0%` |

---

## 6. Conclusiones de las Pruebas
* El componente ejecuta sin errores, valida el CSV de entrada y alcanza **89.33%** de exactitud en prueba, con alta precisión en ambas clases (`0.9000` en `Normal` y `0.8667` en `Retrasado`).
* El *recall* de `Retrasado` (`0.6842`, con `6` falsos negativos de `19` casos reales) muestra que algunos casos frontera con ruido estocástico no se capturan del todo con `max_depth=4`, lo cual constituye una mejora natural para iteraciones futuras (por ejemplo, ajustar profundidad o ampliar el tamaño muestral).