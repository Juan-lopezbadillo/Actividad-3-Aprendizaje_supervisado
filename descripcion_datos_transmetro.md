# Descripción de los Datos — Proyecto Transmetro Barranquilla (Actividad 3)

## 1. Origen y Naturaleza de la Fuente de Datos
El archivo **`datos_transmetro_barranquilla.csv`** constituye la fuente de datos utilizada para entrenar y evaluar el modelo de aprendizaje supervisado basado en **árboles de decisión y reglas de decisión** (en línea con el Capítulo 17 de Palma Méndez, *Inteligencia artificial: métodos, técnicas y aplicaciones*).

Dado que el sistema de transporte masivo **Transmetro de Barranquilla** no expone un conjunto de datos abierto y consolidado en tiempo real con el estado operativo histórico de cada tramo, se construyó una **muestra sintética estructurada de 300 registros** (`TM-0001` a `TM-0300`) a partir de los tramos, estaciones, rutas (`R1`, `B1`, `R1-B1`), tiempos base y transbordos definidos en el proyecto de las actividades anteriores, incorporando variables operativas y climáticas características de Barranquilla (franjas horarias, tipo de día, porcentaje de afluencia y alertas de lluvia/arroyos).

---

## 2. Estructura General del Dataset
* **Archivo:** `datos_transmetro_barranquilla.csv` (codificación UTF-8, separado por comas).
* **Dimensión:** `300` filas (viajes/tramos observados) y `11` columnas (`1` identificador, `9` variables predictoras y `1` variable objetivo).
* **Calidad inicial:** `0` valores nulos o faltantes en todas las columnas.

---

## 3. Diccionario de Variables

| Columna | Tipo de dato | Rol | Valores / Rango observado | Descripción |
| :--- | :--- | :--- | :--- | :--- |
| `id_viaje` | Texto (`object`) | Identificador | `TM-0001` a `TM-0300` | Código único de cada registro de viaje o tramo. |
| `estacion_origen` | Categórica (`object`) | Predictora | `Joe Arroyo`, `Hospital`, `Parque Cultural del Caribe`, `La Catedral`, `Chiquinquira`, `Joaquin Barrios Polo`, `Olaya Herrera` | Estación inicial del tramo evaluado. |
| `estacion_destino` | Categórica (`object`) | Predictora | `La Union`, `Hospital`, `La Catedral`, `Chiquinquira`, `Parque Cultural del Caribe`, `Joaquin Barrios Polo`, `Olaya Herrera` | Estación final del tramo evaluado. |
| `linea` | Categórica (`object`) | Predictora | `R1` (187), `R1-B1` (68), `B1` (45) | Ruta o combinación de líneas asociada al recorrido. |
| `franja_horaria` | Categórica (`object`) | Predictora | `Valle` (100), `Pico_Manana` (76), `Pico_Tarde` (75), `Nocturna` (49) | Periodo del día en el que se realiza el trayecto. |
| `dia_semana` | Categórica (`object`) | Predictora | `Laboral` (191), `Sabado` (60), `Domingo_Festivo` (49) | Clasificación del día de operación. |
| `requiere_transbordo` | Numérica entera (`int64`) | Predictora | `0` (No: 207) o `1` (Sí: 93) | Indica si el trayecto exige cambio de ruta/servicio (`1`) o es directo (`0`). |
| `afluencia_pct` | Numérica entera (`int64`) | Predictora | Mín: `15`, Mediana: `55.0`, Media: `54.65`, Máx: `100`, DE: `23.81` | Porcentaje estimado de ocupación/demanda en el tramo. |
| `clima` | Categórica (`object`) | Predictora | `Despejado` (209), `Lluvia_Moderada` (63), `Arroyo_Alerta` (28) | Condición meteorológica o de alerta vial/pluvial local. |
| `tiempo_base_min` | Numérica entera (`int64`) | Predictora | Mín: `4`, Mediana: `6.0`, Media: `11.56`, Máx: `35`, DE: `10.21` | Duración base de referencia del tramo en minutos. |
| `estado_viaje` | Categórica (`object`) | **Variable objetivo (`y`)** | `Normal` (223 / `74.33%`), `Retrasado` (77 / `25.67%`) | Etiqueta de clase a predecir por el árbol de decisión. |

---

## 4. Resumen Estadístico y Observaciones del Dataset
* **Distribución de clases (`estado_viaje`):** El conjunto presenta `223` registros en estado `Normal` (`74.33%`) y `77` registros en estado `Retrasado` (`25.67%`). Esto refleja una operación mayoritariamente normal con episodios de retraso concentrados en escenarios adversos.
* **Patrones operativos relevantes:**
  * Los recorridos en `Laboral` (`191` registros) y en franjas `Pico_Manana` (`76`) o `Pico_Tarde` (`75`) tienden a concentrar mayores niveles de `afluencia_pct` y mayor probabilidad de `Retrasado`, especialmente cuando `requiere_transbordo = 1`.
  * Las condiciones `Lluvia_Moderada` (`63`) y `Arroyo_Alerta` (`28`) actúan como factores críticos de congestión y demora en la ciudad.
* **Consideración para el modelado:** Al combinar atributos categóricos y numéricos en un dataset simulado con leve ruido estocástico, se aplica codificación *one-hot* para las variables categóricas y un árbol de decisión con criterio de entropía (`entropy`) y control de profundidad (`max_depth=4`, `min_samples_leaf=5`) para obtener reglas interpretables y evitar sobreajuste.