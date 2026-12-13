# Predicción de Estado Operativo en Transmetro Barranquilla (Actividad 3)

Este repositorio contiene el desarrollo de la **Actividad 3 (Métodos de Aprendizaje Supervisado)** aplicado al sistema de transporte masivo **Transmetro de Barranquilla**, utilizando un **Árbol de Decisión** (`DecisionTreeClassifier` con criterio de entropía / ganancia de información, en concordancia con el Capítulo 17 de Palma Méndez).

---

## 1. ¿Qué se presenta en este repositorio?

El proyecto busca predecir si un viaje o tramo en Transmetro tendrá un estado operativo **`Normal`** o **`Retrasado`** a partir de variables de ruta, demanda, horario, transbordos y condiciones climáticas locales (incluyendo escenarios de lluvia y alerta de arroyos en Barranquilla).

Archivos principales del proyecto:
* **`datos_transmetro_barranquilla.csv`**: Fuente de datos tabular (`300` registros y `11` columnas), construida como muestra estructurada a partir de los tramos, estaciones, líneas (`R1`, `B1`, `R1-B1`), tiempos base y transbordos del sistema Transmetro.
* **`transmetro_arbol_decision.py`**: Código fuente en Python que lee directamente el archivo CSV, valida su estructura, preprocesa variables categóricas y numéricas, entrena el árbol de decisión (`75%` entrenamiento / `25%` prueba), muestra métricas de evaluación, imprime las reglas inducidas y ejecuta pruebas sobre nuevos escenarios operativos.
* **`descripcion_datos_transmetro.md`**: Documento con el origen de los datos, estructura del dataset, diccionario de variables y resumen estadístico.
* **`pruebas_modelo_transmetro.md`**: Documento con los resultados de validación en prueba (exactitud, matriz de confusión, precisión, *recall*, *F1-score*), reglas aprendidas y casos de prueba.

---

## 2. Requisitos Previos

Para ejecutar el código se requiere **Python 3.9 o superior** y las siguientes librerías:
* `pandas`
* `scikit-learn`

Instalación rápida desde terminal o consola:

```bash
pip install pandas scikit-learn