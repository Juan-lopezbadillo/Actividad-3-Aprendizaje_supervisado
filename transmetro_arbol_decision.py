"""
Actividad 3 - Métodos de Aprendizaje Supervisado
Proyecto: Predicción de Estado Operativo (Retrasos) en Transmetro Barranquilla
Enfoque: Aprendizaje de Árboles y Reglas de Decisión (Palma Méndez, Cap. 17)
"""

import os
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier, export_text


RUTA_DATASET = "datos_transmetro_barranquilla.csv"


def cargar_datos(ruta: str = RUTA_DATASET) -> pd.DataFrame:
    """Lee directamente el dataset CSV desde disco y valida su estructura."""
    if not os.path.exists(ruta):
        raise FileNotFoundError(
            f"No se encontró el archivo de datos '{ruta}'. "
            "Asegúrese de ubicarlo en el mismo directorio que este script."
        )

    df = pd.read_csv(ruta, encoding="utf-8")
    columnas_esperadas = {
        "id_viaje",
        "estacion_origen",
        "estacion_destino",
        "linea",
        "franja_horaria",
        "dia_semana",
        "requiere_transbordo",
        "afluencia_pct",
        "clima",
        "tiempo_base_min",
        "estado_viaje",
    }
    faltantes = columnas_esperadas - set(df.columns)
    if faltantes:
        raise ValueError(f"El archivo CSV no contiene las columnas esperadas: {faltantes}")

    return df


def entrenar_y_evaluar_modelo(df: pd.DataFrame) -> Pipeline:
    """
    Entrena un Árbol de Decisión (criterio Entropía / Ganancia de Información, Cap. 17)
    sobre los datos cargados del CSV y reporta métricas de desempeño y reglas inducidas.
    """
    columnas_categoricas = [
        "estacion_origen",
        "estacion_destino",
        "linea",
        "franja_horaria",
        "dia_semana",
        "clima",
    ]
    columnas_numericas = [
        "requiere_transbordo",
        "afluencia_pct",
        "tiempo_base_min",
    ]

    X = df[columnas_categoricas + columnas_numericas]
    y = df["estado_viaje"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    preprocesador = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), columnas_categoricas),
            ("num", "passthrough", columnas_numericas),
        ]
    )

    # Criterio 'entropy' basado en Ganancia de Información (Palma Méndez, Cap. 17)
    arbol = DecisionTreeClassifier(
        criterion="entropy",
        max_depth=4,
        min_samples_leaf=5,
        random_state=42,
    )

    modelo = Pipeline(steps=[
        ("preprocesamiento", preprocesador),
        ("clasificador", arbol),
    ])

    modelo.fit(X_train, y_train)
    y_pred = modelo.predict(X_test)

    print("=" * 70)
    print("MODELO SUPERVISADO: ÁRBOL DE DECISIÓN - TRANSMETRO BARRANQUILLA")
    print("=" * 70)
    print(f"Fuente de datos: {RUTA_DATASET}")
    print(f"Total registros: {len(df)} | Entrenamiento (75%): {len(X_train)} | Prueba (25%): {len(X_test)}")
    print(f"Exactitud (Accuracy) en conjunto de prueba: {accuracy_score(y_test, y_pred):.2%}\n")

    print("--- Matriz de Confusión ---")
    etiquetas = ["Normal", "Retrasado"]
    cm = confusion_matrix(y_test, y_pred, labels=etiquetas)
    print(
        pd.DataFrame(
            cm,
            index=[f"Real_{e}" for e in etiquetas],
            columns=[f"Pred_{e}" for e in etiquetas],
        )
    )
    print()

    print("--- Reporte de Clasificación ---")
    print(classification_report(y_test, y_pred, digits=4))

    nombres_caracteristicas = modelo.named_steps["preprocesamiento"].get_feature_names_out()
    reglas_arbol = export_text(
        modelo.named_steps["clasificador"],
        feature_names=list(nombres_caracteristicas),
    )
    print("--- Reglas del Árbol de Decisión Inducido ---")
    print(reglas_arbol)

    return modelo


def ejecutar_pruebas_casos_uso(modelo: Pipeline) -> None:
    """Ejecuta predicciones sobre escenarios operativos nuevos en Transmetro."""
    casos_prueba = pd.DataFrame([
        {
            "estacion_origen": "Joe Arroyo",
            "estacion_destino": "La Catedral",
            "linea": "R1",
            "franja_horaria": "Valle",
            "dia_semana": "Laboral",
            "requiere_transbordo": 0,
            "afluencia_pct": 40,
            "clima": "Despejado",
            "tiempo_base_min": 7,
        },
        {
            "estacion_origen": "Joe Arroyo",
            "estacion_destino": "La Union",
            "linea": "R1-B1",
            "franja_horaria": "Pico_Tarde",
            "dia_semana": "Laboral",
            "requiere_transbordo": 1,
            "afluencia_pct": 88,
            "clima": "Arroyo_Alerta",
            "tiempo_base_min": 35,
        },
        {
            "estacion_origen": "Hospital",
            "estacion_destino": "La Union",
            "linea": "R1-B1",
            "franja_horaria": "Pico_Manana",
            "dia_semana": "Laboral",
            "requiere_transbordo": 1,
            "afluencia_pct": 78,
            "clima": "Lluvia_Moderada",
            "tiempo_base_min": 19,
        },
        {
            "estacion_origen": "Chiquinquira",
            "estacion_destino": "Joaquin Barrios Polo",
            "linea": "R1",
            "franja_horaria": "Pico_Manana",
            "dia_semana": "Laboral",
            "requiere_transbordo": 0,
            "afluencia_pct": 79,
            "clima": "Lluvia_Moderada",
            "tiempo_base_min": 6,
        },
    ])

    predicciones = modelo.predict(casos_prueba)
    probabilidades = modelo.predict_proba(casos_prueba)
    clases = list(modelo.classes_)
    idx_retrasado = clases.index("Retrasado") if "Retrasado" in clases else None

    print("=" * 70)
    print("PRUEBAS DE PREDICCIÓN EN ESCENARIOS OPERATIVOS")
    print("=" * 70)
    for idx, fila in casos_prueba.iterrows():
        prob_texto = (
            f"{probabilidades[idx][idx_retrasado]:.1%}"
            if idx_retrasado is not None
            else "N/A"
        )
        print(
            f"Caso {idx + 1}: {fila['estacion_origen']} -> {fila['estacion_destino']} "
            f"| Franja: {fila['franja_horaria']} | Transbordo: {fila['requiere_transbordo']} "
            f"| Afluencia: {fila['afluencia_pct']}% | Clima: {fila['clima']} "
            f"=> Predicción: {predicciones[idx]} (Prob. Retraso: {prob_texto})"
        )


if __name__ == "__main__":
    datos_transmetro = cargar_datos(RUTA_DATASET)
    modelo_arbol = entrenar_y_evaluar_modelo(datos_transmetro)
    ejecutar_pruebas_casos_uso(modelo_arbol)