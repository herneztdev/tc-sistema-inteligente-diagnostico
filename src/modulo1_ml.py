"""
Módulo 1 - Núcleo predictivo (Aprendizaje Automático).

Pipeline de clasificación binaria sobre el dataset Wisconsin Breast Cancer
(incluido en scikit-learn). Incluye imputación, escalado y la comparación de
Random Forest y SVM mediante validación cruzada estratificada.

Convención: la clase 'maligno' (0) es la clase de interés. Se reporta su recall
porque el error más costoso en este dominio es no detectar un caso maligno.
"""

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import make_scorer, recall_score
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

SEMILLA = 42
CLASE_MALIGNA = 0  # en load_breast_cancer: 0 = maligno, 1 = benigno


def cargar_datos():
    """Devuelve X (DataFrame), y (array) y los nombres de las clases."""
    data = load_breast_cancer(as_frame=True)
    return data.data, data.target.values, list(data.target_names)


def construir_pipeline(modelo):
    """Imputación + escalado + modelo. El escalado se ajusta solo con los datos de entrenamiento."""
    return Pipeline([
        ("imputador", SimpleImputer(strategy="median")),
        ("escalador", StandardScaler()),
        ("modelo", modelo),
    ])


def modelos_candidatos():
    """
    Random Forest y SVM. El SVM se envuelve en CalibratedClassifierCV para obtener
    probabilidades bien calibradas (las necesita el Módulo 2 para detectar casos inciertos).
    """
    return {
        "Random Forest": RandomForestClassifier(n_estimators=300, random_state=SEMILLA),
        "SVM (RBF)": CalibratedClassifierCV(
            SVC(kernel="rbf", C=1.0, gamma="scale"), cv=5, method="sigmoid"),
    }


def _recall_maligno(y_true, y_pred):
    return recall_score(y_true, y_pred, pos_label=CLASE_MALIGNA)


METRICAS = {
    "accuracy": "accuracy",
    "f1": "f1",
    "recall_maligno": make_scorer(_recall_maligno),
    "roc_auc": "roc_auc",
}


def evaluar_con_validacion_cruzada(X, y, n_pliegues=5):
    """Validación cruzada estratificada: media y desviación de cada métrica por modelo."""
    cv = StratifiedKFold(n_splits=n_pliegues, shuffle=True, random_state=SEMILLA)
    filas = []
    for nombre, modelo in modelos_candidatos().items():
        res = cross_validate(construir_pipeline(modelo), X, y, cv=cv, scoring=METRICAS)
        fila = {"modelo": nombre}
        for m in METRICAS:
            fila[m + "_media"] = res[f"test_{m}"].mean()
            fila[m + "_desv"] = res[f"test_{m}"].std()
        filas.append(fila)
    return pd.DataFrame(filas).set_index("modelo")


def dividir_datos(X, y):
    """Partición 80/20 estratificada. La prueba solo se usa para el reporte final."""
    return train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEMILLA)


if __name__ == "__main__":
    X, y, nombres = cargar_datos()
    print(f"Dataset: {X.shape[0]} muestras, {X.shape[1]} variables")
    print(f"Valores faltantes: {int(X.isna().sum().sum())}")
    print(f"Clases: {nombres[0]} = {np.sum(y == 0)}, {nombres[1]} = {np.sum(y == 1)}\n")

    tabla = evaluar_con_validacion_cruzada(X, y)
    tabla.to_csv("resultados/modulo1_cv.csv")
    pd.set_option("display.width", 200)
    pd.set_option("display.precision", 4)
    print("Validación cruzada estratificada (5 pliegues), media ± desviación:")
    for m in METRICAS:
        print(f"  {m:15s}", "  ".join(f"{mod}: {tabla.loc[mod, m + '_media']:.4f} ± {tabla.loc[mod, m + '_desv']:.4f}"
                                      for mod in tabla.index))
