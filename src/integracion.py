"""
Integración de los tres módulos (TC).

Flujo:
  1. Partición 80/20 estratificada (la prueba no se usa para decidir nada).
  2. Módulo 3: el algoritmo genético selecciona variables con datos de entrenamiento.
  3. Módulo 1: SVM calibrado entrenado con las variables seleccionadas -> probabilidades.
  4. Módulo 2: el filtro experto aprende umbrales en entrenamiento y decide cada caso
     de prueba como auto_maligno, auto_benigno o revision_humana.
  5. Evaluación: comparación del ML solo frente al sistema integrado.

Ejecución:  python src/integracion.py   (desde la raíz del proyecto)
"""

import json
import os
import sys

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

sys.path.insert(0, os.path.dirname(__file__))
from modulo1_ml import cargar_datos, dividir_datos, construir_pipeline, modelos_candidatos  # noqa: E402
from modulo2_experto import FiltroExperto  # noqa: E402
from modulo3_ag import AlgoritmoGenetico, crear_fitness  # noqa: E402

CARPETA = os.path.join(os.path.dirname(__file__), "..", "resultados")
CLASE_MALIGNA = 0
VAR_CONCAVIDAD = "worst concave points"
VAR_PERIMETRO = "worst perimeter"


def prob_maligno(modelo, X):
    """Probabilidad de la clase maligna (columna de la clase 0)."""
    idx = list(modelo.classes_).index(CLASE_MALIGNA)
    return modelo.predict_proba(X)[:, idx]


def metricas_maligno(y_true, y_pred):
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "f1_maligno": f1_score(y_true, y_pred, pos_label=CLASE_MALIGNA),
        "recall_maligno": recall_score(y_true, y_pred, pos_label=CLASE_MALIGNA),
    }


def calibrar_umbrales(X_tr, y_tr, cols, min_precision=0.98):
    """
    Elige los cortes de probabilidad del filtro experto usando SOLO entrenamiento:
    probabilidades fuera de muestra (validación cruzada interna). Criterio:
      - cero malignos decididos automáticamente como benignos (error crítico);
      - precisión de las decisiones automáticas >= min_precision;
      - entre las opciones válidas, la de mayor cobertura automática.
    """
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    pipe = construir_pipeline(modelos_candidatos()["SVM (RBF)"])
    p_oof = np.zeros(len(y_tr))
    for tr, te in cv.split(X_tr[cols], y_tr):
        m = construir_pipeline(modelos_candidatos()["SVM (RBF)"]).fit(X_tr[cols].iloc[tr], y_tr[tr])
        p_oof[te] = prob_maligno(m, X_tr[cols].iloc[te])
    filtro_base = FiltroExperto().fit(X_tr[VAR_CONCAVIDAD], X_tr[VAR_PERIMETRO], y_tr)
    mejor = None
    tabla = []
    for bajo in [0.02, 0.05, 0.10, 0.15, 0.20]:
        for alto in [0.80, 0.85, 0.90, 0.95, 0.98]:
            f = FiltroExperto(p_muy_baja=bajo, p_muy_alta=alto).fit(
                X_tr[VAR_CONCAVIDAD], X_tr[VAR_PERIMETRO], y_tr)
            f.umbral_concavidad = filtro_base.umbral_concavidad
            f.umbral_perimetro = filtro_base.umbral_perimetro
            dec, _ = f.decidir_lote(p_oof, X_tr[VAR_CONCAVIDAD].values, X_tr[VAR_PERIMETRO].values)
            dec = np.array(dec)
            auto = np.isin(dec, ["auto_maligno", "auto_benigno"])
            pred = np.where(dec == "auto_maligno", 0, 1)
            cob = auto.mean()
            prec = accuracy_score(y_tr[auto], pred[auto]) if auto.any() else 0.0
            malig_benigno = int(np.sum((y_tr == CLASE_MALIGNA) & (dec == "auto_benigno")))
            tabla.append({"p_bajo": bajo, "p_alto": alto, "cobertura": cob,
                          "precision_auto": prec, "malignos_auto_benigno": malig_benigno})
            if malig_benigno == 0 and prec >= min_precision:
                if mejor is None or cob > mejor[2]:
                    mejor = (bajo, alto, cob)
    if mejor is None:
        mejor = (0.10, 0.90, float("nan"))
    return mejor[0], mejor[1], pd.DataFrame(tabla)


def main():
    os.makedirs(CARPETA, exist_ok=True)
    X, y, nombres = cargar_datos()
    X_tr, X_te, y_tr, y_te = dividir_datos(X, y)
    print(f"Entrenamiento: {len(y_tr)} | Prueba: {len(y_te)}\n")

    # ---- Módulo 3: selección de variables (solo entrenamiento) -------------
    print("[Módulo 3] Algoritmo genético de selección de variables")
    fitness = crear_fitness(X_tr.values, y_tr)
    ag = AlgoritmoGenetico(n_genes=X.shape[1], poblacion=40, generaciones=30, semilla=42)
    mascara, f1_cv = ag.ejecutar(fitness, verbose=False)
    cols = list(X.columns[mascara])
    print(f"  Variables seleccionadas: {len(cols)} de {X.shape[1]}")
    print(f"  F1 de validación cruzada (solo entrenamiento): {f1_cv:.4f}\n")

    # ---- Módulo 1: modelo ML con y sin selección ---------------------------
    print("[Módulo 1] Modelo ML (SVM calibrado)")
    modelo_todas = modelos_candidatos()["SVM (RBF)"]
    pipe_todas = construir_pipeline(modelo_todas).fit(X_tr, y_tr)
    pipe_sel = construir_pipeline(modelos_candidatos()["SVM (RBF)"]).fit(X_tr[cols], y_tr)

    p_sel = prob_maligno(pipe_sel, X_te[cols])
    p_todas = prob_maligno(pipe_todas, X_te)
    pred_ml = np.where(p_sel >= 0.5, CLASE_MALIGNA, 1)  # decisión del ML: umbral 0,5

    # ---- Módulo 2: filtro experto -----------------------------------------
    print("[Módulo 2] Filtro experto (umbrales aprendidos en entrenamiento)")
    p_bajo, p_alto, tabla_cal = calibrar_umbrales(X_tr, y_tr, cols)
    cob_oof = float(tabla_cal.set_index(["p_bajo", "p_alto"]).loc[(p_bajo, p_alto), "cobertura"])
    print(f"  Cortes calibrados con validación cruzada interna: muy baja <= {p_bajo}, muy alta >= {p_alto} (cobertura OOF {cob_oof:.1%})")
    filtro = FiltroExperto(p_muy_baja=p_bajo, p_muy_alta=p_alto).fit(
        X_tr[VAR_CONCAVIDAD], X_tr[VAR_PERIMETRO], y_tr)
    print(f"  Umbral concavidad: {filtro.umbral_concavidad:.4f} | "
          f"Umbral perímetro: {filtro.umbral_perimetro:.2f}")
    decisiones, trazas = filtro.decidir_lote(p_sel, X_te[VAR_CONCAVIDAD].values, X_te[VAR_PERIMETRO].values)
    decisiones = np.array(decisiones)

    # ---- Evaluación --------------------------------------------------------
    print("\n[Evaluación en prueba]")
    res = {}
    res["ML con todas las variables"] = metricas_maligno(y_te, np.where(p_todas >= 0.5, 0, 1))
    res["ML con variables seleccionadas"] = metricas_maligno(y_te, pred_ml)

    automaticas = np.isin(decisiones, ["auto_maligno", "auto_benigno"])
    pred_auto = np.where(decisiones == "auto_maligno", 0, np.where(decisiones == "auto_benigno", 1, -1))
    # Sistema integrado: cada caso con revisión humana se marca como maligno (postura de seguridad)
    pred_int = np.where(pred_auto == -1, CLASE_MALIGNA, pred_auto)
    res["Sistema integrado (M1+M2+M3)"] = metricas_maligno(y_te, pred_int)

    cobertura = automaticas.mean()
    acc_auto = accuracy_score(y_te[automaticas], pred_auto[automaticas]) if automaticas.any() else float("nan")
    malignos_auto_benigno = int(np.sum((y_te == CLASE_MALIGNA) & (decisiones == "auto_benigno")))
    malignos_a_revision = int(np.sum((y_te == CLASE_MALIGNA) & (decisiones == "revision_humana")))
    total_malignos = int(np.sum(y_te == CLASE_MALIGNA))

    tabla = pd.DataFrame(res).T
    print(tabla.round(4).to_string())
    print(f"\nCobertura automática (casos decididos sin revisión): {cobertura:.1%}")
    print(f"Accuracy de las decisiones automáticas:              {acc_auto:.4f}")
    print(f"Casos enviados a revisión humana:                    {int((~automaticas).sum())} de {len(y_te)}")
    print(f"Malignos reales en prueba:                           {total_malignos}")
    print(f"Malignos decididos como BENIGNOS automáticamente:    {malignos_auto_benigno}  <- error crítico")
    print(f"Malignos enviados a revisión humana:                 {malignos_a_revision}")
    print("\nMatriz de confusión del sistema integrado (filas real, columnas predicho: maligno, benigno):")
    cm = confusion_matrix(y_te, pred_int, labels=[0, 1])
    print(cm)

    # ---- Guardar resultados -------------------------------------------------
    tabla.to_csv(os.path.join(CARPETA, "integracion_metricas.csv"))
    tabla_cal.to_csv(os.path.join(CARPETA, "calibracion_umbrales_oof.csv"), index=False)
    with open(os.path.join(CARPETA, "ga_seleccion.json"), "w", encoding="utf-8") as fh:
        json.dump({"variables_seleccionadas": cols, "f1_cv_entrenamiento": f1_cv,
                   "historial": ag.historial}, fh, ensure_ascii=False, indent=2, default=float)
    pd.DataFrame({"real": y_te, "p_maligno": p_sel, "decision": decisiones,
                  "reglas": ["+".join(t) for t in trazas]}).to_csv(
        os.path.join(CARPETA, "integracion_casos_prueba.csv"), index=False)
    print(f"\nResultados guardados en {os.path.abspath(CARPETA)}")


if __name__ == "__main__":
    main()
