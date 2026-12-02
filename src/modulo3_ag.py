"""
Módulo 3 - Búsqueda y optimización (Opción A: Algoritmo Genético).

Selección de características con un algoritmo genético implementado desde cero.
- Cromosoma: vector binario de longitud = nº de variables (1 = se usa la variable).
- Aptitud (fitness): F1-Score de la clase maligna por validación cruzada estratificada
  de un SVM RBF, calculado SOLO con datos de entrenamiento.
- Operadores: selección por torneo, cruce uniforme, mutación bit a bit y elitismo.

El conjunto de prueba nunca participa en la búsqueda.
"""

import numpy as np
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

CLASE_MALIGNA = 0


class AlgoritmoGenetico:
    def __init__(self, n_genes, poblacion=40, generaciones=30, p_cruce=0.8,
                 p_mutacion=None, torneo=3, elite=2, semilla=42):
        self.n_genes = n_genes
        self.poblacion = poblacion
        self.generaciones = generaciones
        self.p_cruce = p_cruce
        self.p_mutacion = p_mutacion if p_mutacion is not None else 1.0 / n_genes
        self.torneo = torneo
        self.elite = elite
        self.rng = np.random.default_rng(semilla)
        self.historial = []        # mejor y media de aptitud por generación
        self.cache = {}            # evita recalcular cromosomas repetidos

    # --- población y aptitud ---------------------------------------------
    def _poblacion_inicial(self):
        pob = self.rng.random((self.poblacion, self.n_genes)) < 0.5
        pob[0, :] = True  # incluir la solución con todas las variables como referencia
        return pob

    def _aptitud(self, cromosoma, fitness_fn):
        clave = cromosoma.tobytes()
        if clave not in self.cache:
            self.cache[clave] = 0.0 if not cromosoma.any() else fitness_fn(cromosoma)
        return self.cache[clave]

    # --- operadores -------------------------------------------------------
    def _seleccion(self, pob, apt):
        candidatos = self.rng.integers(0, len(pob), size=self.torneo)
        return pob[candidatos[np.argmax(apt[candidatos])]]

    def _cruce(self, a, b):
        if self.rng.random() > self.p_cruce:
            return a.copy(), b.copy()
        mascara = self.rng.random(self.n_genes) < 0.5   # cruce uniforme
        return np.where(mascara, a, b), np.where(mascara, b, a)

    def _mutacion(self, c):
        mut = self.rng.random(self.n_genes) < self.p_mutacion
        return np.logical_xor(c, mut)

    # --- bucle principal --------------------------------------------------
    def ejecutar(self, fitness_fn, verbose=True):
        pob = self._poblacion_inicial()
        for g in range(self.generaciones + 1):
            apt = np.array([self._aptitud(c, fitness_fn) for c in pob])
            self.historial.append({"generacion": g, "mejor": apt.max(), "media": apt.mean()})
            if verbose and (g % 5 == 0 or g == self.generaciones):
                print(f"  gen {g:2d}  mejor F1 = {apt.max():.4f}  media = {apt.mean():.4f}  "
                      f"variables = {int(pob[apt.argmax()].sum())}")
            if g == self.generaciones:
                break
            orden = np.argsort(-apt)
            nueva = [pob[i].copy() for i in orden[:self.elite]]   # elitismo
            while len(nueva) < self.poblacion:
                a = self._seleccion(pob, apt)
                b = self._seleccion(pob, apt)
                h1, h2 = self._cruce(a, b)
                nueva.append(self._mutacion(h1))
                if len(nueva) < self.poblacion:
                    nueva.append(self._mutacion(h2))
            pob = np.array(nueva)
        apt = np.array([self._aptitud(c, fitness_fn) for c in pob])
        mejor = pob[apt.argmax()].copy()
        return mejor, float(apt.max())


def crear_fitness(X, y, n_pliegues=5, repeticiones=3, penalizacion=0.01, semilla=42):
    """
    Función de aptitud = F1 medio (clase maligna) sobre varias validaciones cruzadas
    con semillas distintas, menos una penalización por número de variables.

    - Repetir la CV reduce el sobreajuste a una partición concreta (sesgo de selección).
    - La penalización favorece subconjuntos más pequeños con igual rendimiento.
    Solo usa X, y de entrenamiento: el conjunto de prueba nunca llega aquí.
    """
    X = np.asarray(X)
    y = np.asarray(y)
    particiones = []
    for r in range(repeticiones):
        cv = StratifiedKFold(n_splits=n_pliegues, shuffle=True, random_state=semilla + r)
        particiones.extend(cv.split(X, y))

    def fitness(cromosoma):
        cols = np.where(cromosoma)[0]
        f1s = []
        for tr, te in particiones:
            modelo = make_pipeline(StandardScaler(), SVC(kernel="rbf", C=1.0, gamma="scale"))
            modelo.fit(X[tr][:, cols], y[tr])
            pred = modelo.predict(X[te][:, cols])
            f1s.append(f1_score(y[te], pred, pos_label=CLASE_MALIGNA))
        f1_medio = float(np.mean(f1s))
        return f1_medio - penalizacion * cromosoma.mean()

    return fitness


if __name__ == "__main__":
    from modulo1_ml import cargar_datos, dividir_datos
    X, y, _ = cargar_datos()
    X_tr, X_te, y_tr, y_te = dividir_datos(X, y)
    fitness = crear_fitness(X_tr.values, y_tr)

    ag = AlgoritmoGenetico(n_genes=X.shape[1], poblacion=40, generaciones=30, semilla=42)
    print("Ejecutando algoritmo genético (solo datos de entrenamiento):")
    mejor, apt = ag.ejecutar(fitness)
    print(f"\nMejor F1 en validación cruzada (entrenamiento): {apt:.4f}")
    print(f"Variables seleccionadas: {int(mejor.sum())} de {X.shape[1]}")
    print("Variables:", list(X.columns[mejor]))
