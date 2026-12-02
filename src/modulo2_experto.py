"""
Módulo 2 - Conocimiento e incertidumbre (Opción B: Sistema experto).

Motor de inferencia con encadenamiento hacia adelante que valida o filtra las
predicciones del Módulo 1 usando reglas de producción de dominio.

Entrada por caso:
    - p_maligno: probabilidad calibrada de malignidad que da el modelo ML.
    - concavidad_peor: 'worst concave points' (variable clínica del dataset).
    - perimetro_peor: 'worst perimeter' (variable clínica del dataset).

Salida por caso:
    - decision: 'auto_maligno' | 'auto_benigno' | 'revision_humana'
    - trazado: reglas que se dispararon (explicabilidad).

Los umbrales clínicos se aprenden SOLO con el conjunto de entrenamiento
(punto medio entre las medias de ambas clases). Las probabilidades de corte
(0,10 / 0,40 / 0,60 / 0,90) son supuestos de diseño que se justifican en el informe.
"""

import numpy as np

# ---------------------------------------------------------------------------
# Motor de inferencia (encadenamiento hacia adelante, mismo esquema del TI8)
# ---------------------------------------------------------------------------
def motor_adelante(reglas, hechos_iniciales):
    """
    reglas: lista de dicts {id, si: [hechos o 'NO_hecho'], entonces: [hechos]}.
    Repite las reglas hasta que no aparezcan hechos nuevos.
    Devuelve el conjunto de hechos y la lista de reglas disparadas en orden.
    """
    hechos = set(hechos_iniciales)
    disparadas = []
    cambio = True
    while cambio:
        cambio = False
        for regla in reglas:
            if regla["id"] in disparadas:
                continue
            if _cumple(regla["si"], hechos):
                disparadas.append(regla["id"])
                nuevos = [h for h in regla["entonces"] if h not in hechos]
                if nuevos:
                    hechos.update(nuevos)
                    cambio = True
    return hechos, disparadas


def _cumple(condiciones, hechos):
    for c in condiciones:
        if c.startswith("NO_"):
            if c[3:] in hechos:
                return False
        elif c not in hechos:
            return False
    return True


# ---------------------------------------------------------------------------
# Base de conocimiento
# ---------------------------------------------------------------------------
REGLAS = [
    # Confianza alta del modelo
    {"id": "R1", "si": ["prob_muy_alta"], "entonces": ["propuesta_maligno"]},
    {"id": "R2", "si": ["prob_muy_baja", "NO_concavidad_alta"], "entonces": ["propuesta_benigno"]},
    # Zonas inciertas: nunca se decide automáticamente
    {"id": "R3", "si": ["prob_incierta"], "entonces": ["revision"]},
    {"id": "R4", "si": ["prob_zona_critica"], "entonces": ["revision_prioritaria"]},
    # Conflictos entre el modelo y el conocimiento clínico
    {"id": "R5", "si": ["prob_muy_baja", "concavidad_alta"], "entonces": ["revision"]},
    {"id": "R6", "si": ["prob_muy_alta", "NO_concavidad_alta", "NO_perimetro_alto"], "entonces": ["revision"]},
    {"id": "R7", "si": ["prob_muy_baja", "perimetro_alto"], "entonces": ["revision"]},
]


class FiltroExperto:
    """Aprende los umbrales clínicos en entrenamiento y decide caso a caso."""

    def __init__(self, p_muy_baja=0.10, p_muy_alta=0.90, p_crit_inf=0.40, p_crit_sup=0.60):
        self.p_muy_baja = p_muy_baja
        self.p_muy_alta = p_muy_alta
        self.p_crit_inf = p_crit_inf
        self.p_crit_sup = p_crit_sup
        self.umbral_concavidad = None
        self.umbral_perimetro = None

    def fit(self, concavidad, perimetro, y):
        """y: 0 = maligno, 1 = benigno. Umbral = punto medio entre las medias de clase."""
        concavidad, perimetro, y = map(np.asarray, (concavidad, perimetro, y))
        self.umbral_concavidad = (concavidad[y == 0].mean() + concavidad[y == 1].mean()) / 2
        self.umbral_perimetro = (perimetro[y == 0].mean() + perimetro[y == 1].mean()) / 2
        return self

    def _hechos_caso(self, p, concavidad, perimetro):
        h = set()
        if p >= self.p_muy_alta:
            h.add("prob_muy_alta")
        if p <= self.p_muy_baja:
            h.add("prob_muy_baja")
        if self.p_muy_baja < p < self.p_muy_alta:
            h.add("prob_incierta")
        if self.p_crit_inf <= p <= self.p_crit_sup:
            h.add("prob_zona_critica")
        if concavidad > self.umbral_concavidad:
            h.add("concavidad_alta")
        if perimetro > self.umbral_perimetro:
            h.add("perimetro_alto")
        return h

    def decidir(self, p, concavidad, perimetro):
        """Devuelve (decisión, reglas disparadas). Prioridad: revisión > automática."""
        if self.umbral_concavidad is None:
            raise RuntimeError("Primero llame a fit() con los datos de entrenamiento.")
        hechos, disparadas = motor_adelante(REGLAS, self._hechos_caso(p, concavidad, perimetro))
        if {"revision", "revision_prioritaria"} & hechos:
            decision = "revision_humana"        # conservador: ante la duda, revisar
        elif "propuesta_maligno" in hechos:
            decision = "auto_maligno"
        elif "propuesta_benigno" in hechos:
            decision = "auto_benigno"
        else:
            decision = "revision_humana"        # sin regla aplicable: no decidir automáticamente
        return decision, disparadas

    def decidir_lote(self, probs, concavidad, perimetro):
        resultados = [self.decidir(p, c, q) for p, c, q in zip(probs, concavidad, perimetro)]
        decisiones = [r[0] for r in resultados]
        trazas = [r[1] for r in resultados]
        return decisiones, trazas


if __name__ == "__main__":
    # Prueba mínima del motor con casos construidos a mano
    filtro = FiltroExperto().fit([0.05, 0.20], [60, 90], [1, 0])
    print("umbral concavidad:", round(filtro.umbral_concavidad, 4),
          "| umbral perímetro:", round(filtro.umbral_perimetro, 2))
    for caso in [(0.95, 0.01, 60), (0.03, 0.01, 60), (0.03, 0.30, 60), (0.50, 0.01, 60), (0.80, 0.01, 60)]:
        print(caso, "->", filtro.decidir(*caso))
