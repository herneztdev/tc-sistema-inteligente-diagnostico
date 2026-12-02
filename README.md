# TC · Sistema Inteligente de Soporte a la Toma de Decisiones
## Diagnóstico de cáncer de mama (Wisconsin Breast Cancer, scikit-learn)

Integra tres módulos:

| Módulo | Área | Archivo | Técnica |
|---|---|---|---|
| 1 | Aprendizaje automático | `src/modulo1_ml.py` | Pipeline con imputación, escalado; Random Forest y SVM calibrado; validación cruzada estratificada |
| 2 | Conocimiento e incertidumbre | `src/modulo2_experto.py` | Sistema experto (Opción B): motor de encadenamiento hacia adelante con reglas de producción |
| 3 | Búsqueda y optimización | `src/modulo3_ag.py` | Algoritmo genético desde cero (Opción A) para selección de variables, aptitud = F1 |
| Integración | | `src/integracion.py` | Une los tres módulos y evalúa el sistema completo |

## Ejecución

```bash
pip install -r requirements.txt
cd src
python modulo1_ml.py        # Módulo 1: validación cruzada de RF y SVM
python modulo2_experto.py   # Módulo 2: prueba mínima del motor de reglas
python modulo3_ag.py        # Módulo 3: selección de variables con el AG
python integracion.py       # Sistema integrado completo (~1–2 min)
```

Los resultados se guardan en `resultados/`. Todas las ejecuciones usan semilla fija (42).

## Protocolo experimental

- **Partición:** 80 % entrenamiento (455) / 20 % prueba (114), estratificada.
- **El conjunto de prueba no se usa para ajustar ningún componente.** Solo se reporta al final.
- **Módulo 3:** la aptitud es el F1 de la clase maligna por validación cruzada repetida (3 × 5 pliegues) sobre entrenamiento, menos una penalización de 0,01 por variable.
- **Módulo 2:** los umbrales clínicos se aprenden en entrenamiento (punto medio entre las medias de clase). Los cortes de probabilidad se eligen con predicciones fuera de muestra de entrenamiento.

## Resultados principales (conjunto de prueba)

Ver `resultados/integracion_metricas.csv` y `resultados/calibracion_umbrales_oof.csv`.

- El AG selecciona 11 de 30 variables (F1 de validación cruzada en entrenamiento: 0,979).
- Con las 11 variables, el ML en prueba queda por debajo del ML con las 30 (F1 0,930 frente a 0,976). **Resultado negativo**: la mejora observada en entrenamiento no se transfiere a la prueba, aunque la diferencia es de 4 casos sobre 114.
- Sistema integrado: 0 malignos decididos automáticamente como benignos (error crítico), 60 % de cobertura automática con precisión del 98,5 %, y 46 de 114 casos enviados a revisión humana.

## Limitaciones honestas

- **El conjunto de prueba se consultó durante el desarrollo** (en versiones anteriores de la fase de ajuste). Los resultados de prueba son orientativos; una evaluación definitiva requeriría una partición nueva o validación cruzada anidada.
- Los umbrales clínicos del Módulo 2 y los cortes de probabilidad son supuestos de diseño, no protocolos clínicos validados.
- El conjunto de datos es pequeño (569 muestras) y la diferencia entre configuraciones es de pocos casos.
- La regla de «revisión conservadora» reduce el error crítico a costa de la carga de revisión humana: es un compromiso, no una mejora gratuita.

## Declaración de uso de herramientas de IA

{Se utilizo Google Gemini AI,para el analisis del documento,identificacion de la problematica,y toda la parte teorica,luego con Claude se realizo la generacion del codigo y finalmente el informe}
