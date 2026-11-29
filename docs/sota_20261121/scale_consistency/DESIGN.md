# Diseño — Scale Consistency

Objetivo: comprobar si un ajuste físico robusto en espacio inverso aporta información
complementaria a una cabeza geométrica directa cuando la propia historia observable es
consistente.

Se consideraron: (A) física determinista sin aprendizaje; (B) rama directa OOF más
ajuste inverso y gate fijo; (C) árbol/MLP sobre lags. Se eligió B porque separa el valor
de la consistencia física del predictor directo, conserva causalidad y evita repetir un
modelo negro similar a GEO_LEARNED. A queda como `ROBUST_HARD`; C se descarta.

El sistema tendrá módulos separados para lectura fail-closed de dev32, extracción
causal, ajuste/directo OOF, scoring/bootstrap y CLI. Las predicciones guardarán token,
secuencia, truth, tres brazos, condición, seed y diagnósticos; los resultados se
regenerarán desde ese NPZ. No se modificarán fuentes de WP6.
