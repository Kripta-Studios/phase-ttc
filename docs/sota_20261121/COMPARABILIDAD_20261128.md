# Qué comparación sostiene cada afirmación sobre TTC

## GarlTTC Test con regiones suministradas

El archivo de puntuación del servidor para el envío `1058935` contiene 23,47238 Overall MiD, 6.762 muestras y cero fallos. La clasificación pública que el propietario archivó el 18 de noviembre muestra tres entradas y sitúa este envío primero. El historial posterior acredita también el control de solo cajas, con 27,97563 MiD. La posición pública posterior al tercer envío queda por verificar. [Puntuación del segundo envío](../sota_20261118/leaderboard/submission_1058935/RECORD.json) · [Clasificación archivada](../sota_20261118/leaderboard/LEADERBOARD_20261118_after_second_submission.json) · [Puntuación del tercer envío](../sota_20261118/leaderboard/submission_1063261/RECORD.json)

La variante de 23,47 utiliza RGB e historial de cajas proyectadas de cuboides. La comparación que permite atribuir una diferencia al productor visual requiere entregar exactamente las mismas cajas e imágenes a PHASE y a Garl, entrenar cada productor sin las secuencias exteriores y ajustar cada cabeza con predicciones interiores fuera de pliegue. El contraste primario, las cinco particiones y el margen relevante ya están fijados. Un intervalo que incluya cero dejaría sin resolver la diferencia entre productores. [Protocolo exterior congelado](matched_outer/PROTOCOL.md) · [Código y pesos de Garl-TTC](https://github.com/NAIL-HNU/Garl-TTC)

## EvTTC y estimación directa desde eventos

El benchmark oficial de EvTTC publica error relativo y tiempo por secuencia para diez secuencias. Su tabla especifica el sensor, la lente y el equipo de cómputo. Comparar con STRTTC o Image FoE requiere reproducir esas condiciones, los instantes puntuados y la definición del objetivo. Los porcentajes de error de EvTTC y el Overall MiD del test de GarlTTC son métricas diferentes. [Benchmark oficial de EvTTC](https://nail-hnu.github.io/EvTTC/competition/)

REACT explora otro régimen: procesa eventos individualmente, a campo completo, y comunica un error relativo del 9,59 % y 4,6 ms en su protocolo EvTTC. Una predicción global de TTC y una salida por cada objeto plantean exigencias de asociación diferentes cuando coinciden varios objetos. En el piloto de PHASE hubo múltiples objetivos en 45 de los 96 instantes puntuados. Para comparar estos métodos hace falta fijar la regla que convierte sus salidas en una predicción sobre el mismo objetivo. [Preprint de REACT](https://arxiv.org/abs/2609.19204) · [Auditoría de cobertura por objeto](per_object_events/LOSS_ANALYSIS.md)

## Resultado defendible para un artículo

La evidencia disponible permite estudiar hasta qué punto la historia causal de las regiones suministradas explica el rendimiento de un sistema en GarlTTC. El manuscrito puede presentar el resultado oficial, la referencia de solo cajas y la pérdida de cobertura al sustituir las regiones por un detector. Una afirmación de generalización requiere además sesiones independientes, verdad TTC documentada y predicciones selladas antes de abrir las etiquetas. [Hallazgos del proyecto](HALLAZGOS_Y_LIMITES.md) · [Protocolo de transferencia](independent_cohort/PROTOCOL.md)
