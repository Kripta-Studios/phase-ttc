# PHASE-TTC · Resultados del 29 de noviembre

## TTC con una pista de referencia

El nuevo estimador combina la salida RGB con el modelo de árboles de la geometría de cajas. Usa la mezcla en fase únicamente cuando ambos predicen el mismo signo de TTC y sus magnitudes difieren como máximo por un factor de dos. En las demás consultas conserva la salida RGB. El filtro se activó en 66.491 de 69.448 consultas. En 32 secuencias de desarrollo redujo el Overall MiD de 40,6735 a 40,2205 y el error absoluto medio de 1,2593 a 1,2337 s, con cobertura idéntica y cero fallos. Los intervalos del 95 % por secuencia para ambas diferencias fueron [−0,8470, −0,0612] MiD y [−0,0333, −0,0182] s.

La regla surgió después de observar que mezclar siempre reducía MiD y empeoraba el error en segundos. El comparador RGB agrega tres semillas, mientras que el envío histórico de PHASE-TTC-Geo utilizó una. El puntuador oficial ejecutado localmente reprodujo el cálculo del candidato con una diferencia absoluta de 2,2 × 10⁻¹⁴ MiD. El candidato sigue pendiente de una medición oficial en Test12. [Estudio, predicciones e incertidumbre](agreement_blend/REPORT.md) · [Paridad con el puntuador](agreement_blend/OFFICIAL_SCORER_CHECK.json) · [Implementación](../../operational/agreement_blend/runtime.py)

El desglose posterior explica el efecto en segundos. En las 66.491 consultas aceptadas, combinar redujo el MAE de 0,840 a 0,814 s. En las 2.957 rechazadas, combinar habría elevado el MAE de 10,68 a 16,85 s. Incluso al usar solo RGB, esas consultas siguen siendo las difíciles. [Diagnóstico por concordancia](agreement_blend/DISAGREEMENT_DIAGNOSTIC.json)

El uso del cambio de escala de cajas tiene precedentes explícitos en el comparador de detección de TSTTC. GarlTTC ya combina señales RGB y de eventos. La aportación específica de esta campaña es la regla de concordancia de dos estimaciones de TTC firmado y su ablación bajo los dos criterios de error. La evidencia actual permite evaluar esa regla; establecer prioridad histórica o un récord requeriría evidencia adicional. [TSTTC](https://openreview.net/pdf?id=aiGN4UnNM7) · [GarlTTC, implementación de los autores](https://github.com/NAIL-HNU/Garl-TTC)

## TTC con detecciones RGB reales

Se congelaron el detector y las propuestas por fotograma. En doce secuencias piloto, mejorar la asociación aumentó la cobertura de 29 a 72 de 165 observaciones. En veinte secuencias distintas aumentó de 34 a 145 de 226. El número de cambios de identidad bajó de 98 a 56 entre 117 pares adyacentes. Las dos asociaciones localizaron las mismas 146 observaciones. En las 34 observaciones ya cubiertas, la cabeza geométrica original empeoró 1,60 s con la nueva asociación. Así falló el criterio conjunto de cobertura y precisión fijado para el seguidor. [Piloto](detector/track_followup/REPORT.md) · [Réplica](detector/track_followup_dev20/REPORT.md)

Una calibración isotónica aprendida en 72 observaciones del piloto redujo el error de la cabeza geométrica de 6,06 a 3,21 s sobre las mismas 145 observaciones de la réplica. La reducción fue de 2,85 s, con IC 95 % de 1,00 a 5,06 s. La mediana constante del piloto obtuvo 3,74 s. La diferencia de la calibración frente a esa mediana fue −0,53 s [−1,57, +0,46]. Para las 111 observaciones recuperadas, el error medio del sistema calibrado fue de 3,00 s. [Calibración y errores por signo](detector_calibration/REPORT.md) · [Comparación con el sistema anterior](detector/track_followup_dev20/JOINT_SYSTEM_CONTRAST.md)

## Robustez y transferencia

El selector entrenado para reconocer ruido artificial de escala redujo el error MiD bajo esa perturbación, pero aumentó en 0,78 s el error absoluto en detecciones reales del piloto. Añadir movimiento del centro y cambios de proporción de la caja mejoró la precisión bajo ruido artificial y falló el margen de deterioro limpio. Son dos razones empíricas para mantener la evaluación con ruido real. [Selector](quality_routing/REPORT.md) · [Variables geométricas](invariant_box/REPORT.md) · [Ablación factorial](invariant_box/FACTORIAL_REPORT.md)

En FCWD, el modelo de árboles entrenado en las 32 secuencias de eAP redujo el error medio de 2,05 a 1,67 s en 597 consultas con objetivo válido. El error relativo macro bajó de 28,59 % a 25,80 %; el mayor beneficio se concentró en un recorrido y los otros dos empeoraron en error relativo. Las tres sesiones ya se habían usado en investigación. [Resultados por sesión](boost_transfer/RESULTS.json)

En tres recorridos de CODa de la Universidad de Texas se aplicaron los mismos pesos a las cajas de un robot de campus. Las cajas 2D proceden de proyectar cuboides anotados y el TTC de referencia se derivó de la evolución futura de la distancia radial. Sobre las 26.367 consultas elegibles, el error absoluto bajó de 8,54 a 7,97 s y el error relativo macro por recorrido de 62,18 % a 54,77 %. Los tres recorridos mejoraron en promedio, pero la mediana del error relativo subió de 41,62 % a 47,06 %. El resultado describe objetos visibles con historia suficiente; no es una evaluación del detector ni una métrica oficial de CODa. [Cohorte, denominadores y límites](coda_transfer/REPORT.md) · [Dataset original](https://amrl.cs.utexas.edu/coda/)

## Integridad

El cargador histórico del piloto materializó en memoria cajas y etiquetas de ocho secuencias reservadas. Las predicciones se habían sellado y solo se computaron métricas para el piloto previsto. El cargador corregido restringe las lecturas antes de materializar las etiquetas. Una afirmación de evaluación ciega exige otra cohorte o el test privado del organizador. [Errata del piloto](detector/track_followup/ERRATA_20261129.md) · [Cambio de estado de WP8](handoff/WP8_CABEZAS_Y_EVALUACION_FINAL.md)

## Reproducción

Desde la raíz del repositorio, con el entorno del proyecto instalado y los artefactos derivados restaurados, este comando recalcula el contraste RGB en un directorio distinto de la evidencia sellada.

```sh
uv run python -m operational.agreement_blend.evaluate --protocol docs/sota_20261121/agreement_blend/PROTOCOL.json --protocol-sha256 7d1bc531a5603e5c676327241259c17da4fcfa959a6f6774453c986d1886c965 --aligned-dev32 docs/sota_20261121/boost_rgb_blend/PREDICTIONS.npz --truth-dev32 docs/sota_20261121/scale_consistency/PREDICTIONS.npz --output-dir artifacts/reproduction/agreement_blend
```

Los pesos de la calibración isotónica se guardan en JSON. Para aplicarlos a nuevos TTC del detector basta interpolar en los umbrales de la cabeza elegida. Las predicciones por fila, los modelos dependientes del hardware de entrenamiento y los recibos tienen rutas de restauración y huellas SHA-256 en el archivo de evidencias local. [Uso del calibrador](detector_calibration/MODEL_USAGE.md) · [Recuperación de artefactos](storage/EVIDENCE_20261129_RECOVERY.md)

## Comparación directa con la arquitectura S7

La reconstrucción de las cinco particiones de S7 produce una predicción fuera de muestra por cada una de las 69.448 consultas de desarrollo. Aplicar la regla de concordancia al control de una sola semilla redujo el Overall MiD de 41,2370 a 40,4872. La diferencia fue −0,7498 (IC 95 % por secuencia −1,1604 a −0,3351). El MAE bajó de 1,41285 a 1,38418 s y ambos métodos emitieron todas las predicciones. La banda crítica mejoró de 51,1045 a 49,6889 MiD y la corta empeoró de 30,1898 a 30,3051. La medición de desarrollo emplea pistas suministradas y un conjunto de secuencias distinto de las doce privadas del envío oficial de 23,47238. [Resultados por banda y reconstrucción](agreement_blend/s7/RESULTS.json)

## Réplica externa y límite del detector RGB

La réplica CODa fijó doce recorridos de diez jornadas distintas de la jornada del piloto. En 17.211 consultas con referencia válida, el error relativo medio por jornada pasó de 65,28 % a 60,77 %. La diferencia fue −4,51 puntos porcentuales [−7,70, −0,91]. El MAE por jornada pasó de 12,55 a 12,15 s, con una diferencia de −0,40 s [−1,23, +0,51]. Falló el criterio conjunto preespecificado. Entre los 15.199 objetos en aproximación, el MAE aumentó de 8,94 a 9,33 s. Es una limitación importante para la aplicación prevista. [Réplica y desgloses](coda_transfer/replication/REPORT.md)

En el primer panel, ampliar de 32 a 50 las propuestas RGB por fotograma subió el número de objetos localizados de 146 a 149 de 226. El número con TTC válido siguió en 145: se ganaron cuatro y se perdieron otros cuatro. Aun con emparejamiento óptimo, 77 referencias quedaron fuera del alcance de las 50 propuestas almacenadas. [Techo de localización y coste](coverage226/REPORT.md)

## Repetición temporal con el detector RGB

Un segundo clip en cada uno de los mismos veinte recorridos aportó 264 observaciones. Ambos seguidores localizaron 150. El seguidor persistente emitió TTC en 143 frente a 51 del original y redujo los cambios de identidad de 91 a 42 entre 120 pares adyacentes. La calibración primaria redujo el MAE de 6,80 a 4,20 s en los mismos 143 casos. Frente a la mediana constante de 5,44 s, la diferencia fue −1,24 s [−2,46, +0,27]; falló el criterio conjunto. La cabeza robusta secundaria sí superó ambos comparadores. [Seguimiento temporal](detector/track_followup_dev20_temporal/RAW_REPORT.md) · [Calibración congelada](detector_calibration/temporal_followup/REPORT.md) · [Figura de ambos paneles](detector_calibration/temporal_panels.png)

## Detección autónoma a partir de eventos

El detector compacto se entrenó con 2.400 ventanas de doce recorridos, usando sólo anotaciones de cajas. Sobre veinte recorridos de desarrollo diferentes, el productor de TTC que se cronometró en la RTX 5070 Ti localizó 169/226 y emitió 157 TTC válidos. En tres procesos distintos se midieron 11,79, 11,16 y 8,66 ms p95 desde el paquete de eventos residente en memoria hasta el JSON final, con salidas idénticas. Con la lectura HDF5 incluida, los p95 fueron 107,86, 84,62 y 53,57 ms. El MAE fue 4,36 s en esos 157 casos. La referencia RGB persistente alcanzó 145/226 y 3,21 s sobre su propio soporte. [Cobertura ligada al emisor](event_detector226/ONLINE_COVERAGE.json) · [Latencia y tres repeticiones](event_detector226/LATENCY_REPORT.md) · [Pesos, cachés y procedencia](event_detector226/TRAINING_RECEIPT.json)

Con 32 propuestas por modalidad, 41 referencias podían localizarse únicamente con eventos y 18 únicamente con RGB. La unión de todas las propuestas disponibles (50 RGB y 32 de eventos), con asignación óptima contra referencia, alcanzó 189/226. Otras 37 referencias carecían de una propuesta válida de cualquiera de los dos detectores. Este techo de localización permite distinguir los objetos que podrían recuperarse cambiando la selección de propuestas de los que requieren mejorar el detector. [Complementariedad por referencia y tamaño](coverage226/COMPLEMENTARITY.md)

Con un presupuesto fijo de 32 propuestas por fotograma, la combinación de hasta 24 propuestas RGB y ocho adicionales de eventos localizó 180/226 y emitió TTC para 166/226. Su control RGB con la misma asignación de clase emitió 144: ganó 31 observaciones y perdió nueve. Sobre las 135 observaciones comunes, el MAE aumentó 0,165 s (IC 95 % −0,284 a +0,645). El MAE del híbrido en sus 166 observaciones fue 3,917 s. La inferencia RGB del híbrido añade un coste que no está en las mediciones del productor autónomo de eventos. [Comparación de los tres brazos y soporte común](event_detector226/REPORT.md)
