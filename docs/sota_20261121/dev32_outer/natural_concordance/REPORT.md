# Concordancia en panel V de distribución temporal natural

Se regeneró el entrenamiento reducido `mixed_clean` en cinco pliegues estrictos por
recorrido. P y H conservaron exactamente los tokens del panel previo; sólo cambió V.
Dentro de cada recorrido V se hizo muestreo sistemático por tiempo, sin condicionar por
T2/T3, longitud de historial, target o predicción. El panel contiene 60 T2 y 1.220 T3
(4,6875 % T2), con historias L1–L5; el censo label-free dev32 tiene 4,527128 % T2.

Los cinco checkpoints y predicciones ciegas se persistieron y verificaron antes de abrir
ninguna etiqueta V. Después, un scorer único abrió los targets por pushdown exacto. No se
accedió a Test12 ni a las ocho secuencias de reserva.

En 1.280 consultas y 32 recorridos, el control obtuvo **292,7173 MiD** y la regla de
concordancia **289,0931 MiD**. La diferencia fue **−3,6242 MiD**, IC95 % por recorrido
**[−5,6025, −1,6596]**. El MAE bajó de 9,5075 s a 9,4382 s: diferencia **−0,0693 s**,
IC95 % **[−0,1022, −0,0408]**. Hubo 577 activaciones y cero fallos o MiD inválidos.
El gate conjunto preexistente pasa.

La estandarización descriptiva al censo de consultas dio ΔMiD **−3,4895**
[−5,6777, −1,4371] y ΔMAE **−0,0637 s** [−0,0965, −0,0350]. La calibración adicional
T2/T3 al 4,527128 % produjo prácticamente el mismo resultado. Esto no sustituye una
inferencia exacta sobre las 69.448 consultas.

La mejora fue negativa en MiD en los cinco folds; 28/32 recorridos mejoraron el MiD medio
por fila y 27/32 mejoraron MAE. El resumen conserva resultados por fold, por recorrido y
leave-one-sequence-out. Los pesos no se reclaman deterministas bit a bit en CUDA; los
hashes identifican exactamente esta ejecución. El [resumen numérico completo](SUMMARY.json)
queda enlazado en este directorio y es byte a byte idéntico al resumen del agregado.

## Nota de lineage

Después de abrir V se añadieron guardas de hash y formato a scorer/agregador, y se
corrigió una duplicación de `sequence_id` que impedía persistir el NPZ. Estas revisiones
no cambiaron fórmulas ni resultados, y un replay independiente reprodujo todas las cifras
y el gate. Los hashes originales se restauraron en `PRE_FIT_LINEAGE.json`; los hashes
ejecutados y la cronología están separados en `POST_SCORE_LINEAGE_AMENDMENT.json`. El
sello pre-V no dispone de una prueba temporal externa e inmutable y no se presenta como tal.
