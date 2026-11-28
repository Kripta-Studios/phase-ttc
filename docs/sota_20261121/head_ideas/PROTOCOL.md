# Protocolo prerregistrado · WP3 promedio de semillas

Estado: **cerrado antes de calcular puntuaciones o contrastes de este experimento** el
28 de noviembre de 2026. El código puede inspeccionar esquemas y huellas antes de la
medición, pero ninguna elección de brazo, población o regla se cambiará tras ver el
resultado. No se usa FCWD ni Test12.

## Pregunta y alcance focalizado

¿Promediar en espacio TTC las tres predicciones fuera de pliegue ya disponibles de
`RGB_ROBUST_CS` (semillas 7, 13 y 21) reduce el Overall MiD frente a usar solo la
semilla 7, sin empeorar de forma concluyente ninguna banda?

Este paquete prueba exclusivamente la hipótesis 5 de
`docs/sota_20261121/handoff/WP3_IDEAS_DE_MODELO.md`. No entrena cabezas, no ajusta
pesos, no prueba combinaciones ponderadas, medianas, recortes, puertas ni subconjuntos
de semillas. `RGB_ROBUST_CS` es la base cerrada porque es el brazo OOF con menor
Overall publicado antes de este protocolo (38,86). La semilla 7 es el comparador
primario porque es la semilla histórica de producción, no porque se haya observado su
resultado en esta comparación.

## Datos y brazos

- Población: las mismas 88.744 consultas TRAIN40, cinco bloques completos de ocho
  secuencias, de `artifacts/sota_20261118/geometry/work/train_inputs.npz`.
- Predicciones: los 15 ficheros OOF preexistentes
  `artifacts/sota_20261118/saturation_scale/work/jobs/RGB_ROBUST_CS__F{0..4}__S{7,13,21}.npz`.
- `SINGLE_S7` (base): TTC OOF de la semilla 7.
- `MEAN_S7_S13_S21` (candidato): media aritmética fila a fila de los tres TTC OOF.
- No se reentrena ni se usa el objetivo para construir ninguna predicción.
- Se exigirá cobertura exacta una vez por fila y por semilla, identidad de filas,
  pliegues y tokens con la población, y valores finitos.

## Población de decisión y controles

La decisión usa `NOSAT`, las 88.698 filas que no son las 46 filas saturadas reales.
La máscara SAT se toma del campo `sat` de
`artifacts/sota_20261118/geometry_robust/work/robust_work.npz`, mediante el contrato
publicado de `operational.geometry_robust.robust.raw_r_column`. Las 46 filas `SAT` se
puntúan y remuestrean por separado, pero no pueden hacer pasar o fallar el brazo.

Controles cerrados:

1. Reproducir, con tolerancia menor de 0,1 MiD, el 38,86 publicado como media de los
   tres Overall individuales en `RGB_ROBUST_CS` sobre `ALL`.
2. Informar `ALL`, `NOSAT` y `SAT` para cada semilla individual y para el candidato.
3. Informar el contraste del candidato frente a cada semilla 13 y 21 como
   **descriptivo**. No cambia el veredicto.
4. Informar el contraste primario por las cuatro bandas `c`, `s`, `l`, `n`.
5. Informar cuántas secuencias tienen menor media de MiD con el candidato que con la
   base. Es descriptivo y no sustituye al remuestreo.

Hay **una comparación confirmatoria** (`MEAN_S7_S13_S21 − SINGLE_S7` en `NOSAT`) y
dos comparaciones descriptivas adicionales frente a semillas individuales. No se
interpretará como hallazgo ningún intervalo descriptivo aislado.

## Métrica e intervalos

- MiD oficial por fila y bandas del objetivo según
  `operational.phase_geometry.metrics`.
- Overall = `0,5 MiDc + 0,3 MiDs + 0,1 MiDl + 0,1 MiDn`; en un estrato se
  renormalizan los pesos de las bandas presentes con el contrato ya publicado.
- Diferencia siempre `candidato − comparador`; menor es mejor.
- IC 95 % percentil pareado con 10.000 remuestreos de las secuencias completas,
  `numpy.random.default_rng(20261128)`. En cada réplica se incluyen todas las filas de
  cada secuencia extraída y se calcula de nuevo el Overall por banda.
- El mismo tensor de sorteos se usa para todos los contrastes y estratos.

## Regla de decisión

El brazo **PASA** si, simultáneamente:

1. el extremo superior del IC 95 % de la diferencia Overall primaria en `NOSAT` es
   menor que cero; y
2. ninguna banda empeora con un IC que excluye cero, es decir, no existe banda cuyo
   extremo inferior sea mayor que cero.

En cualquier otro caso el resultado es **NO PASA** y se informa como negativo. Las
filas `SAT`, `ALL`, los contrastes frente a semillas 13/21 y el recuento por secuencia
no intervienen en esta regla.

## Integridad, artefactos y reproducción

El evaluador escribirá `RESULTS.json`, `REPORT.md` y un parquet de predicciones OOF
con token, secuencia, pliegue, tres predicciones individuales, base y candidato. El
informe incluirá SHA-256 del protocolo, de cada fuente y del parquet. El código y las
pruebas viven exclusivamente en `operational/head_ideas/` y
`tests/unit/test_head_ideas_*.py`. La ejecución limita BLAS/OpenMP a dos hilos.

Limitación previa: para este brazo con RGB los productores de características vieron
las secuencias evaluadas; solo la cabeza es fuera de pliegue. TRAIN40 es desarrollo
expuesto y este experimento no confirma generalización ni justifica un envío al test.
