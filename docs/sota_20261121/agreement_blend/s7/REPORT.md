# Comparación directa S7 · filtro de concordancia

## Resultado

El filtro congelado **PASA** su criterio primario en las 69.448 consultas dev32:
frente a `RGB_GEO_BAND` semilla 7 reduce Overall MiD en **0,750**
(Δ candidato − S7 = **−0,750**, IC95 pareado por secuencia
**[−1,160, −0,335]**) y MAE en **0,0287 s**
(**[−0,0366, −0,0210]**). Hay cobertura exacta y cero fallos o MiD inválidos.

Esto es la comparación local más próxima al modelo históricamente enviado, pero sigue siendo
un **proxy head-OOF**. Sólo la cabeza excluye el bloque evaluado; los productores RGB/evento
congelados pueden haber visto sus secuencias. No es Test12, no permite inferir un nuevo score
oficial y no demuestra que 23,47 vaya a bajar de 23.

## Brazos y activación

| Brazo | Overall MiD | MAE (s) | Fallos |
|---|---:|---:|---:|
| S7 exacto | 41,2370 | 1,41285 | 0 |
| Concordancia S7 | 40,4872 | 1,38418 | 0 |
| Blend 75/25 sin filtro (descriptivo) | 40,5160 | 1,56547 | 0 |

La regla activa el blend en **66.339/69.448** consultas (95,52 %) y devuelve S7 en 3.109.
No se probaron otros pesos, razones ni puertas.

| Banda | Filas | Activadas | Δ MiD [IC95] | Δ MAE s [IC95] |
|---|---:|---:|---:|---:|
| c | 8.115 | 8.093 | −1,416 [−2,044, −0,745] | −0,0084 [−0,0122, −0,0048] |
| s | 19.836 | 19.699 | +0,115 [−0,204, +0,390] | −0,0058 [−0,0119, −0,0003] |
| l | 14.037 | 13.539 | −0,163 [−0,668, +0,252] | −0,0633 [−0,0819, −0,0461] |
| n | 27.460 | 25.008 | −0,603 [−0,935, −0,311] | −0,0334 [−0,0446, −0,0224] |

## Objetivo MiD oficial <23

El punto dev32 supera la mejora aritmética de 0,472 necesaria para mover el ancla pública
23,47 por debajo de 23, pero su mejora conservadora es sólo 0,335. Por tanto:

- supera **puntualmente** 0,472;
- **no** supera robustamente 0,472;
- no supera el gate subrogado más exigente `IC95 superior < −0,5`;
- tampoco el gate histórico `IC95 superior < −3`.

No se prepara paquete candidato: esta medición no abrió Test12 ni contactó CodaBench.

## Proveniencia y paridad

Se reconstruyó S7 desde los cinco artefactos por fold cuyos hashes coinciden con el registro
histórico. De TRAIN40 sólo se materializaron `sample_token`, `group_id` y `fold`; se abrieron
**cero** features y **cero** etiquetas de las ocho secuencias reservadas. Cada fila dev32 quedó
cubierta exactamente una vez.

El scorer oficial fijado (`f3bbf089…2dce`) se ejecutó sobre control, candidato y brazo
descriptivo. La diferencia máxima frente al cálculo vectorizado fue `7,11e-15`.

Los pesos RGB de la evaluación previa de este estudio eran un promedio de tres semillas; este
informe los sustituye por el **S7 exacto** y no los confunde con él.

## Corrector residual propuesto

La auditoría de viabilidad está en [RESIDUAL_FEASIBILITY.md](RESIDUAL_FEASIBILITY.md). No se
entrenó ese corrector porque faltan estados S7 por fold reutilizables para producir meta-train y
meta-eval con la misma ascendencia; hacerlo ahora exigiría abrir/reentrenar con TRAIN40, incluida
la cohorte reservada, contra el alcance de esta medición.

Como línea independiente permitida se ejecutó además un estimador robusto de fase basado sólo
en geometría dev32 con anidación estricta. [No pasó](geometry_phase/REPORT.md): Δ MiD −0,197
con IC95 [−0,626, +0,241] y empeoró MAE en +0,1053 s. La receta quedó cerrada y no se ajustó.

