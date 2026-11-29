# Seguimiento exploratorio: blend condicionado por concordancia

## Resultado

La hipótesis **pasa el criterio congelado** en las 32 secuencias dev ya observadas. El
único filtro activa el blend en fase 75/25 cuando RGB y boost tienen el mismo signo y
la razón entre la mayor y la menor magnitud es como máximo 2; en cualquier otro caso
conserva RGB.

| Medida | RGB (único control) | Candidato filtrado | Blend 75/25 sin filtro (descriptivo) | Δ candidato−RGB | IC 95 % pareado |
|---|---:|---:|---:|---:|---:|
| Overall MiD | 40,6735 | 40,2205 | 40,2065 | −0,4530 | [−0,8470, −0,0612] |
| MAE (s) | 1,2593 | 1,2337 | 1,4965 | −0,0256 | [−0,0333, −0,0182] |
| Fallos | 0 | 0 | 0 | 0 | — |
| MiD inválidos | 0 | 0 | 0 | 0 | — |

Ambos extremos superiores del IC 95 % son inferiores a cero y no hay fallos. El
blend se activó en **66.491 de 69.448 consultas (95,742 %)**; 2.957 consultas usaron
el fallback RGB. No se probaron otras razones, pesos, espacios de mezcla ni reglas.

## Errores por banda oficial

| Banda | Activadas / filas | MiD RGB | MiD filtrado | Δ MiD (IC 95 %) | MAE RGB (s) | MAE filtrado (s) | Δ MAE (IC 95 %) |
|---|---:|---:|---:|---:|---:|---:|---:|
| c | 8.091 / 8.115 | 49,9004 | 48,9380 | −0,9624 [−1,5498, −0,3593] | 0,2532 | 0,2465 | −0,0067 [−0,0103, −0,0034] |
| s | 19.705 / 19.836 | 30,0495 | 30,3096 | +0,2601 [−0,0476, +0,5315] | 0,6484 | 0,6446 | −0,0037 [−0,0097, +0,0018] |
| l | 13.567 / 14.037 | 34,1786 | 34,1029 | −0,0756 [−0,5694, +0,3326] | 1,8189 | 1,7594 | −0,0595 [−0,0773, −0,0431] |
| n | 25.128 / 27.460 | 32,9059 | 32,4834 | −0,4225 [−0,7434, −0,1283] | 1,7117 | 1,6822 | −0,0296 [−0,0405, −0,0189] |

La mejora conjunta no implica mejora significativa en cada banda: MiD en `s` y `l`,
y MAE en `s`, tienen intervalos que cruzan cero. El gate preregistrado era agregado,
no por banda.

## Paridad, población y alcance

- Población: 69.448 filas OOF, 32 secuencias y folds 0–4, con alineación exacta por
  token y secuencia. La fuente de targets utilizada contiene sólo dev32.
- Cohortes adicionales abiertas: **0**. No se abrió sealed8, Test12, FCWD ni otra
  cohorte.
- Bootstrap: 10.000 réplicas pareadas por secuencia completa, semilla 20261129.
- Paridad: el control RGB y el blend sin filtro reproducen sus anclas previamente
  contrastadas con el scorer oficial; la discrepancia máxima es
  `7,105427357601002e-15`, por debajo de la tolerancia `1e-12`. El candidato usa
  exactamente las mismas fórmulas oficiales de banda, MiD y Overall.

Este resultado es un **seguimiento independiente y exploratorio dentro del dev32 ya
observado**. Responde al problema concreto de la divergencia MiD/MAE del blend sin
filtro, pero no constituye confirmación externa, evaluación en reserva ni autorización
para atribuir generalización fuera de estas 32 secuencias.

## Punto de entrada operativo

`operational.agreement_blend.runtime.AgreementBlendRuntime` recarga el boost real
firmado, valida el orden de las diez features, firmas y tokens, y ofrece
`predict_batch(...)` y `stream(...).predict_one(...)`. Un boost no finito cae a RGB;
un RGB inválido, una firma distinta, features no finitas, tokens duplicados o un orden
distinto producen un error explícito.

La reproducción del filtro sobre las 69.448 filas OOF es **exacta bit a bit** tanto en
predicción como en activación (diferencia máxima 0). En CPU Windows, Python 3.11.15,
NumPy 2.4.6 y scikit-learn 1.9.0, cinco repeticiones del lote completo midieron una
mediana de 475,181 ms total; el filtro/fusión aislado añadió 4,198 ms para 69.448 filas.
En 50 repeticiones batch-1, la mediana total fue 5,605 ms y el filtro/fusión aislado
0,139 ms. Son medidas del punto de entrada con el boost recargado, no una latencia del
pipeline RGB completo.

La entrada RGB del estudio OOF es un **agregado de tres semillas**. No es el modelo S7
oficial y esta paridad no permite sustituir uno por otro. El runtime consume el RGB
actual que le entregue el llamador, pero no se preparó ni evaluó Test12 y no se publicó
ningún artefacto.

