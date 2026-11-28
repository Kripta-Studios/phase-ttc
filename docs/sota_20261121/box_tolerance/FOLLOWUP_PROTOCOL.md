# Protocolo prospectivo — follow-up exploratorio de suavizado causal

Estado: **cerrado antes de calcular las métricas del follow-up**. Fecha: 2026-11-28.

## Hipótesis única

El ruido independiente de escala daña la pendiente temporal. Un EMA causal, fijo y sin
ajuste, de log-ancho y log-alto reducirá el error de `GEO_LEARNED` con jitter de escala del
5 % sin degradar materialmente la condición limpia.

## Población y reserva

- Desarrollo: las 32 identidades exactas de `docs/sota_20261121/detector/PARTITION.json`.
- Reserva no observada: las ocho `sealed_sequence_ids` del mismo manifest, dispersas entre
  los cinco pliegues. El runner comprueba igualdad exacta del set de desarrollo, intersección
  cero y lee los parquets filtrados por identidad; falla si una identidad sellada entra en
  datos, métricas o predicciones nuevas.
- Cabezas: estados exteriores congelados semilla 7 de `matched_outer`, usando para cada fila
  la cabeza que excluyó su bloque. Esas cabezas históricas se ajustaron con los otros cuatro
  bloques y, para las filas de desarrollo, pueden haber visto secuencias ahora selladas. Por
  ello el ensayo es exploratorio de ingeniería, no una validación de la reserva ni una
  estimación independiente para WP7/WP8.
- No se usa FCWD, Test12 ni GPU. CPU con 2 hilos.

## Brazo y controles fijados

Intervención: para cada pista, ordenar los fotogramas ya disponibles y aplicar por separado
a log-ancho y log-alto:

```text
ema_0 = log(size_0)
ema_t = 0.35 * log(size_t) + 0.65 * ema_(t-1)
```

Se reconstruye cada caja con el centro observado del mismo fotograma, el tamaño suavizado y
recorte al sensor. No se usa información futura, TTC, máscaras ni RGB. α=0,35 queda fijo; no
se barrerán valores.

Cuatro condiciones, todas sobre las mismas 32 secuencias:

1. limpio, sin filtro;
2. limpio, EMA causal;
3. jitter independiente 5 %, semilla 20261128, sin filtro;
4. el mismo jitter 5 %, EMA causal.

Los cuatro brazos se reconstruyen sobre la población filtrada. No se abre ninguna fila de las
ocho identidades selladas.

## Corrección prospectiva de población

La primera redacción identificó erróneamente B4 como la reserva. Antes de ejecutar el runner o
calcular métricas se comprobó el manifest WP7: las ocho identidades selladas se eligieron por
hash y están dispersas por los cinco pliegues. Esta versión sustituye B0–B3 por los sets exactos
del manifest. No se observó ningún resultado bajo la población incorrecta.

## Métrica y regla previa

- Primaria: Overall MiD oficial.
- Contrastes pareados por fila: EMA menos sin filtro, en limpio y jitter 5 %.
- IC 95 %: 10.000 remuestreos de las 32 secuencias completas, semilla 20261128.
- Éxito solo si se cumplen ambas condiciones:
  1. jitter 5 %: mejora puntual ≥20 MiD y extremo superior del IC 95 % de Δ < 0;
  2. limpio: degradación puntual ≤3 MiD.

También se informan IoU de caja actual, MAE en segundos y error relativo, sin usarlos para
seleccionar. Un resultado negativo se conserva. No se cambia WP6 y no se toca la reserva.

## Entregables

`FOLLOWUP_RESULTS.json`, `FOLLOWUP_REPORT.md` y artefactos bajo
`artifacts/sota_20261121/box_tolerance/followup/`.
