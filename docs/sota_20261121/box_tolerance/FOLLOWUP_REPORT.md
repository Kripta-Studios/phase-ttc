# Follow-up exploratorio — EMA causal de tamaño

## Veredicto: FALLO

El EMA causal prefijado (α=0,35) redujo el error bajo jitter 5 %, pero no alcanzó la mejora mínima de 20 MiD y degradó gravemente el brazo limpio. No debe promoverse.

| Condición | Overall MiD [IC 95 %] | IoU media | MAE s |
|---|---:|---:|---:|
| limpio, control | 46.28 [44.34, 48.17] | 1.00 | 2.22 |
| limpio, EMA | 98.74 [90.68, 106.50] | 0.92 | 3.23 |
| jitter 5 %, control | 137.45 [132.58, 142.13] | 0.93 | 7.38 |
| jitter 5 %, EMA | 119.90 [112.36, 127.18] | 0.92 | 5.03 |

## Contrastes prerregistrados (EMA menos control)

- Limpio: 52.46 MiD [45.76, 58.86].
- Jitter 5 %: -17.55 MiD [-21.80, -13.33].

La mejora bajo jitter es estadísticamente direccional (IC completamente negativo), pero de 17,55 MiD, inferior a los 20 exigidos. En limpio la degradación es 52,46 MiD, muy por encima del máximo +3. La hipótesis conjunta falla.

## Alcance e integridad de la reserva

Se evaluaron 69,448 filas de las 32 identidades exactas de desarrollo de `detector/PARTITION.json`. Intersección con las ocho identidades selladas: 0; filas o datos sellados leídos: ninguno.

Las cabezas OOF congeladas pueden haber visto durante su ajuste histórico secuencias que ahora están selladas. Por ello este resultado solo guía ingeniería y no valida WP7/WP8 ni generalización externa. No se usó FCWD, Test12 ni GPU.

Protocolo SHA-256 `b3285751839bf5d407228b93d28714c082cd6767d221f11e2bb7330847ec0cb2`; partición SHA-256 `aec49789dc372d5368aef6f7a974bacd83583bb519456637813d7d6e8ea952c9`.
