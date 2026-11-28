# WP5 · Cadencia del productor RGB congelado

Informe generado desde la traza por `python -m operational.latency_winner.report`.
Protocolo previo SHA-256: `ca9230dec2d7ec8dba5be020d9ecbbdd855ff2430cfe4b0bd55a9785c0e7bb79`. 
Traza comprimida SHA-256: `d3edb47090886260fc8d1367821262c5f69fed0b1f3153b24e36c765ec4f967e`.

## Estado de la campaña

**Medición completa bajo host compartido; no demuestra GPU dedicada.**

## Trazas observadas

| brazo | n | mediana ms | p95 | p99 | máx. | ≥20 ms | 1.ª tras reposo | mediana mitad inicial/final | tardanza p95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 10hz | 600 | 15.452 | 23.144 | 29.832 | 35.264 | 89 | 16.470 | 15.180/15.758 | 0.002 |
| 50hz | 600 | 67.731 | 82.448 | 95.834 | 167.930 | 600 | 72.104 | 68.851/67.031 | 28142.664 |
| consecutive | 600 | 65.314 | 80.619 | 100.060 | 145.135 | 600 | 71.162 | 62.181/68.386 | 0.000 |

Las comparaciones son descriptivas y no separan por sí solas temperatura, relojes y planificación de WDDM.
En esta ejecución `10hz` fue el brazo de menor mediana. Frente a él, `50hz` multiplicó la mediana por 4.38× y `consecutive` por 4.23×. La telemetría alcanzó 85–89 °C en los brazos densos; el diseño no permite separar temperatura, potencia, WDDM y planificación del host.

## Paridad

Paridad grafo↔eager en 12 consultas (una por secuencia) y paridad entre brazos sobre todas las salidas. Máximo absoluto entre brazos: `0`; tolerancia `1e-6`; resultado: **pasa**.

## Telemetría e interferencia

- `10hz`: antes del reposo 78 / 2745 MHz / uso 13 %; tras reposo 74 / 247 MHz / uso 1 %; tras brazo 77 / 1830 MHz / uso 7 %.
- `50hz`: antes del reposo 77 / 1830 MHz / uso 7 %; tras reposo 79 / 2542 MHz / uso 7 %; tras brazo 85 / 2647 MHz / uso 6 %.
- `consecutive`: antes del reposo 85 / 2242 MHz / uso 10 %; tras reposo 79 / 780 MHz / uso 4 %; tras brazo 89 / 2655 MHz / uso 34 %.

El escritorio Windows/WDDM permaneció activo. Los inventarios de procesos y las muestras puntuales están completos en `RESULTS.json`; no garantizan ausencia de interferencia entre muestras. La carga CUDA ajena observada antes del smoke había terminado antes de esta campaña, pero la exclusividad sólo se comprobó en puntos discretos. Por ello las conclusiones son descriptivas de este host y no se atribuye una GPU dedicada.

El orden de brazos fue fijo (`10hz` → `50hz` → `consecutive`), por lo que puede haber arrastre térmico pese a los reposos. Otros procesos del host siguieron activos; las muestras de CPU tras brazo abarcaron del 24,3 % al 68,1 %. No se aleatorizó el orden ni se repitió la campaña para estimar variabilidad entre ejecuciones.

## Alcance y decisión WP5

Se midieron H2D, los tres productores congelados y la sincronización CUDA. Se excluyeron disco, PNG, recorte/normalización, `R_CTX`, geometría, cabeza TTC, cola, detector, tracker y sensor. No hubo actualización de pesos ni lectura de targets.

Esta campaña no activa la regla de precisión ±0,3 MiD porque no hay optimización ni modelo nuevo. La paridad numérica sí pasa. El productor aislado no satisface ni el criterio estricto de máximo <20 ms (máximo de 35,264 ms incluso a 10 Hz) ni capacidad a 50 Hz en este host. Esto no completa el gate WP5: aún exige extremo a extremo y >99,9 % de 24.000 ofertas del servicio completo. No se afirma operación en tiempo real.

## Reproducción

Con el Python CUDA del worktree de integración, `PYTHONPATH=<repo>;<repo>/src`, `OMP_NUM_THREADS=2`, `MKL_NUM_THREADS=2`, `OPENBLAS_NUM_THREADS=2`, y las variables `PHASE_TTC_GARLTTC_DATASET` y `PHASE_TTC_EAP_RAW_ROOT`:

```text
python -m operational.latency_winner.run --out artifacts/sota_20261121/latency_winner/run
python -m operational.latency_winner.report --run artifacts/sota_20261121/latency_winner/run --docs docs/sota_20261121/latency_winner
```
