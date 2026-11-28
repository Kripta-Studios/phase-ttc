# WP5 · Diagnóstico prospectivo de latencia del productor RGB

Fecha de fijación: 2026-11-28. Este protocolo se escribe antes de crear o leer las
medidas de esta campaña. El código y las salidas vivirán respectivamente en
`operational/latency_winner/` y `artifacts/sota_20261121/latency_winner/`.

## Pregunta

¿La diferencia histórica entre aproximadamente 11 ms y 21,5 ms del bloque
`R_A5 + R_C2F + PAIR_R` se asocia con la cadencia y el estado operativo de la GPU
cuando se usan las mismas consultas reales y los mismos pesos congelados?

Esta campaña es un diagnóstico del cuello de botella. No es todavía el ensayo de
24.000 ofertas del servicio completo y no prueba el plazo de extremo a extremo.

## Modelo, población y entradas

- Rama RGB publicada y congelada cargada mediante `verified_upstream_paths`, sin
  entrenamiento ni cambio de pesos.
- Camino `ProducerRuntime(..., graphs=True)`, lote 1, FP32, TF32 desactivado,
  `cudnn.benchmark=False`, dos hilos PyTorch/OMP/MKL.
- Las 600 consultas reales ya fijadas por `operational.variant_latency.sampling`:
  50 consultas de cada una de 12 secuencias de TRAIN40, semilla 20261119. No se
  leerá ningún target.
- Para cada consulta se usa su observación RGB causal más reciente. Lectura PNG,
  recorte y normalización quedan fuera del reloj y se hacen antes de cada brazo.
  Los tensores host resultantes se mantienen en RAM; no se escribe una caché.
- Se verifica la identidad SHA-256 de los checkpoints y de la población en el
  recibo de ejecución.

## Brazos y orden

Se ejecutan secuencialmente sobre la misma GPU y las mismas 600 consultas, en el
orden fijo `10 Hz`, `50 Hz`, `consecutive`:

1. `10hz`: comienzos programados cada 100 ms.
2. `50hz`: comienzos programados cada 20 ms.
3. `consecutive`: la siguiente consulta comienza al terminar la anterior.

Antes de cada brazo hay 60 s sin trabajo CUDA del proceso. Se registra telemetría
antes y después del reposo; la primera llamada posterior se informa como
`post_idle_first` y no entra en la distribución. Siguen diez llamadas de
calentamiento, excluidas, y las 600 medidas. Para los brazos programados, si el
host llega tarde no se omite ni reprograma ninguna consulta: se registra la
tardanza. El orden de las 600 consultas es el mismo y determinista en los tres
brazos.

La expresión «tras reposo» describe el procedimiento y no implica una GPU
físicamente fría. Temperatura, relojes, potencia, memoria y uso se registran. El
escritorio Windows permanece activo; se inventarían condiciones si se afirmara
aislamiento del sistema operativo.

## Reloj y métricas

Cada medida comprende solamente H2D + `R_A5 + R_C2F + PAIR_R` + sincronización
CUDA. Se usa `time.perf_counter_ns`; no se insertan sincronizaciones intermedias.
Se guardan todas las observaciones, sin eliminar atípicos.

Por brazo: n, mediana, media, p95, p99, máximo, primera llamada tras reposo,
recuento `>=20 ms`, tardanza de planificación y telemetría. Los cuantiles son
lineales. También se comparan mitades temprana/tardía para describir deriva
térmica; no se interpreta como intervalo estadístico.

## Paridad y fallos cerrados

- Antes de medir, 12 consultas (una por secuencia) se ejecutan con grafos y eager.
  Se exige máximo absoluto `<=1e-6` tanto en los 17 campos como en los expertos.
- Durante los tres brazos se guarda una huella numérica de cada salida. Para una
  misma consulta, grafo y pesos, se exige igualdad entre brazos con máximo
  absoluto `<=1e-6`.
- Cualquier tensor no finito, cambio de pesos/población, menos de 600 consultas,
  o proceso CUDA ajeno identificable invalida la atribución.
- Los procesos gráficos WDDM, memoria y uso de GPU de fondo se conservan como
  interferencia declarada. Si la utilización al final del reposo no es 0 %, el
  resultado sigue siendo descriptivo de este host compartido, pero no se usará
  para afirmar aislamiento térmico.

## Regla de lectura

No hay selección de modelo ni regla de precisión en este diagnóstico, porque no
se modifica la aritmética. La discrepancia se considerará reproducida sólo si los
intervalos descriptivos de los brazos separan materialmente los dos regímenes;
en caso contrario se informará el resultado negativo. Que el productor quede por
debajo de 20 ms no implica que la variante completa cumpla el plazo: para ello
siguen siendo necesarios el máximo extremo a extremo <20 ms y el servicio de
24.000 ofertas >99,9 % definidos en WP5.

## Entregables y límites

`RESULTS.json`, `REPORT.md`, `records.jsonl`, `run.json` y sus SHA-256. No se usa
la expresión «tiempo real». No se incluye cámara, detector, tracker, cola,
geometría, refinador `R_CTX` ni cabeza TTC. TRAIN40 es desarrollo ya expuesto.
