# Medición técnica del `combined_event_ceiling`

## Admisibilidad

La inferencia es ciega a ground truth. Las dos redes pequeñas reciben el mismo
ráster causal de 40 ms. El selector conserva las 16 propuestas superiores del
detector congelado y añade hasta 16 del detector aumentado, rechazando solo
IoU ≥ 0,6 respecto a cajas **predichas** ya aceptadas. No hay asignación a
referencias, matching con GT ni selección por etiqueta.

El brazo sigue siendo **exploratorio**: fue prerregistrado como techo
diagnóstico, no como candidato confirmatorio, y el dev20/226 ya es un panel de
desarrollo expuesto. Su replay congelado localizó 182/226 objetos y emitió 171
TTC, pero esos valores no son validación externa.

## Cierre completo del mismo emisor local

Después del piloto se ejecutaron las 20 secuencias y los 320 ticks. El emisor
escribió 160 emisiones puntuables y un sello SHA-256 sin abrir referencias. Un
segundo proceso verificó el sello y solo entonces abrió una vez las 226
referencias. Cobertura y latencia pertenecen así al mismo productor graph local.

| Métrica | Resultado |
|---|---:|
| Localizados a IoU 0,5 | 181/226 |
| TTC válido | 171/226 |
| Error firmado calibrado | -0,118 s |
| MAE calibrado | 4,320 s |
| Propuestas en 160 ticks | 5.110 |

Los IC95 por bootstrap de secuencias completas fueron [-1,907, 1,996] s para
error firmado y [3,426, 5,300] s para MAE. El emisor local supera 157 TTC en
este panel, pero sigue siendo un resultado exploratorio de desarrollo expuesto.

| Frontera completa, 160 ticks | mediana | p95 | máximo |
|---|---:|---:|---:|
| paquete causal en RAM → TTC JSON | 22,12 ms | 38,71 ms | 43,49 ms |
| lectura HDF5 → TTC JSON | 160,84 ms | 330,23 ms | 585,41 ms |

Los p95 de fase diagnósticos fueron 5,75 ms para ráster, 3,52/2,31 ms para las
dos redes, 8,52 ms para combinar, 9,22 ms para tracking y 10,29 ms para la
cabeza. No se suman. El resultado no alcanza 20 ms p95.

Respecto al caché producido en RTX 4090, 20/5.110 propuestas divergieron más de
1 px (máximo 473,02 px). No se reutilizó su cobertura: el 181/171 y el MAE
anterior proceden exclusivamente de puntuar la salida local sellada.

## Optimización estrictamente equivalente

Una única corrida completa sustituyó los dos grafos independientes por un
grafo CUDA dual que copia el ráster una vez y ejecuta ambas redes. La fusión
Python se reemplazó por una tabla IoU vectorizada que mantiene exactamente el
orden secuencial de aceptación. La tabla vectorizada se comprobó primero sobre
las 320 parejas de propuestas cacheadas: 320/320 selecciones idénticas.

En los 160 ticks medidos, las 5.110 emisiones optimizadas fueron exactamente
iguales al baseline local sellado como objetos JSON: cero diferencias de caja,
disponibilidad o TTC. Por ello conserva legítimamente los 181/226 localizados,
171 TTC válidos y MAE 4,320 s sin volver a abrir referencias.

| Ruta desde paquete en RAM | mediana | p95 | máximo |
|---|---:|---:|---:|
| baseline local | 22,12 ms | 38,71 ms | 43,49 ms |
| grafo dual + fusión vectorial | 9,38 ms | 17,11 ms | 32,01 ms |

La ruta optimizada cumple 20 ms p95 en esta única corrida del panel completo.
No se ajustaron umbrales, pesos, presupuesto, tracker, cabeza ni calibración.
Sigue siendo optimización exploratoria sobre un panel de desarrollo expuesto,
no evidencia confirmatoria externa. El recibo está en
[`OPTIMIZATION_RECEIPT.json`](OPTIMIZATION_RECEIPT.json) y la medición sellada
en [`COMBINED_EVENT_OPTIMIZED_MEASUREMENT.json`](COMBINED_EVENT_OPTIMIZED_MEASUREMENT.json).

### Repetición en procesos nuevos

Sin cambios de código ni selección de repeticiones, se ejecutaron dos procesos
completos adicionales. Los tres conservaron igualdad exacta de campos y
estructuras JSON frente a las emisiones locales selladas; esta afirmación no
implica igualdad byte a byte entre archivos históricos.

| Proceso | mediana RAM→JSON | p95 RAM→JSON | máximo | p95 HDF5→JSON |
|---|---:|---:|---:|---:|
| inicial | 9,383 ms | 17,112 ms | 32,012 ms | 227,404 ms |
| repetición 2 | 5,668 ms | 8,710 ms | 9,939 ms | 99,065 ms |
| repetición 3 | 5,813 ms | 9,117 ms | 11,326 ms | 55,491 ms |

Se retienen los tres valores, incluidos sus máximos y la variación de I/O. Los
tres p95 desde paquete en RAM quedaron por debajo de 20 ms. Las repeticiones 2
y 3 comenzaron respectivamente con 9,18/11,35 GB y 8,97/10,48 GB de memoria
física/virtual libre; había 23 y 24 procesos Python. El primer preflight no fue
capturado. El equipo fue compartido y no se atribuye causalmente toda la mejora
al grafo dual o a la fusión, pues también variaron HDF5, tracker y carga del host.

## Piloto inicial de tres secuencias

Se midieron tres secuencias (`2Y46OkK3ff`, `5ilM1PX2vz`, `6WCDpro5rE`), cada
una con ocho ticks de calentamiento y ocho medidos: 24 observaciones completas,
lote uno, RTX 5070 Ti Laptop.

| Frontera por tick | mediana | p95 | máximo |
|---|---:|---:|---:|
| paquete causal en RAM → TTC JSON | 19,14 ms | 28,76 ms | 85,37 ms |
| lectura HDF5 → TTC JSON | 117,11 ms | 188,35 ms | 302,58 ms |

El p95 procede de los tiempos completos y no de sumar fases. Como diagnóstico,
los p95 de fase fueron 3,95 ms para el ráster compartido, 6,10 ms para la red
congelada, 3,61 ms para la aumentada, 5,23 ms para combinar, 5,06 ms para
tracking y 7,75 ms para la cabeza. No deben sumarse para reconstruir el total.

## Paridad y límite de cobertura

- 760 propuestas emparejadas en los 24 ticks; ningún desacuerdo de conteo.
- 758/760 cajas quedaron dentro de 1 px.
- Dos propuestas de un tick de `6WCDpro5rE` divergieron; máximo 69,13 px.
- La puerta online descartó tres propuestas degeneradas congeladas y ninguna
  del candidato durante los ticks medidos; la segunda red mantuvo el presupuesto
  combinado observado.
- Las emisiones conservaron el conteo, pero hubo 64 discordancias de
  disponibilidad TTC y una discrepancia máxima de 6,85 s frente al replay.

La sensibilidad del tracker amplificó las dos divergencias de propuestas. En
consecuencia, la cobertura congelada de 171/226 no se transfirió a priori al
productor cronometrado local. El pase completo posterior puntuó el productor
vivo y encontró 171 TTC, aunque no confirmó el objetivo <20 ms.

## Control sin grafo

Se repitió la misma población ejecutando ambas redes directamente sobre un
único tensor GPU (`direct_shared`). Produjo exactamente las mismas dos cajas
divergentes (máximo 69,13 px) y las mismas 64 discordancias TTC. Esto descarta
al grafo CUDA como causa: la discontinuidad está en la selección top-k ante
diferencias numéricas entre el productor sellado en RTX 4090/PyTorch 2.8 y la
réplica local RTX 5070 Ti/PyTorch 2.11. El control directo fue además más lento:
p95 58,52 ms desde el paquete y 241,66 ms desde HDF5.

Los tres pases posteriores usaron propuestas calculadas en vivo, con los mismos pesos y umbrales. En los tres procesos, las dos redes en un único grafo reprodujeron todos los campos emitidos por la referencia local. Los p95 desde el paquete en RAM fueron 17,11, 8,71 y 9,12 ms. [Recibo de las tres ejecuciones](OPTIMIZATION_RECEIPT.json) · [Distribuciones completas](REPLAY_LATENCY.png)

El artefacto auditable es
[`COMBINED_EVENT_MEASUREMENT.json`](COMBINED_EVENT_MEASUREMENT.json).
El control sin grafo está en
[`COMBINED_EVENT_DIRECT_MEASUREMENT.json`](COMBINED_EVENT_DIRECT_MEASUREMENT.json).
El cierre del panel y su puntuación están en
[`COMBINED_EVENT_FULL_MEASUREMENT.json`](COMBINED_EVENT_FULL_MEASUREMENT.json),
[`COMBINED_EVENT_FULL_MEASUREMENT.seal.json`](COMBINED_EVENT_FULL_MEASUREMENT.seal.json)
y [`COMBINED_EVENT_FULL_COVERAGE.json`](COMBINED_EVENT_FULL_COVERAGE.json).

