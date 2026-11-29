# Latencia online real del híbrido 24 RGB + 8 eventos

Se ejecutó el productor conjunto, no una suma de perfiles independientes. En
cada uno de los ocho ticks medidos, MonoDGP FP32 y el detector de eventos
generaron propuestas nuevas, se aplicó la regla congelada 24+8, y un único
tracker persistente produjo TTC calibrado y JSON.

## Resultado piloto en RTX 5070 Ti Laptop

| Frontera observada por tick | mediana | p95 | máximo |
|---|---:|---:|---:|
| RGB y paquete de eventos en RAM → JSON | 925,72 ms | 978,94 ms | 984,00 ms |
| tar/JPEG RGB + HDF5 eventos → JSON | 1.216,53 ms | 1.263,18 ms | 1.271,13 ms |

El p95 es el percentil de los ocho tiempos completos y no la suma de
percentiles de fases. Como diagnóstico, MonoDGP dominó la ruta: su mediana fue
711,56 ms y su p95 759,96 ms en este pase. El detector de eventos con grafo
CUDA tuvo p95 3,37 ms; estos valores de fase no reconstruyen el p95 conjunto.

## Paridad con el panel congelado

La ruta medida conservó 32 propuestas por tick (24 RGB + 8 eventos) en los
ocho ticks puntuables.

| Control | Resultado |
|---|---:|
| Discordancias de conteo RGB / eventos / híbrido | 0 / 0 / 0 |
| Máxima discrepancia de caja RGB | 0,000365 px |
| Máxima discrepancia de caja de eventos | 0,079834 px |
| Máxima discrepancia de caja híbrida | 0,054382 px |
| Propuestas híbridas a más de 1 px | 0 / 256 |
| Discordancias de cantidad de emisiones | 0 / 8 ticks |
| Discordancias de disponibilidad TTC | 0 / 256 emisiones |
| Máxima discrepancia TTC | 0,040453 s |

Las diferencias pequeñas son compatibles con ejecutar pesos del detector de
eventos entrenados/materializados originalmente con otra combinación de GPU y
versión de PyTorch. No se impuso paridad bit a bit; se preservó la geometría,
la disponibilidad y el productor causal.

## Cobertura del resultado

- Primera secuencia del dev20 congelado: `2Y46OkK3ff`.
- Ocho ticks de calentamiento y ocho ticks medidos, lote uno.
- 256 propuestas/emisiones medidas tras calentamiento.
- Sin apertura de referencias del panel, etiquetas TTC, Test12 ni datos
  reservados durante el timing.
- Mismos checkpoint MonoDGP, pesos de eventos, regla 24+8, tracker,
  `GEO_LEARNED` y calibración que el replay congelado.
- La cobertura científica del híbrido sigue siendo la ya congelada: 180/226
  objetos localizados y 166/226 con TTC válido. No se vuelve a estimar aquí.

## Limitaciones

Este es un piloto de una secuencia y solo ocho observaciones medidas; el p95
es descriptivo, no un estimador estable del panel completo. El host estaba
compartido y bajo presión de memoria: un primer intento FP32 falló antes de
CUDA con `WinError 1455` y, tras recuperar espacio de commit, el pase válido
mostró tiempos muy superiores a la inferencia RGB histórica. Se coordinó la
ventana GPU con los otros trabajos, pero no hubo aislamiento de sistema
operativo ni control de potencia. Por ello las cifras caracterizan esta
ejecución real congestionada y no son un límite dedicado de la RTX 5070 Ti.

La medición comienza, según la frontera elegida, con datos ya disponibles en
RAM o con archivos locales. Excluye exposición física, adquisición y
transporte del sensor. Tampoco demuestra capacidad en tiempo real: incluso la
frontera más estrecha quedó muy por encima de 20 ms p95.

El artefacto completo, con filas, fases, hashes y entorno, está en
[`MEASUREMENT.json`](MEASUREMENT.json). El protocolo y el comando exacto están
en [`PROTOCOL.md`](PROTOCOL.md) y [`REPRODUCTION.md`](REPRODUCTION.md).

